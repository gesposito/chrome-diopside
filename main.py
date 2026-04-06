"""
Cerebrium endpoint: fine-tune FunctionGemma 270M on Chrome DevTools Protocol commands.

When deployed to Cerebrium, `train_model` becomes an HTTP endpoint.
Call it from run.py (the W&B sweep orchestrator) with hyperparameters.
"""

import json
import os
from pathlib import Path
from typing import Dict

import torch
import wandb
from datasets import Dataset
from huggingface_hub import login
from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only
from trl import SFTTrainer, SFTConfig


SYSTEM_MSG = "You are a browser automation assistant that translates user requests into Chrome DevTools Protocol commands."
DATASET_DIR = Path("dataset/formatted")


def load_cdp_dataset() -> Dataset:
    """Load and combine single-step + multi-step CDP examples."""
    tools = json.loads((DATASET_DIR / "tools.json").read_text())
    single_step = json.loads((DATASET_DIR / "single-step.json").read_text())
    multi_step = json.loads((DATASET_DIR / "multi-step.json").read_text())

    examples = []
    for conversation in single_step + multi_step:
        messages = [{"role": "developer", "content": SYSTEM_MSG}]
        messages.extend(conversation)
        examples.append({"messages": messages, "tools": tools})

    return Dataset.from_list(examples)


def train_model(params: Dict):
    """
    Cerebrium endpoint: train FunctionGemma with the given hyperparameters.

    Expected params:
        learning_rate, num_train_epochs, batch_size, gradient_accumulation_steps,
        lora_r, lora_alpha, lora_dropout, warmup_steps, lr_scheduler_type,
        weight_decay, test_size, seed, run_name, wandb_project
    """
    # Authenticate
    if os.getenv("HF_TOKEN"):
        login(token=os.getenv("HF_TOKEN"))
    wandb.login(key=os.getenv("WANDB_API_KEY"))

    wandb.init(
        project=params.get("wandb_project", "chrome-diopside"),
        name=params.get("run_name"),
        config=params,
    )

    base_model = params.get("base_model", "unsloth/functiongemma-270m-it")
    output_dir = params.get(
        "output_dir",
        f"/persistent-storage/functiongemma-cdp-{wandb.run.id}",
    )

    # Load model with LoRA
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model,
        max_seq_length=params.get("max_seq_length", 4096),
        load_in_4bit=False,
        load_in_8bit=False,
        load_in_16bit=True,
        full_finetuning=False,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=params.get("lora_r", 128),
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=params.get("lora_alpha", 256),
        lora_dropout=params.get("lora_dropout", 0),
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=params.get("seed", 3407),
    )

    # Load and format dataset
    dataset = load_cdp_dataset()

    def format_example(example):
        chat_str = tokenizer.apply_chat_template(
            example["messages"],
            tools=example["tools"],
            add_generation_prompt=False,
            tokenize=False,
        ).removeprefix("<bos>")
        return {"text": chat_str}

    dataset = dataset.map(format_example, remove_columns=dataset.column_names)
    dataset = dataset.train_test_split(
        test_size=params.get("test_size", 0.2),
        seed=params.get("seed", 3407),
    )

    print(f"Train: {len(dataset['train'])} | Test: {len(dataset['test'])}")

    # Trainer config
    args = SFTConfig(
        dataset_text_field="text",
        output_dir=output_dir,
        per_device_train_batch_size=params.get("batch_size", 4),
        per_device_eval_batch_size=params.get("batch_size", 4),
        gradient_accumulation_steps=params.get("gradient_accumulation_steps", 2),
        warmup_steps=params.get("warmup_steps", 10),
        num_train_epochs=params.get("num_train_epochs", 3),
        learning_rate=params.get("learning_rate", 2e-4),
        logging_steps=1,
        eval_strategy="epoch",
        save_strategy="epoch",
        optim="adamw_8bit",
        weight_decay=params.get("weight_decay", 0.001),
        lr_scheduler_type=params.get("lr_scheduler_type", "linear"),
        seed=params.get("seed", 3407),
        report_to="wandb",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        args=args,
    )

    # Only train on model responses
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<start_of_turn>user\n",
        response_part="<start_of_turn>model\n",
    )

    # Train
    trainer.train()

    # Save LoRA adapters
    lora_dir = f"{output_dir}/lora"
    model.save_pretrained(lora_dir)
    tokenizer.save_pretrained(lora_dir)

    # Save GGUF for local Mac inference
    gguf_dir = f"{output_dir}/gguf"
    model.save_pretrained_gguf(gguf_dir, tokenizer, quantization_method="Q8_0")

    wandb.finish()
    return {
        "status": "success",
        "lora_path": lora_dir,
        "gguf_path": gguf_dir,
        "wandb_run_id": wandb.run.id,
    }
