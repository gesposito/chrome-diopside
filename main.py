"""
Cerebrium training endpoint for FunctionGemma 270M on Chrome DevTools Protocol.

When deployed via `cerebrium deploy`, the `train_model` function below becomes
an HTTP endpoint at:
    POST /v4/<project>/chrome-diopside-train/train_model

The local W&B sweep orchestrator (`run.py`) calls this endpoint asynchronously
for each hyperparameter combination, passing the chosen values in the request
body. Each call spins up a fresh GPU replica, trains a LoRA adapter on the CDP
dataset, and pushes the result to a HuggingFace Hub repository.

The training stack is:
- Unsloth      — patches the model for ~2x faster training and lower VRAM use
- TRL          — provides the SFTTrainer + chat template handling
- LoRA (PEFT)  — only ~10% of parameters are trained, drastically reducing memory
- Weights & Biases — captures metrics, hyperparameters, and system stats
- HuggingFace Hub  — durable storage for the trained adapters
"""

import json
import os
import random
from pathlib import Path
from typing import Dict

import torch
import wandb
from datasets import Dataset
from huggingface_hub import HfApi, login
from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only
from trl import SFTConfig, SFTTrainer


# System prompt prepended to every training example. The model is being taught
# to map natural-language browser automation requests to CDP commands.
SYSTEM_MSG = (
    "You are a browser automation assistant that translates user requests "
    "into Chrome DevTools Protocol commands."
)

# Path inside the Cerebrium container where the bundled dataset lives.
# Files are included via `cerebrium.toml` -> [cerebrium.deployment].include.
DATASET_DIR = Path("dataset/formatted")


def load_cdp_dataset() -> Dataset:
    """
    Load the CDP training data and assemble it into the structure SFTTrainer
    expects: a list of conversations, each tagged with the available tools.

    The raw dataset is split across two files:
        single-step.json   — one user intent maps to one CDP tool call
        multi-step.json    — one user intent maps to several sequential calls

    Each example here gets the system prompt prepended and the full tool
    catalog attached. The actual subset of tools used per example is decided
    later in `format_example` (per-example tool subsetting).
    """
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
    Train a LoRA adapter for FunctionGemma on the CDP dataset.

    This function is invoked by Cerebrium when the deployed endpoint receives
    a POST request. The `params` dict comes from the request body and contains
    the hyperparameters chosen by the W&B sweep (or whatever the caller passes).

    Recognised params (all optional, sensible defaults below):
        learning_rate, num_train_epochs, batch_size, gradient_accumulation_steps,
        lora_r, lora_alpha, lora_dropout, warmup_steps, lr_scheduler_type,
        weight_decay, num_distractors, max_seq_length, test_size, seed,
        run_name, wandb_project, base_model, output_dir, hub_repo

    Returns a dict with the run status, persistent storage path, and (if
    `hub_repo` was provided) the URL of the pushed HuggingFace repository.
    """
    # ------------------------------------------------------------------
    # 1. Authenticate against external services
    # ------------------------------------------------------------------
    # HF_TOKEN is needed both to download the base model and to push the
    # trained adapter back to the Hub. WANDB_API_KEY is needed to report
    # metrics to the dashboard. Both are configured as Cerebrium secrets.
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

    # ------------------------------------------------------------------
    # 2. Load the base model and apply LoRA adapters
    # ------------------------------------------------------------------
    # `max_seq_length` controls how many tokens the model and tokenizer can
    # handle in a single example. We've sized this to fit our subsetted
    # examples (used tools + a few distractors) — see the README's
    # "Per-example tool subsetting" section for the rationale.
    max_seq_length = params.get("max_seq_length", 8192)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model,
        max_seq_length=max_seq_length,
        load_in_4bit=False,
        load_in_8bit=False,
        load_in_16bit=True,
        full_finetuning=False,
    )

    # The Gemma tokenizer ships with a high default `model_max_length` that
    # SFTTrainer respects when truncating. Force it to our value so that
    # examples longer than `max_seq_length` are caught by our filter below
    # rather than silently truncated past the response.
    tokenizer.model_max_length = max_seq_length

    # LoRA freezes the base model and trains small adapter matrices inserted
    # into each linear layer of the attention and MLP blocks. With r=32 we
    # train ~10M parameters instead of all 298M, which fits comfortably in
    # 24 GB of GPU memory at our sequence lengths.
    model = FastLanguageModel.get_peft_model(
        model,
        r=params.get("lora_r", 32),
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=params.get("lora_alpha", 64),
        lora_dropout=params.get("lora_dropout", 0),
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=params.get("seed", 3407),
    )

    # ------------------------------------------------------------------
    # 3. Load and format the dataset
    # ------------------------------------------------------------------
    dataset = load_cdp_dataset()

    # Per-example tool subsetting:
    # The chat template wraps every tool definition's string values in
    # <escape> tags, which roughly doubles the JSON size in tokens. Bundling
    # all 79 CDP tools into every example produces ~137k tokens per example,
    # well beyond any reasonable context length.
    #
    # Instead, attach only the tools the example actually calls, plus
    # `num_distractors` random others so the model still learns to choose
    # between similar options. With num_distractors=0 (the MVP default),
    # examples drop to ~2-6k tokens. Raise this for production once a working
    # baseline is established.
    num_distractors = params.get("num_distractors", 0)
    rng = random.Random(params.get("seed", 3407))

    def format_example(example):
        # Identify which tools are actually invoked in this conversation.
        used_names = set()
        for msg in example["messages"]:
            for tc in msg.get("tool_calls") or []:
                used_names.add(tc["function"]["name"])

        used_tools = [
            t for t in example["tools"] if t["function"]["name"] in used_names
        ]
        other_tools = [
            t for t in example["tools"] if t["function"]["name"] not in used_names
        ]
        distractors = rng.sample(
            other_tools, min(num_distractors, len(other_tools))
        )

        # Shuffle the combined list so the model can't learn to pick a tool
        # based on its position (e.g. "the right answer is always first").
        relevant_tools = used_tools + distractors
        rng.shuffle(relevant_tools)

        # Render the conversation through FunctionGemma's chat template.
        # The leading <bos> is stripped because SFTTrainer adds its own.
        chat_str = tokenizer.apply_chat_template(
            example["messages"],
            tools=relevant_tools,
            add_generation_prompt=False,
            tokenize=False,
        ).removeprefix("<bos>")
        return {"text": chat_str}

    dataset = dataset.map(format_example, remove_columns=dataset.column_names)

    # Defensive filter: drop any example that exceeds `max_seq_length`.
    # Without this, SFTTrainer truncates them at the front, which can chop
    # off the assistant's response. `train_on_responses_only` would then
    # find no response tokens to train on and remove the example anyway —
    # but only after a confusing crash. Filtering here is faster and clearer.
    def fits_in_context(example):
        return len(tokenizer(example["text"])["input_ids"]) <= max_seq_length

    before = len(dataset)
    dataset = dataset.filter(fits_in_context, num_proc=2)
    print(f"Filtered {before - len(dataset)}/{before} examples over {max_seq_length} tokens")

    if len(dataset) == 0:
        raise RuntimeError(
            f"No examples fit in max_seq_length={max_seq_length}. "
            f"Increase max_seq_length or num_distractors."
        )

    dataset = dataset.train_test_split(
        test_size=params.get("test_size", 0.2),
        seed=params.get("seed", 3407),
    )

    print(f"Train: {len(dataset['train'])} | Test: {len(dataset['test'])}")

    # ------------------------------------------------------------------
    # 4. Configure and run training
    # ------------------------------------------------------------------
    # batch_size=1 with 8 gradient accumulation steps gives an effective
    # batch size of 8. Larger per-device batches OOM the GPU at our
    # sequence lengths because attention is quadratic in sequence length.
    args = SFTConfig(
        dataset_text_field="text",
        output_dir=output_dir,
        per_device_train_batch_size=params.get("batch_size", 1),
        per_device_eval_batch_size=params.get("batch_size", 1),
        gradient_accumulation_steps=params.get("gradient_accumulation_steps", 8),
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
        max_length=max_seq_length,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        args=args,
    )

    # `train_on_responses_only` masks the loss so the model only learns from
    # its own outputs (the tool calls), not from the user message or the
    # tool declarations. This is the standard pattern for instruction tuning.
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<start_of_turn>user\n",
        response_part="<start_of_turn>model\n",
    )

    trainer.train()

    # ------------------------------------------------------------------
    # 5. Persist the trained adapter
    # ------------------------------------------------------------------
    # Save the LoRA adapter to Cerebrium's persistent volume. We deliberately
    # don't run GGUF conversion here — Unsloth's GGUF export builds llama.cpp
    # from source, which requires system packages the slim Debian image
    # doesn't ship with. Convert locally on Mac after downloading.
    lora_dir = f"{output_dir}/lora"
    model.save_pretrained(lora_dir)
    tokenizer.save_pretrained(lora_dir)

    # If a HuggingFace Hub repository was provided, push the adapter there.
    # The repo is auto-created on first push and is private by default.
    # This is the recommended retrieval path: HF Hub is durable, versioned,
    # and easy to download from any environment (Python, Bun/Node, etc).
    hub_repo = params.get("hub_repo")
    hub_url = None
    if hub_repo:
        api = HfApi(token=os.getenv("HF_TOKEN"))
        api.create_repo(repo_id=hub_repo, exist_ok=True, private=True)
        api.upload_folder(
            folder_path=lora_dir,
            repo_id=hub_repo,
            commit_message=f"sweep run {wandb.run.id}",
        )
        hub_url = f"https://huggingface.co/{hub_repo}"
        print(f"Uploaded to {hub_url}")

    wandb.finish()

    return {
        "status": "success",
        "lora_path": lora_dir,
        "hub_url": hub_url,
        "wandb_run_id": wandb.run.id,
    }
