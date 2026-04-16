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

# Constrain library parallelism to a small fixed number. Cerebrium's container
# sees the host's full CPU count (~52 cores) regardless of what we request in
# `cerebrium.toml`. Letting BLAS/OMP/HuggingFace datasets spawn 52 workers each
# causes contention and has previously coincided with eval-loop hangs that
# didn't reproduce when these were explicitly capped. Set them before any
# heavy import so PyTorch/numpy pick them up at initialisation time.
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("HF_DATASETS_NUM_PROC", "4")

import torch
import wandb
from datasets import Dataset
from huggingface_hub import HfApi, login
from transformers import EarlyStoppingCallback, TrainerCallback
from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only
from trl import SFTConfig, SFTTrainer


class MemoryLoggingCallback(TrainerCallback):
    """
    Print GPU + host memory usage at the moments most likely to hit limits:
    epoch boundaries, eval start/end, and save start/end. Lightweight enough
    to leave on permanently — each call is a few microseconds and prints one
    line, which is invaluable for diagnosing OOM and epoch-boundary hangs
    after the fact.
    """

    def _snapshot(self, label: str) -> None:
        parts: list[str] = []
        if torch.cuda.is_available():
            allocated_gb = torch.cuda.memory_allocated() / 1e9
            reserved_gb = torch.cuda.memory_reserved() / 1e9
            peak_gb = torch.cuda.max_memory_allocated() / 1e9
            total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            parts.append(
                f"GPU {allocated_gb:.2f}/{total_gb:.2f} GB allocated "
                f"(reserved {reserved_gb:.2f}, peak {peak_gb:.2f})"
            )
        try:
            import psutil

            process = psutil.Process(os.getpid())
            rss_gb = process.memory_info().rss / 1e9
            parts.append(f"RSS {rss_gb:.2f} GB")
        except ImportError:
            pass
        print(f"[mem] {label}: {' | '.join(parts) if parts else 'no metrics available'}")

    def on_epoch_begin(self, args, state, control, **kwargs):
        self._snapshot(f"epoch {state.epoch:.0f} begin")

    def on_epoch_end(self, args, state, control, **kwargs):
        self._snapshot(f"epoch {state.epoch:.0f} end")

    def on_evaluate(self, args, state, control, **kwargs):
        self._snapshot(f"evaluate done (epoch {state.epoch:.2f})")

    def on_save(self, args, state, control, **kwargs):
        self._snapshot(f"save done (epoch {state.epoch:.2f})")

    def on_train_end(self, args, state, control, **kwargs):
        self._snapshot("train end")


# System prompt prepended to every training example. The model is being taught
# to map natural-language browser automation requests to CDP commands.
def convert_to_onnx(params: Dict):
    """
    Merge LoRA + export ONNX using a pinned transformers<5 environment.

    The main Cerebrium image has transformers 5.x which is incompatible with
    optimum's ONNX exporter. This endpoint creates a temporary venv with
    transformers 4.x + optimum, runs the export there, and uploads the result.

    Required params:
        lora_path:  path on persistent storage
        hub_repo:   HF repo base name (ONNX uploaded to {hub_repo}-onnx)
    """
    if os.getenv("HF_TOKEN"):
        login(token=os.getenv("HF_TOKEN"))

    lora_path = params["lora_path"]
    hub_repo = params["hub_repo"]
    onnx_repo = params.get("onnx_repo", f"{hub_repo}-onnx")
    base_model = "unsloth/functiongemma-270m-it"

    print(f"Convert to ONNX (transformers 4.x subprocess):", flush=True)
    print(f"  LoRA: {lora_path}", flush=True)
    print(f"  Upload to: {onnx_repo}", flush=True)

    # Step 1: Merge LoRA (uses the main environment's transformers 5.x)
    print("Merging LoRA...", flush=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    base = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.float32)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = PeftModel.from_pretrained(base, lora_path)
    merged = model.merge_and_unload()

    merged_path = f"/tmp/functiongemma-merged-{os.getpid()}"
    merged.save_pretrained(merged_path)
    tokenizer.save_pretrained(merged_path)
    print(f"Merged model saved to {merged_path}", flush=True)

    # Step 2: ONNX export in a clean subprocess with pinned transformers<5
    onnx_path = f"/tmp/functiongemma-onnx-{os.getpid()}"
    print("Creating export environment + running ONNX export...", flush=True)

    import subprocess, sys
    export_script = f"""
import subprocess, sys, os

# Create a temporary venv with transformers<5 + optimum
venv_path = "/tmp/onnx-export-venv"
subprocess.check_call([sys.executable, "-m", "venv", venv_path])
pip = os.path.join(venv_path, "bin", "pip")
python = os.path.join(venv_path, "bin", "python")

print("Installing transformers<5 + optimum...", flush=True)
subprocess.check_call([pip, "install", "-q", "transformers<5", "optimum[onnxruntime]", "torch", "sentencepiece", "protobuf"])

print("Running ONNX export (with KV cache for generation)...", flush=True)
subprocess.check_call([
    python, "-m", "optimum.exporters.onnx",
    "--model", "{merged_path}",
    "--task", "text-generation-with-past",
    "{onnx_path}",
])
print("ONNX export done.", flush=True)
"""
    result = subprocess.run(
        [sys.executable, "-c", export_script],
        capture_output=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ONNX export failed with exit code {result.returncode}")

    # Step 3: Upload to HF Hub
    print(f"Uploading to {onnx_repo}...", flush=True)
    api = HfApi(token=os.getenv("HF_TOKEN"))
    api.create_repo(repo_id=onnx_repo, exist_ok=True, private=True)
    api.upload_folder(
        folder_path=onnx_path,
        repo_id=onnx_repo,
        commit_message="ONNX export (transformers 4.x)",
    )

    hub_url = f"https://huggingface.co/{onnx_repo}"
    print(f"Uploaded to {hub_url}", flush=True)

    return {"status": "success", "hub_url": hub_url, "onnx_repo": onnx_repo}


def merge_and_push(params: Dict):
    """
    Merge a LoRA adapter into the base model and push to HuggingFace Hub.

    The merged model (safetensors + tokenizer) can be loaded directly by
    @huggingface/transformers in Bun/Node — no ONNX/GGUF conversion needed.
    This bypasses all conversion compatibility issues with FunctionGemma.

    Required params:
        lora_path:  path on persistent storage
        hub_repo:   HF repo for the merged model (default: {original}-merged)
    """
    if os.getenv("HF_TOKEN"):
        login(token=os.getenv("HF_TOKEN"))

    lora_path = params["lora_path"]
    hub_repo = params["hub_repo"]
    merged_repo = params.get("merged_repo", f"{hub_repo}-merged")
    base_model = "unsloth/functiongemma-270m-it"

    print(f"Merge and push:", flush=True)
    print(f"  LoRA: {lora_path}", flush=True)
    print(f"  Upload to: {merged_repo}", flush=True)

    # Merge LoRA into base model
    print("Loading base model...", flush=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    base = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.float32)
    tokenizer = AutoTokenizer.from_pretrained(base_model)

    print(f"Applying LoRA from {lora_path}...", flush=True)
    model = PeftModel.from_pretrained(base, lora_path)

    print("Merging...", flush=True)
    merged = model.merge_and_unload()

    merged_path = f"/tmp/functiongemma-merged-{os.getpid()}"
    print(f"Saving merged model to {merged_path}...", flush=True)
    merged.save_pretrained(merged_path)
    tokenizer.save_pretrained(merged_path)

    # Upload to HF Hub
    print(f"Uploading to {merged_repo}...", flush=True)
    api = HfApi(token=os.getenv("HF_TOKEN"))
    api.create_repo(repo_id=merged_repo, exist_ok=True, private=True)
    api.upload_folder(
        folder_path=merged_path,
        repo_id=merged_repo,
        commit_message="Merged model (base + LoRA)",
    )

    hub_url = f"https://huggingface.co/{merged_repo}"
    print(f"Uploaded to {hub_url}", flush=True)

    return {"status": "success", "hub_url": hub_url, "merged_repo": merged_repo}


def push_lora(params: Dict):
    """
    Push an already-saved LoRA adapter from Cerebrium's persistent storage to
    HuggingFace Hub. Useful when a training run completed but the upload step
    failed (wrong repo name, network issue, etc.) — avoids re-training.

    Required params:
        hub_repo:   HuggingFace repo id, e.g. "username/chrome-diopside-cdp"
        lora_path:  path on persistent storage, e.g.
                    "/persistent-storage/functiongemma-cdp-<wandb_run_id>/lora"

    Optional params:
        message:    commit message (default: "upload")
    """
    print("Push LoRA config:")
    print(json.dumps({"hub_repo": params["hub_repo"], "lora_path": params["lora_path"]}, indent=2))

    login(token=os.getenv("HF_TOKEN"))
    api = HfApi(token=os.getenv("HF_TOKEN"))
    api.create_repo(repo_id=params["hub_repo"], exist_ok=True, private=True)
    api.upload_folder(
        folder_path=params["lora_path"],
        repo_id=params["hub_repo"],
        commit_message=params.get("message", "upload"),
    )
    url = f"https://huggingface.co/{params['hub_repo']}"
    print(f"Uploaded to {url}")
    return {"status": "success", "hub_url": url}


def run_eval_inference(params: Dict, run_id: str = ""):
    """
    Run inference on the held-out test split and return predictions.

    This is the GPU-accelerated version of what scripts/eval-inference.py does
    locally. The Bun eval script can call this endpoint instead of spawning a
    slow local Python process.

    Cerebrium injects `run_id` automatically when called async. Predictions
    are saved to /persistent-storage/eval-predictions/{run_id}.json so they
    can be fetched later via get_eval_predictions().

    Required params:
        lora_path:  path on persistent storage, e.g.
                    "/persistent-storage/functiongemma-cdp-<wandb_run_id>/lora"
                    Pass null/omit to run the base model only.

    Optional params:
        num_distractors: number of distractor tools per example (default: 2)
        max_new_tokens:  max generation length per example (default: 1024)

    Returns a list of {id, raw, tool_calls} predictions.
    """
    import re

    if os.getenv("HF_TOKEN"):
        login(token=os.getenv("HF_TOKEN"))

    resolved = {
        "base_model": "unsloth/functiongemma-270m-it",
        "lora_path": params.get("lora_path"),
        "num_distractors": params.get("num_distractors", 7),
        "max_new_tokens": params.get("max_new_tokens", 1024),
        "max_examples_per_tool": params.get("max_examples_per_tool", 50),
        "seed": params.get("seed", 3407),
    }
    print("Resolved eval config:", flush=True)
    print(json.dumps(resolved, indent=2), flush=True)

    base_model = resolved["base_model"]
    lora_path = resolved["lora_path"]
    num_distractors = resolved["num_distractors"]
    max_new_tokens = resolved["max_new_tokens"]
    seed = resolved["seed"]

    # Load model — using transformers directly (not Unsloth) since we only
    # need inference, not training optimizations.
    print("Loading base model...", flush=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.bfloat16)
    print("Base model loaded.", flush=True)
    if lora_path:
        print(f"Loading LoRA from {lora_path}...", flush=True)
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, lora_path)
        print("LoRA loaded.", flush=True)
    print("Moving model to GPU...", flush=True)
    model.to("cuda")
    model.eval()
    print("Model ready on GPU.", flush=True)

    if hasattr(model, "generation_config"):
        model.generation_config.max_length = None

    # Load the raw dataset (plain list, not HF Dataset — avoids null padding)
    print("Loading dataset...", flush=True)
    raw_examples = load_cdp_dataset()
    raw_examples = balance_examples(
        raw_examples, resolved["max_examples_per_tool"], seed,
    )
    print(f"Dataset loaded: {len(raw_examples)} examples", flush=True)

    all_tools = json.loads((get_dataset_dir() / "tools.json").read_text())
    print(f"Tools loaded: {len(all_tools)}", flush=True)

    # Reproduce the same train/test split
    rng_obj = random.Random(seed)
    indices = list(range(len(raw_examples)))
    rng_split = random.Random(seed)
    rng_split.shuffle(indices)
    test_size = int(len(raw_examples) * 0.2)
    test_indices = indices[:test_size]
    print(f"Test split: {len(test_indices)} examples", flush=True)

    # Sanity check: verify no null pollution in the raw data
    first_ex = raw_examples[test_indices[0]]
    for msg in first_ex["messages"]:
        if msg.get("tool_calls"):
            args = msg["tool_calls"][0]["function"]["arguments"]
            null_count = sum(1 for v in args.values() if v is None)
            print(f"[dataset] first test example args: {len(args)} keys, {null_count} nulls", flush=True)
            break

    print("Starting inference...", flush=True)

    # Tool call parsing regex (same as eval-inference.py)
    TOOL_CALL_RE = re.compile(
        r"<start_function_call>call:(\w[\w.]+)\{(.*?)(?:\}<end_function_call>|\}?$)",
        re.DOTALL,
    )
    ARG_RE = re.compile(r"(\w+):(?:<escape>(.*?)<escape>|([^,}]*))")

    def cast_value(raw):
        s = raw.strip().strip("'\"")
        try: return int(s)
        except ValueError: pass
        try: return float(s)
        except ValueError: pass
        if s.lower() == "true": return True
        if s.lower() == "false": return False
        return s

    def parse_tool_calls(text):
        calls = []
        for name, body in TOOL_CALL_RE.findall(text):
            arguments = {}
            for key, escaped, plain in ARG_RE.findall(body):
                value = escaped if escaped else plain
                arguments[key] = cast_value(value)
            calls.append({"name": name, "arguments": arguments})
        return calls

    predictions = []
    for i, idx in enumerate(test_indices):
        example = raw_examples[idx]

        # Per-example tool subsetting
        used_names = set()
        for msg in example["messages"]:
            for tc in msg.get("tool_calls") or []:
                used_names.add(tc["function"]["name"])
        used_tools = [t for t in all_tools if t["function"]["name"] in used_names]
        other_tools = [t for t in all_tools if t["function"]["name"] not in used_names]

        # Same-domain distractor bias as in training (see train_model).
        used_namespaces = {n.split(".", 1)[0] for n in used_names if "." in n}
        same_domain = [
            t for t in other_tools
            if t["function"]["name"].split(".", 1)[0] in used_namespaces
        ]
        other_domain = [
            t for t in other_tools
            if t["function"]["name"].split(".", 1)[0] not in used_namespaces
        ]
        rng_obj.shuffle(same_domain)
        rng_obj.shuffle(other_domain)
        target_same = min(len(same_domain), max(1, (num_distractors * 2) // 3))
        distractors = same_domain[:target_same]
        remaining = num_distractors - len(distractors)
        distractors += other_domain[:remaining]
        if len(distractors) < num_distractors:
            leftover = same_domain[target_same:] + other_domain[remaining:]
            distractors += leftover[: num_distractors - len(distractors)]

        tools = used_tools + distractors
        rng_obj.shuffle(tools)

        # Build prompt (system + user only)
        messages = [
            {"role": "developer", "content": SYSTEM_MSG},
            *[m for m in example["messages"] if m["role"] not in ("assistant", "tool")],
        ]

        inputs = tokenizer.apply_chat_template(
            messages, tools=tools, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).to("cuda")

        with torch.no_grad():
            output = model.generate(
                **inputs, max_new_tokens=max_new_tokens,
                do_sample=False, pad_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.3,
            )

        generated = output[0][inputs["input_ids"].shape[1]:]
        raw = tokenizer.decode(generated, skip_special_tokens=False)

        # Include the expected tool calls so the Bun eval script can judge
        # without needing to reproduce the exact same test split locally.
        expected_calls = []
        for msg in example["messages"]:
            for tc in msg.get("tool_calls") or []:
                # Defensive: strip any None values that might have leaked in
                args = {k: v for k, v in tc["function"]["arguments"].items() if v is not None}
                expected_calls.append({
                    "name": tc["function"]["name"],
                    "arguments": args,
                })

        user_content = next(
            (m.get("content", "") for m in example["messages"] if m["role"] == "user"),
            "",
        )

        predictions.append({
            "id": i,
            "user": user_content,
            "expected": expected_calls,
            "raw": raw,
            "tool_calls": parse_tool_calls(raw),
        })

        if (i + 1) % 20 == 0 or i == 0:
            last = predictions[-1]["tool_calls"]
            names = ", ".join(tc["name"] for tc in last) if last else "<none>"
            print(f"[eval] {i + 1}/{len(test_indices)} — last: {names}", flush=True)

    print(f"[eval] finished — {len(predictions)} predictions", flush=True)

    # Save to persistent storage so results can be fetched later via
    # get_eval_predictions() without re-running inference.
    # run_id is injected by Cerebrium when called async.
    run_id = run_id or "latest"
    output_path = Path(f"/persistent-storage/eval-predictions/{run_id}.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps({"predictions": predictions}))
    print(f"[eval] saved predictions to {output_path}", flush=True)

    return {"predictions": predictions, "saved_to": str(output_path)}


def get_eval_predictions(params: Dict):
    """
    Fetch saved eval predictions from persistent storage.
    Called after run_eval_inference completes asynchronously.

    Required params:
        run_id: the Cerebrium run_id used when calling run_eval_inference
    """
    run_id = params.get("run_id")
    print(f"get_eval_predictions: run_id={run_id}", flush=True)

    # List all saved predictions for debugging
    pred_dir = Path("/persistent-storage/eval-predictions")
    if pred_dir.exists():
        files = list(pred_dir.glob("*.json"))
        print(f"get_eval_predictions: {len(files)} files in {pred_dir}:", flush=True)
        for f in files:
            print(f"  {f.name} ({f.stat().st_size} bytes)", flush=True)
    else:
        print(f"get_eval_predictions: {pred_dir} does not exist", flush=True)

    if not run_id:
        return {"error": "run_id is required"}

    path = Path(f"/persistent-storage/eval-predictions/{run_id}.json")
    print(f"get_eval_predictions: looking for {path} (exists={path.exists()})", flush=True)

    if not path.exists():
        return {"error": f"No predictions found for run_id {run_id}", "status": "not_found"}

    data = json.loads(path.read_text())
    count = len(data.get("predictions", []))
    print(f"get_eval_predictions: returning {count} predictions", flush=True)
    return data


SYSTEM_MSG = (
    "You are a browser automation assistant that translates user requests "
    "into Chrome DevTools Protocol commands."
)

# Dataset repo on HuggingFace Hub. Pushed via `bun run push-dataset`.
# Downloaded at runtime so dataset changes don't require a `cerebrium deploy`.
HF_DATASET_REPO = os.getenv("HF_DATASET_REPO", "gesposito/chrome-diopside-dataset")

_dataset_dir: Path | None = None


def get_dataset_dir() -> Path:
    """Download the dataset from HuggingFace Hub (cached after first call)."""
    global _dataset_dir
    if _dataset_dir and _dataset_dir.exists():
        return _dataset_dir

    from huggingface_hub import snapshot_download
    local_path = snapshot_download(
        repo_id=HF_DATASET_REPO,
        repo_type="dataset",
        token=os.getenv("HF_TOKEN"),
        # Cache to ephemeral /tmp instead of persistent storage. Cerebrium
        # sets HF_HOME to /persistent-storage/.cache/huggingface/ which
        # makes the cache survive across containers. Good for the base model
        # (avoids re-downloading 500 MB each time), bad for the dataset
        # (serves stale data after `bun run push-dataset`). Using /tmp
        # forces a fresh download on each new container.
        cache_dir="/tmp/hf_dataset_cache",
    )
    _dataset_dir = Path(local_path)
    print(f"Dataset loaded from {HF_DATASET_REPO} → {_dataset_dir}", flush=True)
    _diagnose_dataset(_dataset_dir)
    return _dataset_dir


def _diagnose_dataset(dataset_dir: Path) -> None:
    """Print a quick check of dataset quality — catches stale cache issues."""
    data = json.loads((dataset_dir / "single-step.json").read_text())
    null_count = 0
    total_params = 0
    for ex in data[:20]:
        for msg in ex:
            if msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    for k, v in tc["function"]["arguments"].items():
                        total_params += 1
                        if v is None:
                            null_count += 1
    first_args = {}
    for msg in data[0]:
        if msg.get("tool_calls"):
            first_args = msg["tool_calls"][0]["function"]["arguments"]
            break
    print(f"[dataset] first 20 examples: {total_params} params, {null_count} nulls", flush=True)
    print(f"[dataset] example args: {json.dumps(first_args)}", flush=True)


def balance_examples(raw_examples: list[dict], max_per_tool: int, seed: int) -> list[dict]:
    """
    Cap examples per primary tool to reduce class imbalance.

    The dataset is already deduplicated by phrasing template in
    format-dataset.ts. This is a safety-net cap to prevent any single
    tool from dominating training.
    """
    if max_per_tool <= 0:
        return raw_examples

    from collections import defaultdict

    by_tool = defaultdict(list)
    for ex in raw_examples:
        primary = None
        for msg in ex["messages"]:
            if msg.get("tool_calls"):
                primary = msg["tool_calls"][0]["function"]["name"]
                break
        by_tool[primary or "unknown"].append(ex)

    print(f"[balance] before: {len(raw_examples)} examples across {len(by_tool)} tools", flush=True)
    for name, exs in sorted(by_tool.items(), key=lambda x: -len(x[1])):
        print(f"  {name}: {len(exs)}", flush=True)

    balanced = []
    rng = random.Random(seed)
    for tool, examples in by_tool.items():
        if len(examples) > max_per_tool:
            rng.shuffle(examples)
            balanced.extend(examples[:max_per_tool])
        else:
            balanced.extend(examples)

    print(f"[balance] after: {len(balanced)} examples (cap={max_per_tool}/tool)", flush=True)
    return balanced


def load_cdp_dataset() -> list[dict]:
    """
    Load the CDP training data as a plain Python list.

    Returns a list of dicts, each with "messages" and "tools" keys.
    Deliberately NOT a HuggingFace Dataset — Dataset.from_list() infers a
    unified schema across all examples and pads missing argument keys with
    None, which reintroduces the null pollution we stripped in the formatter.
    Callers convert to Dataset after rendering to flat text strings.
    """
    dataset_dir = get_dataset_dir()
    tools = json.loads((dataset_dir / "tools.json").read_text())
    single_step = json.loads((dataset_dir / "single-step.json").read_text())
    multi_step = json.loads((dataset_dir / "multi-step.json").read_text())

    examples = []
    for conversation in single_step + multi_step:
        messages = [{"role": "developer", "content": SYSTEM_MSG}]
        messages.extend(conversation)
        examples.append({"messages": messages, "tools": tools})

    return examples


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

    # Resolve every parameter to its final value (caller-supplied or default)
    # *before* using any of them. This gives us a single source of truth that
    # we can log, push to W&B, and (if needed) reproduce a run from.
    resolved = {
        "base_model": params.get("base_model", "unsloth/functiongemma-270m-it"),
        "wandb_project": params.get("wandb_project", "chrome-diopside"),
        "run_name": params.get("run_name"),
        "hub_repo": params.get("hub_repo"),
        "max_seq_length": params.get("max_seq_length", 8192),
        "num_distractors": params.get("num_distractors", 7),
        "test_size": params.get("test_size", 0.2),
        "seed": params.get("seed", 3407),
        # LoRA
        "lora_r": params.get("lora_r", 32),
        "lora_alpha": params.get("lora_alpha", 64),
        "lora_dropout": params.get("lora_dropout", 0),
        # Training
        "num_train_epochs": params.get("num_train_epochs", 3),
        "batch_size": params.get("batch_size", 1),
        "gradient_accumulation_steps": params.get("gradient_accumulation_steps", 8),
        "learning_rate": params.get("learning_rate", 2e-4),
        "warmup_steps": params.get("warmup_steps", 10),
        "weight_decay": params.get("weight_decay", 0.001),
        "lr_scheduler_type": params.get("lr_scheduler_type", "linear"),
        "max_examples_per_tool": params.get("max_examples_per_tool", 50),
    }

    print("Resolved training config:")
    print(json.dumps(resolved, indent=2))

    wandb.init(
        project=resolved["wandb_project"],
        name=resolved["run_name"],
        config=resolved,
    )

    base_model = resolved["base_model"]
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
    max_seq_length = resolved["max_seq_length"]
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
        r=resolved["lora_r"],
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=resolved["lora_alpha"],
        lora_dropout=resolved["lora_dropout"],
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=resolved["seed"],
    )

    # ------------------------------------------------------------------
    # 3. Load and format the dataset
    # ------------------------------------------------------------------
    raw_examples = load_cdp_dataset()
    raw_examples = balance_examples(
        raw_examples, resolved["max_examples_per_tool"], resolved["seed"],
    )

    # Per-example tool subsetting:
    # The chat template wraps every tool definition's string values in
    # <escape> tags, which roughly doubles the JSON size in tokens. Bundling
    # all 79 CDP tools into every example produces ~137k tokens per example,
    # well beyond any reasonable context length.
    #
    # Instead, attach only the tools the example actually calls, plus
    # `num_distractors` random others so the model learns to discriminate.
    # Sweeping num_distractors on v8 showed 3 is optimal:
    #   distractors=0 → 43.1% tool accuracy (no discrimination ability)
    #   distractors=2 → 96.5%
    #   distractors=3 → 99.5% ← sweet spot
    #   distractors=5 → 99.0% (longer sequences = noisier signal)
    num_distractors = resolved["num_distractors"]
    rng = random.Random(resolved["seed"])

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

        # Hard distractor selection: prefer tools from the same domain
        # (namespace prefix) as the used tools. Same-domain tools are the
        # ones the model actually confuses (e.g. Emulation.setUserAgent
        # vs Emulation.setDeviceMetrics), so distractors from the same
        # namespace teach discrimination where it matters. Fill remaining
        # slots with random out-of-domain tools for variety.
        used_namespaces = {n.split(".", 1)[0] for n in used_names if "." in n}
        same_domain = [
            t for t in other_tools
            if t["function"]["name"].split(".", 1)[0] in used_namespaces
        ]
        other_domain = [
            t for t in other_tools
            if t["function"]["name"].split(".", 1)[0] not in used_namespaces
        ]
        rng.shuffle(same_domain)
        rng.shuffle(other_domain)

        # Aim for up to 2/3 same-domain, rest out-of-domain. This ensures
        # the model always sees at least one cross-domain distractor so it
        # doesn't just learn namespace-level shortcuts.
        target_same = min(len(same_domain), max(1, (num_distractors * 2) // 3))
        distractors = same_domain[:target_same]
        remaining = num_distractors - len(distractors)
        distractors += other_domain[:remaining]
        # If still short (tiny namespace), backfill from whichever pool has items
        if len(distractors) < num_distractors:
            leftover = same_domain[target_same:] + other_domain[remaining:]
            distractors += leftover[: num_distractors - len(distractors)]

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

    # Format each example to text BEFORE creating the Dataset. This avoids
    # Dataset.from_list() inferring a unified schema across all examples'
    # nested tool_call arguments, which pads missing keys with None and
    # reintroduces the null pollution stripped by format-dataset.ts.
    formatted = [format_example(ex) for ex in raw_examples]

    # Sanity check: verify no "None" pollution leaked into the formatted text.
    # This catches Dataset.from_list() regressions or upstream data issues.
    none_count = sum(1 for f in formatted[:50] if ":None" in f["text"] or ",None" in f["text"])
    if none_count > 0:
        print(f"WARNING: {none_count}/50 formatted examples contain 'None' values — "
              f"possible null pollution from Dataset.from_list() or upstream data", flush=True)
    else:
        print(f"[dataset] sanity check passed: 0/50 examples contain None values", flush=True)

    dataset = Dataset.from_list(formatted)  # flat {"text": str} — no nesting issues

    # Defensive filter: drop any example that exceeds `max_seq_length`.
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
        test_size=resolved["test_size"],
        seed=resolved["seed"],
    )

    print(f"Train: {len(dataset['train'])} | Test: {len(dataset['test'])}")

    # ------------------------------------------------------------------
    # 4. Configure and run training
    # ------------------------------------------------------------------
    # batch_size=1 with 8 gradient accumulation steps gives an effective
    # batch size of 8. Larger per-device batches OOM the GPU at our
    # sequence lengths because attention is quadratic in sequence length.
    # Bisect summary (see git history for full configs and run logs):
    #   - Each production callback works individually (bisect-1 through 4).
    #   - All combinations work EXCEPT packing=False + load_best_model_at_end,
    #     which causes a reproducible hang at the epoch-1 eval boundary
    #     (bisect-5 hung, bisect-8 hung).
    #   - v1-production (load_best + early_stopping + save_total_limit, no
    #     packing=False) completed successfully.
    #
    # DO NOT add packing=False to this config.
    args = SFTConfig(
        dataset_text_field="text",
        output_dir=output_dir,
        per_device_train_batch_size=resolved["batch_size"],
        per_device_eval_batch_size=resolved["batch_size"],
        gradient_accumulation_steps=resolved["gradient_accumulation_steps"],
        warmup_steps=resolved["warmup_steps"],
        num_train_epochs=resolved["num_train_epochs"],
        learning_rate=resolved["learning_rate"],
        logging_steps=1,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        optim="adamw_8bit",
        weight_decay=resolved["weight_decay"],
        lr_scheduler_type=resolved["lr_scheduler_type"],
        seed=resolved["seed"],
        report_to="wandb",
        dataset_num_proc=2,
        max_length=max_seq_length,
    )

    callbacks: list[TrainerCallback] = [
        MemoryLoggingCallback(),
        EarlyStoppingCallback(early_stopping_patience=2),
    ]

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        args=args,
        callbacks=callbacks,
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
    # Save the LoRA adapter to Cerebrium's persistent volume. ONNX export
    # is handled by the convert_to_onnx endpoint separately.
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

    run_id = wandb.run.id
    wandb.finish()

    return {
        "status": "success",
        "lora_path": lora_dir,
        "hub_url": hub_url,
        "wandb_run_id": run_id,
    }
