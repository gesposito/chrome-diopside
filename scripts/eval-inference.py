"""
Inference helper for the eval pipeline.

Reads JSON-encoded prediction tasks from stdin (one per line), generates a
prediction for each using the base FunctionGemma model (optionally with a
LoRA adapter on top), and writes the parsed tool calls to stdout (also one
JSON object per line).

This is invoked by `scripts/eval.ts` (Bun) — Bun handles all the orchestration
and only shells out here for the actual model forward pass, which needs the
PyTorch/transformers/peft stack.

Input line schema:
    {
        "id": int,
        "messages": [chat-template-ready messages],
        "tools": [openai-style tool schemas]
    }

Output line schema:
    {
        "id": int,
        "raw": "<raw decoded model output>",
        "tool_calls": [{"name": str, "arguments": dict}, ...]
    }
"""

import argparse
import json
import re
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# Regex to pull tool calls out of FunctionGemma's output format. The model
# emits calls as `<start_function_call>call:NAME{args}<end_function_call>`
# where `args` is a flat key:value list, with each value optionally wrapped
# in `<escape>...<escape>`.
#
# We also accept partial calls where <end_function_call> is missing (the
# model ran out of tokens due to max_new_tokens or degenerate repetition).
# In that case we still extract the tool name + whatever args were generated.
TOOL_CALL_RE = re.compile(
    r"<start_function_call>call:(\w[\w.]+)\{(.*?)(?:\}<end_function_call>|\}?$)",
    re.DOTALL,
)
ARG_RE = re.compile(r"(\w+):(?:<escape>(.*?)<escape>|([^,}]*))")


def cast_value(raw: str):
    """Best-effort cast for argument values: int, float, bool, then string."""
    s = raw.strip().strip("'\"")
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    lower = s.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    return s


def parse_tool_calls(text: str):
    """Extract tool calls from a generated string into a structured list."""
    calls = []
    for name, body in TOOL_CALL_RE.findall(text):
        arguments = {}
        for key, escaped, plain in ARG_RE.findall(body):
            value = escaped if escaped else plain
            arguments[key] = cast_value(value)
        calls.append({"name": name, "arguments": arguments})
    return calls


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-model",
        default="unsloth/functiongemma-270m-it",
        help="HuggingFace repo for the base model.",
    )
    parser.add_argument(
        "--lora-dir",
        default=None,
        help="Local directory containing the LoRA adapter to apply.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=1024,
        help="Maximum tokens to generate per prompt.",
    )
    args = parser.parse_args()

    # Pick the best available device. MPS for Apple Silicon, CUDA elsewhere,
    # CPU as a last resort.
    if torch.backends.mps.is_available():
        device = "mps"
        dtype = torch.float32
    elif torch.cuda.is_available():
        device = "cuda"
        dtype = torch.bfloat16
    else:
        device = "cpu"
        dtype = torch.float32

    print(f"[eval-inference] device={device} dtype={dtype}", file=sys.stderr)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=dtype)
    if args.lora_dir:
        print(f"[eval-inference] loading LoRA from {args.lora_dir}", file=sys.stderr)
        model = PeftModel.from_pretrained(model, args.lora_dir)
    model.to(device)
    model.eval()

    # Override the generation config to avoid the noisy max_length warning.
    # The model ships with max_length=32768 from training, which conflicts
    # with our max_new_tokens. Setting it to None lets max_new_tokens win
    # without a warning on every single generate() call.
    if hasattr(model, "generation_config"):
        model.generation_config.max_length = None

    # Stream tasks from stdin one line at a time. This avoids loading the
    # entire test set into memory and lets the orchestrator pipeline reads
    # and writes.
    count = 0
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        task = json.loads(line)
        count += 1

        inputs = tokenizer.apply_chat_template(
            task["messages"],
            tools=task["tools"],
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.3,
            )

        # Strip the prompt tokens; we only want what the model generated.
        generated = output[0][inputs["input_ids"].shape[1] :]
        raw = tokenizer.decode(generated, skip_special_tokens=False)
        tool_calls = parse_tool_calls(raw)

        if count % 20 == 0 or count == 1:
            tools_str = (
                ", ".join(tc["name"] for tc in tool_calls) if tool_calls else "<none>"
            )
            print(
                f"[eval-inference] {count} examples done — last: {tools_str}",
                file=sys.stderr,
            )

        result = {
            "id": task["id"],
            "raw": raw,
            "tool_calls": tool_calls,
        }
        sys.stdout.write(json.dumps(result) + "\n")
        sys.stdout.flush()

    print(f"[eval-inference] finished — {count} predictions", file=sys.stderr)


if __name__ == "__main__":
    main()
