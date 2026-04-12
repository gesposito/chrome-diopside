# chrome-diopside

CDP (Chrome DevTools Protocol) command logger for Puppeteer and Playwright test suites. Runs each library's tests, captures every CDP command with natural language step labels, and formats the data for fine-tuning.

## Setup

```bash
git clone --recursive <repo-url>
# or if already cloned:
git submodule update --init
```

Then set up each vendor — see [vendor/puppeteer.md](vendor/puppeteer.md) and [vendor/playwright.md](vendor/playwright.md).

## Pipeline

```bash
# 1. Run tests and capture raw CDP logs
bun run dataset              # both libraries
bun run dataset:puppeteer    # puppeteer only
bun run dataset:playwright   # playwright only

# 2. Build training data + commands list + tool definitions
bun run build                # runs format → commands → tools

# 3. Push dataset to HuggingFace Hub
bun run push-dataset         # uploads dataset/formatted/ to HF
```

You can also run each step individually: `bun run format`, `bun run commands`, `bun run tools`.

Dataset changes only need `bun run build && bun run push-dataset` — no `cerebrium deploy` required. The training endpoint downloads the dataset from HuggingFace Hub at runtime.

## Output

### Raw data (`dataset/puppeteer/`, `dataset/playwright/`)

One JSON per passing test with every CDP command and its step label.

### Formatted data (`dataset/formatted/`)

| File                | Description                                                 |
| ------------------- | ----------------------------------------------------------- |
| `single-step.json`  | 1 user intent → 1 tool call                                 |
| `multi-step.json`   | 1 user intent → N tool calls                                |
| `multi-turn.json`   | Full conversations (N user→assistant exchanges)             |
| `cdp-commands.json` | Unique CDP commands used across all tests                   |
| `tools.json`        | Tool definitions with parameters from the CDP protocol spec |

### Training data format

```json
[
  { "role": "user", "content": "click on \"#submit\"" },
  {
    "role": "assistant",
    "tool_calls": [
      {
        "type": "function",
        "function": {
          "name": "Input.dispatchMouseEvent",
          "arguments": {
            "type": "mousePressed",
            "x": 10,
            "y": 20,
            "button": "left"
          }
        }
      }
    ]
  }
]
```

The `step` field uses diverse natural language phrasings that cycle deterministically across runs.

## Training

Fine-tuning runs on [Cerebrium](https://cerebrium.ai) (serverless GPU) with [Weights & Biases](https://wandb.ai) for experiment tracking.

### Architecture

The training pattern follows Cerebrium's endpoint-based model:

```
┌──────────────────────────┐         ┌──────────────────────────┐
│ run.py (your Mac)        │         │ Cerebrium GPU replica    │
│                          │         │                          │
│  W&B sweep agent         │ HTTP    │  main.py                 │
│  ├─ pick hyperparams ────┼────────►│  └─ train_model(params)  │
│  ├─ trigger experiment   │ async   │     ├─ load FunctionGemma│
│  └─ poll W&B for results │         │     ├─ download dataset  │
│                          │ ◄───────┤     ├─ SFTTrainer w/ LoRA│
│                          │ wandb   │     ├─ save LoRA         │
└──────────────────────────┘         │     └─ report to W&B     │
                                     └──────────────────────────┘
```

- **`main.py`** — exposes `train_model(params)`, `run_eval_inference(params)`, `get_eval_predictions(params)`, and `push_lora(params)`. When deployed, Cerebrium turns each into an HTTP endpoint. Each call spins up a fresh GPU replica.
- **`run.py`** — runs locally. Defines a W&B sweep config, then for each experiment posts the chosen hyperparameters to the Cerebrium endpoint asynchronously.
- **`cerebrium.toml`** — deployment config: GPU type (A10), scaling (0–3 replicas), 1-hour response grace period for long training runs.
- **`requirements.txt`** — pip dependencies installed into the Cerebrium image.

The dataset is NOT bundled in the Cerebrium image. It's hosted on [HuggingFace Hub](https://huggingface.co/datasets/gesposito/chrome-diopside-dataset) and downloaded at runtime by `main.py`. This means dataset changes only need `bun run push-dataset`, not a full `cerebrium deploy`.

### Files

| File               | Where it runs   | Purpose                               |
| ------------------ | --------------- | ------------------------------------- |
| `main.py`          | Cerebrium GPU   | Training + eval + push endpoints      |
| `run.py`           | Your Mac        | W&B sweep orchestrator                |
| `cerebrium.toml`   | —               | Deployment config                     |
| `requirements.txt` | Cerebrium image | Pip dependencies                      |

### Setup

1. **Accounts** — sign up for [Cerebrium](https://cerebrium.ai), [W&B](https://wandb.ai), and accept the [FunctionGemma license](https://huggingface.co/google/functiongemma-270m-it) on HuggingFace.

2. **HuggingFace token with write access** — needed both to download FunctionGemma and to upload trained adapters to your own repo. Create one at https://huggingface.co/settings/tokens (Type: "Write").

3. **Local env vars** — copy the example and fill in your keys:

   ```bash
   cp .env.example .env
   ```

   Bun auto-loads `.env` for all local scripts (`run.py`, `eval.ts`). Python scripts inherit it via Bun's child process spawning.

   The same keys also need to be set as **Cerebrium secrets** (in their dashboard) so `main.py` can use them at training time:

   ```
   HF_TOKEN          # write-enabled — download model + dataset, push trained adapters
   WANDB_API_KEY     # to report metrics
   HF_DATASET_REPO   # e.g. gesposito/chrome-diopside-dataset (optional, has default)
   ```

4. **Install Cerebrium CLI**:
   ```bash
   pip install cerebrium
   cerebrium login
   ```

### Push the dataset

```bash
bun run push-dataset
```

Uploads `dataset/formatted/` to a private HuggingFace dataset repo. Each push is a git commit, giving automatic versioning. `main.py` downloads the dataset from this repo at training and eval time.

### Deploy the training endpoint

```bash
cerebrium deploy
```

Bundles `main.py`, `cerebrium.toml`, and `requirements.txt` into a container image and prints the endpoint URL. Copy it into `run.py`'s `ENDPOINT_URL`.

Only needed when **code** changes (`main.py`, `cerebrium.toml`, `requirements.txt`). Dataset changes only need `bun run push-dataset`.

### Run a hyperparameter sweep

```bash
bun run sweep              # 5 experiments (default)
bun run sweep --count 10   # more experiments
```

Fires N training runs on Cerebrium with hyperparameters sampled by W&B's sweep agent. Each run trains in parallel (up to `max_replicas` in `cerebrium.toml`).

> **Known limitation:** the sweep currently runs as parallel **random search**, not true Bayesian optimization. The W&B sweep agent creates a local run, fires an async Cerebrium call, and closes immediately — the training metrics go to a separate W&B run on Cerebrium, so the optimizer never sees results. See the `run.py` docstring for the fix (passing the sweep run ID to Cerebrium so `main.py` resumes it instead of creating a new run).

Replicas scale to zero between runs — you only pay for actual GPU seconds.

**Sweep runs do NOT push to HuggingFace Hub** (`hub_repo` is omitted). Each run saves its LoRA to Cerebrium's persistent volume only. After the sweep:

1. Compare all runs in the W&B dashboard
2. Pick the winner — use the `eval.ts` accuracy metrics, not just `eval/loss` (lower loss doesn't always mean higher accuracy)
3. Push it to HuggingFace Hub using the `push_lora` endpoint:

```bash
curl -X POST "https://api.aws.us-east-1.cerebrium.ai/v4/p-xxxxxxxx/chrome-diopside-train/push_lora" \
  -H "Authorization: Bearer $CEREBRIUM_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"params": {"hub_repo": "your-username/chrome-diopside-cdp", "lora_path": "/persistent-storage/functiongemma-cdp-WINNER_WANDB_RUN_ID/lora"}}'
```

The `wandb_run_id` is visible in both the W&B run URL and the Cerebrium run response.

### Per-example tool subsetting

Each training example bakes the available tools into the prompt via the chat template. With all 79 CDP tool definitions attached, every example expanded to ~137k tokens (the chat template wraps each string value in `<escape>` tags, multiplying the JSON size). That's far too long for any reasonable `max_seq_length`.

`format_example` in `main.py` solves this by attaching only the tools each example actually calls, plus `num_distractors` random others so the model learns to discriminate between similar tools.

| `num_distractors` | Tool accuracy | Params accuracy | Notes |
|---|---|---|---|
| 0 | 43.1% | 42.1% | No discrimination — model always calls the only listed tool |
| 2 | 96.5% | 96.0% | Good, matches eval conditions |
| **3 (default)** | **99.5%** | **99.0%** | **Sweet spot — best accuracy** |
| 5 | 99.0% | 98.5% | Slightly worse — longer sequences add noise |
| All 79 | — | — | Doesn't fit in 8k context (~137k tokens) |

Training with distractors requires a GPU with enough VRAM for the longer sequences. L4 (22 GB) works for `num_distractors=0-1`; L40 (48 GB) or A100 is needed for `num_distractors=2+`.

> **Important:** examples must be formatted to text BEFORE creating a HuggingFace `Dataset`. `Dataset.from_list()` infers a unified schema across all examples' nested tool_call arguments, padding missing keys with `None`. This silently reintroduces null pollution even if the source JSON is clean. See the `[dataset] sanity check` log in `main.py` which catches this.

### Defaults that work

These are baked into `main.py` and verified on L40 (48 GB):

| Setting | Value | Why |
|---|---|---|
| `batch_size` | 1 | Larger batches OOM with long sequences |
| `gradient_accumulation_steps` | 8 | Effective batch size of 8 |
| `lora_r` | 32 | Sufficient for 270M model |
| `lora_alpha` | 64 | 2× rank |
| `max_seq_length` | 8192 | Fits subsetted examples comfortably |
| `num_distractors` | 3 | Best accuracy (see sweep above) |
| `num_train_epochs` | 3 | Loss plateaus around epoch 2-3 |
| `learning_rate` | 2e-4 | Standard for LoRA on small models |

### Single run (no sweep)

Trigger a single training run by hitting the deployed endpoint with curl. Pass `hub_repo` so the trained adapters get pushed to your HuggingFace account (auto-created if missing):

```bash
curl -X POST "https://api.aws.us-east-1.cerebrium.ai/v4/p-xxxxxxxx/chrome-diopside-train/train_model?async=true" \
  -H "Authorization: Bearer $CEREBRIUM_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"params": {"run_name": "test-1", "hub_repo": "your-username/chrome-diopside-cdp"}}'
```

Note the `{"params": {...}}` wrapper — Cerebrium maps JSON body keys to function kwargs, and `train_model(params)` expects a single `params` argument.

Returns a `run_id` immediately. Watch progress in the [Cerebrium dashboard](https://dashboard.cerebrium.ai) or the W&B run.

Drop `?async=true` if you want the request to block until training finishes (capped by `response_grace_period` in `cerebrium.toml`). **Async is strongly recommended** — sync requests time out at the gateway after a few minutes regardless of `response_grace_period`, killing the training job mid-run.

### Retrieve the trained model

If you passed `hub_repo` during training, the LoRA adapters are already on HuggingFace Hub. Download them locally:

```bash
huggingface-cli download your-username/chrome-diopside-cdp --local-dir ./model
```

Or from Bun/Node using `@huggingface/hub`:

```typescript
import { downloadFile, listFiles } from "@huggingface/hub";

const repo = { name: "your-username/chrome-diopside-cdp" };
const credentials = { accessToken: process.env.HF_TOKEN };

for await (const file of listFiles({ repo, credentials })) {
  const blob = await downloadFile({ repo, path: file.path, credentials });
  await Bun.write(`./model/${file.path}`, blob!);
}
```

The downloaded artifacts are LoRA adapters — to run inference locally on Mac, you'll need to merge them into the base model and convert to GGUF (see [llama.cpp](https://github.com/ggerganov/llama.cpp) / [Ollama](https://ollama.com) / [node-llama-cpp](https://github.com/withcatai/node-llama-cpp)).

> GGUF conversion is **not** done on Cerebrium. It requires building llama.cpp from source, which needs system packages the slim Debian image doesn't have. Convert locally instead — your Mac already has the build tools.

### Evaluate the trained model

The eval script compares the fine-tuned model against the base FunctionGemma on the held-out test split. It reports tool-name accuracy, required-parameter coverage, and a sample of failures.

Each test example gets the tools it actually needs plus `--num-distractors` random others (default: 2), matching how the model would be used in production with a tool pre-filter. The full 79-tool catalog doesn't fit in the model's 8k context (~137k tokens), so per-example tool subsetting is required at inference time, not just at training time.

**Setup** — inference needs PyTorch + HuggingFace in a local Python venv:

```bash
uv venv .venv
source .venv/bin/activate
uv pip install torch transformers peft
```

**Run** — remote (recommended) or local:

```bash
# Remote: two-step async flow
bun run eval --remote              # triggers base + fine-tuned inference (async)
bun run eval --remote kdi0mc6u     # same, for a specific W&B run
# → both Cerebrium runs fire in parallel, run_ids saved to outputs/eval/pending.json
# → wait for both to finish (check Cerebrium dashboard)
bun run eval --fetch               # reads pending.json, fetches both, judges, reports

# Local: from HuggingFace Hub (requires HF_TOKEN in .env if repo is private)
bun run eval --hub-repo your-username/chrome-diopside-cdp --python .venv/bin/python

# Local: from a directory
bun run eval --lora-dir ./model --python .venv/bin/python
```

`--remote` queries W&B for the run ID, fires both base and fine-tuned `run_eval_inference` calls async on Cerebrium (two parallel replicas), and saves both `run_id`s to `outputs/eval/pending.json`. `--fetch` reads that file, fetches both prediction sets via `get_eval_predictions`, and judges locally. Requires `CEREBRIUM_API_KEY`, `CEREBRIUM_ENDPOINT_URL`, and `WANDB_API_KEY` in `.env`.

**Base predictions** are cached in `outputs/eval/base-predictions.json`:

| Scenario | What happens |
|---|---|
| `--remote` | Always triggers a fresh base run on Cerebrium (no local cache used) |
| `--fetch` | Fetches base predictions from the Cerebrium run saved in `pending.json` |
| Local + cache exists | Reused (fast) |
| Local + cache missing | Generated locally via Python (~10 min on Apple Silicon) |
| `--refresh-base` (local) | Regenerated regardless of cache |

**Output**:

| File | Format | Content |
|---|---|---|
| `outputs/eval/report.md` | Markdown | Summary table, per-method accuracy, failure samples |
| `outputs/eval/report.json` | JSON | Same data, machine-readable |

**Flags**:

| Flag | Description |
|---|---|
| `--remote [run_id]` | Trigger base + fine-tuned inference async on Cerebrium. Saves run_ids to `pending.json`. No argument = latest finished W&B run. |
| `--fetch` | Fetch predictions for both runs in `pending.json`, judge locally, write report. |
| `--hub-repo <id>` | Download LoRA from HuggingFace Hub (local inference) |
| `--lora-dir <path>` | Use a local LoRA directory (local inference) |
| `--python <path>` | Python binary for local inference (default: `python3`, use `.venv/bin/python` for the venv) |
| `--refresh-base` | Re-run base model inference instead of using cache |
| `--num-distractors <n>` | Random extra tools per example (default: 2). Must fit in 8k context (~4 tools max). |
| `--max-failures <n>` | Number of failure samples in the report (default: 10) |

## Project structure

```
main.py                 # Cerebrium endpoints: train, eval inference, push_lora, get predictions
run.py                  # Local W&B sweep orchestrator
cerebrium.toml          # Cerebrium deployment config (code only, no dataset)
requirements.txt        # Python deps for Cerebrium image
scripts/
  push-dataset.ts       # Upload dataset/formatted/ to HuggingFace Hub
  status.tsx            # Ink CLI — list W&B runs, select to eval
  eval.ts               # Bun — eval orchestrator (trigger, fetch, judge, report)
  eval-inference.py     # Python — model forward pass (spawned by eval.ts for local mode)
  run-tests.ts          # runs test suites, captures raw CDP logs
  format-dataset.ts     # formats raw logs into training data splits
  list-cdp-commands.ts  # extracts unique CDP commands used
  build-tools.ts        # builds tool definitions from CDP protocol spec
dataset/
  puppeteer/            # raw CDP logs from puppeteer tests
  playwright/           # raw CDP logs from playwright tests
  formatted/            # training-ready output (also pushed to HF Hub)
vendor/
  puppeteer.md          # setup + patch docs for puppeteer
  playwright.md         # setup + patch docs for playwright
  puppeteer/            # forked submodule — CDP logging patched
  playwright/           # forked submodule — CDP logging patched
  devtools-protocol/    # submodule — CDP protocol JSON spec
  unslothai-notebooks/  # submodule — fine-tuning notebooks
  cerebriumai-examples/ # submodule — deployment examples
```
