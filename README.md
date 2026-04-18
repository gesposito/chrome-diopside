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
# ── Dataset ──────────────────────────────────────────────────
bun run dataset              # 1. capture raw CDP logs from tests
bun run build                # 2. format → commands → tools
bun run push-dataset         # 3. upload to HuggingFace Hub

# ── Training ─────────────────────────────────────────────────
bun run deploy             # deploy code (only when main.py etc change)
bun run train --name v9      # single training run
bun run sweep                # hyperparameter sweep (5 runs, Bayesian)
bun run pipeline                # interactive pipeline control panel

# ── Evaluation ───────────────────────────────────────────────
bun run eval:remote          # trigger string-match eval on Cerebrium GPU
bun run eval:fetch           # fetch results + write report
bun run eval:exec            # execution-based eval against real Chrome
bun run eval:exec --grounding # …with AX-tree grounding applied to predicted calls
bun run eval:analyze         # confusion pairs + FP breakdown (diffs vs baseline if present)
bun run eval:baseline        # snapshot current report to diff future runs against

# ── Ship ─────────────────────────────────────────────────────
bun run push <wandb_run_id>  # push winning LoRA to HuggingFace Hub
bun run convert <wandb_id>   # merge LoRA + export ONNX (on Cerebrium)
bun run infer "message"      # local inference (pure Bun, no Python)
bun run try --url <url> "msg" # end-to-end: infer + ground + execute on a real page
bun run observe --url <url> "q" # list AX-tree candidates matching a query (no model)
bun run release <name> <id>  # freeze release manifest (SHAs + metrics)

# ── Runtime ──────────────────────────────────────────────────
bun run dev                  # server + extension in parallel (prefixed output)
bun run serve                # inference server only: HTTP /infer + WS /ws
bun run ext                  # extension dev build only (WXT, loads as MV3 unpacked)
```

Dataset changes only need `bun run build && bun run push-dataset` — no `bun run deploy` required. The training endpoint downloads the dataset from HuggingFace Hub at runtime. Code changes (`main.py`, `cerebrium.toml`) or Python dep changes need `bun run deploy`.

`bun run pipeline` is the interactive control panel — navigate all stages, fire each step sequentially, select a W&B run, and auto-fill its ID into eval/push/convert without manually copying IDs between commands.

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

- **`main.py`** — exposes `train_model`, `run_eval_inference`, `get_eval_predictions`, `push_lora`, `convert_to_onnx`, and `merge_and_push`. When deployed, Cerebrium turns each into an HTTP endpoint.
- **`run.py`** — runs locally. Defines a W&B sweep config, then for each experiment posts the chosen hyperparameters to the Cerebrium endpoint asynchronously.
- **`cerebrium.toml`** — deployment config: GPU type (A10), scaling (0–3 replicas), 1-hour response grace period for long training runs.
- **`pyproject.toml` + `uv.lock`** — Python dependencies managed by [uv](https://docs.astral.sh/uv/). `requirements.txt` is auto-generated from the lockfile for Cerebrium.

The dataset is NOT bundled in the Cerebrium image. It's hosted on [HuggingFace Hub](https://huggingface.co/datasets/gesposito/chrome-diopside-dataset) and downloaded at runtime by `main.py`. This means dataset changes only need `bun run push-dataset`, not a full `bun run deploy`.

### Files

| File               | Where it runs   | Purpose                               |
| ------------------ | --------------- | ------------------------------------- |
| `main.py`          | Cerebrium GPU   | Training + eval + push endpoints      |
| `run.py`           | Your Mac        | W&B sweep orchestrator                |
| `cerebrium.toml`   | —               | Deployment config                     |
| `pyproject.toml`   | —               | Python dependencies (source of truth) |
| `uv.lock`          | —               | Pinned dependency lockfile            |
| `requirements.txt` | Cerebrium image | Auto-generated from uv.lock           |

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
   uv tool install cerebrium
   uv tool run cerebrium login
   ```

### Push the dataset

```bash
bun run push-dataset
```

Uploads `dataset/formatted/` to a private HuggingFace dataset repo. Each push is a git commit, giving automatic versioning. `main.py` downloads the dataset from this repo at training and eval time.

### Deploy the training endpoint

```bash
bun run deploy
```

Bundles `main.py`, `cerebrium.toml`, and `requirements.txt` into a container image and prints the endpoint URL. Copy it into `run.py`'s `ENDPOINT_URL`.

Only needed when **code** changes (`main.py`, `cerebrium.toml`) or **Python dependencies** change. Dataset changes only need `bun run push-dataset`.

### Python dependencies

Managed with [uv](https://docs.astral.sh/uv/). The lockfile is the source of truth:

```bash
uv add torch          # add a dep → updates pyproject.toml + uv.lock + installs
uv remove peft        # remove a dep
uv sync               # install from lockfile (e.g. after git pull)
uv run python main.py # run with the managed venv
```

**Never use `uv pip`** — it bypasses the lockfile. Deps installed with `uv pip` will be wiped on the next `uv sync`.

Cerebrium doesn't support uv natively, so we export a `requirements.txt` from the lockfile:

`bun run deploy` handles the export automatically — it runs `uv export` then `cerebrium deploy` in one step.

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

### Baked-in tool knowledge (compressed schemas)

The full 63 CDP tool definitions in JSON Schema form expand to ~107k tokens (the chat template wraps each string value in `<escape>` tags). That doesn't fit in the 270M model's 8k context.

Earlier versions worked around this by subsetting tools per example (correct tool + random distractors) and adding an embedding-based pre-filter at inference. That created a distribution mismatch: training saw 4 tools, inference saw 8 embedding-picked ones — costing ~20 points of accuracy.

`compress_tools()` in `main.py` solves this by stripping parameter schemas — keeping only `{name, description}` per tool, with required param names appended to the description as a hint. Per-tool tokens drop from ~1700 → ~100, so all 63 tools fit in every prompt. Training and inference see the same tool set; no pre-filter, no distractors, no `num_distractors` to sweep.

The model learns parameter formats from training examples instead of reading them from the prompt. This follows the pattern used by Gorilla and ToolLLaMA for small models on fixed APIs.

| Approach                                   | Tools per prompt | Train ↔ inference match | Tool match accuracy |
| ------------------------------------------ | ---------------- | ----------------------- | ------------------- |
| Subsetting + embedding pre-filter (legacy) | ~8 (semantic)    | mismatched              | 62.6% (exec)        |
| **Baked-in compressed schemas**            | **All 63**       | **matched**             | **82.6% (exec)**    |

> **Important:** examples must be formatted to text BEFORE creating a HuggingFace `Dataset`. `Dataset.from_list()` infers a unified schema across all examples' nested tool_call arguments, padding missing keys with `None`. This silently reintroduces null pollution even if the source JSON is clean. See the `[dataset] sanity check` log in `main.py` which catches this.

### Defaults that work

These are baked into `main.py` and verified on L40 (48 GB):

| Setting                       | Value | Why                                         |
| ----------------------------- | ----- | ------------------------------------------- |
| `batch_size`                  | 1     | Larger batches OOM with long sequences      |
| `gradient_accumulation_steps` | 8     | Effective batch size of 8                   |
| `lora_r`                      | 32    | Sufficient for 270M model                   |
| `lora_alpha`                  | 64    | 2× rank                                     |
| `max_seq_length`              | 8192  | Fits all 63 compressed tools + conversation |
| `num_train_epochs`            | 3     | Loss plateaus around epoch 2-3              |
| `learning_rate`               | 2e-4  | Standard for LoRA on small models           |

### Single run

```bash
bun run train --name v9
bun run train --name v9 --hub-repo gesposito/chrome-diopside
bun run train --name v9 --lora-r 64
```

Fires `train_model` async on Cerebrium. All hyperparameters default to the values in the defaults table above. Monitor with `bun run pipeline`.

### Push and convert the trained model

After training, push the winning LoRA to HuggingFace Hub and convert to ONNX for local inference:

```bash
# Push LoRA from Cerebrium persistent storage to HF Hub
bun run push lpm34vo5                              # W&B run ID
bun run push lpm34vo5 --repo gesposito/my-model    # custom repo

# Convert: merge LoRA + export ONNX (runs on Cerebrium, uploads to HF Hub)
bun run convert lpm34vo5                            # W&B run ID
bun run convert --path /persistent-storage/.../lora # explicit path
```

The convert step runs on Cerebrium — it merges the LoRA into the base model, exports to ONNX, and uploads to `{hub_repo}-onnx` on HuggingFace Hub. No local Python needed.

### Local inference

After conversion, inference runs in pure Bun via `@huggingface/transformers` + `onnxruntime-node`. No Python at runtime:

```bash
bun run infer "navigate to github.com"
bun run infer "click the submit button"
echo "reload the page" | bun run infer
```

Output:

```json
{
  "tool": "Page.navigate",
  "arguments": { "url": "https://github.com" },
  "latency_ms": 142
}
```

All 63 CDP tools are passed in their compressed form (`{name, description}` only) on every call — the model knows the full parameter schema from training. No embedding pre-filter, no per-call tool subsetting; training and inference see the exact same tool catalog. The ONNX model is downloaded from HF Hub on first run and cached in `outputs/hf-cache/`. Cross-platform: runs on Mac, Windows, and Linux.

### Evaluate the trained model

The eval script compares the fine-tuned model against the base FunctionGemma on the held-out test split. It reports tool-name accuracy, required-parameter coverage, and a sample of failures.

Every test example sees all 63 CDP tools in compressed form (matches training and production inference). No subsetting, no distractor sweeps — the same prompt the model saw during training is the same prompt it sees at eval and inference time.

**Setup** — local eval and sweep need a Python venv (inference does NOT need Python):

```bash
uv sync    # installs base deps from pyproject.toml
```

Python dependencies are split into two groups in `pyproject.toml`:

- **Base** (`uv sync`) — torch, transformers, peft, wandb. For local eval + sweep.
- **Cerebrium** (`uv sync --extra cerebrium`) — adds unsloth, trl, optimum, etc. Only needed if running training locally.

The `bun run deploy` script auto-exports the full Cerebrium deps to `requirements.txt`.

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

| Scenario                 | What happens                                                            |
| ------------------------ | ----------------------------------------------------------------------- |
| `--remote`               | Always triggers a fresh base run on Cerebrium (no local cache used)     |
| `--fetch`                | Fetches base predictions from the Cerebrium run saved in `pending.json` |
| Local + cache exists     | Reused (fast)                                                           |
| Local + cache missing    | Generated locally via Python (~10 min on Apple Silicon)                 |
| `--refresh-base` (local) | Regenerated regardless of cache                                         |

**Output**:

| File                       | Format   | Content                                             |
| -------------------------- | -------- | --------------------------------------------------- |
| `outputs/eval/report.md`   | Markdown | Summary table, per-method accuracy, failure samples |
| `outputs/eval/report.json` | JSON     | Same data, machine-readable                         |

**Flags**:

| Flag                 | Description                                                                                                                     |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| `--remote [run_id]`  | Trigger base + fine-tuned inference async on Cerebrium. Saves run_ids to `pending.json`. No argument = latest finished W&B run. |
| `--fetch`            | Fetch predictions for both runs in `pending.json`, judge locally, write report.                                                 |
| `--hub-repo <id>`    | Download LoRA from HuggingFace Hub (local inference)                                                                            |
| `--lora-dir <path>`  | Use a local LoRA directory (local inference)                                                                                    |
| `--python <path>`    | Python binary for local inference (default: `python3`, use `.venv/bin/python` for the venv)                                     |
| `--refresh-base`     | Re-run base model inference instead of using cache                                                                              |
| `--max-failures <n>` | Number of failure samples in the report (default: 10)                                                                           |

### Execution-based eval

String-match accuracy tells you if the model picks the right tool; execution-based eval tells you if the generated CDP commands actually work against a real Chrome browser.

```bash
bun run eval:exec                     # full test set (~280 examples)
bun run eval:exec --max-examples 20   # quick subset
bun run eval:exec --predictions <p>   # skip inference, use saved predictions
```

Spawns a headless Chrome via `Bun.WebView` and runs both expected + predicted commands per example, reporting tool match, execution success, and false positives (correct tool name but execution failed).

Reports land in `outputs/eval/exec-report.{md,json}`.

Some commands need browser state the model can't produce (focused inputs, open dialogs, resolved `nodeId`s). `getSetupCommands()` in `eval-exec.ts` navigates to a setup page per method; `resolveRuntimeArgs()` injects runtime values (`nodeId`, history `entryId`) into the command before execution. Destructive commands (`Page.close`, `Browser.close`) skip execution and recreate the browser.

Some tools are in `SKIP_EXECUTION` because the harness can't reproduce their runtime preconditions — they're string-matched but not executed, so they don't inflate the false-positive rate:

- `Page.navigateToHistoryEntry` — needs a real browsing history
- `Browser.setWindowBounds` — headless Chrome has no OS-level window
- `DOM.scrollIntoViewIfNeeded`, `DOM.setFileInputFiles` — need a `nodeId`/`objectId` resolved at runtime
- `Input.dispatchTouchEvent` — `touchEnd`/`touchMove` require a prior `touchStart` in the same session

### Failure analysis and baseline diffs

After each `eval:exec` run, `bun run eval:analyze` prints a breakdown of confusion pairs (`expected → predicted`, sorted by count) and false-positive tools. If `outputs/eval/exec-baseline.json` exists, the output annotates each row with `FIXED (was N)`, `NEW`, `(=)`, or `(±N vs M)` — making it easy to see which confusion pairs a retrain actually fixed.

Typical loop:

```bash
bun run eval:exec       # produce outputs/eval/exec-report.json
bun run eval:baseline   # freeze current state as the baseline
# …iterate on dataset constraints, regen affected tools, retrain…
bun run eval:exec       # produce the new report
bun run eval:analyze    # diff new vs baseline; every pair annotated
```

The script reads `outputs/eval/exec-report.json`; pass `--baseline <path>` to compare against a different file.

### Grounding (AX-tree element resolution)

FunctionGemma emits `Input.dispatchMouseEvent`, `Input.insertText`, etc. with guessed coordinates and targets — it can't see the page. `src/grounding.ts` intercepts predicted calls, fetches the live page's accessibility tree via CDP (`Accessibility.getFullAXTree`), fuzzy-matches the user text against interactive elements' accessible names using `fuse.js`, and either rewrites coordinates or primes focus state before execution. Model args stay intact as a fallback when grounding can't resolve.

**Two grounding modes, dispatched by tool:**

| Tool | Mode | What grounding does |
|---|---|---|
| `Input.dispatchMouseEvent` | coord rewrite | Finds target, rewrites `x`/`y` to its bounding-box centre (`DOM.getBoxModel`) |
| `Input.dispatchDragEvent` | coord rewrite | Same as mouse — single-target drag point |
| `Input.insertText` | focus target | Finds target (filtered to `textbox`/`searchbox`/`combobox`), calls `DOM.focus` on it; call passes through unchanged |
| `Input.dispatchKeyEvent` | focus target | Same pattern — focuses the named target so the subsequent keypress lands on it |
| `DOM.scrollIntoViewIfNeeded` | nodeId inject | Finds target (broader role set incl. `heading`/`region`/landmarks), injects the real frontend `nodeId` into args |
| `DOM.setFileInputFiles` | nodeId inject | Finds target among interactive elements, injects `nodeId`; preserves the model's `files` arg |

**Utterance parsing** (powered by `compromise` for NLP, `fuse.js` for string matching):

- Verbs and fillers stripped (`click`, `the`, `type`, `in`) before fuzzy search
- Role words stripped (`button`, `link`, `checkbox`) since they describe the AX role, not the element name
- Quoted content removed (`"type 'github' in the search"` → target match runs against `"in the search"`, not `"github"`)
- Ordinal hints parsed via compromise: `"click the 3rd comments link"` → pick hits[2]; `"click the last reply"` → pick the final match; compound forms like `"twenty-third"` supported
- Context hints parsed: `"click the login in the header"` filters candidates to those whose AX ancestor chain includes `banner`/`navigation` roles. Ambiguous contexts (`search`, `form`) fall back to no-filter matching when the landmark isn't present; unambiguous landmarks (header/footer/sidebar/main/nav) stay strict

**Three entry points:**

```bash
# End-to-end: model → ground → execute on a real page
bun run try --url https://news.ycombinator.com "click the comments link"

# Execution eval with grounding applied to predicted calls; summary adds
# a "Grounding — predictions rewritten via AX tree: N/total" line
bun run eval:exec --grounding

# Pure AX-tree query (no model) — list candidates matching a description,
# useful for debugging "no match" and previewing what grounding would pick
bun run observe --url https://news.ycombinator.com "comments"
```

**Not in scope**: multi-step decomposition (e.g. `"search for github"` = focus + type + Enter) is explicitly out of scope — the model emits one tool call per inference and the grounding layer deliberately doesn't plan sequences. See the `NOT IN SCOPE` block at the top of `src/grounding.ts` for full details.

**`resolveRuntimeArgs()` in `eval-exec.ts`** now holds only two categories:
- **Session-state pulls** (`Page.navigateToHistoryEntry` fetches real entry IDs)
- **Eval-harness band-aids** (`Network.deleteCookies` default URL, `Page.navigate` URL rewriting for the `data:` sandbox)

The two `DOM.*` cases (`scrollIntoViewIfNeeded`, `setFileInputFiles`) moved to `grounding.ts` in phase 4 — they previously faked nodeId resolution with hardcoded selectors (`"#target, div, body"`, `"input[type=file], #f"`) that only worked on the eval fixture.

### Release pinning

"v19" isn't a single artifact — it's a bundle of dataset + base model + LoRA + ONNX + training config + code. `bun run release` captures the commit SHAs of each piece (via the HF API), the W&B run ID, the current git HEAD, and the eval metrics into `releases/<name>.json`. That file, once committed and tagged, makes the bundle reproducible.

```bash
# Full form (semantic name + W&B run)
bun run release v19 h0qiilug --notes "Browser.setWindowBounds tightened"

# From the pipeline Ship stage (runId auto-filled from selected run; name auto-generated)
# → produces releases/r-20260418-h0qiil.json which you can rename before tagging.

git add releases/v19.json && git commit -m "Release v19"
git tag v19 && git push --tags
```

Captured fields: `dataset`, `base_model`, `lora`, `onnx` (each with `repo` + `sha`); `wandb.run_id` + URL; `git_sha`; `eval_metrics` (tool/params/combined/FP) computed from `outputs/eval/exec-report.json` at the time of freeze.

Not yet wired: `infer.ts` and `eval-exec.ts` don't load `--release v19` to pin the ONNX SHA, and `main.py`'s `snapshot_download` doesn't take a `revision=` arg. The release file documents the pins; using them for reproducible re-runs is manual for now.

### Runtime: inference server + Chrome extension

`bun run try` is single-shot — fine for developing grounding against fixed URLs, not for using the model interactively. For a real "type a prompt, watch it drive a tab" loop the pieces are split across a **Bun server** (loads the model once, serves inference + grounding + execution) and a **Chrome extension** (WXT-based MV3 side panel that wires the active tab's `chrome.debugger` into the server over WebSocket).

#### CDP adapter abstraction

`src/grounding.ts` and the server code only know about a `CdpAdapter` interface — `cdp(method, params) → Promise<unknown>`. Three transports implement it:

| Backend | File | Use case |
|---|---|---|
| Local `Bun.WebView` | `src/cdp/webview.ts` | Server owns a headless Chrome (default for `bun run try`, `eval:exec`) |
| Remote Chrome over WS | `src/cdp/remote.ts` | Chrome running with `--remote-debugging-port=9222` (CI farms, Docker) |
| Proxy to client | `src/cdp/proxy.ts` | Extension bridges the active tab's `chrome.debugger` back over the same WS |

Every entry point (`try`, `observe`, `eval-exec`, `serve`) takes a `CdpAdapter` — the grounding layer is identical regardless of which one.

#### Bun inference server

```bash
bun run serve                              # default: :3765, gesposito/chrome-diopside-onnx
PORT=4000 bun run serve
CDP_MODEL=user/my-model bun run serve
bun run serve --release v20                # pin ONNX SHA + tokenizer SHA from releases/v20.json
```

Loads the model + compressed tools catalog once at startup, then exposes:

| Endpoint | Purpose |
|---|---|
| `GET /health` | `{ok, model, revision, startedAt, toolsLoaded}` |
| `POST /infer` | Stateless: `{userText}` → `{prediction, raw, latencyMs}`. No grounding, no execution. |
| `WS /ws` | Stateful session — see below |

WebSocket messages are a thin JSON envelope with a `type` field. Client → server:

| Client message | Meaning |
|---|---|
| `{type: "init", target}` | Open a session. `target` selects the adapter: `"webview"` (default, server-owned), `"ws://…"` (remote Chrome), `"proxy"` (client will handle `cdp-call` messages and reply with `cdp-response`). |
| `{type: "user-text", text}` | Run inference → grounding → execution against the session's adapter. |
| `{type: "cdp-response", id, result \| error}` | Proxy-mode only: reply to a `cdp-call` the server emitted. |

Server → client:

| Server message | Meaning |
|---|---|
| `{type: "ready"}` | Session adapter attached, accepting user-text. |
| `{type: "prediction", tool, arguments, latencyMs}` | Raw model output before grounding. |
| `{type: "grounding", rewritten, ...}` | Whether grounding fired + before/after args. |
| `{type: "execution", ok, result? \| error?}` | CDP call result from the adapter. |
| `{type: "cdp-call", id, method, params}` | Proxy-mode only: server asks the client to invoke a CDP method. |
| `{type: "error", message}` | Attach / transport / exec failure. |

#### Chrome extension (WXT, MV3)

The extension in `extension/` is a thin bridge — the side panel UI is plain React, the background worker is a `chrome.debugger` ↔ WebSocket forwarder. All model inference, tool selection, grounding, and CDP orchestration happen server-side.

```
┌───────────────────────────────┐            ┌──────────────────────┐
│ Chrome extension (MV3)        │            │ Bun server :3765     │
│                               │            │                      │
│  entrypoints/sidepanel/       │ runtime.   │  WsSession           │
│  App.tsx ── user prompt ──────┼─ Port ────►│  ├─ proxyAdapter     │
│                               │            │  ├─ inference        │
│  entrypoints/background.ts    │            │  ├─ groundToolCall   │
│  ├─ browser.debugger.attach   │ WebSocket  │  └─ adapter.cdp(…) ──┼─┐
│  ├─ WS client ────────────────┼────────────┤                      │ │
│  └─ runs CDP calls the        │            │                      │ │
│     server proxies back ◄─────┼────────────┼──── cdp-call ────────┼─┘
└───────────────────────────────┘            └──────────────────────┘
```

**One-time setup:**

```bash
cd extension
bun install          # if you haven't already
bun run dev          # rebuild on change → extension/.output/chrome-mv3/
```

Then in Chrome:

1. `chrome://extensions` → Developer mode ON
2. **Load unpacked** → select `extension/.output/chrome-mv3/`
3. Start the server in a separate terminal: `bun run serve`
4. Click the extension action → side panel opens → type a prompt

When a side-panel session is active, Chrome shows its standard `Chrome Diopside started debugging this browser` banner (any use of `chrome.debugger` triggers it — not suppressible).

**Files:**

| File | Role |
|---|---|
| `extension/wxt.config.ts` | Manifest + permissions (`debugger`, `activeTab`, `sidePanel`); WXT builds MV3 |
| `extension/entrypoints/background.ts` | Service worker: per-port `Session` owns one `browser.debugger` attachment + one WS to the server. On server `cdp-call`, invokes `browser.debugger.sendCommand` and replies with `cdp-response`. All other server messages forward verbatim to the side panel. |
| `extension/entrypoints/sidepanel/App.tsx` | React side-panel UI: long-lived `browser.runtime.Port` to background, color-coded log, status banner |

The extension uses WXT's `browser.*` polyfill (no `@types/chrome` needed — `@wxt-dev/browser` types `browser.debugger` and `browser.sidePanel` directly).

## Project structure

```
main.py                 # Cerebrium endpoints: train, eval inference, push_lora, get predictions
run.py                  # W&B Bayesian sweep agent (spawned by sweep.ts)
cerebrium.toml          # Cerebrium deployment config (code only, no dataset)
pyproject.toml          # Python deps (source of truth, managed by uv)
uv.lock                 # Pinned dependency lockfile
requirements.txt        # Auto-generated from uv.lock (for Cerebrium)
src/
  browser.ts                # Bun.WebView wrapper + executeCdp with timeout
  queue.ts                  # Sequential CDP command queue with retry policy
  inference.ts              # Shared inference module (shared by infer.ts + eval-exec.ts)
  grounding.ts              # AX-tree element resolution (6 CDP tools, 3 modes)
  releases.ts               # Release manifest loader (releases/<name>.json)
  server.ts                 # Bun inference server: HTTP /infer + WS /ws
  cdp/
    adapter.ts              # CdpAdapter interface — unifies the three transports
    webview.ts              # Local Bun.WebView adapter
    remote.ts               # Remote Chrome over ws://host:9222/devtools/page/<id>
    proxy.ts                # Server-side adapter that forwards CDP to a client (extension)
scripts/
  train.ts                  # Trigger a single training run on Cerebrium
  sweep.ts                  # Launch hyperparameter sweep (spawns run.py)
  pipeline.tsx              # Ink CLI — pipeline control panel
  pipeline/wandb.ts         # W&B GraphQL client + helpers
  pipeline/steps.ts         # Pipeline stage/step definitions
  pipeline/components.tsx   # Shared UI components
  eval.ts                   # String-match eval orchestrator (trigger, fetch, judge)
  eval-exec.ts              # Execution-based eval — runs predicted CDP against real Chrome
  eval-inference.py         # Python — model forward pass (local mode only)
  push-dataset.ts           # Upload dataset/formatted/ to HuggingFace Hub
  push-lora.ts              # Push trained LoRA from Cerebrium to HF Hub
  convert.ts                # Merge LoRA + export ONNX (on Cerebrium)
  infer.ts                  # Local inference CLI (pure Bun, no Python)
  generate-dataset.ts       # Synthetic dataset generation from CDP schemas via Claude API
  run-tests.ts              # Run test suites, capture raw CDP logs
  format-dataset.ts         # Format raw logs into training data splits
  list-cdp-commands.ts      # Extract unique CDP commands used
  build-tools.ts            # Build tool definitions from CDP protocol spec
  clean.ts                  # Remove generated artifacts
extension/              # Chrome MV3 extension (WXT + React)
  wxt.config.ts             # Manifest + permissions
  entrypoints/
    background.ts           # Service worker: chrome.debugger ↔ WS bridge
    sidepanel/              # React side panel UI
dataset/
  puppeteer/            # raw CDP logs from puppeteer tests
  playwright/           # raw CDP logs from playwright tests
  formatted/            # training-ready output (also pushed to HF Hub)
outputs/                # gitignored
  eval/                 # eval reports + cached predictions
  onnx/                 # ONNX model (after conversion)
  hf-cache/             # cached HF models for local inference
vendor/
  puppeteer.md          # setup + patch docs for puppeteer
  playwright.md         # setup + patch docs for playwright
  puppeteer/            # forked submodule — CDP logging patched
  playwright/           # forked submodule — CDP logging patched
  devtools-protocol/    # submodule — CDP protocol JSON spec
  unslothai-notebooks/  # submodule — fine-tuning notebooks
  cerebriumai-examples/ # submodule — deployment examples
```
