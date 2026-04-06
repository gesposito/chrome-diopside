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

# 2. Extract unique CDP commands used
bun run commands

# 3. Build tool definitions from CDP protocol spec
bun run tools

# 4. Format into training data
bun run format
```

## Output

### Raw data (`dataset/puppeteer/`, `dataset/playwright/`)

One JSON per passing test with every CDP command and its step label.

### Formatted data (`dataset/formatted/`)

| File | Description |
|---|---|
| `single-step.json` | 1 user intent → 1 tool call |
| `multi-step.json` | 1 user intent → N tool calls |
| `multi-turn.json` | Full conversations (N user→assistant exchanges) |
| `cdp-commands.json` | Unique CDP commands used across all tests |
| `tools.json` | Tool definitions with parameters from the CDP protocol spec |

### Training data format

```json
[
  {"role": "user", "content": "click on \"#submit\""},
  {"role": "assistant", "tool_calls": [
    {"type": "function", "function": {"name": "Input.dispatchMouseEvent", "arguments": {"type": "mousePressed", "x": 10, "y": 20, "button": "left"}}}
  ]}
]
```

The `step` field uses diverse natural language phrasings that cycle deterministically across runs.

## Project structure

```
scripts/
  run-tests.ts          # runs test suites, captures raw CDP logs
  format-dataset.ts     # formats raw logs into training data splits
  list-cdp-commands.ts  # extracts unique CDP commands used
  build-tools.ts        # builds tool definitions from CDP protocol spec
dataset/
  puppeteer/            # raw CDP logs from puppeteer tests
  playwright/           # raw CDP logs from playwright tests
  formatted/            # training-ready output
vendor/
  puppeteer.md          # setup + patch docs for puppeteer
  playwright.md         # setup + patch docs for playwright
  puppeteer/            # forked submodule — CDP logging patched
  playwright/           # forked submodule — CDP logging patched
  devtools-protocol/    # submodule — CDP protocol JSON spec
  unslothai-notebooks/  # submodule — fine-tuning notebooks
  cerebriumai-examples/ # submodule — deployment examples
```
