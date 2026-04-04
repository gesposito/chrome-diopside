# chrome-diopside

CDP (Chrome DevTools Protocol) command logger for Puppeteer and Playwright test suites. Runs each library's tests and captures every CDP command with natural language step labels.

## Setup

```bash
git clone --recursive <repo-url>
# or if already cloned:
git submodule update --init
```

Then set up each vendor — see [vendor/puppeteer.md](vendor/puppeteer.md) and [vendor/playwright.md](vendor/playwright.md).

## Running tests

```bash
bun run dataset              # both libraries
bun run dataset:puppeteer    # puppeteer only
bun run dataset:playwright   # playwright only
```

## Output

JSON files are written to `dataset/puppeteer/` and `dataset/playwright/`, one per test:

```json
{
  "test": "Page.click should click the button",
  "timestamp": 1712345678000,
  "commands": [
    { "direction": "send", "method": "Runtime.callFunctionOn", "step": "click on \"#submit\"", ... },
    { "direction": "receive", "id": 3, "result": {}, "step": "click on \"#submit\"", ... },
    { "direction": "send", "method": "Input.dispatchMouseEvent", "step": "click on \"#submit\"", ... }
  ]
}
```

The `step` field contains a natural language description of what the user intended (e.g. "navigate to http://...", "type \"hello\" into \"#name\""). Steps cycle through phrasing variants for diversity. Commands between high-level actions have `step: ""`.

## Project structure

```
scripts/
  run-tests.ts          # test runner (bun) — picks which test files to run
dataset/
  puppeteer/            # CDP logs from puppeteer tests
  playwright/           # CDP logs from playwright tests
vendor/
  puppeteer.md          # patch details, manual commands, upstream sync
  playwright.md         # patch details, manual commands, upstream sync
  puppeteer/            # forked submodule with CDP logging patch
  playwright/           # forked submodule with CDP logging patch
```
