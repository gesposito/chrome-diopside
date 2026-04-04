# Playwright — CDP logging patch

## Setup

```bash
cd vendor/playwright
npm ci
npm run build
npx playwright install chromium
```

## What's patched

**`packages/playwright-core/src/server/chromium/crConnection.ts`**
- Pushes every CDP send/receive to `globalThis.__cdpLog`
- Shared with test code via `globalThis` (avoids importing server modules from tests)

**`tests/config/browserTest.ts`**
- Auto-fixture `_cdpLogging` clears the log before each test, writes JSON after
- Wraps page methods (`goto`, `click`, `fill`, etc.) with natural language step labels
- Only captures on Chromium (other browsers use different protocols)
- Writes JSON to `dataset/playwright/`

## Running a single test manually

```bash
cd vendor/playwright
npm run ctest tests/page/page-click.spec.ts
npm run ctest tests/page/page-goto.spec.ts
npm run ctest tests/library/chromium/session.spec.ts
```

## Syncing with upstream

```bash
cd vendor/playwright
git remote add upstream https://github.com/microsoft/playwright.git
git fetch upstream
git rebase upstream/main
```
