# chrome-diopside

CDP (Chrome DevTools Protocol) command logger for Puppeteer and Playwright test suites. Captures every CDP command each library sends during test execution.

## Setup

### Clone with submodules

```bash
git clone --recursive <repo-url>
# or if already cloned:
git submodule update --init
```

### Puppeteer

```bash
cd vendor/puppeteer
npm install
npm run build
npx puppeteer browsers install chrome
```

### Playwright

```bash
cd vendor/playwright
npm ci
npm run build
npx playwright install chromium
```

## Running tests

### Puppeteer — CDP session tests

```bash
cd vendor/puppeteer
npx mocha test/build/cdp/CDPSession.spec.js
```

### Playwright — Chromium session tests

```bash
cd vendor/playwright
npm run ctest tests/library/chromium/session.spec.ts
```

## Output

Each test produces a JSON file in `vendor/<library>/cdp-logs/`:

```json
{
  "test": "Target.createCDPSession should work",
  "timestamp": 1712345678000,
  "commands": [
    { "direction": "send", "method": "Runtime.enable", "id": 1, "timestamp": ..., "step": "" },
    { "direction": "receive", "id": 1, "result": {}, "timestamp": ..., "step": "" }
  ]
}
```

### Step support

Tests can optionally group commands by intent using `setCdpStep()`:

**Puppeteer** (`import {setCdpStep} from 'puppeteer-core/internal/cdp/Connection.js'`):

```ts
setCdpStep("navigate to page");
await page.goto(url);
setCdpStep("click button");
await page.click("#submit");
setCdpStep("");
```

**Playwright** (`import {setCdpStep} from '../../packages/playwright-core/src/server/chromium/crConnection'`):

```ts
setCdpStep("navigate to page");
await page.goto(url);
setCdpStep("click button");
await page.click("#submit");
setCdpStep("");
```

Commands are then tagged with their step name in the `step` field.

## Running other test files

### Puppeteer

```bash
cd vendor/puppeteer
# All CDP-specific tests
npx mocha 'test/build/cdp/*.spec.js'
# Navigation tests
npx mocha test/build/navigation.spec.js
# All Chrome headless tests
npm run test:chrome:headless
```

### Playwright

```bash
cd vendor/playwright
# All Chromium library tests
npm run ctest tests/library/chromium/
# Specific test file
npm run ctest tests/library/chromium/connect-over-cdp.spec.ts
# Page tests (navigation, clicks, etc.)
npm run ctest tests/page/page-goto.spec.ts
```
