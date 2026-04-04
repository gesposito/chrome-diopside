# Puppeteer — CDP logging patch

## Setup

```bash
cd vendor/puppeteer
npm install
npm run build
npx puppeteer browsers install chrome
```

## What's patched

**`packages/puppeteer-core/src/cdp/Connection.ts`**
- Adds `cdpLog` array that captures every CDP send/receive
- Exports `setCdpStep()` / `clearCdpLog()` for step labeling

**`test/src/mocha-utils.ts`**
- Imports the CDP log
- Wraps page methods (`goto`, `click`, `type`, etc.) with natural language step labels
- Writes JSON to `dataset/puppeteer/` after each test via `mochaHooks.afterEach`

## Running a single test manually

```bash
cd vendor/puppeteer
npx mocha test/build/navigation.spec.js --timeout 30000
npx mocha test/build/click.spec.js --timeout 30000
npx mocha 'test/build/cdp/*.spec.js' --timeout 30000
```

## Syncing with upstream

```bash
cd vendor/puppeteer
git remote add upstream https://github.com/puppeteer/puppeteer.git
git fetch upstream
git rebase upstream/main
```
