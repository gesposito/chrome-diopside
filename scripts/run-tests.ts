#!/usr/bin/env bun

import { $ } from "bun";
import { existsSync, mkdirSync } from "fs";
import { join } from "path";

const ROOT = join(import.meta.dirname, "..");
const DATASET = join(ROOT, "dataset");

// Puppeteer tests — run via mocha from vendor/puppeteer
// Kept only tests that represent actions a user would actually request.
const puppeteerTests = [
  // Navigation — "go to this page", "go back", "reload"
  "navigation.spec.js",
  // Clicking — "click this button", "click that link"
  "click.spec.js",
  // Typing — "type my email", "press Enter"
  "keyboard.spec.js",
  // Mouse — "scroll down", "right click", "drag this"
  "mouse.spec.js",
  // File upload — "upload this file"
  "input.spec.js",
  // Touch — "tap on this"
  "touchscreen.spec.js",
  // Drag and drop — "drag this item over there"
  "drag-and-drop.spec.js",
  // Page content — "what's on the page", "run this script"
  "page.spec.js",
  "evaluation.spec.js",
  // Waiting — "wait until this appears"
  "waittask.spec.js",
  // Dialogs — "accept the popup", "dismiss the alert"
  "dialog.spec.js",
  // Frames — "click inside the iframe"
  "frame.spec.js",
  // Cookies — "set a cookie", "check my cookies"
  "cookies.spec.js",
  // Finding elements — "find the search box", "get all the links"
  "elementhandle.spec.js",
  "locator.spec.js",
  "queryselector.spec.js",
  // PDF — "save this page as PDF"
  "cdp/pdf.spec.js",
  // Back/forward cache — "go back to the previous page"
  "cdp/bfcache.spec.js",
];

// Playwright tests — run via npm run ctest from vendor/playwright
// Kept only tests that represent actions a user would actually request.
const playwrightTests = [
  // Navigation — "go to this page", "go back", "wait for it to load"
  "tests/page/page-goto.spec.ts",
  "tests/page/page-navigation.spec.ts",
  "tests/page/page-history.spec.ts",
  "tests/page/page-wait-for-load-state.spec.ts",
  // Clicking — "click this button", "check that checkbox"
  "tests/page/page-click.spec.ts",
  "tests/page/page-check.spec.ts",
  // Filling forms — "type my name", "fill in the email field"
  "tests/page/page-fill.spec.ts",
  "tests/page/page-keyboard.spec.ts",
  // Mouse — "scroll down", "hover over the menu"
  "tests/page/page-mouse.spec.ts",
  // Drag and drop — "drag this file into the upload area"
  "tests/page/page-drag.spec.ts",
  // Focus — "focus on the search box"
  "tests/page/page-focus.spec.ts",
  // Dropdowns — "select 'English' from the language dropdown"
  "tests/page/page-select-option.spec.ts",
  // Page content — "what's on this page", "run a script"
  "tests/page/page-evaluate.spec.ts",
  "tests/page/page-set-content.spec.ts",
  // Dialogs — "accept the popup", "dismiss the confirm"
  "tests/page/page-dialog.spec.ts",
  // Waiting — "wait until the results show up"
  "tests/page/page-wait-for-function.spec.ts",
  // Frames — "click inside the iframe", "navigate the frame"
  "tests/page/frame-evaluate.spec.ts",
  "tests/page/frame-goto.spec.ts",
];

async function runPuppeteer(files: string[]) {
  const cwd = join(ROOT, "vendor/puppeteer");
  console.log(`\n=== Puppeteer: ${files.length} test files ===\n`);

  for (const file of files) {
    const testPath = `test/build/${file}`;
    if (!existsSync(join(cwd, testPath))) {
      console.log(`  SKIP ${file} (not found)`);
      continue;
    }
    console.log(`  RUN  ${file}`);
    const result = await $`npx mocha ${testPath} --timeout 30000`
      .cwd(cwd)
      .nothrow()
      .quiet();
    // Extract pass/fail counts from mocha output
    const output = result.text();
    const passing = output.match(/(\d+) passing/)?.[1] ?? "?";
    const failing = output.match(/(\d+) failing/)?.[1] ?? "0";
    console.log(`  DONE ${file} (${passing} passing, ${failing} failing)`);
  }
}

async function runPlaywright(files: string[]) {
  const cwd = join(ROOT, "vendor/playwright");
  console.log(`\n=== Playwright: ${files.length} test files ===\n`);

  for (const file of files) {
    if (!existsSync(join(cwd, file))) {
      console.log(`  SKIP ${file} (not found)`);
      continue;
    }
    const shortName = file.split("/").pop();
    console.log(`  RUN  ${shortName}`);
    const result =
      await $`npx playwright test --config=tests/library/playwright.config.ts --project=chromium-library --project=chromium-page --reporter=list ${file}`
        .cwd(cwd)
        .env({ ...process.env, PW_TEST_HTML_REPORT_OPEN: "never" })
        .nothrow()
        .quiet();
    // Extract pass/fail counts from playwright output
    const output = result.text();
    const passed = output.match(/(\d+) passed/)?.[1] ?? "?";
    const failed = output.match(/(\d+) failed/)?.[1] ?? "0";
    console.log(`  DONE ${shortName} (${passed} passed, ${failed} failed)`);
  }
}

// --- Main ---

const args = process.argv.slice(2);
const runAll = args.length === 0;
const runPptr = runAll || args.includes("puppeteer") || args.includes("pptr");
const runPw = runAll || args.includes("playwright") || args.includes("pw");

mkdirSync(join(DATASET, "puppeteer"), { recursive: true });
mkdirSync(join(DATASET, "playwright"), { recursive: true });

if (runPptr) await runPuppeteer(puppeteerTests);
if (runPw) await runPlaywright(playwrightTests);

// Count output
const pptrCount = existsSync(join(DATASET, "puppeteer"))
  ? (
      await $`ls ${join(DATASET, "puppeteer")}/*.json 2>/dev/null`
        .nothrow()
        .quiet()
    )
      .text()
      .trim()
      .split("\n")
      .filter(Boolean).length
  : 0;
const pwCount = existsSync(join(DATASET, "playwright"))
  ? (
      await $`ls ${join(DATASET, "playwright")}/*.json 2>/dev/null`
        .nothrow()
        .quiet()
    )
      .text()
      .trim()
      .split("\n")
      .filter(Boolean).length
  : 0;

console.log(`\n=== Done ===`);
console.log(`  dataset/puppeteer/: ${pptrCount} JSON files`);
console.log(`  dataset/playwright/: ${pwCount} JSON files`);
