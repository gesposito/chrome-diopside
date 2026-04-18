#!/usr/bin/env bun
/**
 * List AX-tree candidates on a live page matching a natural-language query.
 *
 * No model inference, no CDP execution — just fetches the accessibility
 * tree of the target URL and fuzzy-matches against the query. Uses the
 * same pipeline that `groundToolCall` uses internally.
 *
 * Useful for:
 *   - Debugging when `bun run try` prints "grounded: false, no match"
 *   - Previewing which element grounding would pick before committing
 *   - Enumerative intent ("what buttons are on this page")
 *
 * Usage:
 *   bun run observe --url https://news.ycombinator.com "comments"
 *   bun run observe --url https://example.com "login" --top 20
 */

import { join } from "node:path";
import { observe } from "../src/grounding.ts";
import { createBrowser, closeBrowser } from "../src/browser.ts";

interface CliArgs {
  query?: string;
  url: string;
  topN: number;
}

function parseArgs(): CliArgs {
  const args: CliArgs = { url: "about:blank", topN: 10 };
  const argv = process.argv.slice(2);
  for (let i = 0; i < argv.length; i++) {
    const flag = argv[i];
    switch (flag) {
      case "--url":
        args.url = argv[++i] ?? args.url;
        break;
      case "--top":
        args.topN = Number(argv[++i]);
        break;
      case "-h":
      case "--help":
        console.log(
          "Usage: bun run observe --url <url> <query> [--top N]\n\n" +
            "Options:\n" +
            "  --url <url>     Page to observe (default: about:blank)\n" +
            "  --top <n>       Number of candidates to print (default: 10)\n",
        );
        process.exit(0);
      default:
        if (flag && !flag.startsWith("-")) args.query = flag;
    }
  }
  return args;
}

async function main() {
  const args = parseArgs();
  if (!args.query) {
    console.error("Error: provide a query (e.g. 'login button')");
    process.exit(1);
  }

  console.error(`Query: ${args.query}`);
  console.error(`URL:   ${args.url}\n`);

  const view = await createBrowser({ initialUrl: args.url });
  try {
    const candidates = await observe(args.query, view, args.topN);
    if (candidates.length === 0) {
      console.log("(no matching interactive elements)");
      return;
    }
    const nameW = Math.max(...candidates.map((c) => c.name.length), "Name".length);
    const roleW = Math.max(...candidates.map((c) => c.role.length), "Role".length);
    const header = "#   Score  " + "Role".padEnd(roleW) + "  " + "Name".padEnd(nameW);
    console.log(header);
    console.log("-".repeat(header.length));
    candidates.forEach((c, i) => {
      const idx = String(i + 1).padStart(2);
      const score = c.score.toFixed(3);
      console.log(`${idx}  ${score}  ${c.role.padEnd(roleW)}  ${c.name}`);
    });
  } finally {
    closeBrowser(view);
  }
}

main().catch((err) => {
  console.error("Fatal:", err);
  process.exit(1);
});
