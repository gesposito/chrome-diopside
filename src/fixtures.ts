/**
 * Local HTTP server for test fixture HTML files.
 *
 * The training dataset contains localhost URLs pointing to Puppeteer/Playwright
 * test fixture files. This server makes those URLs resolvable at eval time by
 * serving the actual fixture files from the vendor submodules.
 */

import { join } from "node:path";

// ── Types ──────────────────────────────────────────────────────────────────

export interface FixtureServer {
  port: number;
  url: string;
  stop(): void;
}

// ── Server ─────────────────────────────────────────────────────────────────

const ROOT = join(import.meta.dirname, "..");
const ASSET_DIRS = [
  join(ROOT, "vendor", "puppeteer", "test", "assets"),
  join(ROOT, "vendor", "playwright", "tests", "assets"),
];

/**
 * Start a static file server on an OS-assigned port.
 * Serves files from both Puppeteer and Playwright test asset directories.
 */
export function startFixtureServer(): FixtureServer {
  const server = Bun.serve({
    port: 0,
    async fetch(req) {
      const url = new URL(req.url);
      const path = decodeURIComponent(url.pathname);

      for (const dir of ASSET_DIRS) {
        const filePath = join(dir, path);
        const file = Bun.file(filePath);
        if (await file.exists()) {
          return new Response(file);
        }
      }

      return new Response("Not Found", { status: 404 });
    },
  });

  return {
    port: server.port,
    url: `http://localhost:${server.port}`,
    stop() {
      server.stop();
    },
  };
}

// ── URL rewriting ──────────────────────────────────────────────────────────

const LOCALHOST_RE = /^https?:\/\/localhost:\d+/;

/**
 * Rewrite a localhost URL to point at the fixture server.
 * Non-localhost URLs are returned unchanged.
 */
export function rewriteLocalhostUrl(url: string, fixturePort: number): string {
  return url.replace(LOCALHOST_RE, `http://localhost:${fixturePort}`);
}
