---
description: Use Bun instead of Node.js, npm, pnpm, or vite.
globs: "*.ts, *.tsx, *.html, *.css, *.js, *.jsx, package.json"
alwaysApply: false
---

Default to using Bun instead of Node.js.

- Use `bun <file>` instead of `node <file>` or `ts-node <file>`
- Use `bun test` instead of `jest` or `vitest`
- Use `bun build <file.html|file.ts|file.css>` instead of `webpack` or `esbuild`
- Use `bun install` instead of `npm install` or `yarn install` or `pnpm install`
- Use `bun run <script>` instead of `npm run <script>` or `yarn run <script>` or `pnpm run <script>`
- Use `bunx <package> <command>` instead of `npx <package> <command>`
- Bun automatically loads .env, so don't use dotenv.

## APIs

- `Bun.serve()` supports WebSockets, HTTPS, and routes. Don't use `express`.
- `bun:sqlite` for SQLite. Don't use `better-sqlite3`.
- `Bun.redis` for Redis. Don't use `ioredis`.
- `Bun.sql` for Postgres. Don't use `pg` or `postgres.js`.
- `WebSocket` is built-in. Don't use `ws`.
- Prefer `Bun.file` over `node:fs`'s readFile/writeFile
- Bun.$`ls` instead of execa.

## Testing

Use `bun test` to run tests.

```ts#index.test.ts
import { test, expect } from "bun:test";

test("hello world", () => {
  expect(1).toBe(1);
});
```

## Frontend

Use HTML imports with `Bun.serve()`. Don't use `vite`. HTML imports fully support React, CSS, Tailwind.

Server:

```ts#index.ts
import index from "./index.html"

Bun.serve({
  routes: {
    "/": index,
    "/api/users/:id": {
      GET: (req) => {
        return new Response(JSON.stringify({ id: req.params.id }));
      },
    },
  },
  // optional websocket support
  websocket: {
    open: (ws) => {
      ws.send("Hello, world!");
    },
    message: (ws, message) => {
      ws.send(message);
    },
    close: (ws) => {
      // handle close
    }
  },
  development: {
    hmr: true,
    console: true,
  }
})
```

HTML files can import .tsx, .jsx or .js files directly and Bun's bundler will transpile & bundle automatically. `<link>` tags can point to stylesheets and Bun's CSS bundler will bundle.

```html#index.html
<html>
  <body>
    <h1>Hello, world!</h1>
    <script type="module" src="./frontend.tsx"></script>
  </body>
</html>
```

With the following `frontend.tsx`:

```tsx#frontend.tsx
import React from "react";
import { createRoot } from "react-dom/client";

// import .css files directly and it works
import './index.css';

const root = createRoot(document.body);

export default function Frontend() {
  return <h1>Hello, world!</h1>;
}

root.render(<Frontend />);
```

Then, run index.ts

```sh
bun --hot ./index.ts
```

For more information, read the Bun API docs in `node_modules/bun-types/docs/**.mdx`.

## Checks

The Python side (`pyproject.toml`, `uv.lock`) runs on uv, ruff, ty and pytest. Prefix each command with `sfw` (for example `sfw uv run pytest`) whenever it may download packages:

```sh
uv run ruff format --check
uv run ruff check
uv check                 # ty, in the base + dev environment
uv run pytest
uv audit --frozen --preview-features audit-command \
  --ignore PYSEC-2026-3716 --ignore PYSEC-2026-4217 \
  --ignore PYSEC-2026-3447 --ignore GHSA-xmj3-9gf7-h52w
```

`uv check` covers the base and dev dependencies; the GPU-only `cerebrium` extra (unsloth, trl, datasets) is not installed locally, so ty allows those imports to stay unresolved.

The audit ignores four advisories, each held back by a version cap that a dependency needs. Any other advisory still fails the audit.

Two of them, both since 2026-12-15, come from unsloth's `datasets<5.0.0`, which keeps both packages below their fixes. Each advisory is also published under a GHSA ID. uv matches an ignore against either ID, and when given both it warns that the second matches nothing.

- `PYSEC-2026-3716` (`GHSA-379c-qx7v-6h59`): path traversal in datasets' folder-based builders, fixed in datasets 5.0.1. This repo builds its datasets with `Dataset.from_list` and never loads a folder-based dataset.
- `PYSEC-2026-4217` (`GHSA-27vj-qcqg-25rc`): template injection in fsspec's `ReferenceFileSystem`, fixed in fsspec 2026.6.0, which only datasets 5.x allows. This repo opens no fsspec filesystem.

Recheck when unsloth lifts that cap: the `datasets` requirement in [unsloth's pyproject.toml](https://github.com/unslothai/unsloth/blob/main/pyproject.toml). Then raise datasets to 5.0.1 or later, upgrade fsspec, and remove both ignores.

The other two, both since 2026-12-16, come from the `setuptools<82` cap in the `cerebrium` extra. setuptools 82 removed `pkg_resources`, and Cerebrium's server wrapper imports it through opentelemetry-instrumentation, so without the cap the app fails at startup. Both advisories are fixed only in later setuptools releases:

- `PYSEC-2026-3447` (`CVE-2026-59890`): an sdist can include files that MANIFEST.in excludes, through Unicode normalization collisions on macOS APFS and HFS+, fixed in setuptools 83.0.0. The image runs on Linux and builds no sdist.
- `GHSA-xmj3-9gf7-h52w`: a path escape through `namespace_packages.txt` when installing a legacy wheel on Windows, fixed in setuptools 84.1.0. The image runs on Linux.

Recheck when Cerebrium's server wrapper stops needing `pkg_resources`: deploy without the cap and watch the startup logs for `ModuleNotFoundError: No module named 'pkg_resources'`. If it starts, remove the cap and both ignores.
