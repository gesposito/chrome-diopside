# chrome-diopside extension

Chrome MV3 extension (WXT + React) — side panel UI + `chrome.debugger` bridge for the chrome-diopside inference server.

The extension is a thin transport layer. Inference, grounding, and CDP orchestration run server-side; the background worker just forwards `cdp-call` messages from the server into `browser.debugger.sendCommand` and replies with `cdp-response`.

See the repo README (`../README.md`) section **"Runtime: inference server + Chrome extension"** for the architecture diagram, WebSocket protocol, and load steps.

## Dev loop

```bash
bun install          # once
bun run dev          # rebuild on change → .output/chrome-mv3/
bun run compile      # typecheck
```

Load `.output/chrome-mv3/` as an unpacked extension in `chrome://extensions`, then start the server with `bun run serve` from the repo root.
