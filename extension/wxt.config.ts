import { defineConfig } from "wxt";
import { viteStaticCopy } from "vite-plugin-static-copy";
import tailwindcss from "@tailwindcss/vite";
import { resolve } from "node:path";

/**
 * Chrome extension that bridges the user's active tab (via `chrome.debugger`)
 * to the local Chrome Diopside inference server (Bun.serve on ws://localhost:3765/ws).
 *
 * Architecture:
 *   - background.ts  — owns WS to server + chrome.debugger attachment; bridges
 *     cdp-call / cdp-response between the two.
 *   - sidepanel/     — React UI for user prompts + streamed server responses.
 *   - Side panel ↔ background via chrome.runtime port (chrome.debugger isn't
 *     callable from extension pages directly).
 *
 * Permissions:
 *   - debugger:   required to call chrome.debugger.sendCommand
 *   - sidePanel:  automatic (enabled by the sidepanel entrypoint)
 *   - tabs:       read the active tab's URL from the side panel (so we can
 *                 detect chrome://-style URLs that chrome.debugger can't
 *                 attach to, and open start.html as a fallback). activeTab
 *                 isn't enough — it's bound to an action invocation and may
 *                 expire before the user clicks "connect" in the panel.
 */
export default defineConfig({
  modules: ["@wxt-dev/module-react"],
  manifest: {
    name: "Chrome Diopside",
    description:
      "Natural-language browser automation via the Chrome Diopside CDP fine-tune + grounding layer.",
    permissions: ["debugger", "tabs", "storage", "scripting"],
    // `<all_urls>` unlocks `chrome.scripting.executeScript` on whatever tab
    // the user happens to be looking at — we use it to paint the voice
    // caption overlay there. Less invasive than the `debugger` perm we
    // already ask for, so no net increase in trust footprint.
    host_permissions: ["<all_urls>"],
    action: {
      default_title: "Open Chrome Diopside side panel",
    },
  },
  // Ship @ricky0123/vad-web's runtime assets (Silero ONNX + audio
  // worklet + ORT wasm) alongside the extension build. MicVAD.new
  // expects fixed filenames under `baseAssetPath` / `onnxWASMBasePath`,
  // which Vite's `?url` import hashing can't provide — so we copy the
  // raw files into the build output at build time. Official recipe
  // per https://docs.vad.ricky0123.com/user-guide/browser (adapted
  // to a `/vad/` subdirectory for clearer packaging).
  vite: () => ({
    resolve: {
      alias: {
        "@": resolve(import.meta.dirname, "."),
      },
    },
    plugins: [
      tailwindcss(),
      viteStaticCopy({
        // `rename` flattens the output — without it, v4 of the plugin
        // preserves the `node_modules/...` source prefix in the
        // destination path (i.e. `vad/node_modules/@ricky0123/...`
        // rather than `vad/silero_vad_v5.onnx`). MicVAD constructs
        // URLs as `${baseAssetPath}<filename>`, so the flat layout is
        // what it expects.
        targets: [
          {
            src: "node_modules/@ricky0123/vad-web/dist/vad.worklet.bundle.min.js",
            dest: "vad",
            rename: { stripBase: true },
          },
          {
            src: "node_modules/@ricky0123/vad-web/dist/silero_vad_v5.onnx",
            dest: "vad",
            rename: { stripBase: true },
          },
          // Baseline SIMD+threaded wasm — what `@ricky0123/vad-web`'s
          // Silero inference expects by default (matches its internal
          // `ort-wasm-simd-threaded.mjs` import). The `.asyncify.*`
          // variants are for JSPI-style async wasm calls (needed by
          // transformers.js on some paths) but we don't use those
          // client-side anymore; skipping keeps the bundle smaller.
          {
            src: "node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.mjs",
            dest: "vad",
            rename: { stripBase: true },
          },
          {
            src: "node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm",
            dest: "vad",
            rename: { stripBase: true },
          },
        ],
      }),
    ],
  }),
});
