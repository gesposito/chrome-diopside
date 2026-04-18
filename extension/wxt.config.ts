import { defineConfig } from "wxt";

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
    permissions: ["debugger", "tabs"],
    action: {
      default_title: "Open Chrome Diopside side panel",
    },
  },
});
