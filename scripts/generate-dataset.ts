#!/usr/bin/env bun
/**
 * Generate a synthetic training dataset for CDP tool calling.
 *
 * Uses Claude to generate diverse (user_intent, tool_call) pairs for each
 * user-facing CDP tool. Produces clean, balanced data with guaranteed correct
 * label-to-command mappings — no mislabeling, no runtime IDs, no class imbalance.
 *
 * Usage:
 *   bun run generate                          # generate full dataset
 *   bun run generate --per-tool 100           # 100 examples per tool (default: 50)
 *   bun run generate --tools Page.navigate    # single tool only
 *   bun run generate --model claude-opus-4-7  # override default model
 *   bun run generate --temperature 0.5        # override sampling temp (default: 0.7)
 *   bun run generate --concurrency 8          # parallel API calls (default: 5)
 *   bun run generate --dry-run                # show prompts, don't call API
 *
 * Env: ANTHROPIC_MODEL overrides default model.
 *
 * Outputs (dataset/formatted/):
 *   single-step.json          generated examples
 *   generation-manifest.json  audit trail: model, temperature, per-tool response_ids
 */

import Anthropic from "@anthropic-ai/sdk";
import { join } from "node:path";

const ROOT = join(import.meta.dirname, "..");
const TOOLS_PATH = join(ROOT, "dataset", "formatted", "tools.json");
const OUTPUT = join(ROOT, "dataset", "formatted");

// ── Generation config ──────────────────────────────────────────────────────
// Generation is non-deterministic even at temp=0 (Anthropic API doesn't
// guarantee bitwise reproducibility). We pin temperature so the knob is
// explicit, and persist the per-tool response_id in generation-manifest.json
// so each batch is traceable to its source API call.
const DEFAULT_MODEL = process.env.ANTHROPIC_MODEL ?? "claude-sonnet-4-6";
const DEFAULT_TEMPERATURE = 0.7;
const DEFAULT_CONCURRENCY = 5;

// ── User-facing tools ─────────────────────────────────────────────────────
// Only tools that a user would directly request through natural language.
// Excludes plumbing (Target.*, Runtime.*, *.enable) and dev-only tools.

export const USER_FACING_TOOLS: Record<string, ToolConfig> = {
  "Page.navigate": {
    description: "Navigate to a URL",
    examples: ["go to https://github.com", "open the React docs", "take me to my email inbox"],
    paramHints: "url is required. referrerPolicy is optional (usually omitted).",
  },
  "Page.reload": {
    description: "Reload / refresh the current page",
    examples: ["reload the page", "refresh", "reload without cache"],
    paramHints: "ignoreCache=true to bypass cache, false for normal reload.",
  },
  "Page.navigateToHistoryEntry": {
    description: "Go back or forward in browser history",
    examples: ["go back to the previous page", "go forward", "navigate back"],
    paramHints: "entryId is a number. Use small positive integers (1-50).",
  },
  "Page.printToPDF": {
    description: "Save / export / print page as PDF",
    examples: [
      "save this page as a PDF",
      "export to PDF in landscape",
      "print the page to a PDF file",
      "download this page as a PDF",
      "generate a PDF of this page",
    ],
    paramHints:
      "landscape (bool), printBackground (bool), scale (number 0.1-2), " +
      "paperWidth/paperHeight in inches (8.5/11 for letter). " +
      "marginTop/Bottom/Left/Right in inches. preferCSSPageSize (bool). " +
      "Only include params the user explicitly mentioned.",
    constraint:
      "Only for EXPORTING/SAVING the page as a PDF FILE (produces a file on disk). " +
      "Not for changing how the page is rendered on screen — that's Emulation.setEmulatedMedia with media='print'. " +
      "Messages like 'show print preview', 'switch to print media' are Emulation.setEmulatedMedia, NOT this tool. " +
      "Do NOT use this tool when the user says 'print' as a TYPING/OUTPUT verb (e.g., 'print my name', 'print hello to the form') — those are Input.insertText. " +
      "Every message MUST reference: PDF / file / save / export / download — 'print' alone without file/PDF framing is ambiguous and belongs elsewhere.",
  },
  "Page.handleJavaScriptDialog": {
    description: "Accept or dismiss a browser dialog (alert, confirm, prompt)",
    examples: [
      "accept the popup",
      "dismiss the alert dialog",
      "click OK on the confirm",
      "in the prompt, type 'yes' and confirm",
      "the page is asking 'Are you sure?' — say no",
      "respond to the dialog with 'admin' and accept",
      "cancel the prompt that appeared",
    ],
    paramHints:
      "accept=true to accept, false to dismiss. " +
      "promptText only if the user provides text for a prompt() dialog.",
    constraint:
      "Every message MUST contain AT LEAST ONE explicit dialog noun — " +
      "one of: dialog, alert, confirm, confirmation, prompt, popup, modal — " +
      "AND express accept/dismiss intent. " +
      "Use phrases like 'accept the alert', 'dismiss the dialog', 'OK the prompt', 'cancel this confirm', 'click yes on the modal'. " +
      "CRITICAL: a bare 'accept', 'hit enter', 'press enter', 'press X', 'click X', or 'type X' " +
      "WITHOUT one of those dialog nouns is NEVER this tool, even though Enter commonly " +
      "accepts a real dialog — those are Input.* tools. " +
      "Do NOT generate messages that name a SPECIFIC KEY (Enter, Escape, Tab, spacebar, Insert, arrow keys, etc.) — " +
      "even 'press Escape to close the dialog' belongs to Input.dispatchKeyEvent, not this tool. " +
      "Do NOT generate generic typing, clicking, or keypress instructions — those belong to Input.* tools.",
  },
  "Input.dispatchMouseEvent": {
    description:
      "Click, hover, or move the mouse — either on a named element or at explicit coordinates",
    examples: [
      // Natural-language element targets (majority — real-world phrasing).
      // The label coords are plausible guesses; a runtime grounding layer
      // (src/grounding.ts) replaces them with real element centres at exec.
      "click the login button",
      "click the submit button",
      "click the sign up link",
      "click the hamburger menu",
      "click the first search result",
      "click the close icon",
      "tap the profile picture",
      "right-click the image",
      "double-click the file name",
      "hover over the help icon",
      "click the next page arrow",
      "click the 'Add to cart' button",
      // "press"/"hit" on a page element is still a mouse click — distinct
      // from pressing a keyboard key. Seeding these phrasings keeps the
      // model from overfitting "press" → Input.dispatchKeyEvent.
      "press the login button",
      "press the Submit button",
      "press the 'AI Mode' button",
      "hit the play button",
      "hit the Save link",
      // Untargeted directional scroll — the idiomatic CDP shape is
      // `type: "mouseWheel"` with a deltaY. DOM.scrollIntoViewIfNeeded
      // can't handle these because it needs a named target node.
      "scroll down",
      "scroll up",
      "scroll down a bit",
      "scroll to the bottom of the page",
      "scroll to the top of the page",
      "scroll down quickly",
      "scroll left",
      "scroll right",
      // Coordinate-explicit fallbacks (keep for dev/testing workflows).
      "click at position 350, 200",
      "right-click at 100, 500",
      "double-click at 400, 150",
      "hover over coordinates 250, 80",
    ],
    paramHints:
      "type: 'mousePressed', 'mouseReleased', 'mouseMoved', or 'mouseWheel'. " +
      "x, y: pixel coordinates (integers). ALWAYS required. For named-element " +
      "clicks, emit plausible guesses (e.g., {x:150, y:80}) — a runtime " +
      "grounding layer rewrites them to the real element's centre. For " +
      "wheel scrolls, pick a point in the viewport (e.g., {x:640, y:400}) — " +
      "scroll direction comes from deltaY/deltaX, not the coord. " +
      "button: 'left' for a normal click, 'right' for right/context click, " +
      "'middle' for middle click. NEVER emit button='none' with type= " +
      "'mousePressed' or 'mouseReleased' — 'none' is valid ONLY with type= " +
      "'mouseMoved' (and implied for 'mouseWheel'). " +
      "clickCount: 1 for single click, 2 for double click. " +
      "For wheel scrolls (type='mouseWheel'): use deltaY > 0 for scroll down, " +
      "deltaY < 0 for scroll up, deltaX for horizontal. Reasonable magnitudes: " +
      "~300 for a single notch, ~800-1200 for 'scroll down', ~5000+ for 'scroll " +
      "to the bottom'. Omit the 'button' field; button='none' is implied. " +
      "For a click, type should be 'mousePressed'. " +
      "Vary the coordinates across examples.",
    constraint:
      "Use this tool WHENEVER the user asks to click, tap, hover, right-click, " +
      "double-click, OR press/hit a NAMED PAGE ELEMENT on the page — whether they " +
      "specify exact coordinates or describe the target by name ('the login button', " +
      "'the comments link', 'the X icon', 'the AI Mode button'). " +
      "'press/hit <X>' where X is a page-element label (button / link / icon / tab / menu item) " +
      "is ALWAYS this tool — with or without an explicit 'button' suffix. 'press ai mode' and " +
      "'press ai mode button' BOTH route here, never to Input.dispatchKeyEvent and never to " +
      "Page.handleJavaScriptDialog (no dialog is implied — the user is clicking a UI control). " +
      "ALSO use this tool for UNTARGETED DIRECTIONAL SCROLL — 'scroll down', 'scroll up', " +
      "'scroll to the bottom', 'scroll left' etc. — with type='mouseWheel' and a suitable " +
      "deltaY/deltaX. Those have no named target node, so they CANNOT go to " +
      "DOM.scrollIntoViewIfNeeded (which requires a nodeId of a specific element). " +
      "Do NOT route element-targeted clicks to Page.handleJavaScriptDialog " +
      "(that's only for accept/dismiss on dialogs) or Page.navigateToHistoryEntry " +
      "(that's only for back/forward history). " +
      "The coords you emit for named-element prompts can be guesses; a runtime " +
      "layer replaces them with real coordinates.",
  },
  "Input.dispatchKeyEvent": {
    description: "Press a keyboard key (Enter, Tab, Escape, arrow keys, etc.)",
    examples: [
      // Naked-verb + key — the most common shape in live use.
      "press Enter",
      "hit enter",
      "press enter",
      "press Tab",
      "hit Tab",
      "press Escape",
      "hit escape",
      "press Space",
      // Key with action context.
      "hit the Escape key",
      "press Tab to move to the next field",
      "press the down arrow",
      "hit the spacebar",
      "press Insert",
      "hit Page Up",
      "press F5",
      "press Backspace",
      // Dialog-accompanying keypress — still this tool, not handleJavaScriptDialog.
      "press Escape to close the dialog",
      "press Enter to submit",
    ],
    paramHints:
      "type: 'keyDown' or 'keyUp'. " +
      "key: the key name ('Enter', 'Tab', 'Escape', 'ArrowDown', 'Backspace', etc). " +
      "code: the physical key code ('Enter', 'Tab', 'Escape', 'ArrowDown', etc). " +
      "key and code MUST be valid KeyboardEvent values from the DOM UI Events spec — " +
      "NEVER a page element's label ('AI Mode', 'Submit', 'Login') and NEVER an arbitrary word " +
      "the user wants typed ('chrome', 'hello', 'password'). " +
      "Only include key, code, and type. Don't add windowsVirtualKeyCode or other low-level fields.",
    constraint:
      "ANY message naming a specific KEYBOARD KEY is this tool. The key must be a standard " +
      "KeyboardEvent value: Enter, Escape (Esc), Tab, Space (spacebar), Backspace, Insert, " +
      "Delete, Home, End, PageUp, PageDown, the four arrow keys, F1-F12, or a single letter/digit. " +
      "Bare 'press enter' / 'hit enter' / 'press tab' WITHOUT any other context is ALWAYS this tool — " +
      "do NOT infer a dialog just because Enter could accept one. " +
      "Key + dialog-accompaniment ('press Escape to close the dialog') is STILL this tool, " +
      "never Page.handleJavaScriptDialog — the KEY is the action, the dialog is the side effect. " +
      "Accept/dismiss-style dialog responses WITHOUT a named key ('dismiss the alert', 'accept the prompt') " +
      "are Page.handleJavaScriptDialog. " +
      "CRITICAL: 'press/hit the <X> button|link|icon|tab' is NEVER this tool — those name PAGE ELEMENTS, " +
      "not keyboard keys. Route them to Input.dispatchMouseEvent. " +
      "CRITICAL: 'type X' / 'enter X' / 'write X' / 'fill in X' is NEVER this tool — X is text " +
      "to be inserted, not a key to press. Route them to Input.insertText, even when X is a " +
      "single word like 'chrome' or 'hello'.",
  },
  "Input.insertText": {
    description: "Type / insert text into the focused element",
    examples: [
      // Quoted text — canonical form.
      "type 'hello world'",
      "enter 'gianluca@example.com'",
      "fill in the search box with 'weather today'",
      "input 'password123'",
      // Naked (unquoted) text — what users actually write.
      "type chrome",
      "type chrome in the search box",
      "type hello in the input field",
      "enter my email address",
      "write a search query",
      "fill in the password field",
      // Multi-word unquoted content.
      "type how do I reset my password",
      "enter the zip code",
    ],
    paramHints:
      "text: the string to type. Always required. " +
      "When the user didn't quote the content (e.g. 'type chrome'), take everything after the verb " +
      "(minus a trailing 'in the <field>' phrase) as the literal text — text='chrome', not 'chrome in the search box'.",
    constraint:
      "ANY message using the verbs 'type', 'enter', 'write', 'input', or 'fill in' to insert text " +
      "content into a form field / input / textarea is this tool — whether or not the text is quoted, " +
      "whether or not the target field is named. " +
      "'Type chrome' (user wants to insert the word 'chrome') is THIS tool. " +
      "Do NOT route to Input.dispatchKeyEvent — that's only for named keyboard KEYS (Enter, Tab, Escape, arrow keys, F1-F12, single letter/digit key press). " +
      "Do NOT route to Emulation.setUserAgentOverride just because the text happens to contain a browser name like 'chrome', 'firefox', or 'safari' — that tool requires the user to explicitly mention 'user agent' / 'UA' / 'pretend to be ...'. " +
      "Do NOT route to Input.dispatchMouseEvent even when a field ('search box', 'input', 'textarea') is named — 'type X in the search box' is insertion, not a click.",
  },
  "Input.dispatchTouchEvent": {
    description: "Tap or perform touch gestures on a touchscreen",
    examples: [
      "tap at 200, 300",
      "touch the screen at 150, 400",
      "perform a tap gesture at 500, 250",
    ],
    paramHints:
      "type: 'touchStart', 'touchEnd', or 'touchMove'. " +
      "touchPoints: array of {x, y} objects. " +
      "For a simple tap, use [{x, y}] with type 'touchStart'.",
  },
  "Emulation.setDeviceMetricsOverride": {
    description: "Emulate a device viewport (rendering area inside the browser)",
    examples: [
      "set the viewport to 1024x768",
      "switch to mobile view",
      "emulate an iPhone screen",
      "test at 375x667 mobile size",
      "render at tablet viewport size",
      "emulate a retina display at 1280x800",
    ],
    paramHints:
      "width, height: integers (pixels). " +
      "deviceScaleFactor: usually 1 (desktop) or 2-3 (mobile retina). " +
      "mobile: true for mobile emulation, false for desktop. " +
      "screenOrientation: {angle: 0, type: 'portraitPrimary'} for portrait.",
    constraint:
      "Only for emulating a DEVICE VIEWPORT inside the browser (mobile viewport emulation, responsive testing, rendering at a specific pixel size). " +
      "The OS window stays the same size — this changes what the PAGE thinks its viewport is. " +
      "Does NOT resize the real browser window (that's Browser.setWindowBounds). " +
      "Does NOT change the User-Agent string identity (that's Emulation.setUserAgentOverride) — so 'make it look like X device' where the user cares about server-side identity is NOT this tool. " +
      "Use for messages framed around PIXEL DIMENSIONS, viewport width/height, mobile view for responsive testing, or explicit 'viewport' vocabulary. " +
      "Does NOT change display/media type — 'dark mode', 'light mode', 'color scheme', 'reduced motion', 'print CSS' are all Emulation.setEmulatedMedia, NOT this tool. " +
      "Does NOT produce a PDF file — that's Page.printToPDF.",
  },
  "Emulation.setUserAgentOverride": {
    description: "Change the browser's user agent string (what servers see as browser identity)",
    examples: [
      "pretend to be an iPhone",
      "set user agent to Chrome on Android",
      "change the user agent to a bot crawler",
      "make it look like I'm using a smart watch browser",
      "make it look like I'm browsing from a Samsung Galaxy phone",
      "identify as an older Kindle browser",
      "report as an iPad running Safari to the server",
      "pretend to be Firefox on Windows",
    ],
    paramHints:
      "userAgent: the full user agent string. Use realistic UA strings matching the device/browser mentioned. " +
      "platform: optional (e.g. 'iPhone', 'Linux', 'Win32').",
    constraint:
      "Only for changing the User-Agent HTTP header (the STRING the server sees) — NOT for resizing the viewport. " +
      "Use for identity/device-type messages: 'make it look like X', 'pretend to be X', 'identify as X', 'report as X'. " +
      "The prompt MUST include explicit identity-framing vocabulary — 'user agent' / 'UA' / 'pretend to be' / 'identify as' / 'report as' / 'make it look like'. " +
      "A prompt that merely contains a browser or device NAME ('type chrome', 'open chrome', 'use firefox') is NOT this tool — those are insertion or navigation depending on the verb. " +
      "Does NOT change viewport dimensions or pixel sizes — that's Emulation.setDeviceMetricsOverride. " +
      "If the user mentions a device name (iPhone, Samsung Galaxy, smart watch, Kindle, iPad) with identity framing (look/pretend/identify/report), this is the tool. " +
      "If they mention pixel sizes or viewport dimensions, use setDeviceMetricsOverride instead.",
  },
  "Emulation.setGeolocationOverride": {
    description: "Set a fake GPS location",
    examples: [
      "set my location to New York",
      "pretend I'm in Tokyo",
      "change geolocation to London",
    ],
    paramHints:
      "latitude, longitude: decimal degrees. Use real coordinates. " +
      "accuracy: meters (e.g. 10). " +
      "Example: NYC = {latitude: 40.7128, longitude: -74.0060, accuracy: 10}.",
  },
  "Network.getCookies": {
    description: "Get / list browser cookies",
    examples: ["show me the cookies", "list all cookies", "get cookies for this page"],
    paramHints: "urls: optional array of URL strings to filter cookies for.",
  },
  "Network.setCookies": {
    description: "Set browser cookies",
    examples: [
      "set a session cookie for example.com with value 'abc123'",
      "add an auth cookie on github.com",
      "set two cookies on app.example.com: session and prefs",
    ],
    paramHints:
      "cookies: array of cookie objects. Each cookie REQUIRES name, value, AND (domain OR url). " +
      "Without domain or url, Chrome REJECTS the cookie at runtime. " +
      "Typical shape: {name, value, domain: '.example.com'} or {name, value, url: 'https://example.com'}. " +
      "Optional: path, secure, httpOnly, sameSite ('Strict'|'Lax'|'None'), expires (epoch seconds).",
    constraint:
      "Every cookie object in the `cookies` array MUST include domain (or url). " +
      "A cookie without domain/url is rejected by Chrome — never omit it. " +
      "Prefer domain when the user mentions a site/host, url only when they give a full URL. " +
      "Infer a realistic domain from the user's message (e.g. 'auth cookie' → '.example.com' or '.github.com').",
  },
  "Network.deleteCookies": {
    description: "Delete a named browser cookie",
    examples: [
      "delete the session cookie",
      "remove the cookie named 'auth_token'",
      "delete the 'tracking_id' cookie for example.com",
      "remove the cart cookie",
      "delete the csrf cookie from the /api path",
    ],
    paramHints:
      "name (REQUIRED): exact cookie name — the CDP command has no 'delete all' mode. " +
      "url/domain/path: optional scoping. " +
      "Always include a plausible cookie name (e.g. 'session', 'auth_token', 'csrf', 'cart_id').",
    constraint:
      "Every message MUST name a SPECIFIC cookie (by name, purpose, or role — e.g. 'the session cookie', 'the auth_token cookie', 'the cart cookie'). " +
      "Do NOT generate bulk-delete phrasings like 'clear all cookies', 'delete all cookies', 'wipe cookies' — " +
      "the CDP command only deletes one named cookie at a time, so those phrasings can't be expressed as a single tool call.",
  },
  "Browser.setWindowBounds": {
    description: "Resize, move, minimize, maximize, or fullscreen the OS-level browser window",
    examples: [
      "resize the browser window to 800x600",
      "maximize the browser window",
      "move the browser window to 100, 100",
      "minimize the browser window",
      "make the browser window fullscreen",
      "restore the browser window to normal size",
      "put the browser window in the top-left corner",
    ],
    paramHints:
      "windowId: use a small integer (1-10). " +
      "bounds: {width, height, left, top, windowState}. " +
      "windowState: ONLY 'normal', 'minimized', 'maximized', or 'fullscreen' — no other values exist in the schema. " +
      "Never invent windowState values like 'focused', 'active', 'forward', 'windowActive' — those are not valid.",
    constraint:
      "Only for resize/move/minimize/maximize/fullscreen/restore of the actual OS-level browser window on the user's desktop. " +
      "Every message MUST use the explicit phrase 'browser window' (or 'Chrome window'). " +
      "Pixel dimensions alone (e.g., '800x600', '1024x768') WITHOUT the literal phrase 'browser window' belong to Emulation.setDeviceMetricsOverride (viewport), NOT this tool. " +
      "Position coordinates alone (e.g., '100, 100') WITHOUT 'browser window' framing also do not belong here. " +
      "Window-state verbs (maximize/minimize/fullscreen/restore) belong here only when combined with 'browser window'. " +
      "Do NOT generate messages about 'activate/focus/raise this window' — those are Page.bringToFront. " +
      "Do NOT generate messages about 'close the window' — those are Page.close or Browser.close. " +
      "Do NOT generate messages about viewport, mobile view, or device emulation. " +
      "windowState MUST be one of: 'normal', 'minimized', 'maximized', 'fullscreen'. Never use other strings.",
  },
  "DOM.scrollIntoViewIfNeeded": {
    description: "Scroll a named element into view",
    examples: [
      "scroll to the submit button",
      "bring the footer into view",
      "scroll down to the comments section",
      "scroll to the login form",
      "scroll to the 'Add to cart' button",
      "scroll the pricing table into view",
    ],
    paramHints:
      "rect: optional {x, y, width, height} of the area to scroll to. " +
      "Usually just {} or omitted — the browser scrolls the element itself. " +
      "A runtime grounding layer injects the real nodeId before execution — " +
      "the model should omit nodeId.",
    constraint:
      "Use this tool ONLY when the user names a SPECIFIC ELEMENT or LANDMARK to " +
      "scroll into view ('scroll to the submit button', 'bring the pricing table " +
      "into view', 'scroll down to the comments section'). The user's prompt MUST " +
      "contain a noun-phrase target. " +
      "Do NOT use this tool for UNTARGETED DIRECTIONAL SCROLL — bare 'scroll down', " +
      "'scroll up', 'scroll to the top of the page', 'scroll to the bottom' have no " +
      "named target and belong to Input.dispatchMouseEvent with type='mouseWheel'. " +
      "Every message you generate MUST name a concrete element or landmark.",
  },
  "Emulation.setLocaleOverride": {
    description: "Change the browser's language / locale",
    examples: ["switch to French", "set the language to Japanese", "change locale to es-ES"],
    paramHints: "locale: BCP 47 language tag (e.g. 'fr-FR', 'ja-JP', 'es-ES', 'de-DE').",
  },
  "Page.addScriptToEvaluateOnNewDocument": {
    description: "Inject a script that runs on every new page load",
    examples: [
      "inject a script that disables animations",
      "add code to override console.log on every page",
      "run a setup script before each page loads",
    ],
    paramHints: "source: JavaScript code as a string. worldName: optional isolated world name.",
  },
  "Browser.close": {
    description: "Close the browser completely",
    examples: [
      "close the browser",
      "quit the browser",
      "shut down the browser",
      "exit the browser application",
      "close the entire browser",
      "quit Chrome",
    ],
    paramHints: "No parameters.",
    constraint:
      "Only for closing/quitting the ENTIRE browser application (all tabs, process exit). " +
      "Messages MUST explicitly reference 'the browser', 'the entire browser', 'quit', 'exit', 'shut down', or name the browser ('Chrome'). " +
      "Do NOT generate messages about 'this tab', 'this page', 'this window', or 'the current window' — those are tab-level and belong to Page.close.",
  },
  "Page.close": {
    description: "Close the current tab / page",
    examples: [
      "close this tab",
      "close the page",
      "close the current tab",
      "close only this tab (keep the browser open)",
      "dismiss this page",
      "get rid of this tab",
      "shut this tab",
    ],
    paramHints: "No parameters.",
    constraint:
      "Only for closing the CURRENT tab/page the user is viewing. " +
      "Use vocabulary: 'tab', 'page', 'current tab' — NEVER 'window'. " +
      "'Window' is browser-level vocabulary and belongs to Browser.* tools. " +
      "Not for closing the entire browser — that's Browser.close. " +
      "Do NOT generate messages with 'the browser', 'quit', 'exit', or 'window'.",
  },
  "Page.bringToFront": {
    description: "Switch to / activate an existing tab",
    examples: [
      "switch to this tab",
      "bring this tab to the front",
      "focus this page",
      "activate the current tab",
      "make this tab active",
      "put this page in focus",
      "raise this tab to the foreground",
    ],
    paramHints: "No parameters.",
    constraint:
      "Every message MUST be about activating/focusing/raising an EXISTING tab or page. " +
      "Use vocabulary: 'tab', 'page', 'current tab' — NEVER 'window'. " +
      "'Window' is browser-level vocabulary owned by Browser.* tools; do not use it here. " +
      "Do NOT generate messages about opening new tabs, creating windows, resizing, or navigating — those belong to other tools.",
  },
  "DOM.setFileInputFiles": {
    description: "Upload a file to a file input element",
    examples: ["upload photo.jpg", "attach the file resume.pdf", "select document.xlsx for upload"],
    paramHints:
      "files: array of file path strings (e.g. ['/Users/me/photo.jpg']). " +
      "Use realistic file paths with common extensions (.jpg, .pdf, .png, .csv, .xlsx, .doc).",
  },
  "Emulation.setEmulatedMedia": {
    description: "Emulate display/media type (dark mode, print media, reduced motion)",
    examples: [
      "switch to dark mode",
      "render the page in print media mode",
      "show print preview rendering",
      "enable reduced motion",
      "switch to light color scheme",
      "emulate print CSS styles",
    ],
    paramHints:
      "media: 'screen' or 'print' (or empty string to reset). " +
      "features: array of {name, value} objects. Common features: " +
      "{name: 'prefers-color-scheme', value: 'dark'}, " +
      "{name: 'prefers-reduced-motion', value: 'reduce'}, " +
      "{name: 'prefers-color-scheme', value: 'light'}.",
    constraint:
      "Only for emulating the DISPLAY/MEDIA TYPE the page renders in on screen (dark/light mode, print CSS, reduced motion). " +
      "Does NOT produce a file. 'Show print preview' means render the page with print CSS — this tool. " +
      "'Save/export/print as PDF' produces a PDF file — that's Page.printToPDF, not this tool. " +
      "Does NOT change viewport dimensions, pixel sizes, or mobile flags — that's Emulation.setDeviceMetricsOverride. " +
      "'Reset', 'revert', 'clear', 'restore defaults' are NOT this tool — those are Emulation.clearDeviceMetricsOverride when the user is undoing a prior viewport change. " +
      "Use ONLY for messages explicitly framed around: dark/light mode, color scheme, reduced motion, print media CSS, or explicit media-type vocabulary. " +
      "Messages about pixel dimensions, viewport, mobile view, responsive testing → setDeviceMetricsOverride, NOT this tool.",
  },
  "Emulation.clearDeviceMetricsOverride": {
    description: "Reset viewport / device emulation to defaults",
    examples: ["reset the viewport", "clear device emulation", "go back to default screen size"],
    paramHints: "No parameters.",
    constraint:
      "Only for REVERTING a previously-applied viewport emulation (setDeviceMetricsOverride). " +
      "Every message MUST reference: reset / clear / revert / restore / undo / remove AND viewport / emulation / device metrics / screen size / resolution. " +
      "Do NOT use this tool for 'reset dark mode' or 'clear media emulation' — those are Emulation.setEmulatedMedia with empty media / features to revert. " +
      "Do NOT use for 'reset the browser window' — that's Browser.setWindowBounds. " +
      "If the user just says 'reset' or 'clear' with no viewport/screen/device context, this is NOT the tool.",
  },
  "Input.dispatchDragEvent": {
    description: "Drag an element from one position to another",
    examples: [
      "drag from 100, 200 to 400, 300",
      "drag the item to the right",
      "move the card from the left column to the right",
    ],
    paramHints:
      "type: 'dragEnter', 'dragOver', 'drop', or 'dragCancel'. " +
      "x, y: pixel coordinates of the drag target. " +
      "data: {items: [{mimeType: 'text/plain', data: '...'}], dragOperationsMask: 1}. " +
      "Vary coordinates across examples.",
  },
  "Network.emulateNetworkConditions": {
    description: "Simulate network conditions (slow 3G, offline, throttling)",
    examples: [
      "simulate slow 3G",
      "go offline",
      "throttle the network to 1 Mbps",
      "simulate a flaky connection",
    ],
    paramHints:
      "ALL FOUR are REQUIRED in every call: offline, latency, downloadThroughput, uploadThroughput. " +
      "offline: true/false. " +
      "latency: milliseconds (100 for 3G, 0 when not throttled). " +
      "downloadThroughput: bytes/sec (-1 for no limit, 750000 for 3G, 0 when offline). " +
      "uploadThroughput: bytes/sec (-1 for no limit, 250000 for 3G, 0 when offline). " +
      "Templates — use these exact shapes for the minimal intents: " +
      "'go offline' → {offline: true, latency: 0, downloadThroughput: 0, uploadThroughput: 0}; " +
      "'restore / reset network / go back online' → {offline: false, latency: 0, downloadThroughput: -1, uploadThroughput: -1}; " +
      "'slow 3G' → {offline: false, latency: 100, downloadThroughput: 750000, uploadThroughput: 250000}.",
  },
  "Target.createTarget": {
    description: "Open a new tab / page",
    examples: ["open a new tab", "create a new page", "open https://github.com in a new tab"],
    paramHints:
      "url: the URL to open (use 'about:blank' for empty tab). " +
      "background: true to open in background, false to focus. " +
      "newWindow: true for new window, false for new tab. " +
      "left / top: window position (requires newWindow:true). " +
      "width / height: window size (requires newWindow:true). " +
      "windowState: 'fullscreen' | 'maximized' | 'minimized' | 'normal' (requires newWindow:true).",
    constraint:
      "CDP HARD RULE: whenever `windowState`, `left`, `top`, `width`, or `height` is set, " +
      "`newWindow: true` MUST also be set — CDP rejects the call otherwise with " +
      "'Target position/window-state can only be set for new windows'. " +
      "If the user is positioning, sizing, or fullscreening the tab (e.g. 'open X fullscreen', " +
      "'open a tab at X,Y with W×H', 'open X in a maximized window'), they are implicitly asking " +
      "for a NEW WINDOW, not a new tab — emit `newWindow: true` in arguments. " +
      "A bare 'open a new tab' or 'open X in the background' does NOT need newWindow.",
  },
};

export interface ToolConfig {
  description: string;
  examples: string[];
  paramHints: string;
  /**
   * Hard constraint added to the prompt to narrow what counts as a valid
   * example. Use to fix over-prediction when a tool gets confused with
   * similar ones.
   */
  constraint?: string;
}

export interface GeneratedExample {
  user: string;
  arguments: Record<string, unknown>;
}

interface ToolCall {
  type: "function";
  function: {
    name: string;
    arguments: Record<string, unknown>;
  };
}

interface Message {
  role: "user" | "assistant";
  content?: string;
  tool_calls?: ToolCall[];
}

type Conversation = Message[];

// ── CLI ───────────────────────────────────────────────────────────────────

interface CliArgs {
  perTool: number;
  tools: string[];
  dryRun: boolean;
  model: string;
  temperature: number;
  concurrency: number;
}

function parseArgs(): CliArgs {
  const args: CliArgs = {
    perTool: 50,
    tools: Object.keys(USER_FACING_TOOLS),
    dryRun: false,
    model: DEFAULT_MODEL,
    temperature: DEFAULT_TEMPERATURE,
    concurrency: DEFAULT_CONCURRENCY,
  };

  const argv = process.argv.slice(2);
  for (let i = 0; i < argv.length; i++) {
    switch (argv[i]) {
      case "--per-tool":
        args.perTool = Number(argv[++i]);
        break;
      case "--tools":
        args.tools = (argv[++i] ?? "").split(",");
        break;
      case "--dry-run":
        args.dryRun = true;
        break;
      case "--model":
        args.model = argv[++i] ?? args.model;
        break;
      case "--temperature":
        args.temperature = Number(argv[++i]);
        break;
      case "--concurrency":
        args.concurrency = Number(argv[++i]);
        break;
      case "-h":
      case "--help":
        console.log(
          "Usage: bun run generate [--per-tool 50] [--tools Page.navigate,...]\n" +
            "                       [--model claude-sonnet-4-6] [--temperature 0.7]\n" +
            "                       [--concurrency 5] [--dry-run]",
        );
        process.exit(0);
    }
  }
  return args;
}

// ── Generation ────────────────────────────────────────────────────────────

export function buildPrompt(
  toolName: string,
  toolSchema: any,
  config: ToolConfig,
  n: number,
): string {
  const params = toolSchema.function.parameters.properties ?? {};
  const paramList = Object.entries(params)
    .map(([k, v]: [string, any]) => `  ${k}: ${v.type}${v.enum ? ` (${v.enum.join("|")})` : ""}`)
    .join("\n");

  const constraintBlock = config.constraint
    ? `\nIMPORTANT CONSTRAINT — read carefully:\n${config.constraint}\n`
    : "";

  return `You are generating training data for a small language model that translates natural language into Chrome DevTools Protocol (CDP) commands for browser automation.

Tool: ${toolName}
Description: ${config.description}
Parameters:
${paramList || "  (none)"}

Parameter guidance: ${config.paramHints}
${constraintBlock}
Generate exactly ${n} diverse user messages that should trigger this tool. Requirements:
- Vary phrasing: casual ("click there"), imperative ("navigate to X"), question ("can you reload?"), shorthand ("refresh")
- Vary specificity: some vague ("change the size"), some precise ("set viewport to 1280x720")
- Vary scenarios: different realistic use cases
- Include edge cases: minimal messages ("refresh"), verbose messages, slightly ambiguous ones
- Each message should be 3-15 words typically
- NO technical jargon about CDP — write as a non-technical user would speak
- Parameters must be realistic and varied (don't repeat the same values)
- Do NOT include runtime IDs (frameId, sessionId, nodeId, objectId, executionContextId) — those come from the browser, not the user
- Only include parameters the user explicitly or implicitly specified
- For optional parameters not mentioned by the user, omit them

Example messages for this tool:
${config.examples.map((e) => `  "${e}"`).join("\n")}

Output a JSON array of exactly ${n} objects. Each object has:
- "user": the natural language message (string)
- "arguments": the CDP command arguments matching the user's intent (object)

Output ONLY the JSON array, no other text.`;
}

export function retryDelayMs(err: unknown, retry: number): number {
  const fallback = Math.min(60_000 * 2 ** (retry - 1), 5 * 60_000);
  if (!(err instanceof Anthropic.APIError)) return fallback;
  const headers = (err as any).headers;
  const hdr = headers?.["retry-after"] ?? headers?.get?.("retry-after");
  const seconds = Number(hdr);
  if (Number.isFinite(seconds) && seconds > 0) return seconds * 1000 + 1000;
  return fallback;
}

async function withRateLimitRetry<T>(
  op: () => Promise<T>,
  label: string,
  maxRetries = 4,
): Promise<T> {
  for (let retry = 0; ; retry++) {
    try {
      return await op();
    } catch (err) {
      const isRateLimit = err instanceof Anthropic.APIError && err.status === 429;
      if (!isRateLimit || retry >= maxRetries) throw err;
      const waitMs = retryDelayMs(err, retry + 1);
      console.error(
        `\n  ${label}: 429 — waiting ${Math.round(waitMs / 1000)}s (retry ${retry + 1}/${maxRetries})`,
      );
      await Bun.sleep(waitMs);
    }
  }
}

async function generateForTool(
  client: Anthropic,
  toolName: string,
  toolSchema: any,
  config: ToolConfig,
  n: number,
  model: string,
  temperature: number,
): Promise<{ examples: GeneratedExample[]; responseId: string }> {
  const prompt = buildPrompt(toolName, toolSchema, config, n);

  const response = await withRateLimitRetry(
    () =>
      client.messages.create({
        model,
        max_tokens: 8192,
        temperature,
        messages: [{ role: "user", content: prompt }],
      }),
    toolName,
  );

  const first = response.content[0];
  const text = first?.type === "text" ? first.text : "";

  // Extract JSON array from response
  const jsonMatch = text.match(/\[[\s\S]*\]/);
  if (!jsonMatch) {
    throw new Error(`No JSON array found in response for ${toolName}`);
  }

  const examples: GeneratedExample[] = JSON.parse(jsonMatch[0]);

  // Validate
  for (const ex of examples) {
    if (typeof ex.user !== "string" || !ex.user.trim()) {
      throw new Error(`Invalid user message for ${toolName}: ${JSON.stringify(ex)}`);
    }
    if (typeof ex.arguments !== "object") {
      throw new Error(`Invalid arguments for ${toolName}: ${JSON.stringify(ex)}`);
    }
  }

  return { examples, responseId: response.id };
}

// ── Validation ────────────────────────────────────────────────────────────

export const RUNTIME_PARAMS = new Set([
  "frameId",
  "sessionId",
  "executionContextId",
  "nodeId",
  "backendNodeId",
  "objectId",
  "browserContextId",
  "targetId",
  "contextId",
]);

export function typeMatches(expectedType: string, value: unknown): boolean {
  if (value === null || value === undefined) return false;
  switch (expectedType) {
    case "string":
      return typeof value === "string";
    case "number":
      return typeof value === "number";
    case "integer":
      return typeof value === "number" && Number.isInteger(value);
    case "boolean":
      return typeof value === "boolean";
    case "array":
      return Array.isArray(value);
    case "object":
      return typeof value === "object" && !Array.isArray(value);
    default:
      return true;
  }
}

export function validateAgainstSchema(path: string, value: unknown, propSchema: any): string[] {
  if (value === null || value === undefined) return [];

  if (propSchema.type && !typeMatches(propSchema.type, value)) {
    return [`Type mismatch at "${path}": expected ${propSchema.type}, got ${typeof value}`];
  }

  const errors: string[] = [];

  if (Array.isArray(propSchema.enum) && !propSchema.enum.includes(value)) {
    errors.push(
      `Invalid enum value at "${path}": "${value}" not in [${propSchema.enum.join(", ")}]`,
    );
  }

  if (
    propSchema.type === "object" &&
    propSchema.properties &&
    typeof value === "object" &&
    !Array.isArray(value)
  ) {
    for (const [key, val] of Object.entries(value as Record<string, unknown>)) {
      const sub = propSchema.properties[key];
      if (sub) {
        errors.push(...validateAgainstSchema(`${path}.${key}`, val, sub));
      }
    }
  }

  if (propSchema.type === "array" && propSchema.items && Array.isArray(value)) {
    for (let i = 0; i < value.length; i++) {
      errors.push(...validateAgainstSchema(`${path}[${i}]`, value[i], propSchema.items));
    }
  }

  return errors;
}

export function validateExample(toolName: string, ex: GeneratedExample, schema: any): string[] {
  const errors: string[] = [];

  if (ex.arguments === null || ex.arguments === undefined) {
    errors.push("Arguments is null/undefined");
    return errors;
  }

  const params = schema.function.parameters.properties ?? {};
  const validParams = new Set(Object.keys(params));
  const requiredParams: string[] = schema.function.parameters.required ?? [];

  for (const key of Object.keys(ex.arguments)) {
    if (RUNTIME_PARAMS.has(key)) {
      errors.push(`Runtime param "${key}" should not be in training data`);
      continue;
    }
    if (!validParams.has(key)) {
      errors.push(`Unknown param "${key}" for ${toolName}`);
      continue;
    }
    errors.push(...validateAgainstSchema(key, ex.arguments[key], params[key]));
  }

  for (const required of requiredParams) {
    if (!(required in ex.arguments)) {
      errors.push(`Missing required param "${required}" for ${toolName}`);
    }
  }

  return errors;
}

// ── Concurrency ────────────────────────────────────────────────────────────

export async function pMap<T, R>(
  items: T[],
  concurrency: number,
  fn: (item: T, index: number) => Promise<R>,
): Promise<R[]> {
  const results: R[] = Array.from({ length: items.length });
  let nextIndex = 0;
  async function worker() {
    while (true) {
      const i = nextIndex++;
      if (i >= items.length) return;
      results[i] = await fn(items[i]!, i);
    }
  }
  await Promise.all(Array.from({ length: Math.min(concurrency, items.length) }, worker));
  return results;
}

// ── Main ──────────────────────────────────────────────────────────────────

interface ToolResult {
  toolName: string;
  conversations: Conversation[];
  kept: number;
  dropped: number;
  dropReasons: Record<string, number>;
  responseId: string;
  error?: string;
}

async function main() {
  const args = parseArgs();
  const allToolSchemas = JSON.parse(await Bun.file(TOOLS_PATH).text());
  const schemaByName = new Map(allToolSchemas.map((t: any) => [t.function.name, t]));

  const toolsToGenerate = args.tools.filter((toolName) => {
    if (!USER_FACING_TOOLS[toolName]) {
      console.error(`No config for ${toolName} — skipping`);
      return false;
    }
    if (!schemaByName.has(toolName)) {
      console.error(`No schema for ${toolName} in tools.json — skipping`);
      return false;
    }
    return true;
  });

  if (args.dryRun) {
    for (const toolName of toolsToGenerate) {
      const config = USER_FACING_TOOLS[toolName]!;
      const schema = schemaByName.get(toolName);
      console.log(`--- ${toolName} ---`);
      console.log(buildPrompt(toolName, schema, config, args.perTool));
      console.log();
    }
    return;
  }

  const client = new Anthropic();
  console.log(
    `Generating ${args.perTool} examples for ${toolsToGenerate.length} tools ` +
      `(model=${args.model}, temp=${args.temperature}, concurrency=${args.concurrency})\n`,
  );

  const startedAt = new Date().toISOString();

  const results = await pMap(
    toolsToGenerate,
    args.concurrency,
    async (toolName): Promise<ToolResult> => {
      const config = USER_FACING_TOOLS[toolName]!;
      const schema = schemaByName.get(toolName);
      try {
        const { examples, responseId } = await generateForTool(
          client,
          toolName,
          schema,
          config,
          args.perTool,
          args.model,
          args.temperature,
        );

        const conversations: Conversation[] = [];
        const toolDropReasons: Record<string, number> = {};
        let dropped = 0;

        for (const ex of examples) {
          const errors = validateExample(toolName, ex, schema);
          if (errors.length > 0) {
            dropped++;
            for (const error of errors) {
              const category = (error.split(/[":]/)[0] ?? error).trim();
              toolDropReasons[category] = (toolDropReasons[category] ?? 0) + 1;
            }
            continue;
          }

          const cleanArgs: Record<string, unknown> = {};
          for (const [k, v] of Object.entries(ex.arguments)) {
            if (v !== null && v !== undefined) cleanArgs[k] = v;
          }

          conversations.push([
            { role: "user", content: ex.user },
            {
              role: "assistant",
              tool_calls: [
                {
                  type: "function",
                  function: { name: toolName, arguments: cleanArgs },
                },
              ],
            },
          ]);
        }

        const kept = conversations.length;
        console.log(`  ${toolName}: ${kept} kept, ${dropped} dropped`);
        return {
          toolName,
          conversations,
          kept,
          dropped,
          dropReasons: toolDropReasons,
          responseId,
        };
      } catch (err: any) {
        console.error(`  ${toolName}: FAILED — ${err.message}`);
        return {
          toolName,
          conversations: [],
          kept: 0,
          dropped: 0,
          dropReasons: {},
          responseId: "",
          error: err.message,
        };
      }
    },
  );

  let totalGenerated = 0;
  let totalDropped = 0;
  const dropReasons: Record<string, number> = {};
  const manifestTools: Record<
    string,
    { response_id: string; kept: number; dropped: number; error?: string }
  > = {};
  const newConversations: Conversation[] = [];

  for (const r of results) {
    newConversations.push(...r.conversations);
    totalGenerated += r.kept;
    totalDropped += r.dropped;
    for (const [k, v] of Object.entries(r.dropReasons)) {
      dropReasons[k] = (dropReasons[k] ?? 0) + v;
    }
    manifestTools[r.toolName] = {
      response_id: r.responseId,
      kept: r.kept,
      dropped: r.dropped,
      ...(r.error ? { error: r.error } : {}),
    };
  }

  // Partial regen: when --tools is a strict subset of the configured tool set,
  // preserve existing single-step.json entries for tools we didn't touch and
  // merge manifest entries. Full regen (no --tools flag or all tools listed)
  // replaces everything.
  const allToolNames = new Set(Object.keys(USER_FACING_TOOLS));
  const regeneratedTools = new Set(toolsToGenerate);
  const isPartialRegen = toolsToGenerate.length < allToolNames.size;

  let preservedExamples: Conversation[] = [];
  let preservedManifestTools: Record<string, unknown> = {};
  if (isPartialRegen) {
    const existingDataFile = Bun.file(join(OUTPUT, "single-step.json"));
    if (await existingDataFile.exists()) {
      const existing: Conversation[] = JSON.parse(await existingDataFile.text());
      preservedExamples = existing.filter((conv) => {
        const name = conv.find((m) => m.role === "assistant")?.tool_calls?.[0]?.function.name;
        return name ? !regeneratedTools.has(name) : false;
      });
    }
    const existingManifestFile = Bun.file(join(OUTPUT, "generation-manifest.json"));
    if (await existingManifestFile.exists()) {
      const existingManifest = JSON.parse(await existingManifestFile.text());
      for (const [tool, entry] of Object.entries(
        (existingManifest.tools ?? {}) as Record<string, unknown>,
      )) {
        if (!regeneratedTools.has(tool)) preservedManifestTools[tool] = entry;
      }
    }
  }

  const singleStep: Conversation[] = [...preservedExamples, ...newConversations];
  const mergedManifestTools = { ...preservedManifestTools, ...manifestTools };

  // Bun.write creates parent directories as needed. multi-step.json is
  // always empty today but is load-bearing: eval-exec.ts, eval.ts,
  // pipeline.tsx, list-cdp-commands.ts, and main.py all read it on
  // startup and would crash on ENOENT.
  await Bun.write(join(OUTPUT, "single-step.json"), JSON.stringify(singleStep, null, 2));
  await Bun.write(join(OUTPUT, "multi-step.json"), "[]");
  await Bun.write(join(OUTPUT, "multi-turn.json"), "[]");

  const manifest = {
    model: args.model,
    temperature: args.temperature,
    per_tool_requested: args.perTool,
    started_at: startedAt,
    finished_at: new Date().toISOString(),
    tools: mergedManifestTools,
  };
  await Bun.write(join(OUTPUT, "generation-manifest.json"), JSON.stringify(manifest, null, 2));

  if (isPartialRegen) {
    console.log(
      `\nPartial regen: ${toolsToGenerate.length}/${allToolNames.size} tools regenerated, ` +
        `preserved ${preservedExamples.length} examples from ${Object.keys(preservedManifestTools).length} untouched tools`,
    );
  }

  // Per-tool summary — failed first, then by kept ascending so the weakest
  // tools float to the top regardless of concurrency-scrambled log order.
  const failedCount = results.filter((r) => r.error).length;
  const header = `Per-tool results (${results.length - failedCount}/${results.length} completed${failedCount > 0 ? `, ${failedCount} FAILED` : ""}):`;
  console.log(`\n${header}`);
  const nameWidth = Math.max(...results.map((r) => r.toolName.length), "Tool".length);
  const sortedResults = [...results].sort((a, b) => {
    if (!!a.error !== !!b.error) return a.error ? -1 : 1;
    return a.kept - b.kept;
  });
  for (const r of sortedResults) {
    const name = r.toolName.padEnd(nameWidth);
    if (r.error) {
      console.log(`  FAIL  ${name}  — ${r.error}`);
    } else {
      console.log(
        `  OK    ${name}  ${String(r.kept).padStart(3)} kept / ${String(r.dropped).padStart(3)} dropped`,
      );
    }
  }

  console.log(`\nDone: ${totalGenerated} examples generated, ${totalDropped} dropped`);
  if (Object.keys(dropReasons).length > 0) {
    console.log("Drop reasons (errors per category):");
    for (const [reason, count] of Object.entries(dropReasons).sort((a, b) => b[1] - a[1])) {
      console.log(`  ${reason}: ${count}`);
    }
  }
  console.log(`Written to ${OUTPUT}/single-step.json`);
  console.log(`Manifest:  ${OUTPUT}/generation-manifest.json`);
  if (failedCount > 0) process.exitCode = 1;
}

if (import.meta.main) {
  main().catch((err) => {
    console.error("Fatal:", err);
    process.exit(1);
  });
}
