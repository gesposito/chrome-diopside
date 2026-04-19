/**
 * AX-tree-based grounding for spatial, focus-targeted, and nodeId-bearing
 * CDP commands.
 *
 * FunctionGemma emits coordinates, nodeIds, and param values by guessing —
 * it has no vision, DOM access, or per-tab session state. This module
 * intercepts predicted tool calls before execution, queries the live page,
 * matches the user's intent text to real page or session state, and:
 *   - rewrites the call's coordinates to the matched element's real centre,
 *     scrolling the element into the layout viewport first so the dispatched
 *     viewport-relative coords can't land off-screen, and hit-testing the
 *     point to catch overlay occlusion (coord tools:
 *     Input.dispatchMouseEvent, Input.dispatchDragEvent,
 *     Input.dispatchTouchEvent), OR
 *   - calls DOM.focus on the matched element as a side effect so the
 *     subsequent call runs against the correct focused target
 *     (focus tools: Input.insertText, Input.dispatchKeyEvent), OR
 *   - injects a real frontend nodeId into the call's args
 *     (nodeId tools: DOM.scrollIntoViewIfNeeded, DOM.setFileInputFiles), OR
 *   - replaces a fabricated session-state value with a live one, e.g. the
 *     real entryId from `Page.getNavigationHistory`
 *     (session-state tools: Page.navigateToHistoryEntry).
 *
 * Covers eight tools: Input.dispatchMouseEvent, Input.dispatchDragEvent,
 * Input.dispatchTouchEvent, Input.insertText, Input.dispatchKeyEvent,
 * DOM.scrollIntoViewIfNeeded, DOM.setFileInputFiles,
 * Page.navigateToHistoryEntry.
 *
 * All other tools pass through unchanged with `grounded: false, reason: "not
 * applicable"` — the caller executes them as-is.
 *
 * ── NOT IN SCOPE ──────────────────────────────────────────────────────────
 *
 * **Multi-step decomposition from a single utterance.** Prompts like "search
 * for github" or "sign in as alice" imply a SEQUENCE of CDP calls (focus →
 * type → press Enter, or click → type → click). The fine-tuned model emits
 * ONE tool call per inference, so these get truncated. The grounding layer
 * deliberately doesn't try to infer "the user probably also wants to press
 * Enter" — that's a planning/decomposition problem above this layer's pay
 * grade.
 *
 * Working patterns (user chains single-step prompts):
 *   "click the search box" → "type 'github'" → "press Enter"
 *
 * Not working patterns (require multi-step training data OR opinionated
 * grounding OR an agent loop above this module):
 *   "search for github"
 *   "sign in as alice with password hunter2"
 *   "fill in the contact form with my info"
 *
 * If multi-step becomes a product requirement, the architecturally-correct
 * fix is to populate `dataset/formatted/multi-step.json` and retrain. A
 * shortcut would be to have this module expand certain patterns (insertText
 * in a search-box context → type + Enter) — tempting but adds implicit
 * behaviour the caller can't see.
 *
 * ── FUTURE: iframe / shadow-DOM grounding ─────────────────────────────────
 *
 * Today we only query the top frame's AX tree, so elements inside iframes
 * (cookie consent banners, embedded widgets, Stripe checkouts) are invisible
 * to matching. When grounding picks a top-frame element at coords that
 * happen to sit under an iframe, the click lands on the iframe's chrome,
 * not the intended button.
 *
 * Plan (phased, in order of value-per-effort):
 *
 * Phase 1 — same-process iframes:
 *   1. Call `Page.getFrameTree` and walk it to collect every frameId.
 *   2. For each frameId, call
 *      `Accessibility.getFullAXTree({ frameId })` in the same session.
 *      Merge returned nodes into the candidate pool, annotating each with
 *      its source frameId so coord resolution knows where it lives.
 *   3. Resolve coords with `DOM.getContentQuads` — on recent Chrome it
 *      returns quads in the outermost viewport's CSS-pixel space, so iframe
 *      offsets are already baked in. Use the first quad's centre.
 *      Fallback if getContentQuads returns frame-local on some Chrome: add
 *      the iframe owner's `DOM.getBoxModel` offset in the parent frame,
 *      recursively for nested iframes.
 *
 * Phase 2 — OOPIF (out-of-process iframes):
 *   1. `Target.setAutoAttach({ autoAttach: true, flatten: true,
 *      waitForDebuggerOnStart: false })` on the top target at session start.
 *   2. Track per-subframe `sessionId`s from `Target.attachedToTarget`.
 *   3. CdpAdapter needs an optional `sessionId` param on `cdp()` (or a
 *      per-frame adapter view) so AX-tree / DOM / Input calls route to the
 *      right target. Most EU cookie banners (Google CMP, OneTrust) are
 *      OOPIF — this phase is where we actually unlock them.
 *
 * Phase 3 — shadow DOM:
 *   `Accessibility.getFullAXTree` already walks open shadow roots in modern
 *   Chrome; closed shadow roots stay opaque and will continue to be
 *   unmatchable without a content script. Not worth a workaround — tell
 *   users their button isn't reachable and defer.
 *
 * Coordinate model reminder: `Input.dispatchMouseEvent` takes coords in the
 * outermost viewport's CSS-pixel space. The compositor handles hit-testing
 * through iframes as long as the coord is right, so we don't need to
 * dispatch into subframes explicitly — just compute correctly.
 */

import Fuse from "fuse.js";
import nlp from "compromise";
import type { ParsedToolCall } from "./inference.ts";
import type { CdpAdapter } from "./cdp/adapter.ts";

// Re-export so callers that already import CdpAdapter from grounding.ts
// still work (grounding is the primary public surface for now).
export type { CdpAdapter } from "./cdp/adapter.ts";

// ── Types ──────────────────────────────────────────────────────────────────

export interface GroundingResult {
  /** Tool call to execute. Rewritten if `grounded` is true, else original. */
  call: ParsedToolCall;
  /** True when this module rewrote coordinates. */
  grounded: boolean;
  /** Why grounding didn't apply or couldn't resolve. */
  reason?: string;
}

/**
 * Single candidate returned by `observe()`. The backendNodeId stays internal —
 * callers identify candidates by name/role/index on the returned list.
 */
export interface ObserveCandidate {
  name: string;
  role: string;
  /** Fuse.js score: 0 = perfect match, 1 = poor match. Lower is better. */
  score: number;
}

/** Minimal AX node shape — covers what we read from Accessibility.getFullAXTree. */
interface AxNode {
  nodeId: string;
  parentId?: string;
  ignored?: boolean;
  role?: { type: string; value: string };
  name?: { type: string; value: string };
  backendDOMNodeId?: number;
}

// ── Config ─────────────────────────────────────────────────────────────────

const INTERACTIVE_ROLES = new Set([
  "button",
  "link",
  "textbox",
  "searchbox",
  "combobox",
  "checkbox",
  "radio",
  "menuitem",
  "menuitemcheckbox",
  "menuitemradio",
  "tab",
  "option",
  "switch",
  "slider",
  "spinbutton",
]);

/**
 * Subset of INTERACTIVE_ROLES that accept text input. Used by insertText /
 * dispatchKeyEvent grounding to narrow the candidate pool — "type in the
 * search box" should never match a button named "Search".
 */
const INPUT_ROLES = new Set(["textbox", "searchbox", "combobox", "spinbutton"]);

/**
 * Broader role set for scroll-to-element targets. Users say "scroll to the
 * comments section" or "scroll to the header" — the target is often a
 * structural landmark (heading, region, main), not an interactive element.
 * Used only by DOM.scrollIntoViewIfNeeded grounding.
 */
const SCROLLABLE_ROLES = new Set([
  ...INTERACTIVE_ROLES,
  "heading",
  "region",
  "article",
  "banner",
  "main",
  "navigation",
  "contentinfo",
  "complementary",
  "form",
  "search",
]);

/**
 * Tokens to strip from user text before fuzzy matching.
 *
 * Three categories:
 *   1. Verbs the user uses to describe the action itself ("click", "press").
 *   2. Grammatical fillers ("the", "please").
 *   3. Role words ("button", "link", "checkbox") — these describe the AX
 *      role, not the element's name. Keeping them inflates the fuzzy
 *      distance against nodes whose name is just "Login" (no "button" in
 *      the accessible name). The role is already our candidate filter.
 */
const STRIPPABLE_TOKENS = new Set([
  // mouse/interaction verbs
  "click",
  "tap",
  "press",
  "hit",
  "hover",
  "over",
  "select",
  "choose",
  "pick",
  "check",
  "uncheck",
  "toggle",
  // text-input verbs
  "type",
  "write",
  "fill",
  "enter",
  // drag verbs
  "drag",
  "drop",
  "move",
  // scroll + file-input verbs
  "scroll",
  "scrolls",
  "scrolled",
  "bring",
  "upload",
  "attach",
  "add",
  // fillers
  "on",
  "in",
  "inside",
  "the",
  "a",
  "an",
  "at",
  "to",
  "into",
  "please",
  "can",
  "you",
  // role words + structural synonyms
  "button",
  "link",
  "checkbox",
  "radio",
  "textbox",
  "searchbox",
  "combobox",
  "menuitem",
  "tab",
  "option",
  "switch",
  "slider",
  "box",
  "field",
  "section",
  "area",
]);

const FUSE_OPTIONS = {
  keys: ["name"],
  threshold: 0.45,
  includeScore: true,
  ignoreLocation: true,
  minMatchCharLength: 2,
};

/**
 * User-facing region names → ARIA landmark roles. When the user says
 * `"click the login in the header"`, we filter AX candidates to those whose
 * ancestor chain contains one of the listed roles.
 *
 * Positional hints ("top", "bottom", "left", "right") are NOT included
 * because they're geometric, not structural — they'd need bounding-box
 * comparison, which is out of current scope.
 */
const REGION_ROLE_MAP: Record<string, string[]> = {
  header: ["banner", "navigation"],
  nav: ["navigation"],
  navigation: ["navigation"],
  footer: ["contentinfo"],
  sidebar: ["complementary"],
  aside: ["complementary"],
  main: ["main"],
  form: ["form"],
  search: ["search"],
};

/**
 * Contexts where "in the X" could plausibly describe the TARGET element
 * itself rather than a containing landmark. For these, resolveTarget falls
 * back to a no-context search when the landmark filter yields nothing.
 *
 * Landmarks like header/footer/sidebar/main/nav are structural — if the
 * page has no such region, the user's request can't be satisfied and we
 * should fail loudly rather than pick a random match.
 */
const AMBIGUOUS_CONTEXTS = new Set(["search", "form"]);

// ── Public API ─────────────────────────────────────────────────────────────

/**
 * Ground a predicted tool call against the live page.
 *
 * Dispatches by tool name:
 *   - Coord tools (Input.dispatchMouseEvent, Input.dispatchDragEvent) →
 *     rewrite x/y to the matched element's centre.
 *   - Focus tools (Input.insertText, Input.dispatchKeyEvent) → DOM.focus
 *     on the matched target; call passes through unchanged.
 *
 * All other tools return `{ grounded: false, reason: "not applicable" }`.
 */
export async function groundToolCall(
  userText: string,
  toolCall: ParsedToolCall,
  view: CdpAdapter,
): Promise<GroundingResult> {
  switch (toolCall.name) {
    case "Input.dispatchMouseEvent":
    case "Input.dispatchDragEvent":
    case "Input.dispatchTouchEvent":
      return groundCoordEvent(userText, toolCall, view);
    case "Input.insertText":
    case "Input.dispatchKeyEvent":
      return groundFocusTarget(userText, toolCall, view);
    case "DOM.scrollIntoViewIfNeeded":
      return groundNodeIdTarget(userText, toolCall, view, SCROLLABLE_ROLES);
    case "DOM.setFileInputFiles":
      return groundNodeIdTarget(userText, toolCall, view, INTERACTIVE_ROLES);
    case "Page.navigateToHistoryEntry":
      return groundHistoryEntry(userText, toolCall, view);
    default:
      return { call: toolCall, grounded: false, reason: "not applicable" };
  }
}

/**
 * Enumerate interactive elements on the live page matching the user's text.
 * Does NOT commit to any action — returns the sorted candidate list so
 * callers can display choices, disambiguate, or pick a non-top match.
 *
 * Use this when the user's intent is enumerative ("list the comments links",
 * "what buttons are on this page") or when you want to preview what
 * `groundToolCall` would pick before committing.
 */
export async function observe(
  userText: string,
  view: CdpAdapter,
  topN: number = 10,
): Promise<ObserveCandidate[]> {
  const { remaining, context } = extractContext(userText);
  const search = await findCandidates(remaining || userText, view, topN, context);
  return search.candidates.map((c) => ({
    name: c.name,
    role: c.role,
    score: c.score,
  }));
}

// ── Coord-event grounding (mouse, drag) ────────────────────────────────────

/**
 * Resolve the described element and rewrite the call's coordinates to its
 * centre. Covers tools that carry explicit coordinates in their args:
 * `Input.dispatchMouseEvent`, `Input.dispatchDragEvent` (flat `x`/`y`), and
 * `Input.dispatchTouchEvent` (an array of `touchPoints` where the first
 * point carries the click location).
 *
 * Before returning the rewritten call, we hit-test the coords to make sure
 * the target isn't covered by an overlay (cookie banner, modal, sticky
 * header). If it is, we pass the call through unchanged with an explanatory
 * reason — dispatching anyway would silently click the overlay.
 */
async function groundCoordEvent(
  userText: string,
  toolCall: ParsedToolCall,
  view: CdpAdapter,
): Promise<GroundingResult> {
  const resolved = await resolveTarget(userText, view, INTERACTIVE_ROLES);
  if (!resolved.ok) {
    return { call: toolCall, grounded: false, reason: resolved.reason };
  }

  const coords = await coordsFor(resolved.backendNodeId, view);
  if (!coords) {
    return {
      call: toolCall,
      grounded: false,
      reason: `matched "${resolved.name}" but couldn't resolve coordinates`,
    };
  }

  const occlusion = await checkOcclusion(resolved.backendNodeId, coords.x, coords.y, view);
  if (!occlusion.clear) {
    return {
      call: toolCall,
      grounded: false,
      reason: `matched "${resolved.name}" but covered by <${occlusion.coveredBy}>`,
    };
  }

  return {
    call: {
      name: toolCall.name,
      arguments: rewriteCoordArgs(toolCall, coords),
    },
    grounded: true,
  };
}

/**
 * Inject resolved coords into the model's tool args, preserving every other
 * field. Mouse / drag events carry `x`/`y` at the top level; touch events
 * carry an array of `touchPoints` — update the first (our single target),
 * keep the rest intact.
 */
function rewriteCoordArgs(
  toolCall: ParsedToolCall,
  coords: { x: number; y: number },
): Record<string, unknown> {
  const args = { ...toolCall.arguments } as Record<string, unknown>;
  if (toolCall.name === "Input.dispatchTouchEvent") {
    const raw = args.touchPoints;
    const existing = Array.isArray(raw) ? (raw as Array<Record<string, unknown>>) : [];
    const first = existing[0] ?? {};
    args.touchPoints = [{ ...first, x: coords.x, y: coords.y }, ...existing.slice(1)];
    return args;
  }
  args.x = coords.x;
  args.y = coords.y;
  return args;
}

// ── Focus-target grounding (insertText, dispatchKeyEvent) ──────────────────

/**
 * For tools that act on whatever element is currently focused (Input.insertText
 * types into focused input; Input.dispatchKeyEvent sends keys to it), find the
 * user's target element and call DOM.focus on it so the subsequent tool call
 * lands on the right input.
 *
 * Strips quoted content first: in `"type 'github' in the search box"`, the
 * `'github'` is what gets TYPED (it lives in the model's `text` arg). Keeping
 * it in the search string would pollute the fuzzy match against the target.
 *
 * The tool call itself is returned UNCHANGED — grounding is purely a
 * page-state side effect. `grounded: true` means "DOM.focus succeeded on the
 * matched target". `false` means the target couldn't be identified or focused;
 * the caller may still execute the call (it'll hit whatever's already focused).
 */
async function groundFocusTarget(
  userText: string,
  toolCall: ParsedToolCall,
  view: CdpAdapter,
): Promise<GroundingResult> {
  const resolved = await resolveTarget(stripQuoted(userText), view, INPUT_ROLES);
  if (!resolved.ok) {
    return { call: toolCall, grounded: false, reason: resolved.reason };
  }

  const nodeId = await resolveNodeId(resolved.backendNodeId, view);
  if (!nodeId) {
    return {
      call: toolCall,
      grounded: false,
      reason: `matched "${resolved.name}" but couldn't resolve nodeId`,
    };
  }

  try {
    await view.cdp("DOM.focus", { nodeId });
  } catch (err) {
    return {
      call: toolCall,
      grounded: false,
      reason: `DOM.focus failed for "${resolved.name}": ${err instanceof Error ? err.message : String(err)}`,
    };
  }

  return { call: toolCall, grounded: true };
}

// ── NodeId-target grounding (scrollIntoViewIfNeeded, setFileInputFiles) ───

/**
 * For tools that carry an explicit `nodeId` in their args (DOM.*), resolve
 * the described element and inject the frontend nodeId. Covers tools where
 * the model can't possibly guess a valid runtime ID.
 *
 * Previously faked by `resolveRuntimeArgs()` in eval-exec.ts with hardcoded
 * selectors (`"#target, div, body"`, `"input[type=file], #f"`) that only
 * worked on the eval fixture. Phase 4 replaces that with real AX-tree
 * resolution so these tools work on arbitrary pages.
 */
async function groundNodeIdTarget(
  userText: string,
  toolCall: ParsedToolCall,
  view: CdpAdapter,
  roleFilter: Set<string>,
): Promise<GroundingResult> {
  const resolved = await resolveTarget(userText, view, roleFilter);
  if (!resolved.ok) {
    return { call: toolCall, grounded: false, reason: resolved.reason };
  }

  const nodeId = await resolveNodeId(resolved.backendNodeId, view);
  if (!nodeId) {
    return {
      call: toolCall,
      grounded: false,
      reason: `matched "${resolved.name}" but couldn't resolve nodeId`,
    };
  }

  return {
    call: {
      name: toolCall.name,
      arguments: { ...toolCall.arguments, nodeId },
    },
    grounded: true,
  };
}

// ── Session-state grounding (navigation history) ──────────────────────────

/**
 * Resolve `Page.navigateToHistoryEntry { entryId }` against the live tab's
 * real navigation history.
 *
 * Why: the model has no access to the per-tab history, so any `entryId` it
 * emits is a guess. Chrome rejects unknown ids with "No entry with passed
 * id". We parse the user's direction from the utterance ("back" / "forward",
 * default `-1` when ambiguous — real usage skews heavily toward back),
 * fetch the real entries, and rewrite `entryId` before execution.
 *
 * This is a session-state pull — same category as the nodeId injection used
 * for `DOM.scrollIntoViewIfNeeded` — not a coordinate or focus rewrite.
 */
async function groundHistoryEntry(
  userText: string,
  toolCall: ParsedToolCall,
  view: CdpAdapter,
): Promise<GroundingResult> {
  const direction = directionFromText(userText);

  let history: { currentIndex?: number; entries?: Array<{ id: number }> };
  try {
    history = (await view.cdp("Page.getNavigationHistory")) as {
      currentIndex?: number;
      entries?: Array<{ id: number }>;
    };
  } catch (err) {
    return {
      call: toolCall,
      grounded: false,
      reason: `Page.getNavigationHistory failed: ${err instanceof Error ? err.message : String(err)}`,
    };
  }

  const entries = history.entries ?? [];
  const currentIndex = history.currentIndex ?? -1;
  const targetIndex = currentIndex + direction;

  if (targetIndex < 0 || targetIndex >= entries.length) {
    return {
      call: toolCall,
      grounded: false,
      reason: `no history entry ${direction < 0 ? "before" : "after"} the current page`,
    };
  }

  const entry = entries[targetIndex];
  if (!entry) {
    return { call: toolCall, grounded: false, reason: "history entry missing" };
  }

  return {
    call: {
      name: toolCall.name,
      arguments: { ...toolCall.arguments, entryId: entry.id },
    },
    grounded: true,
  };
}

/**
 * Classify navigation intent as -1 (back), +1 (forward), defaulting to -1.
 * Keep word-boundary matches strict enough that "forwarded" doesn't read as
 * "forward" and "background" doesn't read as "back".
 */
function directionFromText(userText: string): -1 | 1 {
  const text = ` ${userText.toLowerCase()} `;
  if (/\b(forward|next)\b/.test(text)) return 1;
  if (/\b(back|previous|prev)\b/.test(text)) return -1;
  return -1;
}

// ── Shared target resolution ───────────────────────────────────────────────

type TargetResolution =
  | { ok: true; backendNodeId: number; name: string }
  | { ok: false; reason: string };

/**
 * Parse context + ordinal from user text, run fuzzy search against candidates
 * (optionally narrowed by role), return the picked element. Shared by
 * coord-event and focus-target grounding paths.
 */
async function resolveTarget(
  userText: string,
  view: CdpAdapter,
  roleFilter: Set<string>,
): Promise<TargetResolution> {
  const { remaining: afterContext, context } = extractContext(userText);
  const { remaining, ordinal } = extractOrdinal(afterContext);

  const topN = ordinal === -1 ? 50 : ordinal !== null ? Math.max(ordinal, 10) : 10;

  let search = await findCandidates(remaining || userText, view, topN, context, roleFilter);

  // Graceful fallback for ambiguous contexts only: a user saying "type in
  // the search" usually means the searchbox INPUT, not something inside a
  // <search> landmark. For structural landmarks (header/footer/sidebar/
  // main/nav), we stay strict — no landmark on the page → fail loudly
  // rather than pick a random match elsewhere.
  if (search.candidates.length === 0 && context && AMBIGUOUS_CONTEXTS.has(context)) {
    search = await findCandidates(userText, view, topN, null, roleFilter);
  }

  if (search.candidates.length === 0) {
    return { ok: false, reason: search.reason ?? "no candidates" };
  }

  const pickIdx =
    ordinal === null ? 0 : ordinal === -1 ? search.candidates.length - 1 : ordinal - 1;

  const best = search.candidates[pickIdx];
  if (!best) {
    return {
      ok: false,
      reason: `ordinal ${ordinal} out of range — only ${search.candidates.length} match(es) for "${remaining}"`,
    };
  }

  return { ok: true, backendNodeId: best.backendNodeId, name: best.name };
}

/**
 * Remove single-/double-/backtick-quoted substrings along with their
 * contents. Used to pull the text-to-type out of insertText user prompts
 * before matching the target element.
 */
export function stripQuoted(text: string): string {
  return text
    .replace(/(['"`])[^'"`]*\1/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

// ── Element resolution ─────────────────────────────────────────────────────

/** Internal candidate shape (includes backendNodeId for coord resolution). */
interface ScoredCandidate {
  name: string;
  role: string;
  backendNodeId: number;
  score: number;
}

interface CandidateSearch {
  candidates: ScoredCandidate[];
  /** Non-null when `candidates` is empty, explains why. */
  reason?: string;
}

/**
 * Shared pipeline for grounding and observe:
 *   1. Fetch the full accessibility tree via CDP.
 *   2. Filter to interactive nodes with a computed name.
 *   3. Fuzzy-match user text (stripped of verbs/articles) against node names.
 *
 * Returns the top-N matches sorted by score (best first), or an empty list
 * with a `reason` if no candidates could be produced.
 */
async function findCandidates(
  userText: string,
  view: CdpAdapter,
  topN: number,
  contextRegion: string | null = null,
  roleFilter: Set<string> = INTERACTIVE_ROLES,
): Promise<CandidateSearch> {
  // fetchCandidateNodes returns ALL named non-ignored nodes; findCandidates
  // owns role filtering so callers can pass broader sets (e.g.
  // SCROLLABLE_ROLES includes structural landmarks that fetch-time filter
  // by INTERACTIVE_ROLES would drop).
  let nodes = await fetchCandidateNodes(view);
  if (nodes.length === 0) {
    return { candidates: [], reason: "no named elements on page" };
  }

  nodes = nodes.filter((n) => roleFilter.has(n.role));
  if (nodes.length === 0) {
    const label =
      roleFilter === INPUT_ROLES
        ? "input-accepting elements"
        : roleFilter === INTERACTIVE_ROLES
          ? "interactive elements"
          : "matching elements";
    return { candidates: [], reason: `no ${label} on page` };
  }

  // Filter by ancestor role when the user named a landmark ("in the header").
  if (contextRegion) {
    const regionRoles = REGION_ROLE_MAP[contextRegion] ?? [];
    nodes = nodes.filter((n) => n.ancestorRoles.some((r) => regionRoles.includes(r)));
    if (nodes.length === 0) {
      return {
        candidates: [],
        reason: `no interactive elements in "${contextRegion}"`,
      };
    }
  }

  const query = normalizeUserText(userText);
  if (!query) {
    return { candidates: [], reason: "no searchable terms in user text" };
  }

  const fuse = new Fuse(nodes, FUSE_OPTIONS);
  const hits = fuse.search(query, { limit: topN });
  if (hits.length === 0) {
    return {
      candidates: [],
      reason: `no match for "${query}" among ${nodes.length} candidates`,
    };
  }

  return {
    candidates: hits.map((h) => ({
      name: h.item.name,
      role: h.item.role,
      backendNodeId: h.item.backendNodeId,
      score: h.score ?? 1,
    })),
  };
}

// ── AX tree fetching ───────────────────────────────────────────────────────

interface Candidate {
  name: string;
  role: string;
  backendNodeId: number;
  /**
   * Roles of all ancestors up to the root, in order from immediate parent
   * outward. Enables context filtering ("in the header" → keep only
   * candidates whose ancestor chain includes a `banner`/`navigation` role).
   */
  ancestorRoles: string[];
}

/**
 * Return every named, non-ignored AX node with a backendDOMNodeId. Role
 * filtering happens downstream in findCandidates so different callers can
 * pass different role sets (INTERACTIVE_ROLES for clicks, INPUT_ROLES for
 * text input, SCROLLABLE_ROLES for scroll-to-element).
 */
async function fetchCandidateNodes(view: CdpAdapter): Promise<Candidate[]> {
  const result = (await view.cdp("Accessibility.getFullAXTree")) as {
    nodes?: AxNode[];
  };
  const allNodes = result.nodes ?? [];

  // Build id → node map across ALL nodes (including non-interactive ones
  // like banners and main) so we can walk ancestor chains.
  const byId = new Map<string, AxNode>();
  for (const n of allNodes) byId.set(n.nodeId, n);

  function getAncestorRoles(node: AxNode): string[] {
    const roles: string[] = [];
    let current: AxNode | undefined = node;
    while (current?.parentId) {
      const parent: AxNode | undefined = byId.get(current.parentId);
      if (!parent) break;
      const r = parent.role?.value;
      if (r) roles.push(r);
      current = parent;
    }
    return roles;
  }

  const out: Candidate[] = [];
  for (const n of allNodes) {
    if (n.ignored) continue;
    const role = n.role?.value;
    const name = n.name?.value?.trim();
    const backendNodeId = n.backendDOMNodeId;
    if (!role || !name || !backendNodeId) continue;
    out.push({
      name,
      role,
      backendNodeId,
      ancestorRoles: getAncestorRoles(n),
    });
  }
  return out;
}

// ── Ordinal hints ──────────────────────────────────────────────────────────

/**
 * Extract a positional hint ("3rd", "last", "twenty-third") from user text.
 * Returns the cleaned text (with the hint removed) and the parsed ordinal:
 *   - Positive number (1-based) for explicit positions (including compound
 *     forms like "twenty-third" = 23, via compromise)
 *   - -1 for "last" / "final"
 *   - null when no ordinal is present
 *
 * Only the first ordinal is consumed — "click the 3rd item on the 2nd row"
 * returns ordinal=3 and leaves "2nd" in the remaining text.
 */
export function extractOrdinal(text: string): {
  remaining: string;
  ordinal: number | null;
} {
  // "last"/"final" aren't flagged as #Ordinal by compromise — handle them
  // explicitly before falling through to the number extraction path.
  const lastMatch = text.match(/\b(last|final)\b/i);
  if (lastMatch) {
    return {
      remaining: text
        .replace(/\b(last|final)\b/i, "")
        .replace(/\s+/g, " ")
        .trim(),
      ordinal: -1,
    };
  }

  const doc = nlp(text);
  const nums = doc.numbers();
  for (let i = 0; i < nums.length; i++) {
    const n = nums.eq(i);
    if (!n.has("#Ordinal")) continue;
    const json = n.json() as Array<{ number?: { num?: number } }>;
    const num = json[0]?.number?.num;
    if (typeof num !== "number") continue;
    const ordinalText = n.text();
    return {
      remaining: text.replace(ordinalText, "").replace(/\s+/g, " ").trim(),
      ordinal: num,
    };
  }

  return { remaining: text, ordinal: null };
}

// ── Context hints (prepositional phrases) ──────────────────────────────────

/**
 * Extract a structural context hint ("in the header", "at the bottom") from
 * user text. Returns the cleaned text plus the matched region name when the
 * trailing preposition phrase names a known landmark (header, footer,
 * sidebar, main, nav, search, form).
 *
 * Unknown nouns pass through — `"click the button in the popup"` returns
 * context=null because `popup` isn't a recognised landmark; the rest of
 * grounding then treats the whole utterance as a single target description.
 */
export function extractContext(text: string): {
  remaining: string;
  context: string | null;
} {
  const doc = nlp(text);
  const prepPhrases = doc.match("#Preposition the? #Noun+").out("array") as string[];
  if (prepPhrases.length === 0) return { remaining: text, context: null };

  // Use the LAST prep phrase — "click the X in the Y" parses Y as context
  // (Y being the trailing landmark), X remains the target.
  const phrase = prepPhrases[prepPhrases.length - 1]!;
  const words = phrase.trim().toLowerCase().split(/\s+/);
  const lastNoun = words[words.length - 1];
  if (!lastNoun || !REGION_ROLE_MAP[lastNoun]) {
    return { remaining: text, context: null };
  }

  return {
    remaining: text.replace(phrase, "").replace(/\s+/g, " ").trim(),
    context: lastNoun,
  };
}

// ── Text normalization ─────────────────────────────────────────────────────

/**
 * Strip verbs/articles the user prefixed ("click the", "press"). Keeps the
 * noun phrase fuse.js matches against.
 */
export function normalizeUserText(text: string): string {
  return text
    .toLowerCase()
    .replace(/['"`]/g, "")
    .split(/\s+/)
    .filter((w) => w.length > 0 && !STRIPPABLE_TOKENS.has(w))
    .join(" ")
    .trim();
}

// ── Coordinate / nodeId resolution ─────────────────────────────────────────

/**
 * Resolve an AX-tree backendDOMNodeId into a DOM frontend nodeId. Both
 * coord rewriting (getBoxModel) and focus (DOM.focus) need the frontend
 * nodeId, not the AX one.
 *
 * DOM backend→frontend ID mapping requires the document to have been
 * "requested" first; without the prime, pushNodesByBackendIdsToFrontend
 * fails with "Document needs to be requested first" on a fresh page.
 */
async function resolveNodeId(backendNodeId: number, view: CdpAdapter): Promise<number | null> {
  await view.cdp("DOM.getDocument");
  const pushed = (await view.cdp("DOM.pushNodesByBackendIdsToFrontend", {
    backendNodeIds: [backendNodeId],
  })) as { nodeIds?: number[] };
  return pushed.nodeIds?.[0] ?? null;
}

async function coordsFor(
  backendNodeId: number,
  view: CdpAdapter,
): Promise<{ x: number; y: number } | null> {
  const nodeId = await resolveNodeId(backendNodeId, view);
  if (!nodeId) return null;

  // Ensure the element is inside the layout viewport before measuring.
  // `DOM.getBoxModel` and `Input.dispatchMouseEvent` both use viewport-
  // relative coords, so an element above or below the fold would yield
  // negative / outside-viewport y values and the dispatched click would hit
  // empty space.
  //
  // We use `Element.scrollIntoView({ behavior: "instant" })` via
  // `Runtime.callFunctionOn` rather than CDP's `DOM.scrollIntoViewIfNeeded`
  // because the latter inherits the page's `scroll-behavior` CSS — when a
  // page sets `scroll-behavior: smooth`, or Chrome decides to animate a
  // long-distance scroll, the CDP method returns before the scroll settles
  // and the subsequent `getBoxModel` + click race the animation (coords
  // read during mid-scroll; click lands where the page was a moment later,
  // not where it is now). Forcing `behavior: "instant"` + `block: "center"`
  // resolves synchronously so there is no race. A no-op when the element
  // is already visible.
  try {
    const resolved = (await view.cdp("DOM.resolveNode", { backendNodeId })) as {
      object?: { objectId?: string };
    };
    const objectId = resolved.object?.objectId;
    if (objectId) {
      await view.cdp("Runtime.callFunctionOn", {
        objectId,
        functionDeclaration:
          "function() { this.scrollIntoView({ behavior: 'instant', block: 'center', inline: 'nearest' }); }",
        returnByValue: true,
      });
    }
  } catch {
    // Detached/no-layout nodes or CSP-blocked Runtime — fall through and
    // let the downstream getBoxModel return null via the usual path.
  }

  const box = (await view.cdp("DOM.getBoxModel", { nodeId })) as {
    model?: { content?: number[] };
  };
  const content = box.model?.content;
  if (!content || content.length < 8) return null;

  // content is [x1,y1, x2,y2, x3,y3, x4,y4] — four corners clockwise.
  const xs = [content[0]!, content[2]!, content[4]!, content[6]!];
  const ys = [content[1]!, content[3]!, content[5]!, content[7]!];
  const x = Math.round((Math.min(...xs) + Math.max(...xs)) / 2);
  const y = Math.round((Math.min(...ys) + Math.max(...ys)) / 2);
  return { x, y };
}

/**
 * Hit-test the resolved coords to detect occlusion: fixed-position overlays,
 * consent banners, or sticky headers that sit between our target and the
 * compositor. Uses `this.contains(atPoint)` so descendants of the target
 * (e.g. a <span> inside a <button>) correctly count as the same element
 * (click event bubbles up to the button's handler).
 *
 * Returns `{ clear: true }` when the target (or one of its descendants) is
 * what `document.elementFromPoint` reports. Otherwise returns a short
 * description of the covering node so the caller can surface it instead of
 * dispatching a silent click into the overlay.
 *
 * Best-effort: if the Runtime bridge fails (CSP, detached frame, OOPIF with
 * no execution context), we return `{ clear: true }` so we don't block
 * legitimate clicks on diagnostic failures.
 */
async function checkOcclusion(
  backendNodeId: number,
  x: number,
  y: number,
  view: CdpAdapter,
): Promise<{ clear: true } | { clear: false; coveredBy: string }> {
  try {
    const resolved = (await view.cdp("DOM.resolveNode", { backendNodeId })) as {
      object?: { objectId?: string };
    };
    const objectId = resolved.object?.objectId;
    if (!objectId) return { clear: true };

    const call = (await view.cdp("Runtime.callFunctionOn", {
      objectId,
      functionDeclaration: `function(x, y) {
        const at = document.elementFromPoint(x, y);
        if (!at) return { clear: false, coveredBy: "(nothing at point)" };
        if (at === this || this.contains(at)) return { clear: true };
        const tag = (at.tagName || "?").toLowerCase();
        const cls = typeof at.className === "string"
          ? "." + at.className.split(/\\s+/).filter(Boolean).slice(0, 2).join(".")
          : "";
        return { clear: false, coveredBy: cls ? tag + cls : tag };
      }`,
      arguments: [{ value: x }, { value: y }],
      returnByValue: true,
    })) as {
      result?: { value?: { clear: boolean; coveredBy?: string } };
    };

    const value = call.result?.value;
    if (value?.clear) return { clear: true };
    return { clear: false, coveredBy: value?.coveredBy ?? "unknown overlay" };
  } catch {
    return { clear: true };
  }
}
