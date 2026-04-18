/**
 * AX-tree-based grounding for spatial CDP commands.
 *
 * FunctionGemma emits coordinates by guessing — it has no vision or DOM
 * access. This module intercepts coordinate-bearing tool calls before
 * execution, queries the live page's Accessibility tree, matches the user's
 * intent text to a real element via fuzzy search, and rewrites the call's
 * coordinates to the element's actual centre.
 *
 * Phase 1 scope: Input.dispatchMouseEvent (click/move/hover).
 * Later phases extend to insertText, dispatchKeyEvent, dispatchDragEvent,
 * DOM.scrollIntoViewIfNeeded, DOM.setFileInputFiles.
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
 */

import Fuse from "fuse.js";
import type { ParsedToolCall } from "./inference.ts";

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
  ignored?: boolean;
  role?: { type: string; value: string };
  name?: { type: string; value: string };
  backendDOMNodeId?: number;
}

/** Subset of Bun.WebView the grounding layer needs — keeps this module testable. */
export interface CdpView {
  cdp(method: string, params?: Record<string, unknown>): Promise<unknown>;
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
  // verbs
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
  // fillers
  "on",
  "the",
  "a",
  "an",
  "at",
  "to",
  "into",
  "please",
  "can",
  "you",
  // role words + common synonyms ("box" for textbox/searchbox inputs)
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
]);

const FUSE_OPTIONS = {
  keys: ["name"],
  threshold: 0.45,
  includeScore: true,
  ignoreLocation: true,
  minMatchCharLength: 2,
};

// ── Public API ─────────────────────────────────────────────────────────────

/**
 * Ground a predicted tool call against the live page.
 *
 * Phase 1 handles `Input.dispatchMouseEvent`. Other tools pass through.
 */
export async function groundToolCall(
  userText: string,
  toolCall: ParsedToolCall,
  view: CdpView,
): Promise<GroundingResult> {
  switch (toolCall.name) {
    case "Input.dispatchMouseEvent":
      return groundMouseEvent(userText, toolCall, view);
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
  view: CdpView,
  topN: number = 10,
): Promise<ObserveCandidate[]> {
  const search = await findCandidates(userText, view, topN);
  return search.candidates.map((c) => ({
    name: c.name,
    role: c.role,
    score: c.score,
  }));
}

// ── Mouse event grounding ──────────────────────────────────────────────────

async function groundMouseEvent(
  userText: string,
  toolCall: ParsedToolCall,
  view: CdpView,
): Promise<GroundingResult> {
  const search = await findCandidates(userText, view, 1);
  const best = search.candidates[0];
  if (!best) {
    return { call: toolCall, grounded: false, reason: search.reason };
  }

  const coords = await coordsFor(best.backendNodeId, view);
  if (!coords) {
    return {
      call: toolCall,
      grounded: false,
      reason: `matched "${best.name}" but couldn't resolve coordinates`,
    };
  }

  return {
    call: {
      name: toolCall.name,
      arguments: { ...toolCall.arguments, x: coords.x, y: coords.y },
    },
    grounded: true,
  };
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
  view: CdpView,
  topN: number,
): Promise<CandidateSearch> {
  const nodes = await fetchInteractiveNodes(view);
  if (nodes.length === 0) {
    return { candidates: [], reason: "no interactive elements on page" };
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
}

async function fetchInteractiveNodes(view: CdpView): Promise<Candidate[]> {
  const result = (await view.cdp("Accessibility.getFullAXTree")) as {
    nodes?: AxNode[];
  };
  const nodes = result.nodes ?? [];
  const out: Candidate[] = [];
  for (const n of nodes) {
    if (n.ignored) continue;
    const role = n.role?.value;
    const name = n.name?.value?.trim();
    const backendNodeId = n.backendDOMNodeId;
    if (!role || !name || !backendNodeId) continue;
    if (!INTERACTIVE_ROLES.has(role)) continue;
    out.push({ name, role, backendNodeId });
  }
  return out;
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

// ── Coordinate resolution ──────────────────────────────────────────────────

async function coordsFor(
  backendNodeId: number,
  view: CdpView,
): Promise<{ x: number; y: number } | null> {
  // DOM backend→frontend ID mapping requires the document to have been
  // "requested" first. Without this, pushNodesByBackendIdsToFrontend fails
  // with "Document needs to be requested first" on a fresh page.
  await view.cdp("DOM.getDocument");

  const pushed = (await view.cdp("DOM.pushNodesByBackendIdsToFrontend", {
    backendNodeIds: [backendNodeId],
  })) as { nodeIds?: number[] };
  const nodeId = pushed.nodeIds?.[0];
  if (!nodeId) return null;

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
