import nlp from "compromise";

/**
 * Shallow pre-model decomposition of compound user prompts.
 *
 * The fine-tune emits one tool call per inference. When the user writes a
 * compound prompt ("open a new tab then go to github") we split it here
 * into sub-prompts and drive the server pipeline once per sub-prompt, so
 * the user gets the intuitive "do both things" behaviour without a
 * multi-step-capable model.
 *
 * Two passes:
 *
 * 1. Explicit connectives — always safe to split:
 *      " then ", " and then ", ", then "
 *      ";"  (optionally trailing " then ")
 *      ". " (sentence boundary, only when followed by more text)
 *
 * 2. Verb-led " and " — `"click login and type password"` splits, but
 *    `"click the OK and Cancel buttons"` does not. A chunk is split on
 *    bare " and " only when EVERY resulting piece parses (via
 *    `compromise`) as starting with a verb AND does not begin with an
 *    article/determiner (which marks a noun phrase). One non-verb-led
 *    piece keeps the chunk whole — one false positive is worse than any
 *    number of false negatives here.
 *
 * Both passes operate on a copy of the input where single-quoted, double-
 * quoted, and backtick-quoted substrings are masked with placeholders, so
 * connectives inside literals (`type 'a; b'`, `type "cats and dogs"`) never
 * get treated as step boundaries. Placeholders are unmasked before POS
 * analysis in pass 2 so compromise sees real content.
 *
 * This whole module becomes dead code once the fine-tune learns to emit
 * arrays of tool calls for compound prompts (see `dataset/formatted/
 * multi-step.json`). Until then it's the cheapest useful approximation.
 */
export function splitIntoSteps(text: string): string[] {
  const trimmed = text.trim();
  if (!trimmed) return [trimmed];

  const { masked, placeholders } = maskQuoted(trimmed);

  const explicit = /\s*,?\s+(?:and\s+)?then\s+|\s*;\s*(?:then\s+)?|\.\s+(?=\S)/gi;
  const byExplicit = masked
    .split(explicit)
    .map((s) => s.trim().replace(/[.]+$/, "").trim())
    .filter(Boolean);

  const result: string[] = [];
  for (const chunk of byExplicit) {
    result.push(...splitOnVerbAnd(chunk, placeholders));
  }
  return result;
}

// ── Internals ──────────────────────────────────────────────────────────────

function maskQuoted(text: string): {
  masked: string;
  placeholders: string[];
} {
  const placeholders: string[] = [];
  const masked = text.replace(/(['"`])(?:\\.|(?!\1).)*\1/g, (match) => {
    placeholders.push(match);
    return `\u0000${placeholders.length - 1}\u0000`;
  });
  return { masked, placeholders };
}

function unmask(text: string, placeholders: string[]): string {
  // NUL-byte delimiters (U+0000) are an intentional, rare-in-user-text
  // sentinel chosen in `maskQuoted`;
  // oxlint-disable-next-line no-control-regex
  return text.replace(/\u0000(\d+)\u0000/g, (_, idx) => placeholders[Number(idx)] ?? "");
}

/**
 * Split a chunk on bare " and " iff every piece starts with an imperative
 * verb. Splitting happens on the MASKED text (so quoted "and"s never
 * match), and each piece is then unmasked before being POS-checked /
 * returned.
 */
function splitOnVerbAnd(masked: string, placeholders: string[]): string[] {
  const pieces = masked.split(/\s+and\s+/i);
  if (pieces.length === 1) return [unmask(masked, placeholders)];

  const unmaskedPieces = pieces.map((p) => unmask(p.trim(), placeholders));
  if (unmaskedPieces.every(startsWithImperative)) {
    return unmaskedPieces.filter(Boolean);
  }
  return [unmask(masked, placeholders)];
}

const ARTICLE_LIKE = new Set([
  "a",
  "an",
  "the",
  "my",
  "your",
  "our",
  "their",
  "his",
  "her",
  "its",
  "this",
  "that",
  "these",
  "those",
]);

/**
 * Curated imperative verbs that are unambiguous in browser-automation
 * prompts. Used as the primary signal for "is this clause a command?".
 *
 * Deliberately excludes words that commonly appear as button LABELS
 * ("cancel", "save", "copy", "cut", "print", "accept", "dismiss") so
 * prompts like `"click the OK and Cancel buttons"` don't get mis-split
 * on "and". compromise's #Verb fallback catches less common imperatives
 * ("yeet the file") without reintroducing the button-label ambiguity.
 */
const IMPERATIVES = new Set([
  "click",
  "tap",
  "press",
  "hit",
  "hover",
  "type",
  "write",
  "fill",
  "enter",
  "select",
  "check",
  "uncheck",
  "toggle",
  "open",
  "close",
  "navigate",
  "go",
  "visit",
  "reload",
  "refresh",
  "back",
  "forward",
  "scroll",
  "drag",
  "drop",
  "submit",
  "focus",
  "search",
  "login",
  "logout",
  "upload",
  "download",
  "find",
  "replace",
  "toggle",
  "switch",
  "add",
  "remove",
]);

/**
 * Is the piece a plausible imperative clause? True iff:
 *   - First token is NOT an article / possessive (those mark noun phrases).
 *   - First token is in the curated `IMPERATIVES` list, OR compromise
 *     tags it unambiguously as a verb (not also a noun).
 *
 * The curated list is the confident signal; compromise only catches
 * unknown verbs while staying strict enough that button labels like
 * "Cancel" don't pass.
 */
export function startsWithImperative(piece: string): boolean {
  const trimmed = piece.trim();
  if (!trimmed) return false;
  const firstWord = trimmed.split(/\s+/)[0];
  if (!firstWord) return false;
  const firstLower = firstWord.toLowerCase();
  if (ARTICLE_LIKE.has(firstLower)) return false;
  if (IMPERATIVES.has(firstLower)) return true;

  // Compromise fallback for unknown verbs, but only when it also flags
  // the FULL piece as imperative. A bare `#Verb` tag on the first token
  // is unreliable in our domain — compromise tags isolated "Cancel" and
  // "type" as verbs regardless of context, which would let any button
  // label ("click the OK and Cancel buttons") pass as a sub-imperative.
  return nlp(trimmed).has("^#Imperative");
}
