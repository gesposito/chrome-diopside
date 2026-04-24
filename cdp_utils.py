"""Pure helpers shared by `main.py` (Cerebrium training endpoints) and
`scripts/eval_inference.py` (local eval CLI).

Kept separate so:
  - Tests in `tests/` can import these without pulling in unsloth / torch /
    trl, which `main.py` requires but which aren't installed under the
    default `uv sync` (only under `uv sync --extra cerebrium`).
  - `main.py` and `eval_inference.py` share one canonical parser. The
    previous in-place regex parsers diverged on nested args and
    None/null handling; consolidating them here eliminates the drift.
  - The TypeScript runtime's parser in `src/inference.ts` is the source
    of truth for output-format semantics — this file is the Python port.

Deploy note: `cerebrium.toml`'s `include` list must carry `./cdp_utils.py`
alongside `./main.py`; otherwise the endpoint import fails on Cerebrium.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict


SYSTEM_MSG = (
    "You are a browser automation assistant that translates user requests "
    "into Chrome DevTools Protocol commands."
)


# ── Tool catalog shaping ────────────────────────────────────────────────────


def compress_tools(tools: list[dict]) -> list[dict]:
    """Strip parameter schemas — keep only name and description.

    The model learns parameter formats from training examples instead of
    reading them from the prompt. Per-tool tokens drop from ~1700 to ~100,
    letting the full catalog fit in every prompt (train == inference, no
    pre-filter, no distribution mismatch).

    Required parameter names are appended to the description as a hint to
    reduce hallucinated field names for rarely-seen tools.

    Mirrors `compressTools` in `src/inference.ts`. Any change here must be
    mirrored there (and vice versa); see `tests/test_cdp_utils.py` for
    parity coverage.
    """
    compressed = []
    for t in tools:
        fn = t["function"]
        desc = fn.get("description", "")
        required = fn.get("parameters", {}).get("required", [])
        if required:
            desc = f"{desc} Required: {', '.join(required)}."
        compressed.append(
            {
                "type": "function",
                "function": {"name": fn["name"], "description": desc},
            }
        )
    return compressed


def balance_examples(
    raw_examples: list[dict], max_per_tool: int, seed: int
) -> list[dict]:
    """Cap examples per primary tool to reduce class imbalance.

    Safety-net against any single tool dominating training. Deterministic
    given `seed` — two calls with the same seed return the same subset.
    Non-positive `max_per_tool` disables the cap.
    """
    if max_per_tool <= 0:
        return raw_examples

    by_tool: dict[str, list[dict]] = defaultdict(list)
    for ex in raw_examples:
        primary = None
        for msg in ex["messages"]:
            if msg.get("tool_calls"):
                primary = msg["tool_calls"][0]["function"]["name"]
                break
        by_tool[primary or "unknown"].append(ex)

    print(
        f"[balance] before: {len(raw_examples)} examples across {len(by_tool)} tools",
        flush=True,
    )
    for name, exs in sorted(by_tool.items(), key=lambda x: -len(x[1])):
        print(f"  {name}: {len(exs)}", flush=True)

    balanced: list[dict] = []
    rng = random.Random(seed)
    for _tool, examples in by_tool.items():
        if len(examples) > max_per_tool:
            rng.shuffle(examples)
            balanced.extend(examples[:max_per_tool])
        else:
            balanced.extend(examples)

    print(
        f"[balance] after: {len(balanced)} examples (cap={max_per_tool}/tool)",
        flush=True,
    )
    return balanced


# ── FunctionGemma output parsing ────────────────────────────────────────────
#
# Model emits calls as:
#   <start_function_call>call:NAME{key:value,...}<end_function_call>
#
# Values are primitives, <escape>-wrapped strings, arrays, or nested
# objects. This parser is a Python port of `parseToolCalls` +
# `parseArgsBody` in `src/inference.ts`.

TOOL_CALL_RE = re.compile(
    r"<start_function_call>call:(\w[\w.]+)\{(.*?)(?:\}<end_function_call>|\}?$)",
    re.DOTALL,
)

_INT_RE = re.compile(r"^-?\d+$")
_FLOAT_RE = re.compile(r"^-?\d+\.\d+$")


def cast_value(raw: str):
    """Type-ladder cast for a scraped literal. Matches `parseLiteral` in
    `src/inference.ts` — strict-case `true`/`false`, `None`/`null` → None,
    then int / float, then quote-stripped string.
    """
    val = raw.strip()
    if val == "true":
        return True
    if val == "false":
        return False
    if val in ("None", "null"):
        return None
    if _INT_RE.match(val):
        return int(val)
    if _FLOAT_RE.match(val):
        return float(val)
    if len(val) >= 2 and val[0] in "'\"" and val[-1] in "'\"":
        return val[1:-1]
    return val


class _ArgsParser:
    """Recursive-descent parser for the body between `{` and `}` of a
    function-call envelope. Ported from `parseArgsBody` in
    `src/inference.ts`; kept in the same closure-ish shape for easy diffing.
    """

    def __init__(self, body: str) -> None:
        self.body = body
        self.pos = 0

    def _peek(self) -> str:
        return self.body[self.pos] if self.pos < len(self.body) else ""

    def _advance(self) -> str:
        ch = self._peek()
        self.pos += 1
        return ch

    def _skip_ws(self) -> None:
        while self.pos < len(self.body) and self.body[self.pos] in " \t\n\r":
            self.pos += 1

    def _starts_with_escape(self) -> bool:
        return self.body.startswith("<escape>", self.pos)

    def _parse_value(self):
        self._skip_ws()
        if self._starts_with_escape():
            return self._parse_escaped()
        if self._peek() == "[":
            return self._parse_array()
        if self._peek() == "{":
            return self._parse_object()
        return self._parse_literal()

    def _parse_escaped(self) -> str:
        self.pos += len("<escape>")
        end = self.body.find("<escape>", self.pos)
        if end == -1:
            val = self.body[self.pos :]
            self.pos = len(self.body)
            return val
        val = self.body[self.pos : end]
        self.pos = end + len("<escape>")
        return val

    def _parse_array(self) -> list:
        self._advance()  # consume [
        items: list = []
        self._skip_ws()
        if self._peek() == "]":
            self._advance()
            return items
        items.append(self._parse_value())
        while self._peek() == ",":
            self._advance()
            items.append(self._parse_value())
        if self._peek() == "]":
            self._advance()
        return items

    def _parse_object(self) -> dict:
        self._advance()  # consume {
        obj: dict = {}
        self._skip_ws()
        if self._peek() == "}":
            self._advance()
            return obj
        self._parse_pair_into(obj)
        while self._peek() == ",":
            self._advance()
            self._parse_pair_into(obj)
        if self._peek() == "}":
            self._advance()
        return obj

    def _parse_pair_into(self, target: dict) -> None:
        self._skip_ws()
        key = ""
        while self.pos < len(self.body):
            ch = self._peek()
            if ch.isalnum() or ch == "_":
                key += self._advance()
            else:
                break
        self._skip_ws()
        if self._peek() == ":":
            self._advance()
        value = self._parse_value()
        # Drop null-valued keys — matches the TS contract so optional
        # params the model wrote as None/null don't reach execution.
        if key and value is not None:
            target[key] = value

    def _parse_literal(self):
        val = ""
        while self.pos < len(self.body):
            ch = self._peek()
            if ch in ",}]" or self._starts_with_escape():
                break
            val += self._advance()
        return cast_value(val)

    def parse(self) -> dict:
        result: dict = {}
        self._skip_ws()
        if self.pos < len(self.body):
            self._parse_pair_into(result)
            while self._peek() == ",":
                self._advance()
                self._parse_pair_into(result)
        return result


def parse_args_body(body: str) -> dict:
    """Parse a function-call args body into a dict. See _ArgsParser."""
    return _ArgsParser(body).parse()


def parse_tool_calls(text: str) -> list:
    """Extract tool calls from a generated string.

    Returns at most one call (the first `<start_function_call>` envelope)
    to match `parseToolCalls` in `src/inference.ts`. The model is trained
    to emit one call per turn; later envelopes are dropped.
    """
    match = TOOL_CALL_RE.search(text)
    if not match:
        return []
    name, body = match.group(1), match.group(2)
    return [{"name": name, "arguments": parse_args_body(body)}]
