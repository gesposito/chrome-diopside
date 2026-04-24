"""Tests for `cdp_utils.py`.

Covers the shared helpers used by both `main.py` (Cerebrium) and
`scripts/eval_inference.py` (local eval CLI):

  - FunctionGemma output parser (cast_value, parse_args_body,
    parse_tool_calls) — pinned to match `parseToolCalls` /
    `parseArgsBody` in `src/inference.ts` so remote and local eval
    score predictions the same way the runtime executes them.
  - Training-data prep (compress_tools, balance_examples).

Many parser fixtures mirror `src/inference.test.ts` deliberately.
"""

from cdp_utils import (
    balance_examples,
    cast_value,
    compress_tools,
    parse_args_body,
    parse_tool_calls,
)

# ── cast_value — the type ladder (matches TS parseLiteral) ──────────────────


class TestCastValue:
    def test_integer_literal(self):
        assert cast_value("42") == 42
        assert cast_value("-17") == -17
        assert cast_value("0") == 0

    def test_float_literal(self):
        assert cast_value("3.14") == 3.14
        assert cast_value("-2.5") == -2.5

    def test_booleans_strict_case(self):
        # TS parseLiteral uses strict string compare. Parity means only
        # "true"/"false" cast to bool; other casings fall through.
        assert cast_value("true") is True
        assert cast_value("false") is False
        assert cast_value("True") == "True"
        assert cast_value("FALSE") == "FALSE"

    def test_none_and_null_decode_to_none(self):
        # "None" (Python-style, which main.py emits) and "null"
        # (JS-style, which also appears in raw outputs) both map to None.
        # Downstream, null-valued pair-keys are dropped so optional
        # params don't reach execution with an explicit None.
        assert cast_value("None") is None
        assert cast_value("null") is None

    def test_strips_surrounding_quotes(self):
        assert cast_value("'left'") == "left"
        assert cast_value('"right"') == "right"
        # Inner quotes preserved; only outermost pair trimmed.
        assert cast_value("'a\"b'") == 'a"b'

    def test_unrecognised_falls_through_to_string(self):
        assert cast_value("middle") == "middle"
        assert cast_value("hello world") == "hello world"

    def test_whitespace_is_trimmed(self):
        assert cast_value("  42  ") == 42
        assert cast_value("\tleft\n") == "left"

    def test_empty_string(self):
        assert cast_value("") == ""


# ── parse_tool_calls — top-level envelope ───────────────────────────────────


class TestParseToolCalls:
    def test_canonical_call_with_escape_string(self):
        raw = (
            "<start_function_call>call:Page.navigate"
            "{url:<escape>https://github.com<escape>}"
            "<end_function_call>"
        )
        assert parse_tool_calls(raw) == [
            {"name": "Page.navigate", "arguments": {"url": "https://github.com"}}
        ]

    def test_empty_input_returns_empty_list(self):
        assert parse_tool_calls("") == []
        assert parse_tool_calls("no match anywhere") == []
        # Missing <start_function_call> sentinel → no match.
        assert parse_tool_calls("call:Page.navigate{url:x}") == []

    def test_dotted_tool_name(self):
        raw = (
            "<start_function_call>call:Input.dispatchMouseEvent"
            "{x:100,y:200}<end_function_call>"
        )
        result = parse_tool_calls(raw)
        assert len(result) == 1
        assert result[0]["name"] == "Input.dispatchMouseEvent"

    def test_truncated_output_without_end_marker(self):
        # FunctionGemma sometimes hits max_new_tokens mid-stream. The
        # `\}?$` alternation in TOOL_CALL_RE keeps the partial call.
        raw = "<start_function_call>call:Page.reload{ignoreCache:true}"
        assert parse_tool_calls(raw) == [
            {"name": "Page.reload", "arguments": {"ignoreCache": True}}
        ]

    def test_returns_only_first_envelope_when_multiple_present(self):
        # Parity with src/inference.ts::parseToolCalls — the runtime
        # only ever acts on hit 0 of the list, so dropping the rest
        # keeps Python eval scoring aligned. Model is trained to emit
        # one call per turn; extras are artefacts.
        raw = (
            "<start_function_call>call:Page.reload{}<end_function_call>"
            "<start_function_call>call:Page.bringToFront{}<end_function_call>"
        )
        result = parse_tool_calls(raw)
        assert len(result) == 1
        assert result[0]["name"] == "Page.reload"

    def test_empty_args_body(self):
        raw = "<start_function_call>call:Page.reload{}<end_function_call>"
        assert parse_tool_calls(raw) == [{"name": "Page.reload", "arguments": {}}]


# ── parse_args_body — nested structures (the TS parity win) ─────────────────


class TestParseArgsBody:
    def test_booleans(self):
        assert parse_args_body("ignoreCache:true") == {"ignoreCache": True}
        assert parse_args_body("accept:false") == {"accept": False}

    def test_integers(self):
        assert parse_args_body("x:42,y:-17") == {"x": 42, "y": -17}

    def test_floats(self):
        assert parse_args_body("scale:1.5") == {"scale": 1.5}
        assert parse_args_body("scale:-2.25") == {"scale": -2.25}
        # Non-canonical forms fall through to string — matches TS.
        assert parse_args_body("scale:1.") == {"scale": "1."}
        assert parse_args_body("scale:.5") == {"scale": ".5"}

    def test_none_and_null_drop_the_key(self):
        # Matches TS: null-valued pairs are not added to the output dict.
        # Without this, "omit the optional param" becomes "set it to None"
        # downstream, which breaks execution on tools that reject the key.
        assert parse_args_body("a:None,b:null") == {}
        # Mixed: null-valued keys drop, others stay.
        assert parse_args_body("a:1,b:null,c:<escape>x<escape>") == {"a": 1, "c": "x"}

    def test_escape_string_with_commas_and_braces(self):
        # Only safe carrier for punctuation that would otherwise be
        # interpreted as argument syntax.
        assert parse_args_body("body:<escape>hello, {world}<escape>") == {
            "body": "hello, {world}"
        }

    def test_escape_wrapped_strings(self):
        assert parse_args_body("url:<escape>https://github.com<escape>") == {
            "url": "https://github.com"
        }

    def test_bare_string_literals_with_quote_strip(self):
        assert parse_args_body("button:'left'") == {"button": "left"}
        assert parse_args_body('button:"right"') == {"button": "right"}
        assert parse_args_body("button:middle") == {"button": "middle"}

    def test_unterminated_escape_consumes_to_end(self):
        # Documented degraded path — mirror TS behaviour.
        assert parse_args_body("url:<escape>https://x.com") == {"url": "https://x.com"}

    def test_array_of_integers(self):
        assert parse_args_body("ids:[1,2,3]") == {"ids": [1, 2, 3]}

    def test_empty_array(self):
        assert parse_args_body("ids:[]") == {"ids": []}

    def test_array_of_objects(self):
        # The nested-args case that broke the old regex parser. Each
        # {x,y} pair must reconstruct as its own dict inside the list.
        assert parse_args_body("points:[{x:1,y:2},{x:3,y:4}]") == {
            "points": [{"x": 1, "y": 2}, {"x": 3, "y": 4}]
        }

    def test_array_of_escape_strings(self):
        assert parse_args_body(
            "files:[<escape>/a.txt<escape>,<escape>/b.txt<escape>]"
        ) == {"files": ["/a.txt", "/b.txt"]}

    def test_nested_object(self):
        assert parse_args_body("viewport:{width:1280,height:720}") == {
            "viewport": {"width": 1280, "height": 720}
        }

    def test_empty_object(self):
        assert parse_args_body("meta:{}") == {"meta": {}}

    def test_multiple_top_level_pairs(self):
        assert parse_args_body("x:1,y:2,z:3") == {"x": 1, "y": 2, "z": 3}

    def test_mixed_types_in_one_body(self):
        body = (
            "type:<escape>mousePressed<escape>,x:100,y:200,"
            "button:<escape>left<escape>,clickCount:1"
        )
        assert parse_args_body(body) == {
            "type": "mousePressed",
            "x": 100,
            "y": 200,
            "button": "left",
            "clickCount": 1,
        }

    def test_empty_body(self):
        assert parse_args_body("") == {}
        assert parse_args_body("   ") == {}


# ── parse_tool_calls × parseArgsBody round-trip (realistic payloads) ────────


class TestRealisticPayloads:
    def test_input_dispatch_mouse_event(self):
        raw = (
            "<start_function_call>call:Input.dispatchMouseEvent{"
            "type:<escape>mousePressed<escape>,x:150,y:80,"
            "button:<escape>left<escape>,clickCount:1}"
            "<end_function_call>"
        )
        assert parse_tool_calls(raw) == [
            {
                "name": "Input.dispatchMouseEvent",
                "arguments": {
                    "type": "mousePressed",
                    "x": 150,
                    "y": 80,
                    "button": "left",
                    "clickCount": 1,
                },
            }
        ]

    def test_network_set_cookies_nested(self):
        # The payload shape that exposed the old parser's nested-args bug.
        raw = (
            "<start_function_call>call:Network.setCookies{cookies:["
            "{name:<escape>sid<escape>,value:<escape>abc<escape>,"
            "domain:<escape>example.com<escape>}"
            "]}<end_function_call>"
        )
        assert parse_tool_calls(raw) == [
            {
                "name": "Network.setCookies",
                "arguments": {
                    "cookies": [
                        {"name": "sid", "value": "abc", "domain": "example.com"}
                    ]
                },
            }
        ]


# ── compress_tools — parity with src/inference.ts::compressTools ───────────


class TestCompressTools:
    """Fixtures mirror `src/inference.test.ts` for the TS compressTools
    tests, one-to-one. If either side changes semantics, both test suites
    must be updated together.
    """

    def test_keeps_name_and_description_strips_parameters(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "Page.navigate",
                    "description": "Navigate to a URL",
                    "parameters": {
                        "type": "object",
                        "properties": {"url": {"type": "string"}},
                        "required": [],
                    },
                },
            }
        ]
        out = compress_tools(tools)
        assert out == [
            {
                "type": "function",
                "function": {
                    "name": "Page.navigate",
                    "description": "Navigate to a URL",
                },
            }
        ]
        # Defensive: parameters block truly gone, not present with None value.
        assert "parameters" not in out[0]["function"]

    def test_appends_single_required_param(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "Network.deleteCookies",
                    "description": "Delete cookies",
                    "parameters": {"required": ["name"]},
                },
            }
        ]
        out = compress_tools(tools)
        assert out[0]["function"]["description"] == "Delete cookies Required: name."

    def test_multiple_required_params_joined_with_comma(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "Page.navigate",
                    "description": "Go somewhere",
                    "parameters": {"required": ["url", "referrerPolicy"]},
                },
            }
        ]
        out = compress_tools(tools)
        assert (
            out[0]["function"]["description"]
            == "Go somewhere Required: url, referrerPolicy."
        )

    def test_empty_required_list_leaves_description_untouched(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "Page.reload",
                    "description": "Reload the page",
                    "parameters": {"required": []},
                },
            }
        ]
        out = compress_tools(tools)
        assert out[0]["function"]["description"] == "Reload the page"

    def test_missing_description_becomes_empty_string(self):
        tools = [{"type": "function", "function": {"name": "X"}}]
        out = compress_tools(tools)
        assert out[0]["function"]["description"] == ""

    def test_missing_parameters_no_required_suffix(self):
        tools = [
            {"type": "function", "function": {"name": "X", "description": "does X"}}
        ]
        out = compress_tools(tools)
        assert out[0]["function"]["description"] == "does X"

    def test_preserves_input_order(self):
        tools = [
            {"type": "function", "function": {"name": "A"}},
            {"type": "function", "function": {"name": "B"}},
            {"type": "function", "function": {"name": "C"}},
        ]
        assert [t["function"]["name"] for t in compress_tools(tools)] == ["A", "B", "C"]


# ── balance_examples ───────────────────────────────────────────────────────


def _example(tool_name: str | None) -> dict:
    """Build a minimal training example where the first assistant message
    uses `tool_name`. Passing None produces a tool-less example (buckets
    under 'unknown')."""
    assistant: dict = {"role": "assistant"}
    if tool_name is not None:
        assistant["tool_calls"] = [
            {"type": "function", "function": {"name": tool_name, "arguments": {}}}
        ]
    return {
        "messages": [
            {"role": "user", "content": f"use {tool_name or 'nothing'}"},
            assistant,
        ]
    }


class TestBalanceExamples:
    def test_non_positive_cap_returns_input_unchanged(self):
        examples = [_example("A"), _example("B"), _example("A")]
        assert balance_examples(examples, 0, seed=1) is examples
        assert balance_examples(examples, -5, seed=1) is examples

    def test_under_cap_tools_preserved_entirely(self):
        # Cap is 10; each tool has ≤ 3 examples → nothing trimmed.
        examples = [_example("A")] * 3 + [_example("B")] * 2
        out = balance_examples(examples, 10, seed=1)
        assert len(out) == 5

    def test_over_cap_tools_truncated_to_max_per_tool(self):
        # 10 of A, 2 of B; cap at 3. Expect 3 + 2 = 5 total, with exactly
        # 3 A-examples kept.
        examples = [_example("A")] * 10 + [_example("B")] * 2
        out = balance_examples(examples, 3, seed=42)
        names = [ex["messages"][-1]["tool_calls"][0]["function"]["name"] for ex in out]
        assert names.count("A") == 3
        assert names.count("B") == 2

    def test_same_seed_is_deterministic(self):
        # Regression guard: two balance_examples calls with the same seed
        # must produce identical subsets. Without this the training split
        # is non-reproducible and eval-time regressions become untrackable.
        examples = [_example("A") for _ in range(20)]
        for i, ex in enumerate(examples):
            ex["messages"][0]["content"] = f"msg {i}"  # make them distinguishable
        a = balance_examples(examples, 5, seed=7)
        b = balance_examples(
            list(examples), 5, seed=7
        )  # fresh list to avoid shuffle side-effect
        a_texts = [ex["messages"][0]["content"] for ex in a]
        b_texts = [ex["messages"][0]["content"] for ex in b]
        assert a_texts == b_texts

    def test_examples_without_tool_calls_bucket_under_unknown(self):
        # Safety: a malformed or tool-less example must not crash the
        # balancer. It goes into the "unknown" bucket and gets capped
        # alongside everything else.
        examples = [_example(None)] * 4 + [_example("A")] * 2
        out = balance_examples(examples, 2, seed=1)
        # 2 unknown + 2 A = 4 total.
        assert len(out) == 4

    def test_shuffle_actually_samples_different_subsets_across_seeds(self):
        # Without this we couldn't tell if the seed plumbing is wired up.
        examples = [_example("A") for _ in range(20)]
        for i, ex in enumerate(examples):
            ex["messages"][0]["content"] = f"msg {i}"
        out_a = balance_examples(list(examples), 5, seed=1)
        out_b = balance_examples(list(examples), 5, seed=2)
        texts_a = [ex["messages"][0]["content"] for ex in out_a]
        texts_b = [ex["messages"][0]["content"] for ex in out_b]
        # With 20 inputs and a cap of 5, two different seeds almost
        # certainly pick different subsets. Tight bound: 20-choose-5 is
        # 15504, so collision probability is tiny.
        assert texts_a != texts_b
