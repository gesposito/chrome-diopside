"""Tests for the Python FunctionGemma output parser.

Pinning the parser so it doesn't silently drift from the TypeScript one
in `src/inference.ts::parseToolCalls`. Any divergence here causes the
Python-driven eval (`run_eval_inference` on Cerebrium + local via
`scripts/eval.ts`) to score predictions differently than the runtime
(infer/try/server). Many fixtures mirror the TS test cases in
`src/inference.test.ts` on purpose.
"""

from eval_inference import cast_value, parse_tool_calls


# ── cast_value — the type ladder ────────────────────────────────────────────


class TestCastValue:
    def test_integer_literal(self):
        assert cast_value("42") == 42
        assert cast_value("-17") == -17
        assert cast_value("0") == 0

    def test_float_literal(self):
        assert cast_value("3.14") == 3.14
        assert cast_value("-2.5") == -2.5

    def test_boolean_case_insensitive(self):
        # `cast_value` lowercases the literal, unlike TS (which is strict).
        # This is a tolerated asymmetry — document it so if you ever tighten
        # one side you remember to tighten the other.
        assert cast_value("true") is True
        assert cast_value("True") is True
        assert cast_value("TRUE") is True
        assert cast_value("false") is False

    def test_strips_surrounding_quotes(self):
        assert cast_value("'left'") == "left"
        assert cast_value('"right"') == "right"
        # Inner quotes preserved.
        assert cast_value("'a\"b'") == 'a"b'

    def test_unrecognised_falls_through_to_string(self):
        assert cast_value("middle") == "middle"
        assert cast_value("hello world") == "hello world"

    def test_whitespace_is_trimmed(self):
        assert cast_value("  42  ") == 42
        assert cast_value("\tleft\n") == "left"

    def test_empty_string(self):
        assert cast_value("") == ""


# ── parse_tool_calls — end-to-end parser ────────────────────────────────────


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

    def test_multiple_envelopes_both_extracted(self):
        # NOTE: unlike the TypeScript parser (which returns only the first
        # call), the Python regex uses `findall` and returns EVERY match.
        # This is a known asymmetry — the server/runtime only ever acts on
        # the first call regardless, so it doesn't affect accuracy. If we
        # later tighten the contract, update both sides together.
        raw = (
            "<start_function_call>call:Page.reload{}<end_function_call>"
            "<start_function_call>call:Page.bringToFront{}<end_function_call>"
        )
        result = parse_tool_calls(raw)
        assert [c["name"] for c in result] == ["Page.reload", "Page.bringToFront"]

    def test_escape_string_with_commas_and_braces(self):
        # The <escape> format is the only safe carrier for punctuation
        # that would otherwise be interpreted as argument syntax.
        raw = (
            "<start_function_call>call:Page.printToPDF"
            "{header:<escape>hello, {world}<escape>}<end_function_call>"
        )
        assert parse_tool_calls(raw) == [
            {"name": "Page.printToPDF", "arguments": {"header": "hello, {world}"}}
        ]

    def test_multiple_args_mixed_types(self):
        raw = (
            "<start_function_call>call:Input.dispatchMouseEvent"
            "{type:<escape>mousePressed<escape>,x:150,y:80,"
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

    def test_empty_args_body(self):
        raw = "<start_function_call>call:Page.reload{}<end_function_call>"
        assert parse_tool_calls(raw) == [{"name": "Page.reload", "arguments": {}}]


# ── Known asymmetries vs the TS parser (documented, not fixed) ──────────────


class TestKnownAsymmetriesVsTypeScriptParser:
    """
    These tests pin *current* Python-parser behaviour that diverges from
    `src/inference.ts::parseToolCalls`. They're intentionally red-flagged
    so anyone widening the parser to match the TS state machine knows
    which cases to consult.
    """

    def test_nested_array_not_supported(self):
        # TS parser: {points: [{x:1,y:2},{x:3,y:4}]} → structured array
        # Python parser (regex-based): ARG_RE is flat — it finds "points"
        # followed by "[{x:1" as a plain literal, then stops at the first
        # comma. The rest of the body is not re-entered. Current behaviour
        # is "bag the broken prefix"; tested so a future tightening here
        # gets caught.
        raw = (
            "<start_function_call>call:Input.batch"
            "{points:[{x:1,y:2},{x:3,y:4}]}<end_function_call>"
        )
        result = parse_tool_calls(raw)
        # Assert that SOMETHING comes out — the exact shape is an
        # implementation detail of the regex. The real assertion is that
        # nested structure is NOT faithfully reconstructed.
        assert len(result) == 1
        assert result[0]["name"] == "Input.batch"
        assert "points" in result[0]["arguments"]
        # The value is a string fragment, not a list — hence the asymmetry.
        assert not isinstance(result[0]["arguments"]["points"], list)

    def test_none_and_null_literals_are_kept_as_strings(self):
        # TS parser: `None` / `null` → Python None → dropped from the
        # output dict (so optional params never leak). Python regex
        # parser: doesn't recognise either keyword; they fall through
        # cast_value → returned as literal strings "None" / "null".
        # The TS side is the one that ships to production; the Python
        # eval would score these as mismatches on tools that legitimately
        # omit optional params.
        raw = "<start_function_call>call:X.y{a:None,b:null}<end_function_call>"
        result = parse_tool_calls(raw)
        assert result[0]["arguments"] == {"a": "None", "b": "null"}
