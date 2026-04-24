import { describe, test, expect } from "bun:test";
import { compressTools, hashTools, parseArgsBody, parseToolCalls } from "./inference.ts";

// ── compressTools ──────────────────────────────────────────────────────────

describe("compressTools", () => {
  test("keeps name and description; strips parameters block", () => {
    const tools = [
      {
        type: "function",
        function: {
          name: "Page.navigate",
          description: "Navigate to a URL",
          parameters: {
            type: "object",
            properties: { url: { type: "string" } },
            required: [],
          },
        },
      },
    ];
    const out = compressTools(tools);
    expect(out).toEqual([
      {
        type: "function",
        function: { name: "Page.navigate", description: "Navigate to a URL" },
      },
    ]);
    // Defensive: confirm parameters truly gone, not present with undefined value.
    expect("parameters" in (out[0] as any).function).toBe(false);
  });

  test("appends required params to description", () => {
    const tools = [
      {
        type: "function",
        function: {
          name: "Network.deleteCookies",
          description: "Delete cookies",
          parameters: { required: ["name"] },
        },
      },
    ];
    const out = compressTools(tools);
    expect((out[0] as any).function.description).toBe("Delete cookies Required: name.");
  });

  test("multiple required params joined by ', '", () => {
    const tools = [
      {
        type: "function",
        function: {
          name: "Page.navigate",
          description: "Go somewhere",
          parameters: { required: ["url", "referrerPolicy"] },
        },
      },
    ];
    const out = compressTools(tools);
    expect((out[0] as any).function.description).toBe(
      "Go somewhere Required: url, referrerPolicy.",
    );
  });

  test("empty required list leaves description untouched", () => {
    const tools = [
      {
        type: "function",
        function: {
          name: "Page.reload",
          description: "Reload the page",
          parameters: { required: [] },
        },
      },
    ];
    const out = compressTools(tools);
    expect((out[0] as any).function.description).toBe("Reload the page");
  });

  test("missing description → empty string", () => {
    const tools = [{ type: "function", function: { name: "X" } }];
    const out = compressTools(tools);
    expect((out[0] as any).function.description).toBe("");
  });

  test("missing parameters object → no Required: suffix", () => {
    const tools = [{ type: "function", function: { name: "X", description: "does X" } }];
    const out = compressTools(tools);
    expect((out[0] as any).function.description).toBe("does X");
  });

  test("preserves input order", () => {
    const tools = [
      { type: "function", function: { name: "A" } },
      { type: "function", function: { name: "B" } },
      { type: "function", function: { name: "C" } },
    ];
    const out = compressTools(tools);
    expect(out.map((t: any) => t.function.name)).toEqual(["A", "B", "C"]);
  });
});

// ── hashTools ──────────────────────────────────────────────────────────────

describe("hashTools", () => {
  const make = (names: string[]) => names.map((n) => ({ type: "function", function: { name: n } }));

  test("deterministic for the same input", () => {
    const h1 = hashTools(make(["A", "B", "C"]));
    const h2 = hashTools(make(["A", "B", "C"]));
    expect(h1).toBe(h2);
  });

  test("order-independent — same names in any order hash the same", () => {
    // Required for KV-cache correctness: reordering the catalog must not
    // invalidate the cached prefix.
    const h1 = hashTools(make(["A", "B", "C"]));
    const h2 = hashTools(make(["C", "A", "B"]));
    expect(h1).toBe(h2);
  });

  test("changes when a tool is added or removed", () => {
    const base = hashTools(make(["A", "B"]));
    const added = hashTools(make(["A", "B", "C"]));
    const removed = hashTools(make(["A"]));
    expect(base).not.toBe(added);
    expect(base).not.toBe(removed);
  });

  test("changes when a tool is renamed", () => {
    const a = hashTools(make(["Page.navigate"]));
    const b = hashTools(make(["Page.reload"]));
    expect(a).not.toBe(b);
  });

  test("encodes both the name set and the length", () => {
    // Two tools with the same name have a different hash from one.
    // (In practice tools.json never duplicates, but the length suffix
    // in the hash guards against a bug that would collapse duplicates.)
    const one = hashTools(make(["A"]));
    const two = hashTools(make(["A", "A"]));
    expect(one).not.toBe(two);
  });
});

// ── parseToolCalls (end-to-end) ────────────────────────────────────────────

describe("parseToolCalls", () => {
  test("canonical well-formed call", () => {
    const raw =
      "<start_function_call>call:Page.navigate{url:<escape>https://github.com<escape>}<end_function_call>";
    expect(parseToolCalls(raw)).toEqual([
      { name: "Page.navigate", arguments: { url: "https://github.com" } },
    ]);
  });

  test("returns [] when no tool-call envelope is present", () => {
    expect(parseToolCalls("")).toEqual([]);
    expect(parseToolCalls("I don't know")).toEqual([]);
    expect(parseToolCalls("call:Page.navigate{url:x}")).toEqual([]); // missing <start_function_call>
  });

  test("dotted tool names (Namespace.method)", () => {
    const raw =
      "<start_function_call>call:Input.dispatchMouseEvent{x:100,y:200}<end_function_call>";
    const result = parseToolCalls(raw);
    expect(result[0]!.name).toBe("Input.dispatchMouseEvent");
  });

  test("accepts truncated output missing <end_function_call>", () => {
    // FunctionGemma occasionally runs out of max_new_tokens mid-stream —
    // the trailing `}?$` branch in TOOL_CALL_RE lets us still extract the
    // partial call instead of throwing away the whole generation.
    const raw = "<start_function_call>call:Page.reload{ignoreCache:true}";
    expect(parseToolCalls(raw)).toEqual([
      { name: "Page.reload", arguments: { ignoreCache: true } },
    ]);
  });

  test("returns only the first call when multiple envelopes appear", () => {
    // The model is trained to emit one call per turn; if it emits two,
    // we take the first. This is an intentional product choice, not
    // accidental — the grounding layer also only acts on hit 0.
    const raw =
      "<start_function_call>call:Page.reload{}<end_function_call>" +
      "<start_function_call>call:Page.bringToFront{}<end_function_call>";
    const result = parseToolCalls(raw);
    expect(result).toHaveLength(1);
    expect(result[0]!.name).toBe("Page.reload");
  });
});

// ── parseArgsBody — literal types ──────────────────────────────────────────

describe("parseArgsBody / literals", () => {
  test("booleans", () => {
    expect(parseArgsBody("ignoreCache:true")).toEqual({ ignoreCache: true });
    expect(parseArgsBody("accept:false")).toEqual({ accept: false });
  });

  test("integers", () => {
    expect(parseArgsBody("x:42,y:-17")).toEqual({ x: 42, y: -17 });
  });

  test("floats require a digit after the decimal point", () => {
    expect(parseArgsBody("scale:1.5")).toEqual({ scale: 1.5 });
    expect(parseArgsBody("scale:-2.25")).toEqual({ scale: -2.25 });
    // Non-canonical forms fall through to string — documenting the
    // contract, not celebrating it.
    expect(parseArgsBody("scale:1.")).toEqual({ scale: "1." });
    expect(parseArgsBody("scale:.5")).toEqual({ scale: ".5" });
  });

  test("None and null both decode to null (and are then dropped)", () => {
    // The assistant is trained on Python-style None (`main.py` emits it);
    // the parser accepts either and then drops the key because the
    // pair-setter treats null as "omit." This keeps optional-param
    // hallucinations from entering downstream execution.
    expect(parseArgsBody("a:None,b:null")).toEqual({});
  });

  test("<escape>-wrapped strings", () => {
    expect(parseArgsBody("url:<escape>https://github.com<escape>")).toEqual({
      url: "https://github.com",
    });
  });

  test("<escape> string containing commas and braces", () => {
    // The escape format is the only safe way to carry punctuation that
    // would otherwise be interpreted as syntax.
    const body = "body:<escape>hello, {world}<escape>";
    expect(parseArgsBody(body)).toEqual({ body: "hello, {world}" });
  });

  test("bare-string literals fall through (quotes stripped)", () => {
    expect(parseArgsBody("button:'left'")).toEqual({ button: "left" });
    expect(parseArgsBody('button:"right"')).toEqual({ button: "right" });
    expect(parseArgsBody("button:middle")).toEqual({ button: "middle" });
  });

  test("unterminated <escape> consumes to end of body", () => {
    // Not ideal but documented: if the closing `<escape>` is missing,
    // the parser takes the rest of the body rather than bailing.
    const body = "url:<escape>https://x.com";
    expect(parseArgsBody(body)).toEqual({ url: "https://x.com" });
  });
});

// ── parseArgsBody — collections ────────────────────────────────────────────

describe("parseArgsBody / collections", () => {
  test("array of integers", () => {
    expect(parseArgsBody("ids:[1,2,3]")).toEqual({ ids: [1, 2, 3] });
  });

  test("empty array", () => {
    expect(parseArgsBody("ids:[]")).toEqual({ ids: [] });
  });

  test("array of objects", () => {
    expect(parseArgsBody("points:[{x:1,y:2},{x:3,y:4}]")).toEqual({
      points: [
        { x: 1, y: 2 },
        { x: 3, y: 4 },
      ],
    });
  });

  test("array of escape-wrapped strings", () => {
    expect(parseArgsBody("files:[<escape>/a.txt<escape>,<escape>/b.txt<escape>]")).toEqual({
      files: ["/a.txt", "/b.txt"],
    });
  });

  test("nested object", () => {
    expect(parseArgsBody("viewport:{width:1280,height:720}")).toEqual({
      viewport: { width: 1280, height: 720 },
    });
  });

  test("empty object", () => {
    expect(parseArgsBody("meta:{}")).toEqual({ meta: {} });
  });

  test("multiple top-level pairs", () => {
    expect(parseArgsBody("x:1,y:2,z:3")).toEqual({ x: 1, y: 2, z: 3 });
  });

  test("mixed types in one call", () => {
    const body =
      "type:<escape>mousePressed<escape>,x:100,y:200,button:<escape>left<escape>,clickCount:1";
    expect(parseArgsBody(body)).toEqual({
      type: "mousePressed",
      x: 100,
      y: 200,
      button: "left",
      clickCount: 1,
    });
  });

  test("empty body returns an empty object", () => {
    expect(parseArgsBody("")).toEqual({});
    expect(parseArgsBody("   ")).toEqual({});
  });

  test("real Input.dispatchMouseEvent payload round-trips", () => {
    const raw =
      "<start_function_call>call:Input.dispatchMouseEvent{" +
      "type:<escape>mousePressed<escape>,x:150,y:80,button:<escape>left<escape>,clickCount:1" +
      "}<end_function_call>";
    expect(parseToolCalls(raw)).toEqual([
      {
        name: "Input.dispatchMouseEvent",
        arguments: {
          type: "mousePressed",
          x: 150,
          y: 80,
          button: "left",
          clickCount: 1,
        },
      },
    ]);
  });

  test("Network.setCookies with nested array + object", () => {
    const raw =
      "<start_function_call>call:Network.setCookies{cookies:[" +
      "{name:<escape>sid<escape>,value:<escape>abc<escape>,domain:<escape>example.com<escape>}" +
      "]}<end_function_call>";
    expect(parseToolCalls(raw)).toEqual([
      {
        name: "Network.setCookies",
        arguments: {
          cookies: [{ name: "sid", value: "abc", domain: "example.com" }],
        },
      },
    ]);
  });
});
