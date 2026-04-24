import { describe, test, expect } from "bun:test";
import Anthropic from "@anthropic-ai/sdk";
import {
  USER_FACING_TOOLS,
  buildPrompt,
  pMap,
  retryDelayMs,
  typeMatches,
  validateAgainstSchema,
  validateExample,
  type GeneratedExample,
  type ToolConfig,
} from "./generate-dataset.ts";

// ── Fixtures ───────────────────────────────────────────────────────────────

/**
 * Minimal schema shape `validateExample` expects. Mirrors the real
 * `dataset/formatted/tools.json` entries (function-calling format with
 * nested `.function.parameters`) but kept inline so tests don't depend on
 * the live catalog.
 */
function schema(name: string, properties: Record<string, unknown>, required: string[] = []): any {
  return {
    function: { name, parameters: { properties, required } },
  };
}

function example(user: string, args: Record<string, unknown>): GeneratedExample {
  return { user, arguments: args };
}

// ── typeMatches ────────────────────────────────────────────────────────────

describe("typeMatches", () => {
  test("string matches string literals", () => {
    expect(typeMatches("string", "hello")).toBe(true);
    expect(typeMatches("string", "")).toBe(true);
    expect(typeMatches("string", 42)).toBe(false);
  });

  test("number accepts floats and integers; rejects strings", () => {
    expect(typeMatches("number", 3.14)).toBe(true);
    expect(typeMatches("number", 42)).toBe(true);
    expect(typeMatches("number", "42")).toBe(false);
  });

  test("integer rejects floats", () => {
    expect(typeMatches("integer", 42)).toBe(true);
    expect(typeMatches("integer", 3.14)).toBe(false);
    expect(typeMatches("integer", "42")).toBe(false);
  });

  test("boolean", () => {
    expect(typeMatches("boolean", true)).toBe(true);
    expect(typeMatches("boolean", false)).toBe(true);
    expect(typeMatches("boolean", "true")).toBe(false);
    expect(typeMatches("boolean", 1)).toBe(false);
  });

  test("array rejects objects and scalars", () => {
    expect(typeMatches("array", [])).toBe(true);
    expect(typeMatches("array", [1, 2])).toBe(true);
    expect(typeMatches("array", {})).toBe(false);
    expect(typeMatches("array", "a")).toBe(false);
  });

  test("object rejects arrays and scalars", () => {
    expect(typeMatches("object", {})).toBe(true);
    expect(typeMatches("object", { a: 1 })).toBe(true);
    expect(typeMatches("object", [])).toBe(false);
    expect(typeMatches("object", "hi")).toBe(false);
  });

  test("null and undefined never match", () => {
    // Treating null/undefined as "no value" is what lets optional params
    // pass through validateExample untouched — don't regress this.
    for (const t of ["string", "number", "integer", "boolean", "array", "object"]) {
      expect(typeMatches(t, null)).toBe(false);
      expect(typeMatches(t, undefined)).toBe(false);
    }
  });

  test("unknown type name is permissive", () => {
    expect(typeMatches("whatever", 123)).toBe(true);
  });
});

// ── validateAgainstSchema ──────────────────────────────────────────────────

describe("validateAgainstSchema", () => {
  test("primitive type mismatch surfaces path", () => {
    const errs = validateAgainstSchema("url", 42, { type: "string" });
    expect(errs).toHaveLength(1);
    expect(errs[0]).toMatch(/Type mismatch at "url"/);
    expect(errs[0]).toMatch(/expected string, got number/);
  });

  test("null / undefined pass unchecked (optional-param semantics)", () => {
    expect(validateAgainstSchema("x", null, { type: "string" })).toEqual([]);
    expect(validateAgainstSchema("x", undefined, { type: "string" })).toEqual([]);
  });

  test("enum rejects unlisted value", () => {
    const propSchema = { type: "string", enum: ["left", "right", "middle"] };
    const errs = validateAgainstSchema("button", "pinky", propSchema);
    expect(errs).toHaveLength(1);
    expect(errs[0]).toMatch(/Invalid enum value at "button"/);
  });

  test("enum accepts listed value", () => {
    const propSchema = { type: "string", enum: ["left", "right"] };
    expect(validateAgainstSchema("button", "left", propSchema)).toEqual([]);
  });

  test("nested object recurses into properties", () => {
    const propSchema = {
      type: "object",
      properties: {
        width: { type: "integer" },
        height: { type: "integer" },
      },
    };
    const errs = validateAgainstSchema("viewport", { width: 1280, height: "tall" }, propSchema);
    expect(errs).toHaveLength(1);
    expect(errs[0]).toMatch(/Type mismatch at "viewport\.height"/);
  });

  test("array items are validated", () => {
    const propSchema = { type: "array", items: { type: "string" } };
    const errs = validateAgainstSchema("tags", ["a", 42, "b"], propSchema);
    expect(errs).toHaveLength(1);
    expect(errs[0]).toMatch(/Type mismatch at "tags\[1\]"/);
  });

  test("object property without a schema entry is silently ignored", () => {
    // validateAgainstSchema is internal; the top-level unknown-param check
    // lives in validateExample. Here we just confirm no false positive.
    const propSchema = { type: "object", properties: { a: { type: "string" } } };
    expect(validateAgainstSchema("x", { a: "ok", extra: 99 }, propSchema)).toEqual([]);
  });
});

// ── validateExample ────────────────────────────────────────────────────────

describe("validateExample", () => {
  const navigate = schema(
    "Page.navigate",
    {
      url: { type: "string" },
      referrerPolicy: {
        type: "string",
        enum: ["noReferrer", "origin", "strictOrigin"],
      },
    },
    ["url"],
  );

  test("happy path: required + valid optional", () => {
    const ex = example("go to github", { url: "https://github.com", referrerPolicy: "origin" });
    expect(validateExample("Page.navigate", ex, navigate)).toEqual([]);
  });

  test("happy path: required only, optional omitted", () => {
    const ex = example("go to github", { url: "https://github.com" });
    expect(validateExample("Page.navigate", ex, navigate)).toEqual([]);
  });

  test("missing required param flagged", () => {
    const ex = example("go somewhere", {});
    const errs = validateExample("Page.navigate", ex, navigate);
    expect(errs).toContainEqual(expect.stringMatching(/Missing required param "url"/));
  });

  test("unknown param rejected", () => {
    const ex = example("go to github", { url: "https://github.com", gibberish: 1 });
    const errs = validateExample("Page.navigate", ex, navigate);
    expect(errs).toContainEqual(expect.stringMatching(/Unknown param "gibberish"/));
  });

  test("runtime param rejected (nodeId/frameId/etc. must never reach training)", () => {
    // This is the hardest-hitting regression: if Claude returns a nodeId
    // and we ship it, the fine-tune learns to emit fake nodeIds at inference
    // time. Every runtime param in the blocklist must fail the check.
    const runtimeParams = [
      "frameId",
      "sessionId",
      "executionContextId",
      "nodeId",
      "backendNodeId",
      "objectId",
      "browserContextId",
      "targetId",
      "contextId",
    ];
    for (const p of runtimeParams) {
      const ex = example("click", { url: "https://x.com", [p]: "abc" });
      const errs = validateExample("Page.navigate", ex, navigate);
      expect(errs).toContainEqual(expect.stringMatching(new RegExp(`Runtime param "${p}"`)));
    }
  });

  test("type mismatch surfaces", () => {
    const ex = example("go somewhere", { url: 123 });
    const errs = validateExample("Page.navigate", ex, navigate);
    expect(errs).toContainEqual(expect.stringMatching(/Type mismatch at "url"/));
  });

  test("enum mismatch surfaces", () => {
    const ex = example("go somewhere", { url: "https://x.com", referrerPolicy: "whatever" });
    const errs = validateExample("Page.navigate", ex, navigate);
    expect(errs).toContainEqual(expect.stringMatching(/Invalid enum value at "referrerPolicy"/));
  });

  test("null arguments short-circuits to a single error", () => {
    const errs = validateExample("Page.navigate", { user: "x", arguments: null as any }, navigate);
    expect(errs).toEqual(["Arguments is null/undefined"]);
  });

  test("undefined arguments short-circuits to a single error", () => {
    const errs = validateExample(
      "Page.navigate",
      { user: "x", arguments: undefined as any },
      navigate,
    );
    expect(errs).toEqual(["Arguments is null/undefined"]);
  });

  test("multiple errors reported at once (not short-circuited)", () => {
    const ex = example("x", { url: 1, bogus: "a", nodeId: 5 });
    const errs = validateExample("Page.navigate", ex, navigate);
    // bogus → unknown; nodeId → runtime; url → type; no url → missing
    // (url key exists but is wrong type, so missing-required is satisfied
    // — we only flag the type mismatch in that case.)
    expect(errs.length).toBeGreaterThanOrEqual(3);
  });
});

// ── buildPrompt ────────────────────────────────────────────────────────────

describe("buildPrompt", () => {
  const fakeSchema = schema("Test.do", {
    mode: { type: "string", enum: ["a", "b", "c"] },
    count: { type: "integer" },
  });
  const fakeConfig: ToolConfig = {
    description: "A test tool",
    examples: ["do a thing", "do another thing"],
    paramHints: "mode=a|b|c, count is an integer",
  };

  test("includes tool name, description, and examples", () => {
    const out = buildPrompt("Test.do", fakeSchema, fakeConfig, 10);
    expect(out).toContain("Tool: Test.do");
    expect(out).toContain("A test tool");
    expect(out).toContain("do a thing");
    expect(out).toContain("do another thing");
  });

  test("parameter list renders types and enums inline", () => {
    const out = buildPrompt("Test.do", fakeSchema, fakeConfig, 10);
    expect(out).toContain("mode: string (a|b|c)");
    expect(out).toContain("count: integer");
  });

  test("shows paramHints verbatim", () => {
    const out = buildPrompt("Test.do", fakeSchema, fakeConfig, 10);
    expect(out).toContain("mode=a|b|c, count is an integer");
  });

  test("constraint block appears only when config.constraint is set", () => {
    const noConstraint = buildPrompt("Test.do", fakeSchema, fakeConfig, 10);
    expect(noConstraint).not.toContain("IMPORTANT CONSTRAINT");

    const withConstraint: ToolConfig = { ...fakeConfig, constraint: "Never pass mode=d." };
    const hit = buildPrompt("Test.do", fakeSchema, withConstraint, 10);
    expect(hit).toContain("IMPORTANT CONSTRAINT");
    expect(hit).toContain("Never pass mode=d.");
  });

  test("runtime-param exclusion guidance is present (anti-leakage)", () => {
    // If this line ever drops out of the template, Claude starts leaking
    // nodeId/frameId/sessionId into args and the validator has to do all the
    // heavy lifting. Keep the guidance as a belt *and* suspenders.
    const out = buildPrompt("Test.do", fakeSchema, fakeConfig, 10);
    expect(out).toMatch(/Do NOT include runtime IDs/);
    expect(out).toMatch(/frameId.*sessionId.*nodeId.*objectId.*executionContextId/);
  });

  test("requests exactly N objects to match --per-tool", () => {
    const out = buildPrompt("Test.do", fakeSchema, fakeConfig, 37);
    expect(out).toContain("exactly 37 diverse user messages");
    expect(out).toContain("exactly 37 objects");
  });

  test("empty params renders '(none)' instead of a blank block", () => {
    const emptySchema = schema("Page.bringToFront", {});
    const out = buildPrompt("Page.bringToFront", emptySchema, fakeConfig, 5);
    expect(out).toContain("(none)");
  });

  test("ends with 'Output ONLY the JSON array' instruction", () => {
    // Regression guard: the extractor downstream matches a bare JSON array;
    // adding prose around it makes parsing fragile.
    const out = buildPrompt("Test.do", fakeSchema, fakeConfig, 5);
    expect(out.trim().endsWith("Output ONLY the JSON array, no other text.")).toBe(true);
  });
});

// ── buildPrompt × real USER_FACING_TOOLS ───────────────────────────────────

describe("USER_FACING_TOOLS prompts", () => {
  // Minimal schema that matches any tool — we're only testing that the
  // prompt template correctly reflects each tool's config fields.
  const anySchema: any = {
    function: { name: "any", parameters: { properties: {}, required: [] } },
  };

  test("every configured tool's description, examples, and paramHints land in its prompt", () => {
    for (const [toolName, config] of Object.entries(USER_FACING_TOOLS)) {
      const out = buildPrompt(toolName, anySchema, config, 10);
      expect(out, `${toolName} description`).toContain(config.description);
      expect(out, `${toolName} paramHints`).toContain(config.paramHints);
      for (const ex of config.examples) {
        expect(out, `${toolName} example: ${ex}`).toContain(ex);
      }
    }
  });

  test("every tool with a `constraint` renders it in the IMPORTANT block", () => {
    // The single highest-leverage regression test in this file. If someone
    // edits the prompt template and drops the constraint block, every
    // disambiguator silently vanishes and the next dataset regen produces
    // mislabelled examples (Page.printToPDF for "print my name", etc.).
    for (const [toolName, config] of Object.entries(USER_FACING_TOOLS)) {
      if (!config.constraint) continue;
      const out = buildPrompt(toolName, anySchema, config, 10);
      expect(out, `${toolName} constraint header`).toContain("IMPORTANT CONSTRAINT");
      expect(out, `${toolName} constraint body`).toContain(config.constraint);
    }
  });

  test("tools that need disambiguation actually have a constraint set", () => {
    // Belt-and-suspenders: these tools are known to be confusable with
    // neighbours and MUST ship a constraint. If someone removes one, this
    // catches it before regen.
    const mustHaveConstraint = [
      "Page.printToPDF", // vs Emulation.setEmulatedMedia; "print X" as typing verb
      "Page.handleJavaScriptDialog", // vs Input.dispatchKeyEvent on Enter/Escape
      "Input.dispatchMouseEvent", // vs DOM.scrollIntoViewIfNeeded for scroll
      "Input.dispatchKeyEvent", // vs Page.handleJavaScriptDialog / Input.insertText
      "Input.insertText", // vs Input.dispatchKeyEvent for bare words
    ];
    for (const name of mustHaveConstraint) {
      const config = USER_FACING_TOOLS[name];
      expect(config, `${name} must be configured`).toBeDefined();
      expect(config!.constraint, `${name} must carry a constraint`).toBeDefined();
      expect(config!.constraint!.length).toBeGreaterThan(0);
    }
  });
});

// ── retryDelayMs ───────────────────────────────────────────────────────────

describe("retryDelayMs", () => {
  // The SDK's APIError constructor calls `headers.get(...)` to extract the
  // request-id, which assumes a Web `Headers` instance. Our prod code
  // supports both plain-object and Headers-instance headers via
  // `headers?.[key] ?? headers?.get?.(key)`, so we fake the error with
  // Object.create to skip the SDK constructor and test both shapes.
  function fakeApiError(
    status: number,
    headers?: Record<string, string> | Headers,
  ): Anthropic.APIError {
    const err = Object.create(Anthropic.APIError.prototype) as Anthropic.APIError;
    (err as any).status = status;
    (err as any).headers = headers;
    return err;
  }

  test("non-APIError falls back to exponential backoff", () => {
    expect(retryDelayMs(new Error("network"), 1)).toBe(60_000);
    expect(retryDelayMs(new Error("network"), 2)).toBe(120_000);
    expect(retryDelayMs(new Error("network"), 3)).toBe(240_000);
  });

  test("caps at 5 minutes", () => {
    expect(retryDelayMs(new Error("x"), 10)).toBe(5 * 60_000);
    expect(retryDelayMs(new Error("x"), 50)).toBe(5 * 60_000);
  });

  test("APIError with plain-object retry-after honored + 1s buffer", () => {
    const err = fakeApiError(429, { "retry-after": "12" });
    expect(retryDelayMs(err, 1)).toBe(13_000);
  });

  test("APIError with Headers-instance retry-after honored + 1s buffer", () => {
    // The SDK returns a real Headers instance at runtime; this is the
    // production path. Bracket access on Headers returns undefined, so
    // this exercises the `.get()` fallback in the prod code.
    const err = fakeApiError(429, new Headers({ "retry-after": "7" }));
    expect(retryDelayMs(err, 1)).toBe(8_000);
  });

  test("APIError without headers falls back to exponential", () => {
    const err = fakeApiError(429);
    expect(retryDelayMs(err, 1)).toBe(60_000);
    expect(retryDelayMs(err, 2)).toBe(120_000);
  });

  test("APIError with invalid retry-after falls back to exponential", () => {
    const err = fakeApiError(429, { "retry-after": "not-a-number" });
    expect(retryDelayMs(err, 2)).toBe(120_000);
  });

  test("APIError with zero retry-after falls back to exponential", () => {
    // Guarding against a buggy server that responds "retry-after: 0" and
    // triggers a hot-loop.
    const err = fakeApiError(429, { "retry-after": "0" });
    expect(retryDelayMs(err, 1)).toBe(60_000);
  });
});

// ── pMap ───────────────────────────────────────────────────────────────────

describe("pMap", () => {
  test("preserves input-to-output order regardless of completion order", async () => {
    // Stagger delays so completion order != input order; assert order is
    // still by index.
    const delays = [50, 10, 30, 0, 20];
    const out = await pMap(delays, 5, async (d, i) => {
      await Bun.sleep(d);
      return i;
    });
    expect(out).toEqual([0, 1, 2, 3, 4]);
  });

  test("concurrency=1 is strictly sequential", async () => {
    const running: number[] = [];
    let maxInFlight = 0;
    await pMap([1, 2, 3, 4], 1, async (x) => {
      running.push(x);
      maxInFlight = Math.max(maxInFlight, running.length);
      await Bun.sleep(5);
      running.pop();
      return x;
    });
    expect(maxInFlight).toBe(1);
  });

  test("concurrency limit is honored even with many items", async () => {
    let inFlight = 0;
    let peak = 0;
    await pMap(
      Array.from({ length: 12 }, (_, i) => i),
      3,
      async (x) => {
        inFlight++;
        peak = Math.max(peak, inFlight);
        await Bun.sleep(5);
        inFlight--;
        return x;
      },
    );
    expect(peak).toBe(3);
  });

  test("empty input → empty output without spawning workers", async () => {
    let called = 0;
    const out = await pMap<number, number>([], 5, async (x) => {
      called++;
      return x;
    });
    expect(out).toEqual([]);
    expect(called).toBe(0);
  });

  test("propagates errors", async () => {
    await expect(
      pMap([1, 2, 3], 2, async (x) => {
        if (x === 2) throw new Error("boom");
        return x;
      }),
    ).rejects.toThrow("boom");
  });
});
