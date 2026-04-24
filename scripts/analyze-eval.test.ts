import { describe, test, expect } from "bun:test";
import { analyze, countAnnotation, pct, pctDelta } from "./analyze-eval.ts";

// ── Fixtures ───────────────────────────────────────────────────────────────

/**
 * Build a judged-sample for the analyze() input. Defaults give a correct
 * prediction that executes cleanly; flip flags per-test.
 */
function sample(opts: {
  expected: string;
  predicted?: string;
  toolMatch?: boolean;
  paramsMatch?: boolean;
  predictedSkipped?: boolean;
  predictedExec?: { ok: boolean };
}) {
  const predicted = opts.predicted ?? opts.expected;
  return {
    expected: [{ name: opts.expected }],
    predicted: [{ name: predicted }],
    toolMatch: opts.toolMatch ?? true,
    paramsMatch: opts.paramsMatch ?? true,
    predictedSkipped: opts.predictedSkipped,
    predictedExec: opts.predictedExec ?? { ok: true },
  };
}

// ── analyze ────────────────────────────────────────────────────────────────

describe("analyze()", () => {
  test("all clean: totals count every positive axis", () => {
    const report = {
      judged: [
        sample({ expected: "Page.navigate" }),
        sample({ expected: "Page.reload" }),
        sample({ expected: "DOM.focus" }),
      ],
    };
    const a = analyze(report);
    expect(a.total).toBe(3);
    expect(a.toolMatch).toBe(3);
    expect(a.paramsMatch).toBe(3);
    expect(a.combined).toBe(3);
    expect(a.fp).toBe(0);
    expect(a.misses).toBe(0);
    expect(a.pairs).toEqual({});
    expect(a.fpByTool).toEqual({});
  });

  test("tool mismatch produces a confusion pair keyed 'expected → predicted'", () => {
    const report = {
      judged: [
        sample({
          expected: "Input.dispatchKeyEvent",
          predicted: "Page.handleJavaScriptDialog",
          toolMatch: false,
        }),
      ],
    };
    const a = analyze(report);
    expect(a.toolMatch).toBe(0);
    expect(a.misses).toBe(1);
    expect(a.combined).toBe(0); // toolMatch false → combined can't fire
    expect(a.pairs).toEqual({
      "Input.dispatchKeyEvent → Page.handleJavaScriptDialog": 1,
    });
  });

  test("repeated confusion pairs accumulate", () => {
    const report = {
      judged: [
        sample({ expected: "A.x", predicted: "B.y", toolMatch: false }),
        sample({ expected: "A.x", predicted: "B.y", toolMatch: false }),
        sample({ expected: "A.x", predicted: "B.y", toolMatch: false }),
      ],
    };
    const a = analyze(report);
    expect(a.pairs).toEqual({ "A.x → B.y": 3 });
  });

  test("false positive: right tool, predicted execution fails, not skipped", () => {
    // The classic "eval:analyze" signal — model picked the right tool but
    // produced params the runtime rejected.
    const report = {
      judged: [
        sample({
          expected: "Network.deleteCookies",
          predictedExec: { ok: false },
        }),
      ],
    };
    const a = analyze(report);
    expect(a.fp).toBe(1);
    expect(a.fpByTool).toEqual({ "Network.deleteCookies": 1 });
    expect(a.combined).toBe(0); // predictedExec not ok → no combined hit
  });

  test("predictedSkipped=true counts as 'combined' (not a false positive)", () => {
    // SKIP_EXECUTION tools (Page.navigateToHistoryEntry etc.) — right tool
    // counts as success even though no CDP command ran.
    const report = {
      judged: [
        sample({
          expected: "Page.navigateToHistoryEntry",
          predictedSkipped: true,
          predictedExec: { ok: false }, // would be FP if not skipped
        }),
      ],
    };
    const a = analyze(report);
    expect(a.combined).toBe(1);
    expect(a.fp).toBe(0);
  });

  test("predictedExec missing → combined falls back to !predictedSkipped path", () => {
    // If a sample has no predictedExec entry (e.g. dry-run eval), the
    // analysis considers it not-combined unless it's also skipped.
    const report = {
      judged: [
        // toolMatch is true but no exec data; combined should NOT count it.
        {
          expected: [{ name: "X.y" }],
          predicted: [{ name: "X.y" }],
          toolMatch: true,
          paramsMatch: true,
        },
      ],
    };
    const a = analyze(report);
    expect(a.combined).toBe(0);
    expect(a.fp).toBe(0);
  });

  test("missing predicted[0] falls back to '(none)' in the pair key", () => {
    const report = {
      judged: [
        {
          expected: [{ name: "X.y" }],
          predicted: [],
          toolMatch: false,
          paramsMatch: false,
        },
      ],
    };
    const a = analyze(report);
    expect(a.pairs).toEqual({ "X.y → (none)": 1 });
  });
});

// ── pct ────────────────────────────────────────────────────────────────────

describe("pct()", () => {
  test("formats to one decimal with % suffix", () => {
    expect(pct(1, 2)).toBe("50.0%");
    expect(pct(123, 456)).toBe("27.0%");
    expect(pct(3, 4)).toBe("75.0%");
  });

  test("zero total returns '0.0%' (no division by zero)", () => {
    expect(pct(0, 0)).toBe("0.0%");
    expect(pct(5, 0)).toBe("0.0%");
  });
});

// ── pctDelta ───────────────────────────────────────────────────────────────

describe("pctDelta()", () => {
  test("positive delta carries a leading +", () => {
    // 60% now vs 40% before = +20.0
    expect(pctDelta(6, 10, 4, 10)).toBe("60.0%  (+20.0 vs 40.0%)");
  });

  test("negative delta has no leading sign (the '-' is part of the number)", () => {
    expect(pctDelta(3, 10, 6, 10)).toBe("30.0%  (-30.0 vs 60.0%)");
  });

  test("zero delta is shown as 0.0 without sign", () => {
    expect(pctDelta(5, 10, 5, 10)).toBe("50.0%  (0.0 vs 50.0%)");
  });

  test("zero totals become 0%", () => {
    expect(pctDelta(0, 0, 0, 0)).toBe("0.0%  (0.0 vs 0.0%)");
  });
});

// ── countAnnotation ────────────────────────────────────────────────────────

describe("countAnnotation()", () => {
  test("no baseline → empty string (annotation noise should be opt-in)", () => {
    expect(countAnnotation(3, 0, false)).toBe("");
    expect(countAnnotation(0, 5, false)).toBe("");
  });

  test("count dropped to zero → FIXED (was N)", () => {
    expect(countAnnotation(0, 3, true)).toBe("  FIXED (was 3)");
  });

  test("count rose from zero → NEW", () => {
    expect(countAnnotation(5, 0, true)).toBe("  NEW");
  });

  test("unchanged count → (=)", () => {
    expect(countAnnotation(7, 7, true)).toBe("  (=)");
  });

  test("positive delta → (+N vs prev)", () => {
    expect(countAnnotation(5, 2, true)).toBe("  (+3 vs 2)");
  });

  test("negative delta → (-N vs prev)", () => {
    expect(countAnnotation(2, 5, true)).toBe("  (-3 vs 5)");
  });
});
