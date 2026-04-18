import { describe, test, expect } from "bun:test";
import { groundToolCall, normalizeUserText, type CdpView } from "./grounding.ts";
import type { ParsedToolCall } from "./inference.ts";

// ── Mock CDP view ──────────────────────────────────────────────────────────

interface MockNode {
  role: string;
  name: string;
  backendId: number;
  box: [number, number, number, number]; // [x, y, width, height]
}

/**
 * Build a CdpView mock backed by a fixed list of AX nodes. Handles the three
 * CDP methods the grounding layer uses: Accessibility.getFullAXTree,
 * DOM.pushNodesByBackendIdsToFrontend, DOM.getBoxModel.
 */
function mockView(nodes: MockNode[]): CdpView {
  return {
    async cdp(method, params) {
      if (method === "DOM.getDocument") {
        return { root: { nodeId: 0 } };
      }
      if (method === "Accessibility.getFullAXTree") {
        return {
          nodes: nodes.map((n, i) => ({
            nodeId: String(i + 1),
            ignored: false,
            role: { type: "role", value: n.role },
            name: { type: "computedString", value: n.name },
            backendDOMNodeId: n.backendId,
          })),
        };
      }
      if (method === "DOM.pushNodesByBackendIdsToFrontend") {
        const backendIds = (params as { backendNodeIds?: number[] }).backendNodeIds;
        return { nodeIds: backendIds?.map((b) => b + 1000) };
      }
      if (method === "DOM.getBoxModel") {
        const frontendId = (params as { nodeId?: number }).nodeId;
        const node = nodes.find((n) => n.backendId + 1000 === frontendId);
        if (!node) throw new Error(`unknown nodeId ${frontendId}`);
        const [x, y, w, h] = node.box;
        return {
          model: {
            content: [x, y, x + w, y, x + w, y + h, x, y + h],
          },
        };
      }
      throw new Error(`unexpected CDP call: ${method}`);
    },
  };
}

const click: ParsedToolCall = {
  name: "Input.dispatchMouseEvent",
  arguments: {
    type: "mousePressed",
    x: 150,
    y: 80,
    button: "left",
    clickCount: 1,
  },
};

// ── normalizeUserText ──────────────────────────────────────────────────────

describe("normalizeUserText", () => {
  test("strips verbs and articles", () => {
    expect(normalizeUserText("click the login")).toBe("login");
    expect(normalizeUserText("press Submit")).toBe("submit");
    expect(normalizeUserText("hover over the search box")).toBe("search");
  });

  test("strips role words (button/link/etc.)", () => {
    expect(normalizeUserText("click the login button")).toBe("login");
    expect(normalizeUserText("tap the signup link")).toBe("signup");
    expect(normalizeUserText("check the subscribe checkbox")).toBe("subscribe");
  });

  test("preserves unknown descriptors", () => {
    expect(normalizeUserText("click the search icon")).toBe("search icon");
    expect(normalizeUserText("click the red delete button")).toBe("red delete");
  });

  test("strips quotes and extra whitespace", () => {
    expect(normalizeUserText("click 'Sign up'")).toBe("sign up");
    expect(normalizeUserText("  tap   the  Submit  ")).toBe("submit");
  });

  test("empty input or pure fillers → empty string", () => {
    expect(normalizeUserText("")).toBe("");
    expect(normalizeUserText("click the")).toBe("");
    expect(normalizeUserText("please")).toBe("");
  });
});

// ── groundToolCall: Input.dispatchMouseEvent ───────────────────────────────

describe("groundToolCall — mouse events", () => {
  const fixture = mockView([
    { role: "button", name: "Login", backendId: 101, box: [400, 200, 100, 40] },
    { role: "button", name: "Cancel", backendId: 102, box: [510, 200, 100, 40] },
    { role: "link", name: "Forgot password?", backendId: 103, box: [400, 260, 150, 20] },
  ]);

  test("rewrites coordinates to the matched element's centre", async () => {
    const r = await groundToolCall("click the login button", click, fixture);
    expect(r.grounded).toBe(true);
    // Login box: x=400..500, y=200..240 → centre (450, 220)
    expect(r.call.arguments.x).toBe(450);
    expect(r.call.arguments.y).toBe(220);
  });

  test("preserves non-coordinate args (type, button, clickCount)", async () => {
    const r = await groundToolCall("click cancel", click, fixture);
    expect(r.grounded).toBe(true);
    expect(r.call.arguments.type).toBe("mousePressed");
    expect(r.call.arguments.button).toBe("left");
    expect(r.call.arguments.clickCount).toBe(1);
  });

  test("matches fuzzy names (Forgot password?)", async () => {
    const r = await groundToolCall("click forgot password", click, fixture);
    expect(r.grounded).toBe(true);
    // Forgot password box: x=400..550, y=260..280 → centre (475, 270)
    expect(r.call.arguments.x).toBe(475);
    expect(r.call.arguments.y).toBe(270);
  });

  test("returns grounded=false with reason when no element matches", async () => {
    const r = await groundToolCall("click the kitchen sink", click, fixture);
    expect(r.grounded).toBe(false);
    expect(r.reason).toMatch(/no match/i);
    // Original call preserved so the caller can still execute or abort
    expect(r.call).toBe(click);
  });

  test("returns grounded=false when page has no interactive elements", async () => {
    const empty = mockView([]);
    const r = await groundToolCall("click login", click, empty);
    expect(r.grounded).toBe(false);
    expect(r.reason).toMatch(/no interactive elements/i);
  });

  test("returns grounded=false when user text is all fillers", async () => {
    const r = await groundToolCall("click the", click, fixture);
    expect(r.grounded).toBe(false);
    expect(r.reason).toMatch(/no searchable terms/i);
  });
});

// ── groundToolCall: non-applicable tools ───────────────────────────────────

describe("groundToolCall — passthrough for non-applicable tools", () => {
  const fixture = mockView([
    { role: "button", name: "Login", backendId: 101, box: [400, 200, 100, 40] },
  ]);

  test("Page.navigate passes through unchanged", async () => {
    const navigate: ParsedToolCall = {
      name: "Page.navigate",
      arguments: { url: "https://github.com" },
    };
    const r = await groundToolCall("go to github", navigate, fixture);
    expect(r.grounded).toBe(false);
    expect(r.reason).toBe("not applicable");
    expect(r.call).toBe(navigate);
  });

  test("Input.insertText passes through (phase 1 scope is click-only)", async () => {
    const insert: ParsedToolCall = {
      name: "Input.insertText",
      arguments: { text: "hello" },
    };
    const r = await groundToolCall("type hello", insert, fixture);
    expect(r.grounded).toBe(false);
    expect(r.reason).toBe("not applicable");
    expect(r.call).toBe(insert);
  });
});

// ── Integration: filtering ─────────────────────────────────────────────────

describe("groundToolCall — AX tree filtering", () => {
  test("ignores non-interactive roles (heading, paragraph, image)", async () => {
    const withNoise = mockView([
      { role: "heading", name: "Login", backendId: 100, box: [0, 0, 200, 40] },
      { role: "button", name: "Login", backendId: 101, box: [400, 200, 100, 40] },
      { role: "paragraph", name: "Login to continue", backendId: 102, box: [0, 40, 300, 60] },
    ]);
    const r = await groundToolCall("click login", click, withNoise);
    expect(r.grounded).toBe(true);
    // Must pick the button (backendId 101 → centre 450, 220), not the heading
    expect(r.call.arguments.x).toBe(450);
    expect(r.call.arguments.y).toBe(220);
  });
});
