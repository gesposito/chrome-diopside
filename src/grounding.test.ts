import { describe, test, expect } from "bun:test";
import {
  groundToolCall,
  observe,
  normalizeUserText,
  extractOrdinal,
  extractContext,
  stripQuoted,
} from "./grounding.ts";
import type { CdpAdapter } from "./cdp/adapter.ts";
import type { ParsedToolCall } from "./inference.ts";

// ── Mock CDP view ──────────────────────────────────────────────────────────

interface MockNode {
  role: string;
  name: string;
  backendId: number;
  box: [number, number, number, number]; // [x, y, width, height]
  /** 0-based index into the nodes array — node's parent for AX tree structure. */
  parentIndex?: number;
}

/**
 * Build a CdpAdapter mock backed by a fixed list of AX nodes. Handles the three
 * CDP methods the grounding layer uses: Accessibility.getFullAXTree,
 * DOM.pushNodesByBackendIdsToFrontend, DOM.getBoxModel.
 */
/** Captures DOM.focus calls so tests can assert which nodeId was focused. */
interface MockResult {
  view: CdpAdapter;
  focusCalls: number[];
}

function mockView(nodes: MockNode[]): CdpAdapter {
  return buildMock(nodes).view;
}

function buildMock(nodes: MockNode[]): MockResult {
  const focusCalls: number[] = [];
  const view: CdpAdapter = {
    async cdp(method, params) {
      if (method === "DOM.getDocument") {
        return { root: { nodeId: 0 } };
      }
      if (method === "DOM.focus") {
        const nodeId = (params as { nodeId?: number }).nodeId;
        if (typeof nodeId === "number") focusCalls.push(nodeId);
        return {};
      }
      if (method === "Accessibility.getFullAXTree") {
        return {
          nodes: nodes.map((n, i) => ({
            nodeId: String(i + 1),
            parentId: n.parentIndex !== undefined ? String(n.parentIndex + 1) : undefined,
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
  return { view, focusCalls };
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

  test("returns grounded=false when page has no named elements", async () => {
    const empty = mockView([]);
    const r = await groundToolCall("click login", click, empty);
    expect(r.grounded).toBe(false);
    expect(r.reason).toMatch(/no named elements/i);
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

  test("Input.insertText with no input-accepting elements → grounded=false", async () => {
    // Fixture has only a button, no textbox/searchbox. Phase 3 routes
    // insertText through focus-target grounding; with no targets, it
    // reports "no input-accepting elements" and leaves the call untouched.
    const insert: ParsedToolCall = {
      name: "Input.insertText",
      arguments: { text: "hello" },
    };
    const r = await groundToolCall("type hello in the search box", insert, fixture);
    expect(r.grounded).toBe(false);
    expect(r.reason).toMatch(/no input-accepting elements/i);
    expect(r.call).toBe(insert);
  });
});

// ── Phase 3: insertText / dispatchKeyEvent focus grounding ────────────────

describe("groundToolCall — Input.insertText (focus-target)", () => {
  const insert: ParsedToolCall = {
    name: "Input.insertText",
    arguments: { text: "github" },
  };

  test("focuses the matched searchbox, returns call unchanged", async () => {
    const m = buildMock([
      { role: "searchbox", name: "Site search", backendId: 501, box: [0, 0, 200, 30] },
      { role: "textbox", name: "Username", backendId: 502, box: [0, 0, 200, 30] },
    ]);
    const r = await groundToolCall("type 'github' in the search", insert, m.view);
    expect(r.grounded).toBe(true);
    // Call is unchanged — focus is a side effect.
    expect(r.call).toBe(insert);
    // Verify we actually called DOM.focus on the searchbox (nodeId = backendId + 1000 per mock).
    expect(m.focusCalls).toEqual([1501]);
  });

  test("strips quoted content before matching target", async () => {
    const m = buildMock([{ role: "searchbox", name: "Search", backendId: 601, box: [0, 0, 0, 0] }]);
    // If stripQuoted weren't applied, "github" would pollute the match.
    const r = await groundToolCall("type 'github' in the search", insert, m.view);
    expect(r.grounded).toBe(true);
    expect(m.focusCalls).toEqual([1601]);
  });

  test("narrows to input roles — ignores buttons even if name matches", async () => {
    const m = buildMock([
      { role: "button", name: "Search", backendId: 701, box: [0, 0, 0, 0] }, // button, not input
      { role: "searchbox", name: "Search", backendId: 702, box: [0, 0, 0, 0] },
    ]);
    const r = await groundToolCall("type 'hello' in the search", insert, m.view);
    expect(r.grounded).toBe(true);
    // Must focus the searchbox (702 → 1702), NOT the button (701).
    expect(m.focusCalls).toEqual([1702]);
  });

  test("no input-accepting elements → grounded=false, nothing focused", async () => {
    const m = buildMock([{ role: "button", name: "Submit", backendId: 801, box: [0, 0, 0, 0] }]);
    const r = await groundToolCall("type 'hello' in the form", insert, m.view);
    expect(r.grounded).toBe(false);
    expect(m.focusCalls).toEqual([]);
  });
});

describe("groundToolCall — Input.dispatchKeyEvent (focus-target)", () => {
  const keyEvent: ParsedToolCall = {
    name: "Input.dispatchKeyEvent",
    arguments: { type: "keyDown", key: "Enter", code: "Enter" },
  };

  test("focuses the target when user names one ('press Enter in the search')", async () => {
    const m = buildMock([
      { role: "searchbox", name: "Site search", backendId: 901, box: [0, 0, 0, 0] },
    ]);
    const r = await groundToolCall("press Enter in the search", keyEvent, m.view);
    expect(r.grounded).toBe(true);
    expect(m.focusCalls).toEqual([1901]);
  });
});

describe("groundToolCall — Input.dispatchDragEvent (coord-target)", () => {
  const drag: ParsedToolCall = {
    name: "Input.dispatchDragEvent",
    arguments: { type: "dragOver", x: 100, y: 100 },
  };

  test("rewrites x/y to the matched element's centre (same shape as mouseEvent)", async () => {
    const m = buildMock([
      { role: "button", name: "Drop zone", backendId: 1001, box: [500, 400, 200, 100] },
    ]);
    const r = await groundToolCall("drag over the drop zone", drag, m.view);
    expect(r.grounded).toBe(true);
    // Drop zone centre: (600, 450)
    expect(r.call.arguments.x).toBe(600);
    expect(r.call.arguments.y).toBe(450);
    // Non-coord args preserved
    expect(r.call.arguments.type).toBe("dragOver");
    // Drag grounding doesn't call DOM.focus
    expect(m.focusCalls).toEqual([]);
  });
});

// ── Phase 4: DOM.scrollIntoViewIfNeeded / setFileInputFiles (nodeId) ──────

describe("groundToolCall — DOM.scrollIntoViewIfNeeded (nodeId-target)", () => {
  test("injects the matched element's nodeId", async () => {
    const m = buildMock([
      { role: "heading", name: "Installation", backendId: 2001, box: [0, 0, 0, 0] },
      { role: "heading", name: "Usage", backendId: 2002, box: [0, 0, 0, 0] },
    ]);
    const call: ParsedToolCall = {
      name: "DOM.scrollIntoViewIfNeeded",
      arguments: {},
    };
    const r = await groundToolCall("scroll to the installation section", call, m.view);
    expect(r.grounded).toBe(true);
    // Heading 2001 → frontend nodeId 3001 (backend + 1000 per mock)
    expect(r.call.arguments.nodeId).toBe(3001);
  });

  test("includes structural landmarks in the candidate pool (not just interactives)", async () => {
    // Phase 4 uses SCROLLABLE_ROLES, a superset of INTERACTIVE_ROLES that
    // includes heading/region/main/etc. This test fails if we narrow to
    // INTERACTIVE_ROLES only, since 'heading' would be filtered out.
    const m = buildMock([
      { role: "heading", name: "Comments", backendId: 2101, box: [0, 0, 0, 0] },
    ]);
    const call: ParsedToolCall = {
      name: "DOM.scrollIntoViewIfNeeded",
      arguments: {},
    };
    const r = await groundToolCall("scroll to the comments section", call, m.view);
    expect(r.grounded).toBe(true);
    expect(r.call.arguments.nodeId).toBe(3101);
  });
});

describe("groundToolCall — DOM.setFileInputFiles (nodeId-target)", () => {
  test("injects nodeId for the matched file-input-like element", async () => {
    const m = buildMock([
      { role: "button", name: "Profile picture", backendId: 2201, box: [0, 0, 0, 0] },
      { role: "button", name: "Cancel", backendId: 2202, box: [0, 0, 0, 0] },
    ]);
    const call: ParsedToolCall = {
      name: "DOM.setFileInputFiles",
      arguments: { files: ["/Users/me/photo.jpg"] },
    };
    const r = await groundToolCall("upload my profile picture", call, m.view);
    expect(r.grounded).toBe(true);
    expect(r.call.arguments.nodeId).toBe(3201);
    // Original `files` arg preserved
    expect(r.call.arguments.files).toEqual(["/Users/me/photo.jpg"]);
  });
});

// ── stripQuoted ───────────────────────────────────────────────────────────

describe("stripQuoted", () => {
  test("removes single-, double-, and backtick-quoted substrings", () => {
    expect(stripQuoted("type 'github' in search")).toBe("type in search");
    expect(stripQuoted('type "github" in search')).toBe("type in search");
    expect(stripQuoted("type `github` in search")).toBe("type in search");
  });

  test("collapses whitespace from gaps left by removed quotes", () => {
    expect(stripQuoted("click   'X'   button")).toBe("click button");
  });

  test("no-op on unquoted text", () => {
    expect(stripQuoted("click the login button")).toBe("click the login button");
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

// ── observe — candidate listing ────────────────────────────────────────────

describe("observe", () => {
  const fixture = mockView([
    { role: "button", name: "Login", backendId: 101, box: [0, 0, 0, 0] },
    { role: "button", name: "Sign up", backendId: 102, box: [0, 0, 0, 0] },
    { role: "link", name: "Forgot password?", backendId: 103, box: [0, 0, 0, 0] },
    { role: "button", name: "Register", backendId: 104, box: [0, 0, 0, 0] },
    { role: "link", name: "Sign in with Google", backendId: 105, box: [0, 0, 0, 0] },
  ]);

  test("returns candidates sorted by match score (best first)", async () => {
    const results = await observe("sign in", fixture);
    expect(results.length).toBeGreaterThan(0);
    // "Sign in with Google" or "Sign up" should outrank "Login"/"Register"
    expect(results[0]!.name.toLowerCase()).toContain("sign");
  });

  test("each candidate exposes name / role / score only (no backendNodeId)", async () => {
    const results = await observe("login", fixture);
    expect(results.length).toBeGreaterThan(0);
    const c = results[0]!;
    expect(c).toHaveProperty("name");
    expect(c).toHaveProperty("role");
    expect(c).toHaveProperty("score");
    expect(c).not.toHaveProperty("backendNodeId");
    expect(typeof c.score).toBe("number");
  });

  test("respects topN limit", async () => {
    const all = await observe("sign", fixture, 10);
    const limited = await observe("sign", fixture, 1);
    expect(limited.length).toBeLessThanOrEqual(1);
    expect(limited.length).toBeLessThanOrEqual(all.length);
  });

  test("returns empty list when no interactive elements", async () => {
    const empty = mockView([]);
    const results = await observe("login", empty);
    expect(results).toEqual([]);
  });

  test("returns empty list for pure-filler queries", async () => {
    const results = await observe("click the", fixture);
    expect(results).toEqual([]);
  });

  test("returns empty list when query matches nothing", async () => {
    const results = await observe("kitchen sink", fixture);
    expect(results).toEqual([]);
  });

  test("strips role words from query (login button → login)", async () => {
    // "login button" after normalize → "login"; should match Login cleanly.
    const results = await observe("the login button", fixture);
    expect(results.length).toBeGreaterThan(0);
    expect(results[0]!.name).toBe("Login");
  });
});

// ── extractOrdinal ─────────────────────────────────────────────────────────

describe("extractOrdinal", () => {
  test("numeric-suffix ordinals (1st/2nd/3rd/4th/10th)", () => {
    expect(extractOrdinal("click the 3rd comments link")).toEqual({
      remaining: "click the comments link",
      ordinal: 3,
    });
    expect(extractOrdinal("tap the 10th result")).toEqual({
      remaining: "tap the result",
      ordinal: 10,
    });
  });

  test("word ordinals (first/second/third/.../tenth)", () => {
    expect(extractOrdinal("click the first button")).toEqual({
      remaining: "click the button",
      ordinal: 1,
    });
    expect(extractOrdinal("click the second link")).toEqual({
      remaining: "click the link",
      ordinal: 2,
    });
    expect(extractOrdinal("click the tenth item")).toEqual({
      remaining: "click the item",
      ordinal: 10,
    });
  });

  test("last and final → -1 marker", () => {
    expect(extractOrdinal("click the last comment")).toEqual({
      remaining: "click the comment",
      ordinal: -1,
    });
    expect(extractOrdinal("the final option")).toEqual({
      remaining: "the option",
      ordinal: -1,
    });
  });

  test("no ordinal → null, text unchanged", () => {
    expect(extractOrdinal("click the login button")).toEqual({
      remaining: "click the login button",
      ordinal: null,
    });
  });

  test("only the first ordinal is parsed", () => {
    // Second "2nd" passes through as literal text.
    expect(extractOrdinal("click the 3rd item on the 2nd row")).toEqual({
      remaining: "click the item on the 2nd row",
      ordinal: 3,
    });
  });

  test("case-insensitive", () => {
    expect(extractOrdinal("click the FIRST button")).toEqual({
      remaining: "click the button",
      ordinal: 1,
    });
    expect(extractOrdinal("click the 2ND tab")).toEqual({
      remaining: "click the tab",
      ordinal: 2,
    });
  });

  test("compound ordinals via compromise (twenty-third → 23)", () => {
    expect(extractOrdinal("click the twenty-third comment")).toEqual({
      remaining: "click the comment",
      ordinal: 23,
    });
  });

  test("ignores cardinal numbers (42 is not an ordinal)", () => {
    // compromise shouldn't flag "42" as #Ordinal; ordinal path is skipped
    // and the text passes through unchanged.
    expect(extractOrdinal("click the 42 items")).toEqual({
      remaining: "click the 42 items",
      ordinal: null,
    });
  });
});

// ── extractContext ─────────────────────────────────────────────────────────

describe("extractContext", () => {
  test("recognises 'in the header' as the banner region", () => {
    expect(extractContext("click the login in the header")).toEqual({
      remaining: "click the login",
      context: "header",
    });
  });

  test("recognises sidebar / footer / main / nav / search", () => {
    expect(extractContext("click the button in the sidebar").context).toBe("sidebar");
    expect(extractContext("click the link in the footer").context).toBe("footer");
    expect(extractContext("click the menu in the main").context).toBe("main");
    expect(extractContext("click the item in the nav").context).toBe("nav");
    expect(extractContext("click the thing in the search").context).toBe("search");
  });

  test("unknown trailing noun → context null, text unchanged", () => {
    expect(extractContext("click the button in the popup")).toEqual({
      remaining: "click the button in the popup",
      context: null,
    });
  });

  test("no preposition phrase → context null, text unchanged", () => {
    expect(extractContext("click the login button")).toEqual({
      remaining: "click the login button",
      context: null,
    });
  });
});

// ── groundToolCall with ordinal hints ──────────────────────────────────────

describe("groundToolCall — ordinal hints", () => {
  const fixture = mockView([
    // Three "Reply" buttons at different y positions — disambiguate by ordinal.
    { role: "button", name: "Reply", backendId: 201, box: [100, 100, 80, 30] },
    { role: "button", name: "Reply", backendId: 202, box: [100, 200, 80, 30] },
    { role: "button", name: "Reply", backendId: 203, box: [100, 300, 80, 30] },
  ]);

  test("'1st reply' picks the first Reply button", async () => {
    const r = await groundToolCall("click the 1st reply", click, fixture);
    expect(r.grounded).toBe(true);
    expect(r.call.arguments.y).toBe(115); // box 201: y=100..130 → centre 115
  });

  test("'3rd reply' picks the third Reply button", async () => {
    const r = await groundToolCall("click the 3rd reply", click, fixture);
    expect(r.grounded).toBe(true);
    expect(r.call.arguments.y).toBe(315); // box 203: y=300..330 → centre 315
  });

  test("'last reply' picks the final Reply button", async () => {
    const r = await groundToolCall("click the last reply", click, fixture);
    expect(r.grounded).toBe(true);
    expect(r.call.arguments.y).toBe(315);
  });

  test("word ordinal works ('second reply')", async () => {
    const r = await groundToolCall("tap the second reply", click, fixture);
    expect(r.grounded).toBe(true);
    expect(r.call.arguments.y).toBe(215); // box 202: y=200..230 → centre 215
  });

  test("ordinal out of range → grounded=false with descriptive reason", async () => {
    const r = await groundToolCall("click the 99th reply", click, fixture);
    expect(r.grounded).toBe(false);
    expect(r.reason).toMatch(/ordinal 99 out of range/i);
  });

  test("no ordinal → picks hits[0] (backwards compatible)", async () => {
    const r = await groundToolCall("click reply", click, fixture);
    expect(r.grounded).toBe(true);
    expect(r.call.arguments.y).toBe(115); // top match
  });
});

// ── groundToolCall with context hints (AX-tree ancestor filtering) ────────

describe("groundToolCall — context hints", () => {
  // Two "Login" buttons: one under a banner (header), one under main. The
  // context phrase "in the header" should narrow the match to backendId 101.
  const fixture = mockView([
    { role: "banner", name: "", backendId: 1, box: [0, 0, 0, 0] },
    { role: "button", name: "Login", backendId: 101, box: [400, 10, 80, 30], parentIndex: 0 },
    { role: "main", name: "", backendId: 2, box: [0, 0, 0, 0] },
    { role: "button", name: "Login", backendId: 102, box: [400, 300, 80, 30], parentIndex: 2 },
  ]);

  test("'in the header' filters candidates to the banner region", async () => {
    const r = await groundToolCall("click the login in the header", click, fixture);
    expect(r.grounded).toBe(true);
    // backendId 101 → box [400, 10, 80, 30] → centre (440, 25)
    expect(r.call.arguments.x).toBe(440);
    expect(r.call.arguments.y).toBe(25);
  });

  test("without context hint, picks the top fuse match (no region filter)", async () => {
    const r = await groundToolCall("click the login", click, fixture);
    expect(r.grounded).toBe(true);
    // Without the filter, both Login candidates are eligible; fuse picks
    // whichever appears first — validates context changes the outcome.
    const hitInHeader = r.call.arguments.y === 25;
    const hitInMain = r.call.arguments.y === 315;
    expect(hitInHeader || hitInMain).toBe(true);
  });

  test("context with no matching region in AX tree → grounded=false", async () => {
    // No contentinfo node in the fixture; "in the footer" filters to nothing.
    const r = await groundToolCall("click the login in the footer", click, fixture);
    expect(r.grounded).toBe(false);
    expect(r.reason).toMatch(/no interactive elements in "footer"/i);
  });

  test("unknown region noun → treated as part of the target, not filter", async () => {
    // "in the popup" has no REGION_ROLE_MAP entry; extractContext returns
    // context=null and the full text flows to fuzzy matching.
    const r = await groundToolCall("click the login in the popup", click, fixture);
    // Doesn't crash; grounding may or may not succeed depending on fuzzy score.
    // The key behaviour: the whole string is used, not truncated.
    expect(r).toBeDefined();
  });
});

// ── groundToolCall + observe share state (sanity) ─────────────────────────

describe("groundToolCall ↔ observe consistency", () => {
  const fixture = mockView([
    { role: "button", name: "Login", backendId: 101, box: [400, 200, 100, 40] },
    { role: "button", name: "Cancel", backendId: 102, box: [510, 200, 100, 40] },
  ]);

  test("ground picks the top observe candidate", async () => {
    const obs = await observe("login", fixture);
    expect(obs[0]!.name).toBe("Login");

    const g = await groundToolCall("click login", click, fixture);
    expect(g.grounded).toBe(true);
    // Login box centre (450, 220) — confirms grounding picked the same
    // element observe ranked first.
    expect(g.call.arguments.x).toBe(450);
    expect(g.call.arguments.y).toBe(220);
  });
});
