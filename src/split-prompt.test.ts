import { describe, expect, test } from "bun:test";
import { splitIntoSteps, startsWithImperative } from "./split-prompt.ts";

describe("splitIntoSteps — single-step (no-op)", () => {
  test("plain command", () => {
    expect(splitIntoSteps("click the login button")).toEqual(["click the login button"]);
  });

  test("empty input", () => {
    expect(splitIntoSteps("")).toEqual([""]);
  });

  test("whitespace only", () => {
    expect(splitIntoSteps("   ")).toEqual([""]);
  });

  test("embedded 'and' inside single-quoted text", () => {
    expect(splitIntoSteps("type 'cats and dogs'")).toEqual(["type 'cats and dogs'"]);
  });

  test("embedded 'and' inside double-quoted text", () => {
    expect(splitIntoSteps('type "cats and dogs"')).toEqual(['type "cats and dogs"']);
  });

  test("embedded 'then' inside quoted text", () => {
    expect(splitIntoSteps("type 'then run'")).toEqual(["type 'then run'"]);
  });

  test("single sentence with trailing period", () => {
    expect(splitIntoSteps("click login.")).toEqual(["click login"]);
  });

  test("'and' between noun phrases stays joined", () => {
    expect(splitIntoSteps("click the OK and Cancel buttons")).toEqual([
      "click the OK and Cancel buttons",
    ]);
  });

  test("'and' coordinating a single noun object", () => {
    expect(splitIntoSteps("fill in name and email")).toEqual(["fill in name and email"]);
  });
});

describe("splitIntoSteps — explicit connectives", () => {
  test("' then '", () => {
    expect(splitIntoSteps("open a new tab then go to github")).toEqual([
      "open a new tab",
      "go to github",
    ]);
  });

  test("' and then '", () => {
    expect(splitIntoSteps("click OK and then dismiss")).toEqual(["click OK", "dismiss"]);
  });

  test("semicolon", () => {
    expect(splitIntoSteps("open tab; navigate")).toEqual(["open tab", "navigate"]);
  });

  test("'; then '", () => {
    expect(splitIntoSteps("click login; then type password")).toEqual([
      "click login",
      "type password",
    ]);
  });

  test("', then '", () => {
    expect(splitIntoSteps("open tab, then go to github")).toEqual(["open tab", "go to github"]);
  });

  test("period boundary between two commands", () => {
    expect(splitIntoSteps("click login. type password.")).toEqual(["click login", "type password"]);
  });

  test("three-way split on semicolons", () => {
    expect(splitIntoSteps("open tab; navigate to github; click login")).toEqual([
      "open tab",
      "navigate to github",
      "click login",
    ]);
  });

  test("connective inside quotes does not trigger", () => {
    expect(splitIntoSteps("type 'then run'; press enter")).toEqual([
      "type 'then run'",
      "press enter",
    ]);
  });
});

describe("splitIntoSteps — verb-led 'and'", () => {
  test("two imperatives", () => {
    expect(splitIntoSteps("click login and type password")).toEqual([
      "click login",
      "type password",
    ]);
  });

  test("verb + noun 'and' stays joined", () => {
    expect(splitIntoSteps("click the OK and Cancel buttons")).toEqual([
      "click the OK and Cancel buttons",
    ]);
  });

  test("open+navigate", () => {
    expect(splitIntoSteps("open a new tab and go to github")).toEqual([
      "open a new tab",
      "go to github",
    ]);
  });

  test("three imperatives", () => {
    expect(splitIntoSteps("click login and type password and press enter")).toEqual([
      "click login",
      "type password",
      "press enter",
    ]);
  });

  test("quoted 'and' survives, outer 'and' splits", () => {
    expect(splitIntoSteps("type 'cats and dogs' and press enter")).toEqual([
      "type 'cats and dogs'",
      "press enter",
    ]);
  });

  test("bare 'and' between noun phrase and imperative does not split", () => {
    // Second piece starts with an article-led noun phrase → keep together.
    expect(splitIntoSteps("click OK and the Cancel button")).toEqual([
      "click OK and the Cancel button",
    ]);
  });
});

describe("splitIntoSteps — mixed connectives", () => {
  test("' then ' + verb-led and", () => {
    expect(splitIntoSteps("open github then click login and type password")).toEqual([
      "open github",
      "click login",
      "type password",
    ]);
  });
});

describe("startsWithImperative", () => {
  test("simple imperatives", () => {
    expect(startsWithImperative("click login")).toBe(true);
    expect(startsWithImperative("type password")).toBe(true);
    expect(startsWithImperative("open a new tab")).toBe(true);
    expect(startsWithImperative("go to github")).toBe(true);
    expect(startsWithImperative("press enter")).toBe(true);
  });

  test("noun phrases are not imperatives", () => {
    expect(startsWithImperative("the OK button")).toBe(false);
    expect(startsWithImperative("a submit button")).toBe(false);
    expect(startsWithImperative("my profile")).toBe(false);
    expect(startsWithImperative("this link")).toBe(false);
  });

  test("empty / whitespace", () => {
    expect(startsWithImperative("")).toBe(false);
    expect(startsWithImperative("   ")).toBe(false);
  });
});
