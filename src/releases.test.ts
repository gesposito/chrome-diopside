import { describe, test, expect } from "bun:test";
import { readdirSync } from "node:fs";
import { join } from "node:path";
import { loadRelease } from "./releases.ts";

const RELEASES_DIR = join(import.meta.dirname, "..", "releases");

// ── loadRelease ────────────────────────────────────────────────────────────

describe("loadRelease", () => {
  // The checked-in releases/ dir is the fixture. Tests verify that real
  // on-disk manifests parse into the documented Release shape. If someone
  // adds a release with a missing field or malformed JSON, the build
  // should fail loudly — these tests are the tripwire.
  const names = readdirSync(RELEASES_DIR)
    .filter((f) => f.endsWith(".json"))
    .map((f) => f.replace(/\.json$/, ""));

  test("at least one release manifest exists to exercise the loader", () => {
    expect(names.length).toBeGreaterThan(0);
  });

  test("loading an existing release returns a structurally-correct Release", async () => {
    const name = names[0]!;
    const release = await loadRelease(name);
    // Schema sanity: fields the Release interface promises.
    expect(typeof release.name).toBe("string");
    expect(typeof release.created_at).toBe("string");
    expect(release.dataset.repo).toBeDefined();
    expect(release.base_model.repo).toBeDefined();
    expect(release.lora.repo).toBeDefined();
    expect(release.onnx.repo).toBeDefined();
    expect(typeof release.wandb.run_id).toBe("string");
    expect(typeof release.wandb.url).toBe("string");
  });

  test("every checked-in manifest parses (no partial regressions)", async () => {
    for (const name of names) {
      const release = await loadRelease(name);
      expect(release.name, `${name}.json should carry a name field`).toBeDefined();
      // `sha` may be null (documented on ReleaseArtifact), but `repo` never.
      expect(typeof release.onnx.repo).toBe("string");
    }
  });

  test("missing file throws with the full path in the message", async () => {
    await expect(loadRelease("release-that-does-not-exist-xyz")).rejects.toThrow(
      /No release file at .*release-that-does-not-exist-xyz\.json/,
    );
  });
});
