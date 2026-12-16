"""Tests for `onnx-export-requirements.txt`, the lock for convert's export venv.

`convert_to_onnx` in `main.py` installs this file into a separate venv on
Cerebrium, because optimum's ONNX exporter needs transformers<5 while the
image runs transformers 5. These tests keep that install fixed: every package
pinned with hashes, the file shipped in the image, and `main.py` installing it
with `--require-hashes`.
"""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCK = ROOT / "onnx-export-requirements.txt"


def _requirements() -> dict[str, list[str]]:
    """Map each requirement line in the lock to its continuation lines."""
    reqs: dict[str, list[str]] = {}
    current = None
    for raw in LOCK.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if raw[0].isspace() or line.startswith("--hash"):
            assert current is not None, (
                f"continuation line before a requirement: {raw!r}"
            )
            reqs[current].append(line)
        else:
            current = line.rstrip(" \\")
            reqs[current] = []
    return reqs


def test_every_requirement_is_pinned_with_hashes():
    reqs = _requirements()
    assert reqs, "the lock lists no requirements"
    for req, extra in reqs.items():
        assert re.fullmatch(r"[A-Za-z0-9_.\-]+==[A-Za-z0-9_.+\-]+", req), (
            f"not an exact pin: {req!r}"
        )
        assert any(e.startswith("--hash=sha256:") for e in extra), (
            f"no hash for {req!r}"
        )


def test_exporter_packages_are_locked():
    names = {req.split("==")[0].lower() for req in _requirements()}
    for name in (
        "transformers",
        "optimum",
        "optimum-onnx",
        "onnxruntime",
        "onnx",
        "torch",
    ):
        assert name in names, f"{name} missing from the lock"


def test_transformers_stays_below_5():
    pins = {req.split("==")[0].lower(): req.split("==")[1] for req in _requirements()}
    assert int(pins["transformers"].split(".")[0]) < 5


def test_lock_ships_in_the_image():
    config = tomllib.loads((ROOT / "cerebrium.toml").read_text())
    assert (
        "./onnx-export-requirements.txt" in config["cerebrium"]["deployment"]["include"]
    )


def test_convert_installs_the_lock_with_hashes():
    source = (ROOT / "main.py").read_text()
    assert "onnx-export-requirements.txt" in source
    assert "--require-hashes" in source
