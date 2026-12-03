"""Verify that published dashboard evidence matches committed raw artifacts.

This is a fast, dependency-free integrity check. It deliberately does not
validate a model's scientific quality; it catches accidental divergence between
rollout logs, dashboard/data.js, manifests, and replay media.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_MANIFESTS = {
    "train_episodes.json": "96a0e825d555da06926002c9e6e2ff6f2d66e3d09f2a7d3304cbe5ae5387b5f6",
    "eval_layouts.json": "ded01bd7661a7bb9f0c776454c770222d32c79544f9d44c1aee9dec88ced43e8",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dashboard_data() -> dict:
    raw = (ROOT / "dashboard/data.js").read_text()
    prefix = "window.DATA = "
    if not raw.startswith(prefix) or not raw.rstrip().endswith(";"):
        raise ValueError("dashboard/data.js is not a window.DATA JSON assignment")
    return json.loads(raw[len(prefix):].rstrip().removesuffix(";"))


def main() -> int:
    errors: list[str] = []
    data = dashboard_data()
    for name, expected in EXPECTED_MANIFESTS.items():
        actual = sha(ROOT / "data/manifests" / name)
        if actual != expected:
            errors.append(f"manifest hash mismatch: {name}")

    for path in sorted((ROOT / "results/rollouts").glob("test_Sawyer_red-right_b0_*.jsonl")):
        match = re.fullmatch(r"test_Sawyer_red-right_b0_(.+)_s(\d+)\.jsonl", path.name)
        if not match:
            continue
        condition, seed = match.groups()
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        held = [row for row in rows if row["is_heldout"]]
        seen = [row for row in rows if not row["is_heldout"]]
        got = data["cells"].get(f"{condition}/{seed}")
        expected = {
            "held": sum(bool(row["success"]) for row in held), "held_n": len(held),
            "seen": sum(bool(row["success"]) for row in seen), "seen_n": len(seen),
        }
        if got is None:
            errors.append(f"dashboard is missing cell {condition}/{seed}")
        elif any(got[key] != value for key, value in expected.items()):
            errors.append(f"dashboard counts disagree with {path.name}")

    for media, exists in data.get("media", {}).items():
        if exists and not (ROOT / "dashboard/media" / media).is_file():
            errors.append(f"missing replay media: {media}")

    if errors:
        print("Artifact validation failed:", *[f"  - {error}" for error in errors], sep="\n")
        return 1
    print("Artifact validation passed: manifests, dashboard counts, and replay media agree.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
