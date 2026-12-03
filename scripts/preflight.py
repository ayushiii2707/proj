"""Report whether this checkout can run LangBridge live, replay evidence, or train.

Usage:
  python scripts/preflight.py
  python scripts/preflight.py --strict
  python scripts/preflight.py --json

The check intentionally uses only the standard library so it remains useful
before the project's heavy simulator stack is installed.
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_PRIMARY_RUNS = 12
MIN_LIVE_CHECKPOINTS = 1
RUNTIME_MODULES = ("torch", "cv2", "mujoco", "robosuite")


def present(path: str) -> bool:
    return bool(glob.glob(str(ROOT / path), recursive=True))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true", help="exit non-zero unless live arcade is ready")
    ap.add_argument("--json", action="store_true", help="emit machine-readable status")
    args = ap.parse_args()

    modules = {name: importlib.util.find_spec(name) is not None for name in RUNTIME_MODULES}
    runtime_checkpoints = glob.glob(str(ROOT / "runs/red-right/b0/*/s*/best.pt"))
    bundled_checkpoints = glob.glob(str(ROOT / "checkpoints/*_s*_best.pt"))
    # serve.py hydrates tracked bundles into the ignored runs/ layout. Count
    # either location so a clean clone reports what it can start with.
    checkpoints = runtime_checkpoints or bundled_checkpoints
    features = present("data/features*/text.pt") or present("checkpoints/text.pt")
    episodes = present("data/episodes/**/*.npz")
    manifests = present("data/manifests/train_episodes.json") and present("data/manifests/eval_layouts.json")
    replay = present("dashboard/data.js") and present("dashboard/media/*.mp4")
    runtime = all(modules.values())
    # A live arcade can run any available policy; a complete primary result
    # requires all four conditions across three seeds.
    live = runtime and features and len(checkpoints) >= MIN_LIVE_CHECKPOINTS
    trainable = runtime and episodes and manifests
    status = {
        "python": sys.version.split()[0],
        "runtime_modules": modules,
        "cached_features": features,
        "raw_episodes": episodes,
        "manifests": manifests,
        "checkpoints_found": len(checkpoints),
        "runtime_checkpoints_found": len(runtime_checkpoints),
        "bundled_checkpoints_found": len(bundled_checkpoints),
        "expected_primary_checkpoints": EXPECTED_PRIMARY_RUNS,
        "replay_ready": replay,
        "live_arcade_ready": live,
        "training_ready": trainable,
    }
    if args.json:
        print(json.dumps(status, indent=2, sort_keys=True))
    else:
        print("LangBridge preflight")
        print(f"  Replay evidence: {'READY' if replay else 'MISSING'}")
        print(f"  Live arcade:    {'READY' if live else 'NOT READY'}")
        print(f"  Training:       {'READY' if trainable else 'NOT READY'}")
        print(f"  Checkpoints:    {len(checkpoints)} available / {EXPECTED_PRIMARY_RUNS} for the full primary sweep")
        if bundled_checkpoints and not runtime_checkpoints:
            print("  Note: serve.py will hydrate bundled checkpoints for the live arcade.")
        if not runtime:
            missing = ", ".join(name for name, ok in modules.items() if not ok)
            print(f"  Missing runtime modules: {missing}")
        if not features:
            print("  Missing cached features: run collection and scripts/cache_features.py first.")
        if not episodes:
            print("  Missing raw episodes: collect them before training can be reproduced.")
        if not live:
            print("  Use dashboard/playground.html replay mode until all live artifacts are restored.")
    return 0 if (live or not args.strict) else 1


if __name__ == "__main__":
    raise SystemExit(main())
