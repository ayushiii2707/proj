# Artifact recovery checklist

The Git repository intentionally excludes large generated artifacts. This file
lists the smallest complete handoff needed for each capability.

## A. Restore the live arcade (fastest)

Copy these paths from a working machine into the same relative paths here:

```text
runs/red-right/b0/<condition>/s<seed>/best.pt
runs/red-right/b0/<condition>/s<seed>/train_log.json
data/features_r384/text.pt
```

For the currently reported primary sweep, `<condition>` is one of
`sawyer_only`, `joint_correct`, `joint_shuffled`, or `joint_blank`, and
`<seed>` is `17`, `29`, or `43` (12 checkpoints total). The local machine also
needs the pinned runtime from `requirements.lock.txt` and the frozen VLM model
cache required by `FrozenBackbone`.

Verify with:

```bash
python scripts/preflight.py --strict
python scripts/serve.py --port 8765
```

## B. Reproduce training and evaluations

In addition to A's runtime, restore either the original raw episodes or
regenerate them. Required source artifacts are:

```text
data/episodes/Panda/*.npz
data/episodes/Sawyer/*.npz
data/manifests/train_episodes.json
data/manifests/eval_layouts.json
```

Then run the exact order below from the repository root:

```bash
python scripts/collect.py               # only if episodes were not restored
XEMB_RES=384 python scripts/cache_features.py
scripts/sweep.sh primary controls
python scripts/make_dashboard_data.py
python scripts/validate_artifacts.py
```

Do not call a checkpoint equivalent to the reported one unless its manifest,
feature revision, training configuration, fresh-process reload check, and
rollout logs are retained with it.

## C. What to provide to continue this work

Any one of the following is useful:

1. A folder or archive containing `runs/**/best.pt` plus matching
   `train_log.json` files (restores live policy playback).
2. A folder or archive containing `data/episodes/` (enables reproducible
   feature caching and retraining).
3. Permission and a machine/runtime capable of installing the pinned MuJoCo /
   Robosuite stack and running the collection-plus-sweep pipeline.

The committed replay dashboard remains the honest fallback when none of those
artifacts are available.
