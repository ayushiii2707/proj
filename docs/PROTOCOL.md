# LangBridge decision protocol

This document defines what the current experiment can claim and what must be
completed before a stronger claim is made. It is deliberately separate from
the dashboard so a missing artifact or attractive visualization cannot change
the decision rule after results are known.

## Question

Can correctly labelled Panda demonstrations cause a Sawyer to execute the
held-out `red -> right` object--destination composition when the Sawyer has
zero target demonstrations of that composition?

## Primary estimand

For each independently trained seed, measure closed-loop Sawyer success on the
50 frozen held-out layouts. The primary estimand is the mean percentage-point
difference between `joint_correct` and each comparator:

- `sawyer_only` -- no Panda trajectories;
- `joint_shuffled` -- identical Panda trajectories with balanced incorrect
  language labels;
- `joint_blank` -- identical Panda trajectories with language removed;
- `vision_only` -- no language for either embodiment; and
- `sawyer_only_matched` -- target-only data with the joint-model update budget.

The final two controls are planned and must remain visibly marked **not run**
until their checkpoints, rollout logs, and manifests exist.

## Confirmatory decision gate

Call the evidence *consistent with language-mediated cross-embodiment
transfer* only when all of the following hold:

1. The three existing source-label comparators and the two planned controls
   have completed the declared seed count and frozen-layout evaluation.
2. `joint_correct` improves over both shuffled and blank labels in the
   seed-level analysis, not only in a layout bootstrap pooled across seeds.
3. The improvement is not explained by matched compute or removal of target
   language.
4. Every evaluated checkpoint passes a fresh-process reload check, and each
   rollout file matches its frozen manifest hash.
5. The report includes every completed seed, including failures and interrupted
   runs; no seed is removed after observing held-out performance.

Before those gates pass, the appropriate language is: **suggestive evidence
from a controlled two-arm simulation**, not a general transfer claim.

## Secondary analyses

- Report success by seed, task, and failure class; never replace denominators
  with percentages alone.
- Treat 5/20-demo budgets, other held-out combinations, LoRA, and world-model
  experiments as exploratory unless they are run under their own frozen
  protocol.
- Report the exact software environment, VLM revision, data-manifest hashes,
  selected step, and whether the evaluation used CPU/MPS/GPU.

## Artifact gate

An experiment is reproducible only if the following are available together:

- the `best.pt` checkpoint and its training configuration;
- the matching cached text/image features or the raw episodes needed to build
  them;
- the train/evaluation manifests and rollout logs; and
- the pinned simulator and model environment.

If any item is absent, the dashboard must use replay mode and label it as such.
