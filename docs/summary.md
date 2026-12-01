# LangBridge: research summary (status as of 2026-12-02, work in progress)

**Hypothesis.** Correctly labelled Panda demos of *red cube → right tray* let a Sawyer that never saw that
combination execute it. The pre-registered competing explanation is that extra source trajectories help
regardless of labels, which is tested with shuffled-label and blank-label source controls on identical
trajectories, batch order and update schedule.

**Nearest prior work** (docs/related_work.md). RT-X "emergent skills" and ZETA (cross-embodiment transfer);
held-out object×destination pairs within one embodiment (Robust Skills/Brittle Grounding, ACT-VLA, Stable Language
Guidance); fixed-scene instruction sensitivity (LIBERO-CF, STAGE/SAT-Bench). None of the papers I found pairs a held-out
task×embodiment cell with a matched source-language-label control, which is the pre-registered differentiator.

## Measured so far

| Item | Result |
|---|---|
| LIBERO Spatial, public `lerobot/smolvla_libero@1611e7b`, 10 tasks × 10 episodes, seed 1000 | **85/100 (85%)** |
| Scripted expert on the 50 frozen test layouts × 4 instructions, first attempt | Panda **200/200**, Sawyer **200/200** |
| Demonstrations (scripted simulation data, data v2) | 1,040/1,040 accepted, 0 rejected attempts |
| Overfit check, fixed 64-sample batch | Huber 0.588 → 0.061; only the intended robot's parameters update |
| Dev layouts, Sawyer-only, seed 17, seen combinations (30 rollouts each) | 256 px / small head **3/30** · 384 px / small head **7/30** · 384 px / larger head, 8k steps **11/30** |

Dev numbers are for recipe selection only (seen combinations; the held-out combination is not used for selection).
They come from one training seed and 10 layouts, so differences between rows are suggestive, not established.

## Not run yet

The main comparison (conditions 1–5, 3 seeds, 50 test layouts), the LoRA ablation, the 5/20-demo data-efficiency
curve, the world-model recovery experiment, and the small LIBERO fine-tune check. **There is no result on the research
question yet.** The joint (Panda + Sawyer, correct labels) dev test is in progress.

## A bug that invalidated the first data

robosuite grippers keep an accumulated command in a Python attribute that `reset()` does not clear. Rollouts started with
whatever the previous rollout left behind, and the simulator-state hash did not cover it. It was found when the policy
commanded "close" at step 4 on most dev layouts. The fix zeroes it in `set_layout()` and includes it in `state_hash()`. All
earlier data, features, runs and pilot numbers were discarded and regenerated (docs/embodiments.md, item 5).

## Limits

- Fusion is late (frozen image and text encoded separately, fused by a trained head), unlike SmolVLA's joint prefix.
- Compute is one Apple M2 (8 GB, MPS); the full sweep has not been re-timed with the final recipe.
- Only the red→right split is defined so far; the other three held-out splits are not run.
