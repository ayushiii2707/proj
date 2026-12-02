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
| LIBERO small fine-tune (40 steps, expert only) | only the intended tensors changed (expert/projection 122/156; language model 0/147; vision encoder 0/197); reload in a fresh process drove a closed-loop rollout (1/1) |
| Scripted expert, 50 frozen test layouts × 4 instructions, first attempt | Panda **200/200**, Sawyer **200/200** |
| Demonstrations (scripted simulation data, data v2) | 1,040/1,040 accepted, 0 rejected attempts |
| Overfit check, fixed 64-sample batch | Huber 0.588 → 0.061; only the intended robot's parameters update |

### Recipe selection on dev layouts (seen combinations, 30 rollouts per row, one seed)

| Setup | Success |
|---|---|
| 256 px (16 tokens), small head | 3/30 |
| 384 px (36 tokens), small head | 7/30 |
| 384 px, larger head (d=384, 6 layers), 8k steps | **11/30** |
| + Panda data (joint, correct labels) | 11/30 |
| + trained keypoint branch (interrupted at 6k/8k steps) | 8/30 |

Panda data and the keypoint branch did **not** help. Failed grasps close a median 4 cm sideways of the cube, successful ones 1.5 cm
(`scripts/diag_close.py`), so the weak point is approach precision. The Sawyer set has only 40 distinct layouts, so limited layout
diversity is the leading, untested explanation. The sweep therefore runs at ~37% seen-combination competence, a stated limitation:
the held-out comparison has a low ceiling and its power is limited.

## Main experiment

The pre-registered sweep (conditions 1–5 × seeds 17/29/43 × 50 test layouts, then the 5/20-demo budgets) is running with
`scripts/sweep.sh`. **Results are in `results/REPORT.md`, generated from the rollout logs. Anything not yet in that report was not run.**

## Not run

The LoRA ablation (needs an online, trainable vision encoder; not built) and the world-model recovery experiment (its precondition,
a working main comparison, was not met). The other three held-out splits.

## A bug that invalidated the first data

robosuite grippers keep an accumulated command in a Python attribute that `reset()` does not clear. Rollouts started with
whatever the previous rollout left behind, and the simulator-state hash did not cover it. It was found when the policy
commanded "close" at step 4 on most dev layouts. The fix zeroes it in `set_layout()` and includes it in `state_hash()`. All
earlier data, features, runs and pilot numbers were discarded and regenerated (docs/embodiments.md, item 5).

## Limits

- Fusion is late (frozen image and text encoded separately, fused by a trained head), unlike SmolVLA's joint prefix.
- Compute is one Apple M2 (8 GB, MPS). A power loss interrupted one dev run.
- Recipe selection used one seed and 30 rollouts per setting.
