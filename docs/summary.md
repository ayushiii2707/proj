# LangBridge: research summary (status as of 2026-12-03)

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

## Main experiment (primary stage complete: 4 conditions × 3 seeds × 50 test layouts)

Held-out Sawyer combination **red → right**, 0 target demos, success on 50 frozen test layouts (seeds 17 / 29 / 43):

| Condition | Per seed | Mean |
|---|---|---|
| Sawyer only | 20% / 10% / 34% | 21.3% |
| Joint, correct source labels | 32% / 32% / 34% | **32.7%** |
| Joint, shuffled source labels | 14% / 0% / 6% | 6.7% |
| Joint, blank source labels | 16% / 26% / 6% | 16.0% |

Paired layout-bootstrap contrasts (joint-correct minus X, pooled over seeds, 95% CI): vs Sawyer-only **+11.3 pp [+2.0, +20.7]**;
vs shuffled **+26.0 pp [+17.3, +35.3]**; vs blank **+16.7 pp [+8.0, +25.3]**.

**What this supports.** Correct labels beat both wrong and missing labels, and wrong labels are worse than no Panda data. The gain over
Sawyer-only meets the pre-registered +10 pp target but is not consistent across seeds (per-seed +12, +22, 0 pp) and Sawyer-only itself
varies from 10% to 34% across seeds.

**What it does not show.** The CIs reflect layout uncertainty for three trained seeds, not training-seed variation. Absolute competence is
modest (about 26-33% mean seen-combination success on the test scenes). The vision-only and matched-compute controls were still running when this was written (the README shows the current state), and the 5/20-demo budgets were **not run**, so the
"labels, not extra trajectories" claim rests on the shuffled and blank controls alone. Full tables, failure labels and denominators: `results/REPORT.md`.

## Side experiments

- **LoRA ablation** (reduced 1,500-step matched schedule, seed 17, dev layouts): LoRA on the vision encoder gave dev action Huber 0.0748 vs 0.0760 frozen
  and 0/30 vs 2/30 closed-loop seen success, at about 4× the training time. No benefit observed at this scale; not a claim about LoRA in general.
- **World model** (blue → right, disturbed cube): predicts held-out future latents better than copying the current frame (26–67% lower error), but reranking
  candidates with it did **not** improve recovery (VLA 7/50, VLA + WM 4/50, shuffled-action WM 7/50; CIs include zero).

## Not run

The 5/20-demo data-efficiency curve, and the other three held-out splits.

## A bug that invalidated the first data

robosuite grippers keep an accumulated command in a Python attribute that `reset()` does not clear. Rollouts started with
whatever the previous rollout left behind, and the simulator-state hash did not cover it. It was found when the policy
commanded "close" at step 4 on most dev layouts. The fix zeroes it in `set_layout()` and includes it in `state_hash()`. All
earlier data, features, runs and pilot numbers were discarded and regenerated (docs/embodiments.md, item 5).

## Limits

- Fusion is late (frozen image and text encoded separately, fused by a trained head), unlike SmolVLA's joint prefix.
- Compute is one Apple M2 (8 GB, MPS). A power loss interrupted one dev run.
- Recipe selection used one seed and 30 rollouts per setting.
- Sawyer training data has only 40 layouts, which likely caps competence.
