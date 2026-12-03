# LangBridge: cross-robot language transfer (Panda → Sawyer)

**Question.** Can a Sawyer arm execute an instruction combination it has never demonstrated on its own body
(*"Put the red cube in the right tray."*) after that combination was demonstrated **only on a Franka Panda**?
And is any gain caused by the **correct source-robot language labels**, or just by the **extra source trajectories**?

This repository is a complete, reproducible study in simulation: the benchmark, a scripted-expert dataset, a vision-language-action (VLA) policy
trained from scratch on top of a frozen SmolVLM2 backbone, a pre-registered set of controls, the full evaluation with confidence intervals,
side experiments (LoRA, a learned world model, a public LIBERO baseline), a 3D results site, and an arcade that runs the real trained policies.

- Related work and pre-registration: [docs/related_work.md](docs/related_work.md)
- Claim boundaries and confirmatory decision gates: [docs/PROTOCOL.md](docs/PROTOCOL.md)
- Embodiments, scene frame, success definition, engineering fixes: [docs/embodiments.md](docs/embodiments.md)
- Measured results, generated from logs: [results/REPORT.md](results/REPORT.md)
- Research summary: [docs/summary.md](docs/summary.md)

## Contents

1. [Results at a glance](#results-at-a-glance)
2. [Research questions and pre-registration](#research-questions-and-pre-registration)
3. [Experimental design](#experimental-design)
4. [The benchmark (simulator, scene, success definition)](#the-benchmark)
5. [The dataset](#the-dataset)
6. [Model architecture](#model-architecture)
7. [How it was trained](#how-it-was-trained)
8. [Evaluation protocol and statistics](#evaluation-protocol-and-statistics)
9. [Results in detail](#results-in-detail)
10. [Side experiments](#side-experiments)
11. [Limitations and threats to validity](#limitations-and-threats-to-validity)
12. [Related work](#related-work)
13. [Reproduce it](#reproduce-it)
14. [Repository map](#repository-map)
15. [Checkpoints, data and what is not in git](#checkpoints-data-and-what-is-not-in-git)
16. [The 3D site and the arcade](#the-3d-site-and-the-arcade)
17. [Acknowledgements and licenses](#acknowledgements-and-licenses)

## Results at a glance

![Experiment pipeline](docs/figures/pipeline.png)

<!-- RESULTS:START -->
### Held-out Sawyer task *red → right*, 0 target demos (50 frozen test scenes per seed)

![Held-out success by condition](docs/figures/results.png)

| Condition | seed 17 | seed 29 | seed 43 | mean held-out success | mean seen-task success |
|---|---|---|---|---|---|
| Sawyer only (baseline) | 10/50 (20.0%) | 5/50 (10.0%) | 17/50 (34.0%) | **21.3% (k=3)** | 28.9% |
| Joint, correct labels | 16/50 (32.0%) | 16/50 (32.0%) | 17/50 (34.0%) | **32.7% (k=3)** | 33.1% |
| Joint, shuffled labels | 7/50 (14.0%) | 0/50 (0.0%) | 3/50 (6.0%) | **6.7% (k=3)** | 26.4% |
| Joint, blank labels | 8/50 (16.0%) | 13/50 (26.0%) | 3/50 (6.0%) | **16.0% (k=3)** | 26.7% |
| Vision only (no language) | 0/50 (0.0%) | not run yet | not run yet | **0.0% (k=1)** | 9.3% |
| Sawyer only, matched compute | not run yet | not run yet | not run yet | **not run yet** | – |

Paired layout-bootstrap contrasts (10,000 draws, 95% CI, pooled over the seeds that finished; **layout uncertainty only, not training-seed variation**). Per-seed differences are in [`results/REPORT.md`](results/REPORT.md).

| Joint-correct minus | difference (pp) | 95% CI | seeds |
|---|---|---|---|
| Sawyer only (baseline) | **+11.3** | [+2.0, +20.7] | 3 |
| Joint, shuffled labels | **+26.0** | [+17.3, +35.3] | 3 |
| Joint, blank labels | **+16.7** | [+8.0, +25.3] | 3 |
| Vision only (no language) | **+32.0** | [+20.0, +46.0] | 1 |
| Sawyer only, matched compute | not run yet | | |

Controls finished so far: vision-only 1/3 seeds, matched compute 0/3 seeds (this block is regenerated from the logs by `scripts/update_readme.py`).

**How to read it.** A positive language-transfer claim needs joint-correct to beat **both** joint-shuffled and joint-blank, consistently across seeds, and the controls test whether the gain is explained by extra trajectories or extra updates instead of correct words. The target of +10 pp over Sawyer-only is an engineering target, not an outcome.
<!-- RESULTS:END -->

Full tables with denominators, per-seed secondary metrics, latency and compute are in [`results/REPORT.md`](results/REPORT.md) (generated from the rollout logs by `scripts/report.py`).

## Research questions and pre-registration

The design and endpoints were fixed before the sweep was trained ([`docs/related_work.md`](docs/related_work.md)).

| # | Question | How it is answered |
|---|---|---|
| **RQ1** | Does a Sawyer policy trained on Panda demos of *red → right* (and Sawyer demos of the other three combinations) execute *red → right* on the Sawyer? | Held-out success of joint-correct vs the Sawyer-only baseline at **0 target demos** (primary endpoint). |
| **RQ2** | If it helps, is it the **correct language labels** or just extra Panda trajectories? | The *same* Panda trajectories, batch order and update schedule with **shuffled** labels and with **blank** labels. A positive language-transfer claim needs joint-correct > joint-shuffled **and** > joint-blank, consistently across seeds. |
| **RQ3** | Is the gain explained by language at all, or by seeing extra data / more updates? | Controls: **vision-only** (all instructions blank, all data) and **Sawyer-only with matched compute** (same number of updates). |
| **RQ4** | Where do the policies fail? | Non-exclusive failure labels from a privileged evaluator: never grasped, dropped, wrong cube, wrong tray, timeout. |
| **RQ5 (secondary)** | Does an action-conditioned latent world model help the VLA recover from a disturbance? | 3-method closed-loop recovery experiment (VLA alone, VLA + world model, VLA + shuffled-action world model). |
| **RQ6 (secondary)** | Does LoRA on the vision encoder help versus a frozen backbone? | Matched reduced-schedule ablation. |

Pre-registered endpoints: **primary** = Sawyer closed-loop success on *red → right* at 0 target demos, reported as n/N per seed;
**primary contrasts** = joint-correct minus {Sawyer-only, joint-shuffled, joint-blank} in percentage points with a paired layout bootstrap (95%);
**engineering target** (a target, not an outcome) = at least +10 pp over Sawyer-only.
The narrow claim the design can support: *whether correct source-robot language labels, as opposed to extra source trajectories, cause the target robot to execute a held-out object–destination composition, in a controlled two-arm simulation.*
No priority claim is made beyond "this control was not found in the papers surveyed" ([related work](#related-work)).

## Experimental design

| | Panda (source, embodiment 0) | Sawyer (target, embodiment 1) |
|---|---|---|
| Role | teacher: demonstrates all four instructions | student: demonstrates only three; **never** *red → right* (at 0 target demos) |
| Training demos | 400 (100 layouts × 4 instructions) | 120 (40 layouts × 3 seen instructions) |
| Reserved target demos | n/a | 40 *red → right* demos (first 5 / 20 layouts) for the 5/20-demo budgets, **not used at 0 demos** |

The four instructions are the 2 × 2 grid {red, blue} × {left, right} (*"Put the {color} cube in the {tray} tray."*). The held-out cell is **red → right on the Sawyer**.

Training conditions (all use identical Sawyer data and the identical Sawyer sample stream; the seed fixes model init and both RNG streams):

| Condition | Sawyer data | Panda data | Instruction text given to the policy |
|---|---|---|---|
| `sawyer_only` | 120 seen-combination demos | none | correct |
| `joint_correct` | same | 400 demos | **correct** |
| `joint_shuffled` | same | same 400 demos | balanced permutation of the Panda labels (112/400 happen to stay correct; each instruction still appears 100×) |
| `joint_blank` | same | same 400 demos | Panda instructions replaced by a blank token (Sawyer keeps correct labels) |
| `vision_only` | same | same 400 demos | **every** instruction (Sawyer and Panda) blank |
| `sawyer_only_matched` | same | none | correct, but draws 128 Sawyer samples per step so total compute matches the joint models |

Seeds: 17, 29, 43. Held-out budgets: 0 (run), 5 and 20 (not run).

## The benchmark

Two cubes (red, blue), two identical grey trays (left, right), one shared overhead camera, two arms. Details and measured values: [`docs/embodiments.md`](docs/embodiments.md), [`results/bench/embodiments.json`](results/bench/embodiments.json).

- **Simulator:** robosuite 1.4.0 on MuJoCo 3.1.6 (3.8 rejects the Sawyer head mesh, so it is pinned). Controller `OSC_POSITION` (delta), 20 Hz, 200-step horizon.
- **Embodiments:** Panda (PandaGripper) and Sawyer (RethinkGripper). Both take the same 4-D action `[dx, dy, dz, grip]` in [-1, 1] (±1 → ±5 cm target offset per step; gripper −1 open / +1 close) but are treated as **two embodiments**: different step response, **opposite gripper joint sign convention**, different start pose. Each has its own proprio/action normalisation, state adapter and action head.
- **Scene frame:** table top z = 0.80 m, +x away from the robot, **+y is the robot's left**. Left tray at (0.10, +0.24), right tray at (0.10, −0.24) (inner 12 × 12 cm, 3 cm walls). Cubes are 4 cm, spawned uniformly in x ∈ [0.00, 0.17], y ∈ [−0.12, 0.12], ≥ 8 cm apart; colour is independent of position.
- **Camera:** `sharedview`, pos (−0.12, 0, 1.85) looking at (0.12, 0, 0.80), fovy 38°, 384 × 384 px, with a JPEG (q = 90) round-trip applied identically at train and test time.
- **Policy observations:** one RGB frame, the instruction, and 9-D proprioception (end-effector position 3, quaternion 4, gripper joints 2). It never sees object poses, episode IDs or layout IDs.
- **Success (privileged evaluator only):** the instructed cube is inside the instructed tray footprint, is not grasped, and has speed < 2 cm/s, **all for 10 consecutive steps within 200 steps**. Same code for both arms ([`xemb/env.py`](xemb/env.py) `Evaluator`).
- **Failure labels (non-exclusive):** `wrong_object`, `wrong_tray`, `no_grasp`, `dropped`; the residual is `timeout`.

Engineering fixes found and documented before any reported number (one of them invalidated and forced re-collection of the first dataset): a MuJoCo version pin, a locked Sawyer base joint (contact exclusion), tray render groups, camera sample timing, and a gripper command accumulator that leaked across resets ([`docs/embodiments.md`](docs/embodiments.md)).

## The dataset

Scripted simulation data from a privileged-state expert ([`xemb/expert.py`](xemb/expert.py)): phases *approach → descend → grasp → lift → transport → lower → release → retreat*, with per-episode waypoint jitter and action noise 0.1 for diversity. **No human demonstrations; no real-robot data.**

| Split | Robot | Layouts | Instructions | Episodes | Frames | Used for |
|---|---|---|---|---|---|---|
| `P` train | Panda | 100 (seeds 100000+) | 4 | 400 | 44,397 | source demonstrations |
| `S` train | Sawyer | 40 (seeds 200000+) | 4 (3 used at 0 demos) | 160 | 19,435 | target demonstrations (120 seen + 40 reserved) |
| `D` dev | Sawyer | 20 (seeds 300000+) | 4 | 80 | 9,728 | checkpoint and recipe selection (seen combinations only) |
| `T` test | Sawyer | 50 (seeds 400000+) | 4 | 200 | 24,365 | final closed-loop evaluation (frozen) |
| `T` test | Panda | 50 | 4 | 200 | 22,311 | expert-readiness check only |
| **Total** | | | | **1,040** | **120,236** | 1,040 / 1,040 attempts accepted, 0 rejected |

- **Splits are by layout**, decided *before* instruction variants are generated, and seed ranges are disjoint; all four instruction variants of a layout live in the same split ([`xemb/splits.py`](xemb/splits.py)).
- **Per-episode file** (`data/episodes/<robot>/<layout>_<color>_<tray>.npz`): JPEG-encoded 384-px frames, 9-D proprioception, 4-D actions, and privileged cube positions (privileged data is never given to the policy).
- **Manifests** with per-episode SHA-256 and the initial simulator-state hash: [`data/manifests/train_episodes.json`](data/manifests/train_episodes.json) (`sha256 96a0e825d555da06926002c9e6e2ff6f2d66e3d09f2a7d3304cbe5ae5387b5f6`), [`data/manifests/eval_layouts.json`](data/manifests/eval_layouts.json) (`ded01bd7661a7bb9f0c776454c770222d32c79544f9d44c1aee9dec88ced43e8`). Every evaluation reset is checked against the manifest hash.
- **Expert readiness** (engineering check): on the 50 frozen test layouts × 4 instructions the expert succeeds **200/200 on Panda and 200/200 on Sawyer** on the first attempt ([`results/bench/expert_check.json`](results/bench/expert_check.json)).
- **Cached features:** the frozen backbone encodes every frame once (36 visual tokens × 960, float16), about 6.8 GB for all frames (not in git); instruction embeddings are cached in `text.pt` (included in [`checkpoints/`](checkpoints)).
- **World-model data** (side experiment): 150 noisy rollouts on 150 extra layouts plus 50 held-out disturbed rollouts, manifest in [`data/manifests/wm_episodes.json`](data/manifests/wm_episodes.json).
- Collection took about 15 minutes in total; regenerate with `python scripts/collect.py`.

## Model architecture

![Policy architecture](docs/figures/architecture.png)

- **Frozen backbone** (HuggingFaceTB/SmolVLM2-500M-Video-Instruct, the same weights and truncation depth as SmolVLA): images go through the vision encoder + connector; the instruction goes through the first 16 language-model layers. They are encoded **separately** (late fusion, a documented simplification relative to SmolVLA's joint prefix) so image features can be cached once and reused across conditions that differ only in text.
- **Trained from scratch** ([`xemb/policy.py`](xemb/policy.py), `XEmbPolicy`): LayerNorm + linear projections of visual and text tokens to d = 384, learned positional and token-type embeddings, a robot-specific MLP state adapter, an embodiment embedding, 8 learned action queries, and a **6-layer, 6-head, pre-norm transformer** (GELU MLP 4d, dropout 0.1) with full self-attention over `[text | vision | state | embodiment | queries]`.
- **Per-robot parts:** proprio/action normalisation (fit on training data only), the state adapter, and the action head (`Linear(384 → 4)`). Everything else is shared across robots.
- **Output:** an 8-step × 4-D action chunk (normalised, then denormalised with the acting robot's statistics). The first 4 steps are executed, then the policy observes again and replans (chunked closed-loop control).
- **Size:** 11,727,752 trainable parameters. LoRA adapters add 589,824 in the LoRA ablation only.
- An optional trained spatial-softmax **keypoint branch** exists in the code and was tested during recipe selection; it did **not** help and is not used in the sweep.

## How it was trained

| Item | Value |
|---|---|
| Objective | masked Huber (δ = 1) on the normalised 8-step action chunk; steps past the end of an episode are masked |
| Optimizer | AdamW, lr 1e-3, weight decay 1e-4, grad-clip 1.0 |
| Schedule | 200-step linear warm-up, cosine decay to 0, **8,000 steps** |
| Batch | 64 Sawyer frames per step; joint conditions add 64 Panda frames (128 total) |
| Matched schedule | Sawyer and Panda sample streams come from separate RNGs seeded only by `--seed`; the model init uses the same seed. `joint_correct`, `joint_shuffled`, `joint_blank` and `vision_only` therefore see **identical frames in identical order** and differ only in the text label. `sawyer_only` uses the identical Sawyer stream. |
| Checkpoint selection | best **dev** seen-combination action error, evaluated every 500 steps. **Test layouts are never used for selection.** |
| Seeds | 17, 29, 43 |
| Hardware | one Apple M2 (8 GB, PyTorch MPS), backbone in fp16; about 70–80 minutes per run |
| Recipe choice | made on 10 of the 20 dev layouts with seen combinations only (table below), one seed, 30 rollouts per setting |

Recipe selection (10 dev layouts × 3 seen combinations, success n/30):

| Setup | Success |
|---|---|
| 256 px (16 tokens), small head | 3/30 |
| 384 px (36 tokens), small head | 7/30 |
| 384 px, larger head (d = 384, 6 layers), 8k steps | **11/30** |
| + Panda data (joint, correct labels) | 11/30 |
| + trained keypoint branch (run interrupted at 6k of 8k steps) | 8/30 |

The weak point of the policy is approach precision (failed grasps close a median 4 cm sideways of the cube, successful ones 1.5 cm). With only 40 Sawyer layouts, limited layout diversity is the leading untested explanation, so the sweep runs at roughly 26-33% mean seen-combination success on the test scenes (see the table above). This is a stated limitation.

## Evaluation protocol and statistics

- For every one of the 50 frozen test layouts, all four instructions run as four independent rollouts from the **identical reconstructed simulator state** (hash-verified), so the instruction is the only variable. The policy keeps no history beyond its action queue.
- Replanning: predict 8 actions, execute 4, observe, replan. 200-step horizon.
- Primary metric: held-out success (*red → right*), reported as n/50 per seed. Also reported: seen-combination success, four-instruction-per-layout success, destination-switch and object-switch pairs, failure labels, latency and compute.
- **Uncertainty:** paired bootstrap resampling whole layout IDs (10,000 draws, 95% CI), with all conditions, instructions and seeds of a layout kept together. These intervals reflect **layout** uncertainty for the trained seeds, **not training-seed variation**; per-seed differences are listed separately.

## Results in detail

![How held-out rollouts fail](docs/figures/failures.png)

- Wrong labels hurt: shuffled and blank Panda labels land at or below the Sawyer-only baseline, and also reduce seen-task success.
- The dominant failure is **never grasped** (approach precision), not choosing the wrong cube or tray.
- Per-seed variation of Sawyer-only is large (10% to 34%), so the gain of joint-correct over Sawyer-only is not consistent across seeds even though the pooled interval clears zero. The cleaner evidence is joint-correct vs shuffled/blank.

## Side experiments

**Public LIBERO baseline (pipeline proof).** The public `lerobot/smolvla_libero@1611e7b` checkpoint evaluated on LIBERO-Spatial (10 tasks × 10 episodes): **85/100 (95% CI 76.7–90.7)**. A 40-step small fine-tune on `lerobot/libero@a1aaacb` changed only the intended tensors (action expert/projection 122/156 changed; language model 0/147; vision encoder 0/197), and a fresh-process reload drove a closed-loop rollout ([`results/libero/`](results/libero)).

**LoRA ablation (reduced matched schedule, seed 17, 10 dev layouts).** Rank-8 LoRA on the vision encoder's attention (48 modules, 589,824 parameters), activation checkpointing:

| | Frozen | LoRA |
|---|---|---|
| Dev seen-combination action Huber (offline, all 20 dev layouts) | 0.0760 | 0.0748 |
| Closed-loop dev seen success (10 layouts × 3 combinations) | 2/30 | 0/30 |
| Train time / peak memory | 31 min / 2.27 GB | 130 min / 4.31 GB |

No benefit observed at this scale (an observation about this schedule, not about LoRA in general).

**World model + replanning (blue → right, a seen combination; cube shifted 7 cm at step 12).** A per-token PCA latent (16 × 36 = 576-d) with a residual-MLP, action-conditioned dynamics model for horizons 1/4/8. It predicts held-out future latents far better than copying the current frame (26%, 56%, 67% lower error at h = 1, 4, 8), and its error rises when actions are scrambled, so it uses them. **It did not improve closed-loop recovery:** VLA alone 7/50, VLA + world-model reranking (8 candidates) 4/50, VLA + shuffled-action world model 7/50; all paired intervals include zero ([`results/worldmodel/`](results/worldmodel)). Reranking adds about 4 ms per call (VLA alone p50 64 ms, with reranking p50 68 ms on the M2).

## Limitations and threats to validity

- **Simulation only, scripted-expert data.** No real robots, no human demonstrations; success is judged by a privileged simulator referee.
- **Weak target-robot competence.** Mean seen-combination success is only about 26-33% across conditions, limited by only 40 Sawyer training layouts; the held-out comparison therefore has a low ceiling and modest power.
- **Three seeds, 50 test scenes per seed.** The bootstrap interval covers layout variation only, not training-seed variation; the Sawyer-only baseline varies from 10% to 34% across seeds.
- **Late fusion** (frozen image and text encoded separately) differs from SmolVLA's joint prefix; a joint-prefix model could behave differently.
- **Single held-out cell** (*red → right*) and a single task family; the other three held-out splits were not run.
- **Not run:** the 5- and 20-demo data-efficiency curve; the world-model recovery experiment covers one task; the LoRA ablation uses a reduced schedule; recipe selection used one seed.
- **Compute:** one Apple M2 (8 GB). A power loss interrupted one early dev run; the first dataset was discarded after a simulator state-leak bug was found (documented in [`docs/embodiments.md`](docs/embodiments.md)).

## Related work

A survey table of the closest papers (RT-X emergent skills, ZETA, held-out object × destination pairings, LIBERO variants, counterfactual relabeling) and the pre-registered differentiator are in [`docs/related_work.md`](docs/related_work.md). The survey is not exhaustive. The design point is a **matched source-language-label control** (shuffled/blank labels on identical source trajectories) for a **held-out task × embodiment cell**; no surveyed paper reported that exact control.

## Reproduce it

Pinned environment: Python 3.12, torch 2.15 (MPS), lerobot 0.7.0, hf-libero 0.1.5, robosuite 1.4.0, **mujoco 3.1.6**, transformers 5.22.2 (full lock in `requirements.lock.txt`).

```bash
uv venv -p 3.12 .venv && source .venv/bin/activate
uv pip install "lerobot[smolvla,dataset]==0.7.0" scipy peft
uv pip install --no-deps hf-libero==0.1.5 robosuite==1.4.0 bddl==1.0.1
uv pip install mujoco==3.1.6 hydra-core easydict einops thop matplotlib cloudpickle opencv-python termcolor future numba gymnasium "imageio[ffmpeg]"
```

Before running a heavyweight command, inspect the available artifacts:

```bash
python scripts/preflight.py
```

It distinguishes evidence-backed replay from a checkpoint-backed live arcade
and reports exactly which dependencies, episodes, cached features, or weights
are missing.

Validate that the dashboard and arcade replay match the committed evidence:

```bash
python scripts/validate_artifacts.py
```

The same lightweight checks run on every GitHub push and pull request. Locally,
use `make check` for the syntax and evidence gate, `make replay` for the
checkpoint-free arcade, and `make arcade` once the simulator runtime is ready.

For the exact folders needed to restore live policies or reproduce the sweep,
see [docs/ARTIFACT_RECOVERY.md](docs/ARTIFACT_RECOVERY.md).

| Step | Command |
|---|---|
| LIBERO Spatial eval (public checkpoint) | `scripts/libero_eval.sh "[0,1,2,3,4,5,6,7,8,9]" 10 results/libero/spatial_full` |
| LIBERO fine-tune + fresh-process reload + rollout | `scripts/libero_finetune.sh` |
| Collect expert data + frozen manifests | `python scripts/collect.py` |
| Reachability + expert sanity check | `python scripts/check_expert.py --n 5` |
| Cache frozen-backbone features | `XEMB_RES=384 python scripts/cache_features.py` |
| Overfit sanity check | `python scripts/train.py --overfit --condition sawyer_only` |
| Train one condition | `XEMB_RES=384 python scripts/train.py --condition joint_correct --seed 17 --budget 0 --steps 8000 --d 384 --layers 6` |
| Full sweep (train + eval, resumable) | `scripts/sweep.sh primary` (then `controls`, `budgets`) |
| Closed-loop evaluation | `XEMB_RES=384 python scripts/evaluate.py --run runs/red-right/b0/joint_correct/s17` |
| LoRA ablation | `scripts/run_lora_ablation.sh` |
| World-model data, training, recovery eval | `python scripts/collect_wm.py` then `scripts/run_worldmodel.sh` |
| Report, figures, README tables, site data | `python scripts/report.py && python scripts/make_figures.py && python scripts/make_dashboard_data.py && python scripts/update_readme.py` |
| Clips / split-screen demo | `python scripts/make_clips.py`; `python scripts/make_demo.py --run <run> --layouts T033,T003` |
| Report | `python scripts/report.py` |
| Interactive playground (run policies, compare conditions on one scene, drive the robot yourself, audit the numbers) | `python scripts/serve.py --port 8770` serves the whole game site at http://localhost:8770/ (a short tour plays on first visit) and the arcade at /playground.html. Run it from a normal terminal (the simulator's renderer needs a GUI session). Needs the trained checkpoints (`runs/**/best.pt`, not in git) and cached text features, so reproduce them with the sweep first |
| Evidence-backed dashboard and arcade replay (works without checkpoints) | `python scripts/serve_replay.py` then open http://localhost:8765. Watch/Versus/Audit use committed rollouts and videos; live policy and teleoperation remain unavailable until the full runtime passes `scripts/preflight.py`. |
| Dashboard data refresh | `python scripts/make_dashboard_data.py`, then use `python scripts/serve_replay.py` |

### Bundled live policies

The repository now includes two seed-17 checkpoints: `joint_correct` and
`sawyer_only`, plus their cached text features. `scripts/serve.py` copies these
tracked artifacts into the ignored runtime layout on first launch, so the
arcade can discover them without a manual `cp` step. This is enough for a
two-policy live demonstration; it is **not** the complete 12-checkpoint primary
sweep, and raw collection episodes are still required to reproduce training.

The sweep pauses before each new run while `logs/PAUSE` exists (so other GPU jobs can run). Wall-clock on one M2: about 70–80 minutes per training run plus about 15–20 minutes of evaluation.

## Repository map

```
xemb/                  library: env.py (simulator, evaluator), expert.py, splits.py, backbone.py, policy.py, data.py
scripts/               collect, check_expert, cache_features, train, evaluate, sweep.sh, LoRA, world model,
                       report.py, make_figures.py, make_dashboard_data.py, update_readme.py, serve.py (arcade server)
data/manifests/        frozen, hashed split manifests (train, eval layouts, world-model episodes)
results/               REPORT.md, rollouts/*.jsonl (one row per test rollout), bench/, libero/, worldmodel/, demo/
runs/                  per-run train_log.json (checkpoints are not in git, except the two in checkpoints/)
checkpoints/           two trained policies + train logs + cached instruction features (see below)
docs/                  related_work.md, embodiments.md, summary.md, figures/
dashboard/             the 3D results site and the arcade (index.html, playground.html, scene.js, tour.js, vendored three.js, fonts)
```

## Checkpoints, data and what is not in git

- **In git:** [`checkpoints/joint_correct_s17_best.pt`](checkpoints/joint_correct_s17_best.pt) and [`checkpoints/sawyer_only_s17_best.pt`](checkpoints/sawyer_only_s17_best.pt) (46.9 MB each) with their `train_log.json` and `text.pt`; all manifests; every rollout log; per-run training logs; all figures.
- **Not in git (regenerate with the commands above):** raw episodes (3.3 GB), cached features (6.8 GB), and the other checkpoints (about 47 MB each).

To use the two checkpoints with the evaluator and the arcade:

```bash
mkdir -p runs/red-right/b0/joint_correct/s17 runs/red-right/b0/sawyer_only/s17 data/features_r384
cp checkpoints/joint_correct_s17_best.pt runs/red-right/b0/joint_correct/s17/best.pt
cp checkpoints/joint_correct_s17_train_log.json runs/red-right/b0/joint_correct/s17/train_log.json
cp checkpoints/sawyer_only_s17_best.pt runs/red-right/b0/sawyer_only/s17/best.pt
cp checkpoints/sawyer_only_s17_train_log.json runs/red-right/b0/sawyer_only/s17/train_log.json
cp checkpoints/text.pt data/features_r384/text.pt
```

## The 3D site and the arcade

`python scripts/serve.py --port 8770` serves everything at **http://localhost:8770/**:

- **`/` The 3D lab:** a scroll-driven site with a revolving turntable diorama (the Panda demonstrates *red → right*, then the Sawyer repeats it), a chapter wheel, and every table, bar and video generated from the logs. A short guided tour plays on the first visit.
- **`/playground.html` The arcade:** runs the **real simulator and the real trained policies**: watch one policy on any test layout (or custom cube positions), run several conditions head to head on the same scene, drive the robot yourself with the keyboard (judged by the same referee), and audit every headline number by recomputing it from the raw logs and checking the manifest hashes. Run `serve.py` from a normal terminal (the renderer needs a GUI session). A rollout takes tens of seconds on CPU while a training job runs, a few seconds on the GPU.

The static pages also work without the server (the arcade needs it).

## Acknowledgements and licenses

Built on SmolVLM2 / SmolVLA and LeRobot (Hugging Face), LIBERO, robosuite, and MuJoCo. The site uses three.js (MIT license, vendored in `dashboard/vendor/`) and the Space Grotesk and JetBrains Mono fonts (SIL Open Font License, in `dashboard/fonts/`). Public model and dataset revisions are pinned above.
