# LangBridge: cross-robot language transfer (Panda → Sawyer)

> Status: primary experiment complete (3 seeds); controls and demo-efficiency runs not run. See [docs/summary.md](docs/summary.md).

Question: can a Sawyer execute an instruction combination it has never seen on its own body
(red cube → right tray) after that combination was demonstrated only on a Franka Panda? And is any gain
caused by the **correct source-robot language labels**, or just by the extra source trajectories?

- Related work and pre-registration: [docs/related_work.md](docs/related_work.md)
- Claim boundaries and confirmatory decision gates: [docs/PROTOCOL.md](docs/PROTOCOL.md)
- Embodiments, scene frame, success definition, engineering fixes: [docs/embodiments.md](docs/embodiments.md)
- Measured results, generated from logs: [results/REPORT.md](results/REPORT.md)
- Research summary: [docs/summary.md](docs/summary.md)

## Environment (pinned)

Python 3.12.14 · torch 2.15.0 (MPS) · lerobot 0.7.0 · hf-libero 0.1.5 · robosuite 1.4.0 · **mujoco 3.1.6** ·
transformers 5.22.2. Full lock: `requirements.lock.txt`.
Public checkpoint `lerobot/smolvla_libero@1611e7bf8e0769ca05e39c7604fdee32a96dd82d`; dataset
`lerobot/libero@a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4`; backbone `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`
(snapshot hash recorded in `data/features/text.pt`).

```bash
uv venv -p 3.12 .venv && source .venv/bin/activate
uv pip install "lerobot[smolvla,dataset]==0.7.0" scipy peft
uv pip install --no-deps hf-libero==0.1.5 robosuite==1.4.0 bddl==1.0.1
uv pip install mujoco==3.1.6 hydra-core easydict einops thop matplotlib cloudpickle opencv-python termcolor future numba gymnasium "imageio[ffmpeg]"
```
LIBERO config: run `scripts/setup_libero_config.sh` once (writes `.libero/config.yaml` for this checkout).
(`lerobot[libero]` is Linux-only, and resolving it together with `hf-libero` backtracks for a long time. The staged install above avoids that.)

## One-command entry points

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
| Expert data collection + frozen manifests | `python scripts/collect.py` |
| Reachability + expert sanity check | `python scripts/check_expert.py --n 5` |
| Cache frozen-backbone features | `python scripts/cache_features.py` |
| Overfit sanity check | `python scripts/train.py --overfit --condition sawyer_only` |
| Train one condition | `python scripts/train.py --condition joint_correct --seed 17 --budget 0` |
| Full sweep (train + eval) | `scripts/sweep.sh` |
| Closed-loop evaluation | `python scripts/evaluate.py --run runs/red-right/b0/joint_correct/s17` |
| Latency | `python scripts/latency.py runs/red-right/b0/joint_correct/s17` |
| LoRA ablation (frozen vs LoRA, reduced matched schedule) | `scripts/run_lora_ablation.sh` |
| World-model data (rollouts with mistakes, recovery and the cube-shift disturbance) | `python scripts/collect_wm.py` then `XEMB_RES=384 python scripts/cache_features.py --manifest data/manifests/wm_episodes.json` |
| World-model experiment (train, prediction metrics, 3-method recovery eval, latency) | `scripts/run_worldmodel.sh` |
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

The sweep pauses before each new run while `logs/PAUSE` exists (so other GPU jobs can run); `scripts/sweep.sh` otherwise resumes where it stopped.
Sweep recipe: 384-px features (36 tokens), head d=384 / 6 layers, 8,000 steps (`STEPS`, `ARCH` in `scripts/sweep.sh`).

Conditions: `sawyer_only`, `joint_correct`, `joint_shuffled`, `joint_blank`, `vision_only`, `sawyer_only_matched`.
