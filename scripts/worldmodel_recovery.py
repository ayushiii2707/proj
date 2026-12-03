"""Closed-loop recovery experiment (Section 7): action-conditioned planning with a latent world model.

python scripts/worldmodel_recovery.py --run runs/dev/D_joint_r384_d384_8k          # 3 methods x 50 held-out layouts
python scripts/worldmodel_recovery.py --run ... --bench_latency                    # batch-1 latency, p50/p95

Methods (same base checkpoint, same disturbance, same replanning cadence of 4 steps, same layouts and initial states):
  vla          the VLA alone, replanning every 4 steps from fresh camera observations
  wm_real      the VLA proposes a chunk; a FIXED generator makes 8 candidates (the proposal + 7 noisy copies, seeded by layout/step);
               the action-conditioned world model predicts the latent 8 steps ahead for each; the candidate whose predicted latent is
               closest to the instruction-specific goal latent is executed (first 4 steps)
  wm_shuffled  identical candidate pool and scoring pipeline, but the dynamics model was trained on shuffled actions (control)
Planning idea adapted from action-conditioned latent planning / model-predictive control with learned video-prediction models
(e.g. Finn & Levine 2017, "Deep Visual Foresight"); the candidate generator and goal representation here are simple, fixed choices.
Disturbance (pre-registered): at control step 12, if the instructed cube is untouched and on the table, shift it 7 cm along y toward the
table centre. Start state hash, trigger, displacement and whether it fired are logged per rollout.
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xemb.backbone import FrozenBackbone, FEAT_DIR  # noqa: E402
from xemb.env import TwoCubeTrays, Layout, Evaluator, COMBOS, HORIZON, image, proprio, jpeg_roundtrip, TABLE_OFFSET, CUBE_HALF  # noqa: E402
from xemb.policy import EXEC  # noqa: E402
from scripts.evaluate import load_policy, DEV  # noqa: E402
from scripts.collect_wm import disturbance_delta, FIRE_STEP, DISP  # noqa: E402
from scripts.worldmodel import LatentCoder, WorldModel, HS  # noqa: E402

TASK = ("blue", "right")   # one Sawyer task, seen in training; chosen before any test run
N_CAND, SIGMA = 8, 0.15
OUT = "results/worldmodel"


def fire(env, color):
    """The pre-registered disturbance. Returns an info dict (fired flag etc.)."""
    info = dict(fired=False, step=FIRE_STEP, trigger="control step 12, cube untouched and on the table")
    if not env.is_grasped(color) and env.cube_pos(color)[2] < TABLE_OFFSET[2] + CUBE_HALF + 0.01:
        p0 = env.cube_pos(color).copy(); d = disturbance_delta(p0[1])
        j = env.cubes[color].joints[0]; q = env.sim.data.get_joint_qpos(j).copy(); q[0] += d[0]; q[1] += d[1]
        env.sim.data.set_joint_qpos(j, q); env.sim.data.set_joint_qvel(j, np.zeros(6)); env.sim.forward()
        info.update(fired=True, displacement_xy=d.tolist(), cube_before=p0.tolist(), cube_after=env.cube_pos(color).tolist())
    return info


def candidates(nominal, seed, step):
    """Fixed generator: candidate 0 = the VLA's chunk; 1..7 = chunk + Gaussian noise (sigma 0.15) on xyz, gripper untouched."""
    rng = np.random.default_rng(seed * 1000 + step); c = np.repeat(nominal[None], N_CAND, 0).copy()
    c[1:, :, :3] = np.clip(c[1:, :, :3] + rng.normal(0, SIGMA, c[1:, :, :3].shape), -1, 1)
    return c


def load_wm():
    ck = torch.load(f"{OUT}/worldmodel.pt"); coder = LatentCoder.load(ck["coder"]); ms = {}
    for k in ("real", "shuffled"):
        m = WorldModel(); m.load_state_dict(ck[k]); ms[k] = m.eval()
    return coder, ms, {k: v for k, v in ck["goals"].items()}


@torch.no_grad()
def plan(method, vis, prop_np, nominal, seeds, step, coder, ms, goal):
    """vis (N,36,960) tokens; nominal (N,8,4). Returns chosen chunks (N,8,4) and the WM scoring time (s)."""
    if method == "vla":
        return nominal, 0.0
    t0 = time.perf_counter(); N = len(nominal)
    cand = np.stack([candidates(nominal[i], seeds[i], step) for i in range(N)])                      # N,8,8,4
    z = coder(vis.cpu()); zr = z.repeat_interleave(N_CAND, 0)
    pr = torch.from_numpy(prop_np).float().repeat_interleave(N_CAND, 0)
    acts = torch.from_numpy(cand.reshape(N * N_CAND, 8, 4)).float()
    zh = ms[method.split("_")[1]](zr, pr, acts, torch.full((N * N_CAND,), HS.index(8)))
    score = -((zh - goal[None]) ** 2).sum(-1).view(N, N_CAND)
    best = score.argmax(1).numpy()
    return cand[np.arange(N), best], time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--n_layouts", type=int, default=50); ap.add_argument("--group", type=int, default=10)
    ap.add_argument("--methods", default="vla,wm_real,wm_shuffled"); ap.add_argument("--bench_latency", action="store_true")
    ap.add_argument("--save_frames", default="")
    a = ap.parse_args()
    text = torch.load(f"{FEAT_DIR}/text.pt"); tt, tm = text["tokens"].float(), text["mask"]
    bb = FrozenBackbone(device=DEV); pol = load_policy(f"{a.run}/best.pt"); coder, ms, goals = load_wm()
    k = COMBOS.index(TASK); goal = goals[f"{TASK[0]}->{TASK[1]}"]
    if a.bench_latency:
        return bench(bb, pol, tt, tm, k, coder, ms, goal)
    lays = json.load(open("data/manifests/eval_layouts.json"))["test"][: a.n_layouts]
    envs = [TwoCubeTrays("Sawyer", img_size=384) for _ in range(a.group)]
    rows, t_all = [], time.time(); keep = set(x for x in a.save_frames.split(",") if x)
    for method in a.methods.split(","):
        for g in range(0, len(lays), a.group):
            grp = lays[g:g + a.group]; n = len(grp); obs, evs, q, hs, infos, lat, wmt, fr = [], [], [], [], [], [], [], [[] for _ in grp]
            for env, L in zip(envs, grp):
                lay = Layout(L["layout_id"], L["seed"], tuple(L["red_xy"]), tuple(L["blue_xy"]))
                obs.append(env.set_layout(lay)); h = env.state_hash(); assert h == L["init_state_hash"]["Sawyer"], "state mismatch"
                hs.append(h); evs.append(Evaluator(env, *TASK)); q.append([]); infos.append(None); lat.append([]); wmt.append([])
            active = [True] * n
            for step in range(HORIZON):
                for i in range(n):
                    if active[i] and step == FIRE_STEP:
                        infos[i] = fire(envs[i], TASK[0]); obs[i] = envs[i]._get_observations(force_update=True)
                need = [i for i in range(n) if active[i] and not q[i]]
                if need:
                    if DEV == "mps": torch.mps.synchronize()
                    t0 = time.perf_counter()
                    imgs = np.stack([jpeg_roundtrip(image(obs[i])) for i in need])
                    with torch.no_grad():
                        vis = bb.encode_images(imgs).float(); prop = np.stack([proprio(obs[i]) for i in need]); pt = torch.from_numpy(prop).to(DEV)
                        emb = torch.ones(len(need), dtype=torch.long, device=DEV); ti = torch.full((len(need),), k)
                        nom = pol.denorm(pol(vis, tt[ti].to(DEV), tm[ti].to(DEV), pt, emb), emb).clamp(-1, 1).cpu().numpy()
                    if DEV == "mps": torch.mps.synchronize()
                    t_vla = (time.perf_counter() - t0) * 1000 / len(need)
                    chosen, t_wm = plan(method, vis, prop, nom, [grp[i]["seed"] for i in need], step, coder, ms, goal)
                    for j, i in enumerate(need):
                        q[i] = list(chosen[j][:EXEC]); lat[i].append(t_vla); wmt[i].append(t_wm * 1000 / len(need))
                for i in range(n):
                    if not active[i]: continue
                    if grp[i]["layout_id"] in keep: fr[i].append(image(obs[i]))
                    obs[i], *_ = envs[i].step(q[i].pop(0))
                    if evs[i].update(): active[i] = False
                if not any(active): break
            for i, L in enumerate(grp):
                lab = evs[i].labels(); info = infos[i] or dict(fired=False)
                rows.append(dict(method=method, layout_id=L["layout_id"], instruction=f"{TASK[0]}->{TASK[1]}", init_state_hash=hs[i], disturbance=info,
                                 steps=evs[i].steps, n_candidates=(1 if method == "vla" else N_CAND), replans=len(lat[i]),
                                 vla_ms_per_call_batched=float(np.mean(lat[i])), wm_ms_per_call_batched=float(np.mean(wmt[i])), checkpoint=a.run, **lab))
                if fr[i]:
                    os.makedirs(f"{OUT}/frames", exist_ok=True); np.savez_compressed(f"{OUT}/frames/{method}_{L['layout_id']}.npz", frames=np.stack(fr[i]), success=lab["success"], primary=lab["primary"])
            done = [r for r in rows if r["method"] == method]
            print(f"[{method}] {len(done)}/{len(lays)} | fired {sum(r['disturbance']['fired'] for r in done)} | success {sum(r['success'] for r in done)} | {time.time()-t_all:.0f}s", flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/recovery_rollouts.jsonl", "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    print("wrote", f"{OUT}/recovery_rollouts.jsonl")


def bench(bb, pol, tt, tm, k, coder, ms, goal, warm=20, n=100):
    """Batch-1 latency: VLA alone vs VLA + 8-candidate world-model reranking, after warm-up."""
    img = np.random.default_rng(0).integers(0, 255, (1, 384, 384, 3), dtype=np.uint8); prop = np.zeros((1, 9), np.float32)
    def vla():
        with torch.no_grad():
            v = bb.encode_images(img).float(); emb = torch.ones(1, dtype=torch.long, device=DEV)
            nom = pol.denorm(pol(v, tt[[k]].to(DEV), tm[[k]].to(DEV), torch.from_numpy(prop).to(DEV), emb), emb).clamp(-1, 1).cpu().numpy()
        return v, nom
    res = {}
    for name, method in (("vla", "vla"), ("vla_plus_wm", "wm_real")):
        ts = []
        for it in range(warm + n):
            if DEV == "mps": torch.mps.synchronize()
            t0 = time.perf_counter(); v, nom = vla(); plan(method, v, prop, nom, [1], it, coder, ms, goal)
            if DEV == "mps": torch.mps.synchronize()
            if it >= warm: ts.append((time.perf_counter() - t0) * 1000)
        res[name] = dict(p50_ms=float(np.percentile(ts, 50)), p95_ms=float(np.percentile(ts, 95)), n=n, warmup=warm)
    res["hardware"] = "Apple M2, 8 GB, PyTorch MPS (backbone fp16); world model on CPU; machine shared with other jobs while measured"
    os.makedirs(OUT, exist_ok=True); json.dump(res, open(f"{OUT}/latency.json", "w"), indent=1); print(res)


if __name__ == "__main__":
    main()
