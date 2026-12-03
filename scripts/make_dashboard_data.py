"""Build dashboard/data.js from the recorded logs (no numbers are typed by hand).
python scripts/make_dashboard_data.py && open dashboard/index.html
"""
import glob, json, os, shutil
import numpy as np

CONDS = ["sawyer_only", "joint_correct", "joint_shuffled", "joint_blank", "vision_only", "sawyer_only_matched"]
SEEDS = [17, 29, 43]
rng = np.random.default_rng(0)


def load(c, s):
    f = f"results/rollouts/test_Sawyer_red-right_b0_{c}_s{s}.jsonl"
    return [json.loads(l) for l in open(f)] if os.path.exists(f) else None


def per_layout(rows):
    return {r["layout_id"]: r["success"] for r in rows if r["is_heldout"]}


R = {c: {s: load(c, s) for s in SEEDS} for c in CONDS}
cells = {}
for c in CONDS:
    for s in SEEDS:
        r = R[c][s]
        if r is None:
            cells[f"{c}/{s}"] = None; continue
        h = [x for x in r if x["is_heldout"]]; se = [x for x in r if not x["is_heldout"]]
        fails = {k: sum(x[k] for x in h) for k in ("wrong_object", "wrong_tray", "no_grasp", "dropped", "timeout")}
        cells[f"{c}/{s}"] = dict(held=sum(x["success"] for x in h), held_n=len(h), seen=sum(x["success"] for x in se), seen_n=len(se), fails=fails)


def contrast(a, b):
    seeds = [s for s in SEEDS if R[a][s] and R[b][s]]
    if not seeds: return None
    lays = sorted(per_layout(R[a][seeds[0]]))
    A = np.array([[per_layout(R[a][s])[l] for l in lays] for s in seeds], float)
    B = np.array([[per_layout(R[b][s])[l] for l in lays] for s in seeds], float)
    d = A.mean(0) - B.mean(0); est = d.mean() * 100
    bs = [d[rng.integers(0, len(lays), len(lays))].mean() * 100 for _ in range(10000)]
    return dict(diff=est, lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), seeds=seeds)


contrasts = {c: contrast("joint_correct", c) for c in CONDS if c != "joint_correct"}
done = [l.split()[-1] for l in open("logs/sweep_progress.log")] if os.path.exists("logs/sweep_progress.log") else []
wm = json.load(open("results/worldmodel/summary.json")); pm = json.load(open("results/worldmodel/prediction_metrics.json"))
la = {m: json.load(open(f"runs/lora_ablation/{m}/train_log.json")) for m in ("frozen", "lora")}
lev = {}
for m in la:
    f = f"results/rollouts/dev_Sawyer_lora_ablation_{m}.jsonl"
    if os.path.exists(f):
        rr = [json.loads(l) for l in open(f)]; se = [r for r in rr if not r["is_heldout"]]; lev[m] = [sum(r["success"] for r in se), len(se)]
dev = []
for k, name in (("A_r256_6k", "256 px, small head"), ("B_r384_6k", "384 px, small head"), ("C_r384_d384_8k", "384 px, larger head"), ("D_joint_r384_d384_8k", "+ Panda data"), ("E_cnn_r384_d384_8k", "+ keypoint branch (interrupted)")):
    f = f"results/rollouts/dev_Sawyer_dev_{k}.jsonl"
    if os.path.exists(f):
        rr = [json.loads(l) for l in open(f)]; se = [r for r in rr if not r["is_heldout"]]; dev.append([name, sum(r["success"] for r in se), len(se)])
libero = json.load(open("results/libero/spatial_full/eval_info.json"))
media = {}
for src, dst in (("results/demo/same_scene_T033.mp4", "demo_success.mp4"), ("results/demo/same_scene_T003.mp4", "demo_failure.mp4"),
                 ("results/worldmodel/clips/recovery_T003_mixed.mp4", "wm_mixed.mp4"), ("results/worldmodel/clips/recovery_T011_failure.mp4", "wm_failure.mp4")):
    if os.path.exists(src): shutil.copy(src, f"dashboard/media/{dst}"); media[dst] = True
data = dict(cells=cells, contrasts=contrasts, done_runs=done, lora=dict(train=la, closed_loop=lev), dev=dev, media=media,
            wm=dict(summary=wm, prediction=pm["held_out_prediction"]), libero=[sum(t['metrics']['successes']) for t in libero['per_task']], libero_n=[len(t['metrics']['successes']) for t in libero['per_task']])
open("dashboard/data.js", "w").write("window.DATA = " + json.dumps(data, default=float) + ";\n")
print("wrote dashboard/data.js;", sum(v is not None for v in cells.values()), "of 18 primary/control cells present")
