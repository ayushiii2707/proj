"""Closed-loop evaluation. One row per rollout -> results/rollouts/<tag>.jsonl

python scripts/evaluate.py --run runs/red-right/b0/joint_correct/s17 [--split test] [--n_layouts 50]

For every layout, the four instructions run as four independent rollouts from the identical
reconstructed simulator state (hash-checked against the frozen manifest). The policy keeps no
history beyond its action queue, which is empty at the start of each rollout. Replanning:
predict 8 actions, execute the first 4, observe, replan. Rollouts in a group are stepped in
lockstep so replanning can be batched; batching does not couple the rollouts.
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xemb.backbone import FEAT_DIR  # noqa: E402
from xemb.env import TwoCubeTrays, Layout, Evaluator, COMBOS, HORIZON, image, proprio, jpeg_roundtrip  # noqa: E402
from xemb.backbone import FrozenBackbone  # noqa: E402
from xemb.policy import XEmbPolicy, EXEC  # noqa: E402
from xemb.data import BLANK  # noqa: E402
from xemb.imgprep import prep  # noqa: E402

DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def load_policy(path):
    ck = torch.load(path, map_location="cpu")
    m = XEmbPolicy(**{k: v for k, v in ck["cfg"].items()}).to(DEV)
    m.load_state_dict(ck["state"]); m.eval()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n_layouts", type=int, default=None)
    ap.add_argument("--group", type=int, default=3, help="layouts per lockstep group")
    ap.add_argument("--robot", default="Sawyer")
    ap.add_argument("--only", default="", help="comma list of layout ids to evaluate (default: the first n_layouts)")
    ap.add_argument("--tag_suffix", default="")
    ap.add_argument("--save_video", default=None, help="comma list of layout ids to save frames for")
    a = ap.parse_args()
    log = json.load(open(f"{a.run}/train_log.json"))
    cond, seed = log["args"]["condition"], log["args"]["seed"]
    heldout = tuple(log["args"]["heldout"].split(","))
    budget = log["args"]["budget"]
    lays = json.load(open("data/manifests/eval_layouts.json"))[a.split][: a.n_layouts]
    if a.only:
        lays = [L for L in json.load(open("data/manifests/eval_layouts.json"))[a.split] if L["layout_id"] in set(a.only.split(","))]
    text = torch.load(f"{FEAT_DIR}/text.pt")
    tt, tm = text["tokens"].float(), text["mask"]
    bb = FrozenBackbone(device=DEV)
    pol = load_policy(f"{a.run}/{a.ckpt}")
    _ck = torch.load(f"{a.run}/{a.ckpt}", map_location="cpu")
    if "lora_state" in _ck:   # LoRA-ablation checkpoints: re-attach the adapters to the vision encoder
        from scripts.train_lora import add_lora
        add_lora(bb, _ck["lora_cfg"]["r"], _ck["lora_cfg"]["alpha"]); bb.vlm.vision_model.load_state_dict(_ck["lora_state"], strict=False)
    emb_id = int(a.robot == "Sawyer")
    envs = [TwoCubeTrays(a.robot, img_size=384) for _ in range(a.group * 4)]
    tag = f"{a.split}_{a.robot}_{a.run.replace('runs/', '').replace('/', '_')}"
    tag += a.tag_suffix
    outdir = "results/aux_rollouts" if a.tag_suffix else "results/rollouts"   # auxiliary runs (demo clips) never mix into the main results
    os.makedirs(outdir, exist_ok=True)
    out_path = f"{outdir}/{tag}.jsonl"
    vids = set((a.save_video or "").split(",")) - {""}
    rows, t0 = [], time.time()
    for g in range(0, len(lays), a.group):
        grp = lays[g:g + a.group]
        slots = [(L, c, t) for L in grp for (c, t) in COMBOS]
        obs, evs, queues, frames, lat, hashes = [], [], [], [], [], []
        for env, (L, c, t) in zip(envs, slots):
            lay = Layout(L["layout_id"], L["seed"], tuple(L["red_xy"]), tuple(L["blue_xy"]))
            obs.append(env.set_layout(lay))
            h = env.state_hash(); hashes.append(h)
            assert h == L["init_state_hash"][a.robot], f"state mismatch on {L['layout_id']}"
            evs.append(Evaluator(env, c, t)); queues.append([]); frames.append([]); lat.append([])
        active = [True] * len(slots)
        for step in range(HORIZON):
            need = [i for i in range(len(slots)) if active[i] and not queues[i]]
            if need:
                imgs = np.stack([jpeg_roundtrip(image(obs[i])) for i in need])
                tidx = torch.tensor([BLANK if cond == "vision_only" else COMBOS.index(slots[i][1:]) for i in need])
                if DEV == "mps": torch.mps.synchronize()
                ts = time.perf_counter()
                with torch.no_grad():
                    vis = bb.encode_images(imgs).float()
                    prop = torch.from_numpy(np.stack([proprio(obs[i]) for i in need])).to(DEV)
                    emb = torch.full((len(need),), emb_id, device=DEV, dtype=torch.long)
                    small = None
                    if pol.use_cnn:
                        small = torch.from_numpy(np.stack([prep(x) for x in imgs])).to(DEV).permute(0, 3, 1, 2).float() / 255.0
                    an = pol(vis, tt[tidx].to(DEV), tm[tidx].to(DEV), prop, emb, small)
                    act = pol.denorm(an, emb).clamp(-1, 1).cpu().numpy()
                if DEV == "mps": torch.mps.synchronize()
                dt = (time.perf_counter() - ts) * 1000 / len(need)
                for j, i in enumerate(need):
                    queues[i] = list(act[j][:EXEC]); lat[i].append(dt)
            for i in range(len(slots)):
                if not active[i]:
                    continue
                if slots[i][0]["layout_id"] in vids:
                    frames[i].append(image(obs[i]))
                obs[i], *_ = envs[i].step(queues[i].pop(0))
                if evs[i].update():
                    active[i] = False
            if not any(active):
                break
        for i, (L, c, t) in enumerate(slots):
            lab = evs[i].labels()
            row = dict(condition=cond, train_seed=seed, heldout=f"{heldout[0]}->{heldout[1]}", target_budget=budget,
                       ckpt=a.ckpt, split=a.split, robot=a.robot, layout_id=L["layout_id"], color=c, tray=t,
                       instruction=f"{c}->{t}", is_heldout=(c, t) == heldout, steps=evs[i].steps,
                       init_state_hash=hashes[i], latency_ms_per_call_batched=float(np.mean(lat[i])), n_policy_calls=len(lat[i]), **lab)
            rows.append(row)
            if frames[i]:
                os.makedirs("results/videos/frames", exist_ok=True)
                np.savez_compressed(f"results/videos/frames/{tag}_{L['layout_id']}_{c}_{t}.npz", frames=np.stack(frames[i]), success=lab["success"], primary=lab["primary"])
        ho = [r for r in rows if r["is_heldout"]]
        print(f"[{tag}] {len(rows)//4}/{len(lays)} layouts | heldout {sum(r['success'] for r in ho)}/{len(ho)} | "
              f"seen {sum(r['success'] for r in rows if not r['is_heldout'])}/{len(rows)-len(ho)} | {time.time()-t0:.0f}s", flush=True)
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
