"""One-command training.

python scripts/train.py --condition joint_correct --seed 17 [--budget 0] [--heldout red,right]
python scripts/train.py --overfit            # small-batch overfit sanity check

Matched schedule: Sawyer and Panda sample-index streams come from separate RNGs seeded only by
--seed, and the model init uses the same seed, so joint_correct / joint_shuffled / joint_blank /
vision_only see identical frames in identical order and differ only in text labels.
sawyer_only uses the identical Sawyer stream without Panda samples. sawyer_only_matched draws
B_s + B_p Sawyer samples per step (matched total compute, extra Sawyer repetitions).
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xemb.backbone import FEAT_DIR  # noqa: E402
from xemb.data import build_pools, Pool, select_episodes, combo_idx, CONDITIONS  # noqa: E402
from xemb.policy import XEmbPolicy, masked_huber  # noqa: E402
from xemb.env import COMBOS  # noqa: E402

DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def fit_norm(model, pools):
    for p in pools.values():
        e = p.emb
        model.prop_mean[e] = p.prop.mean(0); model.prop_std[e] = p.prop.std(0).clamp(min=1e-3)
        a = p.chunk[:, 0]
        model.act_mean[e] = a.mean(0); model.act_std[e] = a.std(0).clamp(min=1e-3)


@torch.no_grad()
def eval_pool(model, pool, tt, tm, bs=512):
    model.eval()
    tot, n = 0.0, 0.0
    for k in range(0, len(pool), bs):
        b = pool.batch(np.arange(k, min(k + bs, len(pool))), tt, tm, DEV)
        pred = model(b["vis"], b["txt"], b["txt_mask"], b["prop"], b["emb"], b.get("img"))
        tgt = model.norm_actions(b["target"], b["emb"])
        tot += float(masked_huber(pred, tgt, b["mask"])) * float(b["mask"].sum()); n += float(b["mask"].sum())
    model.train()
    return tot / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default="joint_correct", choices=CONDITIONS)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--budget", type=int, default=0)
    ap.add_argument("--heldout", default="red,right")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs_s", type=int, default=64)
    ap.add_argument("--bs_p", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--out", default=None)
    ap.add_argument("--overfit", action="store_true")
    ap.add_argument("--cnn", action="store_true", help="add the trained spatial-softmax keypoint branch")
    ap.add_argument("--d", type=int, default=256); ap.add_argument("--layers", type=int, default=4)
    a = ap.parse_args()
    heldout = tuple(a.heldout.split(","))
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    text = torch.load(f"{FEAT_DIR}/text.pt")
    tt, tm = text["tokens"], text["mask"]
    pools, info = build_pools(a.condition, heldout, a.budget, with_img=a.cnn)
    man = json.load(open("data/manifests/train_episodes.json"))
    seen = [c for c in COMBOS if c != heldout]
    dev_eps = select_episodes(man, "D", "Sawyer", seen)
    dev_pool = Pool(dev_eps, [combo_idx(e) for e in dev_eps], emb=1, with_img=a.cnn)
    test_ho = select_episodes(man, "T", "Sawyer", [heldout])
    have = all(os.path.exists(e["path"].replace("data/episodes", FEAT_DIR).replace(".npz", ".npy")) for e in test_ho)
    test_ho_pool = Pool(test_ho, [combo_idx(e) for e in test_ho], emb=1, with_img=a.cnn) if (have and (not a.cnn or all(os.path.exists(e['path'].replace('data/episodes','data/img_small').replace('.npz','.npy')) for e in test_ho))) else None
    model = XEmbPolicy(d=a.d, layers=a.layers, heads=a.d // 64, n_vis=pools["sawyer"].feats.shape[1], dropout=0.0 if a.overfit else 0.1, use_cnn=a.cnn).to(DEV)
    fit_norm(model, pools)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 200) * 0.5 * (1 + np.cos(np.pi * min(s, a.steps) / a.steps)))
    rng_s = np.random.default_rng(a.seed * 1000 + 1)
    rng_p = np.random.default_rng(a.seed * 1000 + 2)
    use_p = "panda" in pools
    bs_s = a.bs_s + (a.bs_p if a.condition == "sawyer_only_matched" else 0)
    out = a.out or f"runs/{a.heldout.replace(',', '-')}/b{a.budget}/{a.condition}/s{a.seed}"
    os.makedirs(out, exist_ok=True)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log = dict(args=vars(a), info=info, trainable_params=n_train, device=DEV, curve=[])
    if a.overfit:
        fixed = pools["sawyer"].batch(rng_s.integers(0, len(pools["sawyer"]), 64), tt, tm, DEV)
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        for s in range(600):
            pred = model(fixed["vis"], fixed["txt"], fixed["txt_mask"], fixed["prop"], fixed["emb"], fixed.get("img"))
            loss = masked_huber(pred, model.norm_actions(fixed["target"], fixed["emb"]), fixed["mask"])
            opt.zero_grad(); loss.backward(); opt.step()
            if s % 100 == 0 or s == 599:
                print(f"overfit step {s} loss {loss.item():.5f}")
        changed = [n for n, p in model.named_parameters() if not torch.equal(before[n], p.detach())]
        unchanged = [n for n, p in model.named_parameters() if torch.equal(before[n], p.detach())]
        print(f"params updated: {len(changed)}/{len(before)}; unchanged: {unchanged}")
        json.dump(dict(final_loss=loss.item(), updated=len(changed), total=len(before), unchanged=unchanged), open(f"{out}/overfit.json", "w"), indent=1)
        return
    t0 = time.time(); best = (1e9, -1)
    if DEV == "mps":
        torch.mps.reset_peak_memory_stats() if hasattr(torch.mps, "reset_peak_memory_stats") else None
    for step in range(1, a.steps + 1):
        bs = [pools["sawyer"].batch(rng_s.integers(0, len(pools["sawyer"]), bs_s), tt, tm, DEV)]
        if use_p:
            bs.append(pools["panda"].batch(rng_p.integers(0, len(pools["panda"]), a.bs_p), tt, tm, DEV))
        # different text lengths are padded to the same L (text.pt is padded jointly)
        b = {k: torch.cat([x[k] for x in bs]) for k in bs[0]}
        pred = model(b["vis"], b["txt"], b["txt_mask"], b["prop"], b["emb"], b.get("img"))
        loss = masked_huber(pred, model.norm_actions(b["target"], b["emb"]), b["mask"])
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % a.eval_every == 0 or step == a.steps:
            dv = eval_pool(model, dev_pool, tt, tm)
            ho = eval_pool(model, test_ho_pool, tt, tm) if test_ho_pool else float('nan')
            log["curve"].append(dict(step=step, train_loss=loss.item(), dev_seen_huber=dv, test_heldout_huber=ho, t=time.time() - t0))
            print(f"step {step} loss {loss.item():.4f} dev_seen {dv:.4f} test_heldout(diag) {ho:.4f} {time.time()-t0:.0f}s", flush=True)
            torch.save(dict(state=model.state_dict(), cfg=model.cfg, step=step), f"{out}/step{step}.pt")
            if dv < best[0]:
                best = (dv, step)
    # checkpoint selection on DEV seen-combination action error only
    import shutil
    shutil.copy(f"{out}/step{best[1]}.pt", f"{out}/best.pt")
    for f in os.listdir(out):  # keep only the selected checkpoint (best.pt)
        if f.startswith("step") and f.endswith(".pt"):
            os.remove(f"{out}/{f}")
    peak = torch.mps.driver_allocated_memory() / 2**20 if DEV == "mps" else None
    log.update(best_step=best[1], best_dev_seen_huber=best[0], optimizer_steps=a.steps, samples_per_step=bs_s + (a.bs_p if use_p else 0),
               wall_s=time.time() - t0, mps_driver_alloc_mb_end=peak,
               heldout_action_huber_at_best=[c["test_heldout_huber"] for c in log["curve"] if c["step"] == best[1]][0])
    json.dump(log, open(f"{out}/train_log.json", "w"), indent=1)
    print(f"best step {best[1]} dev {best[0]:.4f}; {time.time()-t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
