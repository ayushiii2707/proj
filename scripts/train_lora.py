"""LoRA vs frozen-backbone ablation (matched joint model, correct source labels, 0 held-out demos).

python scripts/train_lora.py --mode frozen --out runs/lora_ablation/frozen
python scripts/train_lora.py --mode lora   --out runs/lora_ablation/lora
python scripts/train_lora.py --verify_reload runs/lora_ablation/lora      # fresh-process reload check

Both arms run the SAME online pipeline (JPEG frame -> SmolVLM2 vision encoder + connector -> head), the same
sample streams, head, data and schedule. They differ only in whether rank-r LoRA adapters on the vision
encoder's attention projections (q/k/v/out) are trainable. Reduced schedule (see --steps/--bs): running the
main 8k-step recipe online with a trainable encoder is not feasible on one 8 GB M2.
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xemb.backbone import FrozenBackbone, FEAT_DIR, IMG_RES  # noqa: E402
from xemb.data import select_episodes, combo_idx, CHUNK  # noqa: E402
from xemb.env import COMBOS, decode_jpeg  # noqa: E402
from xemb.policy import XEmbPolicy, masked_huber  # noqa: E402
from scripts.train import fit_norm, DEV  # noqa: E402


class OnlinePool:
    """Frames are decoded from stored JPEGs per batch; actions/proprio/chunks are small and kept in memory."""

    def __init__(self, eps, labels, emb):
        self.paths, self.lens, self.emb = [], [], emb
        prop, chunk, mask, txt, ep, tt = [], [], [], [], [], []
        for k, (e, lab) in enumerate(zip(eps, labels)):
            z = np.load(e["path"]); a, p = z["actions"], z["proprio"]; T = len(a)
            ap = np.concatenate([a, np.zeros((CHUNK, a.shape[1]), a.dtype)]); idx = np.arange(T)[:, None] + np.arange(CHUNK)[None]
            chunk.append(ap[idx]); mask.append((idx < T).astype(np.float32)); prop.append(p); txt.append(np.full(T, lab))
            ep.append(np.full(T, k)); tt.append(np.arange(T)); self.paths.append(e["path"]); self.lens.append(T)
        self.prop = torch.from_numpy(np.concatenate(prop)).float(); self.chunk = torch.from_numpy(np.concatenate(chunk)).float()
        self.mask = torch.from_numpy(np.concatenate(mask)); self.txt = torch.from_numpy(np.concatenate(txt)).long()
        self.ep = np.concatenate(ep); self.t = np.concatenate(tt); self._jp = {}

    def __len__(self):
        return len(self.prop)

    def frames(self, idx):
        out = []
        for i in idx:
            k = int(self.ep[i]);
            if k not in self._jp:
                z = np.load(self.paths[k]); self._jp[k] = (z["jpeg"], z["jpeg_offsets"])
            j, off = self._jp[k]; t = int(self.t[i]); out.append(decode_jpeg(j[off[t]:off[t + 1]].tobytes()))
        return np.stack(out)

    def batch(self, idx, tok, msk, device):
        idx = torch.as_tensor(idx); t = self.txt[idx]
        return dict(frames=self.frames(idx.numpy()), txt=tok[t].to(device).float(), txt_mask=msk[t].to(device), prop=self.prop[idx].to(device),
                    emb=torch.full((len(idx),), self.emb, device=device, dtype=torch.long), target=self.chunk[idx].to(device), mask=self.mask[idx].to(device))


def _enc(bb, x):
    return bb.vlm.connector(bb.vlm.vision_model(pixel_values=x).last_hidden_state).float()


def encode(bb, frames, grad, mb=4):
    """With grad (LoRA arm): activation checkpointing in micro-batches of `mb` images. The batch and the loss are unchanged;
    activations are recomputed chunk by chunk in backward, so peak GPU memory stays within this machine's budget."""
    x = torch.from_numpy(np.ascontiguousarray(frames)).to(bb.device).permute(0, 3, 1, 2).to(bb.dtype) / 255.0 * 2 - 1
    if not grad:
        with torch.no_grad():
            return _enc(bb, x)
    from torch.utils.checkpoint import checkpoint
    return torch.cat([checkpoint(_enc, bb, x[i:i + mb], use_reentrant=False) for i in range(0, len(x), mb)])


def add_lora(bb, r, alpha):
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=r, lora_alpha=alpha, target_modules=["q_proj", "k_proj", "v_proj", "out_proj"], lora_dropout=0.0)
    bb.vlm.vision_model = get_peft_model(bb.vlm.vision_model, cfg)
    return [p for p in bb.vlm.vision_model.parameters() if p.requires_grad]


def lora_state(bb):
    return {k: v.detach().cpu() for k, v in bb.vlm.vision_model.state_dict().items() if "lora_" in k}


def checksum(bb):
    return sum(float(p.float().abs().sum()) for n, p in bb.vlm.vision_model.named_parameters() if "lora_" not in n)


@torch.no_grad()
def dev_huber(bb, pol, pool, tok, msk, stride=6, bs=16):
    pol.eval(); idx = np.arange(0, len(pool), stride); tot = n = 0.0
    for k in range(0, len(idx), bs):
        b = pool.batch(idx[k:k + bs], tok, msk, DEV)
        pr = pol(encode(bb, b["frames"], False), b["txt"], b["txt_mask"], b["prop"], b["emb"])
        tot += float(masked_huber(pr, pol.norm_actions(b["target"], b["emb"]), b["mask"])) * float(b["mask"].sum()); n += float(b["mask"].sum())
    pol.train(); return tot / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["frozen", "lora"], default="lora"); ap.add_argument("--out", default="runs/lora_ablation/lora")
    ap.add_argument("--seed", type=int, default=17); ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--bs_s", type=int, default=8); ap.add_argument("--bs_p", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--lora_lr", type=float, default=3e-4)
    ap.add_argument("--r", type=int, default=8); ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--verify_reload", default=None); ap.add_argument("--dev_stride", type=int, default=6)
    a = ap.parse_args()
    a.condition, a.heldout, a.budget = "joint_correct", "red,right", 0   # recorded so scripts/evaluate.py can read this run
    text = torch.load(f"{FEAT_DIR}/text.pt"); tok, msk = text["tokens"].float(), text["mask"]
    if a.verify_reload:
        return verify_reload(a.verify_reload, tok, msk)
    torch.manual_seed(a.seed)
    man = json.load(open("data/manifests/train_episodes.json")); ho = ("red", "right"); seen = [c for c in COMBOS if c != ho]
    saw = select_episodes(man, "S", "Sawyer", seen); pan = select_episodes(man, "P", "Panda")
    ps = OnlinePool(saw, [combo_idx(e) for e in saw], 1); pp = OnlinePool(pan, [combo_idx(e) for e in pan], 0)
    dev_eps = select_episodes(man, "D", "Sawyer", seen); pd = OnlinePool(dev_eps, [combo_idx(e) for e in dev_eps], 1)
    bb = FrozenBackbone(device=DEV, dtype=torch.float16)
    for p in bb.vlm.parameters():
        p.requires_grad_(False)
    pol = XEmbPolicy(d=384, layers=6, heads=6, n_vis=36, dropout=0.1).to(DEV)
    fit_norm(pol, dict(sawyer=type("P", (), dict(emb=1, prop=ps.prop, chunk=ps.chunk))(), panda=type("P", (), dict(emb=0, prop=pp.prop, chunk=pp.chunk))()))
    head_params = [p for p in pol.parameters() if p.requires_grad]
    lora_params = add_lora(bb, a.r, a.alpha) if a.mode == "lora" else []
    groups = [dict(params=head_params, lr=a.lr)] + ([dict(params=lora_params, lr=a.lora_lr)] if lora_params else [])
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 100) * 0.5 * (1 + np.cos(np.pi * min(s, a.steps) / a.steps)))
    n_head = sum(p.numel() for p in head_params); n_lora = sum(p.numel() for p in lora_params)
    base_ck0 = checksum(bb) if a.mode == "lora" else None
    rng_s, rng_p = np.random.default_rng(a.seed * 1000 + 1), np.random.default_rng(a.seed * 1000 + 2)   # identical in both arms
    os.makedirs(a.out, exist_ok=True); log = dict(args=vars(a), trainable_head=n_head, trainable_lora=n_lora, curve=[], checks={}); peak = 0.0; t0 = time.time()
    for step in range(1, a.steps + 1):
        pol.train()
        bs = [ps.batch(rng_s.integers(0, len(ps), a.bs_s), tok, msk, DEV), pp.batch(rng_p.integers(0, len(pp), a.bs_p), tok, msk, DEV)]
        fr = np.concatenate([b["frames"] for b in bs]); b = {k: torch.cat([x[k] for x in bs]) for k in bs[0] if k != "frames"}
        vis = encode(bb, fr, a.mode == "lora")
        loss = masked_huber(pol(vis, b["txt"], b["txt_mask"], b["prop"], b["emb"]), pol.norm_actions(b["target"], b["emb"]), b["mask"])
        opt.zero_grad(); loss.backward()
        if a.mode == "lora" and step in (1, 2):   # gradient verification: B nonzero at step 1, A nonzero from step 2
            gA = [float(p.grad.abs().max()) for n, p in bb.vlm.vision_model.named_parameters() if "lora_A" in n and p.grad is not None]
            gB = [float(p.grad.abs().max()) for n, p in bb.vlm.vision_model.named_parameters() if "lora_B" in n and p.grad is not None]
            log["checks"][f"step{step}_lora_grads"] = dict(A_nonzero=f"{sum(v > 0 for v in gA)}/{len(gA)}", B_nonzero=f"{sum(v > 0 for v in gB)}/{len(gB)}")
        torch.nn.utils.clip_grad_norm_(head_params + lora_params, 1.0); opt.step(); sched.step()
        peak = max(peak, torch.mps.driver_allocated_memory() / 2**30 if DEV == "mps" else 0.0)
        if step % 100 == 0 or step == a.steps:
            e = dict(step=step, train_loss=float(loss), t=time.time() - t0); log["curve"].append(e)
            print(f"[{a.mode}] step {step} loss {e['train_loss']:.4f} {e['t']:.0f}s", flush=True)
    dev = dev_huber(bb, pol, pd, tok, msk, stride=a.dev_stride)
    wall = time.time() - t0
    if a.mode == "lora":
        log["checks"]["base_weights_unchanged"] = bool(abs(checksum(bb) - base_ck0) < 1e-3 * max(1.0, abs(base_ck0)))
        log["checks"]["lora_params_moved"] = float(sum(float(v.float().abs().sum()) for k, v in lora_state(bb).items() if "lora_B" in k)) > 0
    ck = dict(state=pol.state_dict(), cfg=pol.cfg, step=a.steps)
    if a.mode == "lora":
        ck["lora_state"] = lora_state(bb); ck["lora_cfg"] = dict(r=a.r, alpha=a.alpha)
    torch.save(ck, f"{a.out}/best.pt")
    # reference output for the fresh-process reload check
    pol.eval(); fixed = pd.batch(np.arange(0, 64, 4), tok, msk, DEV)
    with torch.no_grad():
        ref = pol(encode(bb, fixed["frames"], False), fixed["txt"], fixed["txt_mask"], fixed["prop"], fixed["emb"]).cpu()
    torch.save(dict(idx=np.arange(0, 64, 4), ref=ref), f"{a.out}/reload_ref.pt")
    log.update(dev_seen_huber=dev, optimizer_steps=a.steps, samples_per_step=a.bs_s + a.bs_p, wall_s=wall, gpu_hours=wall / 3600,
               peak_mps_driver_gb=peak, trainable_total=n_head + n_lora, condition="joint_correct", seed=a.seed, heldout="red,right", budget=0,
               note="reduced schedule; wall-clock shared the GPU with the main sweep, so times are inflated")
    json.dump(log, open(f"{a.out}/train_log.json", "w"), indent=1)
    print(f"[{a.mode}] done: dev_seen_huber {dev:.4f}, head {n_head:,} + lora {n_lora:,} trainable, peak {peak:.2f} GB, {wall/60:.1f} min, checks {log['checks']}")


def verify_reload(run, tok, msk):
    """Fresh process: rebuild base + adapters from the checkpoint and match the saved reference output."""
    ck = torch.load(f"{run}/best.pt", map_location="cpu"); ref = torch.load(f"{run}/reload_ref.pt", weights_only=False)  # self-generated file
    man = json.load(open("data/manifests/train_episodes.json")); ho = ("red", "right"); seen = [c for c in COMBOS if c != ho]
    dev_eps = select_episodes(man, "D", "Sawyer", seen); pd = OnlinePool(dev_eps, [combo_idx(e) for e in dev_eps], 1)
    bb = FrozenBackbone(device=DEV, dtype=torch.float16)
    if "lora_state" in ck:
        add_lora(bb, ck["lora_cfg"]["r"], ck["lora_cfg"]["alpha"])
        miss = bb.vlm.vision_model.load_state_dict({k: v for k, v in ck["lora_state"].items()}, strict=False)
        assert not [k for k in miss.unexpected_keys if "lora_" in k], miss.unexpected_keys
    pol = XEmbPolicy(**ck["cfg"]).to(DEV); pol.load_state_dict(ck["state"]); pol.eval()
    fixed = pd.batch(ref["idx"], tok, msk, DEV)
    with torch.no_grad():
        out = pol(encode(bb, fixed["frames"], False), fixed["txt"], fixed["txt_mask"], fixed["prop"], fixed["emb"]).cpu()
    d = float((out - ref["ref"]).abs().max())
    res = dict(run=run, max_abs_diff=d, reload_ok=bool(d < 1e-2), lora=("lora_state" in ck))
    json.dump(res, open(f"{run}/reload_check.json", "w"), indent=1); print(res)


if __name__ == "__main__":
    main()
