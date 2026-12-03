"""Action-conditioned latent dynamics model (Section 7). Trains on CPU.

python scripts/worldmodel.py            # fits PCA latents, trains real + shuffled-action models, evaluates prediction on held-out trajectories

Latent: SmolVLM2 visual tokens (36 x 960, 384-px frames) -> per-token PCA to 16 dims -> 576-d vector, standardised.
Training data: clean scripted demos on the Sawyer TRAINING layouts (S) + the perturbed rollouts on NEW training layouts (W).
Held-out: perturbed rollouts on the frozen TEST layouts (blue -> right). Nothing from dev/test layouts is used for fitting.
Model: z_hat(t+h) = z(t) + MLP([z(t), proprio(t), a(t..t+h-1) zero-padded to 8, horizon]) for h in {1, 4, 8}.
Baselines: last observation (z_hat = z(t)); same model trained on shuffled actions (the control also used for planning).
"""
import json, os, sys, time
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xemb.backbone import FEAT_DIR  # noqa: E402
from xemb.env import COMBOS  # noqa: E402

HS = (1, 4, 8)
K = 16
OUT = "results/worldmodel"


def feat_path(e):
    return e["path"].replace("data/episodes", FEAT_DIR).replace(".npz", ".npy")


class LatentCoder:
    """Per-token PCA (fit on training frames only) + per-dimension standardisation."""

    def __init__(self, tokens_sample=None):
        if tokens_sample is not None:
            x = torch.from_numpy(tokens_sample.reshape(-1, tokens_sample.shape[-1])).float()
            self.mean = x.mean(0); _, _, V = torch.pca_lowrank(x - self.mean, q=K, center=False, niter=4); self.comp = V[:, :K]
            z = self.raw(torch.from_numpy(tokens_sample).float()); self.mu = z.mean(0); self.sd = z.std(0).clamp(min=1e-3)

    def raw(self, tok):  # (..., 36, 960) -> (..., 576)
        return ((tok - self.mean) @ self.comp).flatten(-2)

    def __call__(self, tok):
        return (self.raw(tok.float()) - self.mu) / self.sd

    def state(self):
        return dict(mean=self.mean, comp=self.comp, mu=self.mu, sd=self.sd)

    @staticmethod
    def load(s):
        c = LatentCoder(); c.mean, c.comp, c.mu, c.sd = s["mean"], s["comp"], s["mu"], s["sd"]; return c


class WorldModel(nn.Module):
    def __init__(self, zdim=36 * K, pdim=9, hid=768):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(zdim + pdim + 8 * 4 + len(HS), hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU(), nn.Linear(hid, zdim))
        self.register_buffer("pm", torch.zeros(pdim)); self.register_buffer("ps", torch.ones(pdim))

    def forward(self, z, prop, acts, h_idx):
        """z (B,576), prop (B,9), acts (B,8,4) with steps >= h zeroed, h_idx (B,) index into HS."""
        hv = torch.nn.functional.one_hot(h_idx, len(HS)).float()
        return z + self.net(torch.cat([z, (prop - self.pm) / self.ps, acts.flatten(1), hv], -1))


def load_split(eps, coder):
    Z, P, A = [], [], []
    for e in eps:
        z = coder(torch.from_numpy(np.load(feat_path(e)))); d = np.load(e["path"])
        Z.append(z); P.append(torch.from_numpy(d["proprio"]).float()); A.append(torch.from_numpy(d["actions"]).float())
    return Z, P, A


def make_samples(Z, P, A, hs=HS):
    """All (episode, t, h) with t + h < T. Returns index tensors."""
    ei, ti, hi = [], [], []
    for k, z in enumerate(Z):
        T = len(z)
        for j, h in enumerate(hs):
            n = T - h
            if n > 0:
                ei.append(np.full(n, k)); ti.append(np.arange(n)); hi.append(np.full(n, j))
    return np.concatenate(ei), np.concatenate(ti), np.concatenate(hi)


def gather(Z, P, A, ei, ti, hi, shuffle_actions=False, rng=None):
    z0 = torch.stack([Z[k][t] for k, t in zip(ei, ti)]); prop = torch.stack([P[k][t] for k, t in zip(ei, ti)])
    z1 = torch.stack([Z[k][t + HS[j]] for k, t, j in zip(ei, ti, hi)])
    acts = torch.zeros(len(ei), 8, 4)
    for r, (k, t, j) in enumerate(zip(ei, ti, hi)):
        h = HS[j]; acts[r, :h] = A[k][t:t + h]
    if shuffle_actions:   # permute action chunks across samples: breaks the action->effect link, keeps the marginal
        acts = acts[torch.from_numpy(rng.permutation(len(acts)))]
    return z0, prop, acts, torch.from_numpy(hi).long(), z1


def train(Z, P, A, shuffle, seed, steps=6000, bs=512):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    ei, ti, hi = make_samples(Z, P, A)
    z0, prop, acts, h_idx, z1 = gather(Z, P, A, ei, ti, hi, shuffle_actions=shuffle, rng=rng)
    m = WorldModel(); m.pm.copy_(prop.mean(0)); m.ps.copy_(prop.std(0).clamp(min=1e-3))
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for s in range(steps):
        i = torch.from_numpy(rng.integers(0, len(z0), bs))
        loss = ((m(z0[i], prop[i], acts[i], h_idx[i]) - z1[i]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return m, float(loss), len(z0)


@torch.no_grad()
def evaluate(models, Z, P, A, seed=0):
    ei, ti, hi = make_samples(Z, P, A); z0, prop, acts, h_idx, z1 = gather(Z, P, A, ei, ti, hi)
    rng = np.random.default_rng(seed); sacts = acts[torch.from_numpy(rng.permutation(len(acts)))]
    res = {}
    for j, h in enumerate(HS):
        s = h_idx == j; base = float(((z0[s] - z1[s]) ** 2).mean()); r = dict(n=int(s.sum()), last_observation_mse=base)
        for name, m in models.items():
            r[f"{name}_mse"] = float(((m(z0[s], prop[s], acts[s], h_idx[s]) - z1[s]) ** 2).mean())
            r[f"{name}_vs_last_obs"] = 1 - r[f"{name}_mse"] / base
        r["real_model_with_shuffled_test_actions_mse"] = float(((models["real"](z0[s], prop[s], sacts[s], h_idx[s]) - z1[s]) ** 2).mean())
        res[f"h={h}"] = r
    return res


def main():
    t0 = time.time(); os.makedirs(OUT, exist_ok=True)
    man = json.load(open("data/manifests/train_episodes.json"))["episodes"]; wm = json.load(open("data/manifests/wm_episodes.json"))["episodes"]
    train_eps = [e for e in man if e["robot"] == "Sawyer" and e["layout_id"].startswith("S")] + [e for e in wm if e["tag"] == "wm_train"]
    held_eps = [e for e in wm if e["tag"] == "wm_heldout"]
    assert not any(e["layout_id"].startswith(("D", "T", "WT")) for e in train_eps), "world model must be fit on training layouts only"
    sample = np.concatenate([np.asarray(np.load(feat_path(e), mmap_mode="r")[::8]) for e in train_eps[::3]])   # PCA fit on training frames only
    coder = LatentCoder(sample)
    Z, P, A = load_split(train_eps, coder); Zh, Ph, Ah = load_split(held_eps, coder)
    # instruction-specific goal representation: mean final-frame latent of the clean training demos with that instruction
    goals = {}
    for c, t in COMBOS:
        fs = [coder(torch.from_numpy(np.load(feat_path(e), mmap_mode="r")[-1:]))[0] for e in train_eps if (e["color"], e["tray"]) == (c, t) and e["layout_id"].startswith("S")]
        goals[f"{c}->{t}"] = torch.stack(fs).mean(0)
    real, l_real, n = train(Z, P, A, False, 17); shuf, l_shuf, _ = train(Z, P, A, True, 17)
    res = evaluate(dict(real=real, shuffled_trained=shuf), Zh, Ph, Ah)
    meta = dict(train_episodes=len(train_eps), train_frames=int(sum(len(z) for z in Z)), train_samples=n, heldout_episodes=len(held_eps), heldout_frames=int(sum(len(z) for z in Zh)),
                latent_dim=36 * K, final_train_loss=dict(real=l_real, shuffled=l_shuf), wall_s=time.time() - t0,
                note="MSE in standardised latent units; *_vs_last_obs = 1 - mse/last-observation mse (positive = better than copying the current latent)")
    json.dump(dict(meta=meta, held_out_prediction=res), open(f"{OUT}/prediction_metrics.json", "w"), indent=1)
    torch.save(dict(coder=coder.state(), real=real.state_dict(), shuffled=shuf.state_dict(), goals=goals), f"{OUT}/worldmodel.pt")
    print(json.dumps(meta, indent=1))
    for h, r in res.items():
        print(h, {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})


if __name__ == "__main__":
    main()
