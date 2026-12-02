"""Action head written from scratch in PyTorch.

Inputs : visual tokens (frozen backbone), instruction tokens (frozen backbone),
         proprioception (robot-specific adapter), embodiment ID.
Shared : token projections + transformer trunk.
Per-robot: proprio/action normalisation, state adapter, action head.
Output : CHUNK x 4 continuous actions (normalised); execute the first EXEC, then replan.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

CHUNK = 8
EXEC = 4
N_EMB = 2  # 0 = Panda, 1 = Sawyer


class KeypointEncoder(nn.Module):
    """Small trained CNN + spatial softmax: image -> K (x, y) keypoints in [-1, 1].
    Fixed camera, so absolute keypoint coordinates are informative and near-linear in world position."""

    def __init__(self, k=32):
        super().__init__()
        def blk(i, o, st):
            return nn.Sequential(nn.Conv2d(i, o, 3, st, 1), nn.GroupNorm(8, o), nn.ReLU())
        self.net = nn.Sequential(nn.Conv2d(3, 32, 5, 2, 2), nn.GroupNorm(8, 32), nn.ReLU(), blk(32, 32, 1), blk(32, 64, 2), blk(64, 64, 1), blk(64, 64, 1))
        self.kp = nn.Conv2d(64, k, 1)
        self.temp = nn.Parameter(torch.zeros(1))

    def forward(self, img):  # img (B,3,H,W) float in [0,1]
        f = self.kp(self.net(img - 0.5))
        B, K, H, W = f.shape
        a = torch.softmax(f.flatten(2) * torch.exp(self.temp), -1).view(B, K, H, W)
        ys = torch.linspace(-1, 1, H, device=img.device); xs = torch.linspace(-1, 1, W, device=img.device)
        return torch.stack([(a.sum(2) * xs).sum(-1), (a.sum(3) * ys).sum(-1)], -1)  # B,K,2


class XEmbPolicy(nn.Module):
    def __init__(self, d=256, layers=4, heads=4, n_vis=16, feat_dim=960, prop_dim=9, act_dim=4, max_txt=32, dropout=0.1, use_cnn=False, n_kp=32):
        super().__init__()
        self.cfg = dict(d=d, layers=layers, heads=heads, n_vis=n_vis, feat_dim=feat_dim, prop_dim=prop_dim, act_dim=act_dim, max_txt=max_txt, use_cnn=use_cnn, n_kp=n_kp)
        self.vis_proj = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, d))
        self.txt_proj = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, d))
        self.state_adapters = nn.ModuleList([nn.Sequential(nn.Linear(prop_dim, d), nn.GELU(), nn.Linear(d, d)) for _ in range(N_EMB)])
        self.emb_token = nn.Embedding(N_EMB, d)
        self.queries = nn.Parameter(torch.randn(CHUNK, d) * 0.02)
        self.vis_pos = nn.Parameter(torch.randn(n_vis, d) * 0.02)
        self.txt_pos = nn.Parameter(torch.randn(max_txt, d) * 0.02)
        self.type_emb = nn.Embedding(6 if use_cnn else 5, d)  # txt, vis, state, emb, query, (keypoint)
        self.use_cnn = use_cnn
        if use_cnn:
            self.kp_enc = KeypointEncoder(n_kp)
            self.kp_proj = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d))
            self.kp_id = nn.Parameter(torch.randn(n_kp, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True, activation="gelu")
        self.trunk = nn.TransformerEncoder(layer, layers)
        self.out_norm = nn.LayerNorm(d)
        self.action_heads = nn.ModuleList([nn.Linear(d, act_dim) for _ in range(N_EMB)])
        # per-robot normalisation stats (fit on training data only)
        self.register_buffer("prop_mean", torch.zeros(N_EMB, prop_dim)); self.register_buffer("prop_std", torch.ones(N_EMB, prop_dim))
        self.register_buffer("act_mean", torch.zeros(N_EMB, act_dim)); self.register_buffer("act_std", torch.ones(N_EMB, act_dim))

    def forward(self, vis, txt, txt_mask, prop, emb, img=None):
        B = vis.shape[0]
        prop_n = (prop - self.prop_mean[emb]) / self.prop_std[emb]
        st = torch.stack([self.state_adapters[e](prop_n) for e in range(N_EMB)], 1)[torch.arange(B), emb]
        L = txt.shape[1]
        toks = [self.txt_proj(txt) + self.txt_pos[:L] + self.type_emb.weight[0],
                self.vis_proj(vis) + self.vis_pos + self.type_emb.weight[1],
                (st + self.type_emb.weight[2])[:, None],
                (self.emb_token(emb) + self.type_emb.weight[3])[:, None]]
        if self.use_cnn:
            kp = self.kp_enc(img)
            toks.append(self.kp_proj(kp) + self.kp_id + self.type_emb.weight[5])
        toks += [(self.queries + self.type_emb.weight[4]).expand(B, -1, -1)]
        x = torch.cat(toks, 1)
        pad = torch.cat([~txt_mask, torch.zeros(B, x.shape[1] - L, dtype=torch.bool, device=x.device)], 1)
        h = self.out_norm(self.trunk(x, src_key_padding_mask=pad)[:, -CHUNK:])
        out = torch.stack([hd(h) for hd in self.action_heads], 1)  # B, N_EMB, CHUNK, act
        return out[torch.arange(B), emb]  # normalised actions

    def denorm(self, a_n, emb):
        return a_n * self.act_std[emb][:, None] + self.act_mean[emb][:, None]

    def norm_actions(self, a, emb):
        return (a - self.act_mean[emb][:, None]) / self.act_std[emb][:, None]


def masked_huber(pred, target, mask, delta=1.0):
    """pred/target (B,CHUNK,A); mask (B,CHUNK) 1 for valid steps. Padding contributes zero loss."""
    l = F.huber_loss(pred, target, reduction="none", delta=delta).mean(-1)
    return (l * mask).sum() / mask.sum().clamp(min=1)
