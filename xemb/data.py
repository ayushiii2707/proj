"""In-memory frame pools built from cached features, with per-condition text labels."""
import json
import numpy as np
import torch

from .env import COMBOS
from .policy import CHUNK
from .backbone import FEAT_DIR

BLANK = 4  # index of blank instruction in data/features/text.pt
CONDITIONS = ["sawyer_only", "sawyer_only_matched", "joint_correct", "joint_shuffled", "joint_blank", "vision_only"]
SHUFFLE_SEED = 12345


def combo_idx(e):
    return COMBOS.index((e["color"], e["tray"]))


def select_episodes(man, split_prefix, robot, combos=None):
    out = [e for e in man["episodes"] if e["robot"] == robot and e["layout_id"].startswith(split_prefix)]
    if combos is not None:
        out = [e for e in out if (e["color"], e["tray"]) in combos]
    return sorted(out, key=lambda e: e["path"])


def balanced_shuffle(eps, seed=SHUFFLE_SEED):
    """Permute instruction labels across Panda episodes. A permutation preserves the label
    multiset, so the overall label distribution is unchanged. Returns new labels and the
    number of labels that stayed correct."""
    labels = np.array([combo_idx(e) for e in eps])
    perm = np.random.default_rng(seed).permutation(len(labels))
    new = labels[perm]
    return new, int((new == labels).sum())


class Pool:
    """Flattened frames of a set of episodes."""

    def __init__(self, eps, text_labels, emb, with_img=False):
        # Preallocate and fill in place: concatenating per-episode arrays would briefly hold two
        # copies of the (multi-GB) feature tensor, which does not fit comfortably in 8 GB.
        paths = [e["path"].replace("data/episodes", FEAT_DIR).replace(".npz", ".npy") for e in eps]
        lens = [np.load(p, mmap_mode="r").shape[0] for p in paths]
        N = int(sum(lens))
        shp = np.load(paths[0], mmap_mode="r").shape[1:]
        self.feats = torch.empty((N, *shp), dtype=torch.float16)
        self.imgs = None
        if with_img:
            ip = [e["path"].replace("data/episodes", "data/img_small").replace(".npz", ".npy") for e in eps]
            self.imgs = torch.empty((N, *np.load(ip[0], mmap_mode="r").shape[1:]), dtype=torch.uint8)
        prop, chunk, mask, txt, epi = [], [], [], [], []
        o = 0
        for k, (e, lab, p, T) in enumerate(zip(eps, text_labels, paths, lens)):
            self.feats[o:o + T] = torch.from_numpy(np.load(p))
            if with_img:
                im = np.load(ip[k]); assert len(im) == T; self.imgs[o:o + T] = torch.from_numpy(im)
            o += T
            z = np.load(e["path"])
            a, pr = z["actions"], z["proprio"]
            assert len(a) == T, (e["path"], len(a), T)
            ap = np.concatenate([a, np.zeros((CHUNK, a.shape[1]), a.dtype)])
            idx = np.arange(T)[:, None] + np.arange(CHUNK)[None]
            chunk.append(ap[idx]); mask.append((idx < T).astype(np.float32))
            prop.append(pr); txt.append(np.full(T, lab)); epi.append(np.full(T, k))
        self.prop = torch.from_numpy(np.concatenate(prop)).float()
        self.chunk = torch.from_numpy(np.concatenate(chunk)).float()
        self.mask = torch.from_numpy(np.concatenate(mask))
        self.txt = torch.from_numpy(np.concatenate(txt)).long()
        self.epi = np.concatenate(epi)
        self.emb = emb
        self.n_eps = len(eps)

    def __len__(self):
        return len(self.prop)

    def batch(self, idx, text_tok, text_mask, device):
        idx = torch.as_tensor(idx)
        t = self.txt[idx]
        extra = {} if self.imgs is None else dict(img=self.imgs[idx].to(device).permute(0, 3, 1, 2).float() / 255.0)
        return dict(**extra, vis=self.feats[idx].to(device).float(), txt=text_tok[t].to(device).float(), txt_mask=text_mask[t].to(device),
                    prop=self.prop[idx].to(device), emb=torch.full((len(idx),), self.emb, device=device, dtype=torch.long),
                    target=self.chunk[idx].to(device), mask=self.mask[idx].to(device))


def build_pools(condition, heldout, budget, manifest="data/manifests/train_episodes.json", with_img=False):
    man = json.load(open(manifest))
    heldout = tuple(heldout)
    seen = [c for c in COMBOS if c != heldout]
    saw = select_episodes(man, "S", "Sawyer", seen)
    ho = select_episodes(man, "S", "Sawyer", [heldout])
    ho = sorted(ho, key=lambda e: e["layout_id"])[:budget]  # nested: first k Sawyer layouts
    saw_eps = saw + ho
    blank_all = condition == "vision_only"
    saw_lab = [BLANK if blank_all else combo_idx(e) for e in saw_eps]
    info = dict(condition=condition, heldout=list(heldout), budget=budget, n_sawyer_eps=len(saw_eps),
                sawyer_layouts=sorted({e["layout_id"] for e in saw_eps}))
    pools = dict(sawyer=Pool(saw_eps, saw_lab, emb=1, with_img=with_img))
    if condition.startswith("joint") or condition == "vision_only":
        pan = select_episodes(man, "P", "Panda")
        if condition == "joint_correct":
            lab = [combo_idx(e) for e in pan]
        elif condition == "joint_shuffled":
            lab, kept = balanced_shuffle(pan)
            info["shuffle_labels_unchanged"] = f"{kept}/{len(pan)}"
            info["shuffle_label_counts"] = np.bincount(lab, minlength=4).tolist()
            lab = lab.tolist()
        else:  # joint_blank / vision_only
            lab = [BLANK] * len(pan)
        pools["panda"] = Pool(pan, lab, emb=0, with_img=with_img)
        info["n_panda_eps"] = len(pan)
    return pools, info
