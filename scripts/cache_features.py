"""Encode every stored frame once with the frozen backbone -> data/features/<robot>/<name>.npy (fp16).
Also encodes all instruction strings (+ blank) -> data/features/text.pt.
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xemb.backbone import FrozenBackbone, BLANK_INSTRUCTION, VLM_ID, FEAT_DIR  # noqa: E402
from xemb.env import COMBOS, instruction_text, decode_jpeg  # noqa: E402


def load_frames(path):
    z = np.load(path)
    j, off = z["jpeg"], z["jpeg_offsets"]
    return np.stack([decode_jpeg(j[off[i]:off[i + 1]].tobytes()) for i in range(len(off) - 1)])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--manifest", default="data/manifests/train_episodes.json"); ap.add_argument("--bs", type=int, default=48); ap.add_argument("--only", default=None, help="e.g. Sawyer:SD"); ap.add_argument("--combo", default=None, help="e.g. red,right")
    a = ap.parse_args()
    bb = FrozenBackbone()
    texts = [instruction_text(c, t) for c, t in COMBOS] + [BLANK_INSTRUCTION]
    tok, mask = bb.encode_text(texts)
    os.makedirs(FEAT_DIR, exist_ok=True)
    from huggingface_hub import snapshot_download
    rev = os.path.basename(snapshot_download(VLM_ID, local_files_only=True))
    torch.save(dict(texts=texts, tokens=tok.half(), mask=mask, vlm_id=VLM_ID, vlm_revision=rev), f"{FEAT_DIR}/text.pt")
    eps = [e for e in json.load(open(a.manifest))["episodes"] if not (e["robot"] == "Panda" and e["layout_id"].startswith("T"))]
    if a.only:
        rb, pre = a.only.split(":"); eps = [e for e in eps if e["robot"] == rb and e["layout_id"][0] in pre]
    if a.combo:
        c0, t0_ = a.combo.split(","); eps = [e for e in eps if (e["color"], e["tray"]) == (c0, t0_)]
    eps.sort(key=lambda e: (e["robot"] != "Sawyer", e["path"]))  # Sawyer first so pilots can start early
    t0, nfr = time.time(), 0
    for i, e in enumerate(eps):
        out = e["path"].replace("data/episodes", FEAT_DIR).replace(".npz", ".npy")
        if os.path.exists(out):
            continue
        os.makedirs(os.path.dirname(out), exist_ok=True)
        fr = load_frames(e["path"])
        feats = torch.cat([bb.encode_images(fr[k:k + a.bs]).cpu() for k in range(0, len(fr), a.bs)])
        np.save(out + ".tmp.npy", feats.numpy().astype(np.float16)); os.replace(out + ".tmp.npy", out)  # atomic
        nfr += len(fr)
        if i % 50 == 0:
            print(f"{i}/{len(eps)} eps, {nfr/(time.time()-t0):.1f} frames/s", flush=True)
    print(f"done {nfr} frames in {time.time()-t0:.0f}s; vlm revision {rev}")


if __name__ == "__main__":
    main()
