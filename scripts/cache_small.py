"""Cache cropped 112x128 uint8 frames -> data/img_small/<robot>/<name>.npy (for the keypoint branch)."""
import json, os, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xemb.env import decode_jpeg
from xemb.imgprep import prep


def work(path):
    out = path.replace("data/episodes", "data/img_small").replace(".npz", ".npy")
    if os.path.exists(out):
        return 0
    os.makedirs(os.path.dirname(out), exist_ok=True)
    z = np.load(path); j, off = z["jpeg"], z["jpeg_offsets"]
    fr = np.stack([prep(decode_jpeg(j[off[i]:off[i + 1]].tobytes())) for i in range(len(off) - 1)])
    np.save(out + ".tmp.npy", fr); os.replace(out + ".tmp.npy", out)
    return len(fr)


if __name__ == "__main__":
    eps = json.load(open("data/manifests/train_episodes.json"))["episodes"]
    paths = [e["path"] for e in eps if (e["robot"] == "Sawyer" and e["layout_id"][0] in "SD") or (e["robot"] == "Panda" and e["layout_id"][0] == "P")]
    with Pool(4) as p:
        n = sum(p.imap_unordered(work, paths, chunksize=4))
    print("cached frames:", n, "episodes:", len(paths))
