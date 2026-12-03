"""Split-screen demo: the SAME Sawyer scene (identical reset state) under four instructions, outcomes from a trained checkpoint.

python scripts/make_demo.py --run runs/red-right/b0/sawyer_only/s17 --layouts T003,T011
Requires frames saved by:  scripts/evaluate.py --run ... --only T003,T011 --save_video T003,T011 --tag_suffix _demo
Layout: top row red->left | red->right (the held-out combination), bottom row blue->left | blue->right.
"""
import argparse, glob, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.make_clips import panel
import imageio

ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--layouts", required=True); ap.add_argument("--out", default="results/demo"); a = ap.parse_args()
tag = "test_Sawyer_" + a.run.replace("runs/", "").replace("/", "_") + "_demo"
os.makedirs(a.out, exist_ok=True)
for L in a.layouts.split(","):
    cells = []
    for c, t in (("red", "left"), ("red", "right"), ("blue", "left"), ("blue", "right")):
        f = f"results/videos/frames/{tag}_{L}_{c}_{t}.npz"
        cells.append((f"{c} cube -> {t} tray" + ("  (held out)" if (c, t) == ("red", "right") else ""), np.load(f)))
    n = max(len(z["frames"]) for _, z in cells)
    ims = []
    for k in range(n):
        ps = [panel(z["frames"][:, ::2, ::2], k, title, bool(z["success"]), str(z["primary"])) for title, z in cells]
        ims.append(np.concatenate([np.concatenate(ps[:2], 1), np.concatenate(ps[2:], 1)], 0))
    out = f"{a.out}/same_scene_{L}.mp4"; imageio.mimsave(out, ims, fps=10, macro_block_size=1)
    print("wrote", out, f"{len(ims)} frames", {t: (bool(z['success']), str(z['primary'])) for t, z in cells})
