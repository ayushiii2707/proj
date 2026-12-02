"""Dev diagnostic over all seen tasks: state at the first 'close' command vs whether the grasp worked."""
import sys, os, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xemb.backbone import FrozenBackbone, FEAT_DIR
from xemb.env import TwoCubeTrays, Layout, image, proprio, jpeg_roundtrip, COMBOS
from scripts.evaluate import load_policy, DEV
from xemb.imgprep import prep
run = sys.argv[1]; n = int(sys.argv[2]); mode = sys.argv[3] if len(sys.argv) > 3 else "sign"
pol = load_policy(f"{run}/best.pt"); bb = FrozenBackbone(device=DEV)
text = torch.load(f"{FEAT_DIR}/text.pt"); tt, tm = text["tokens"].float(), text["mask"]
env = TwoCubeTrays("Sawyer", img_size=384); rows = []
for L in json.load(open("data/manifests/eval_layouts.json"))["dev"][:n]:
    for (c, t) in [("red", "left"), ("blue", "left"), ("blue", "right")]:
        o = env.set_layout(Layout(L["layout_id"], L["seed"], tuple(L["red_xy"]), tuple(L["blue_xy"]))); q = []; fc = None; g = False; zmax = 0
        for step in range(110):
            if not q:
                e = torch.ones(1, dtype=torch.long, device=DEV); p = torch.from_numpy(proprio(o))[None].to(DEV)
                im = jpeg_roundtrip(image(o)); v = bb.encode_images(im[None]).float(); k = COMBOS.index((c, t))
                sm = torch.from_numpy(prep(im))[None].to(DEV).permute(0, 3, 1, 2).float() / 255.0 if pol.use_cnn else None
                q = list(pol.denorm(pol(v, tt[[k]].to(DEV), tm[[k]].to(DEV), p, e, sm), e).clamp(-1, 1).detach().cpu().numpy()[0][:4])
            a = q.pop(0); d = o["robot0_eef_pos"] - env.cube_pos(c)
            if a[3] > 0 and fc is None: fc = (step, d.copy())
            g |= env.is_grasped(c); zmax = max(zmax, env.cube_pos(c)[2]); o, *_ = env.step(a)
        rows.append((L["layout_id"], f"{c}->{t}", fc, g, zmax))
ok = [r for r in rows if r[3]]; bad = [r for r in rows if not r[3]]
f = lambda rs, i: np.array([abs(r[2][1][i]) for r in rs if r[2]])
print(f"rollouts {len(rows)} | grasped {len(ok)} | never grasped {len(bad)} | never closed {sum(1 for r in rows if r[2] is None)}")
for nm, rs in (("grasped", ok), ("not grasped", bad)):
    if rs:
        dz = np.array([r[2][1][2] for r in rs if r[2]]); dxy = np.array([np.linalg.norm(r[2][1][:2]) for r in rs if r[2]])
        print(f"{nm:12s} n={len(rs):2d} | dz at close: median {np.median(dz):+.3f} [min {dz.min():+.3f}, max {dz.max():+.3f}] | xy err at close: median {np.median(dxy):.3f} [max {dxy.max():.3f}]")
print("not-grasped detail:", [(r[0], r[1], None if r[2] is None else f"dz={r[2][1][2]:+.3f} xy={np.linalg.norm(r[2][1][:2]):.3f}") for r in bad][:14])
