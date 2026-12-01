"""Dev diagnostic: where is the gripper relative to the requested cube when the policy first commands 'close'?"""
import sys, os, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xemb.backbone import FrozenBackbone, FEAT_DIR
from xemb.env import TwoCubeTrays, Layout, image, proprio, jpeg_roundtrip, COMBOS
from scripts.evaluate import load_policy, DEV
run, n = sys.argv[1], int(sys.argv[2])
pol = load_policy(f"{run}/best.pt"); bb = FrozenBackbone(device=DEV)
text = torch.load(f"{FEAT_DIR}/text.pt"); tt, tm = text["tokens"].float(), text["mask"]
env = TwoCubeTrays("Sawyer", img_size=384)
for L in json.load(open("data/manifests/eval_layouts.json"))["dev"][:n]:
    for (c, t) in [("blue", "left"), ("red", "left")]:
        o = env.set_layout(Layout(L["layout_id"], L["seed"], tuple(L["red_xy"]), tuple(L["blue_xy"]))); q = []; first = None; minxy = 9
        for step in range(120):
            if not q:
                e = torch.ones(1, dtype=torch.long, device=DEV); p = torch.from_numpy(proprio(o))[None].to(DEV)
                v = bb.encode_images(jpeg_roundtrip(image(o))[None]).float(); k = COMBOS.index((c, t))
                q = list(pol.denorm(pol(v, tt[[k]].to(DEV), tm[[k]].to(DEV), p, e), e).clamp(-1, 1).detach().cpu().numpy()[0][:4])
            a = q.pop(0)
            d = o["robot0_eef_pos"] - env.cube_pos(c); minxy = min(minxy, np.linalg.norm(d[:2]))
            if a[3] > 0 and first is None:
                first = (step, d.round(3))
            o, *_ = env.step(a)
        print(L["layout_id"], c, t, "first close at step", first[0] if first else None, "eef-cube dxyz", first[1] if first else None, "| min xy dist", round(minxy, 3), "| grasped", env.is_grasped(c))
