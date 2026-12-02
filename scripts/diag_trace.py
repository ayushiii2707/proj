"""Dev diagnostic: per-step trace around the grasp (gripper command, eef-cube offset, contact, cube lift)."""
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
    c, t = "blue", "left"
    o = env.set_layout(Layout(L["layout_id"], L["seed"], tuple(L["red_xy"]), tuple(L["blue_xy"]))); q = []; tr = []
    for step in range(110):
        if not q:
            e = torch.ones(1, dtype=torch.long, device=DEV); p = torch.from_numpy(proprio(o))[None].to(DEV)
            v = bb.encode_images(jpeg_roundtrip(image(o))[None]).float(); k = COMBOS.index((c, t))
            q = list(pol.denorm(pol(v, tt[[k]].to(DEV), tm[[k]].to(DEV), p, e), e).clamp(-1, 1).detach().cpu().numpy()[0][:4])
        a = q.pop(0); d = o["robot0_eef_pos"] - env.cube_pos(c)
        tr.append((step, float(a[3]), d.copy(), env.is_grasped(c), float(env.cube_pos(c)[2])))
        o, *_ = env.step(a)
    fc = next((i for i, x in enumerate(tr) if x[1] > 0), None)
    print(f"--- {L['layout_id']} {c}->{t}: first close step {fc}; ever grasped {any(x[3] for x in tr)}; max cube z {max(x[4] for x in tr):.3f}")
    if fc is not None:
        for i in range(max(0, fc - 3), min(len(tr), fc + 22), 3):
            s, g, d, gr, z = tr[i]; print(f"  t={s:3d} grip_cmd={g:+.2f} eef-cube dxyz=({d[0]:+.3f},{d[1]:+.3f},{d[2]:+.3f}) contact={gr} cube_z={z:.3f}")
