"""Reachability check + scripted-expert readiness on a set of layouts for both arms."""
import sys, json, time, argparse, numpy as np
sys.path.insert(0, '.')
from xemb.env import TwoCubeTrays, Layout, Evaluator, COMBOS, SPAWN_X, SPAWN_Y, TRAY_CENTERS, TABLE_OFFSET, HORIZON
from xemb.expert import ScriptedExpert

ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=10); ap.add_argument('--seed0', type=int, default=900000)
ap.add_argument('--noise', type=float, default=0.0); ap.add_argument('--out', default='results/bench/expert_check.json')
args = ap.parse_args()
out = {}
for robot in ["Panda", "Sawyer"]:
    env = TwoCubeTrays(robot, use_camera_obs=False)
    # 1) reachability: drive eef to spawn corners (cube height) and both trays (release height)
    reach = {}
    pts = {f"spawn_{x:+.2f}_{y:+.2f}": (x, y, TABLE_OFFSET[2] + 0.015) for x in SPAWN_X for y in SPAWN_Y}
    pts.update({f"tray_{k}": (c[0], c[1], TABLE_OFFSET[2] + 0.075) for k, c in TRAY_CENTERS.items()})
    for name, p in pts.items():
        o = env.set_layout(Layout("far", 0, (0.6, 0.35), (0.6, -0.35)))  # cubes out of the way
        p = np.array(p)
        for _ in range(120):
            a = np.clip(0.7 * (p - o["robot0_eef_pos"]) / 0.05, -1, 1)
            o, *_ = env.step(np.concatenate([a, [-1]]))
        reach[name] = round(float(np.linalg.norm(p - o["robot0_eef_pos"])), 4)
    # 2) expert success on layouts, all four instructions from the same layout
    rows = []
    t0 = time.time()
    for i in range(args.n):
        lay = Layout.sample(f"chk{i}", args.seed0 + i)
        for color, tray in COMBOS:
            o = env.set_layout(lay)
            ev = Evaluator(env, color, tray)
            ex = ScriptedExpert(env, color, tray, rng=np.random.default_rng(i), noise=args.noise)
            for t in range(HORIZON):
                o, *_ = env.step(ex.act(o))
                if ev.update(): break
            lab = ev.labels(); lab.update(layout=lay.layout_id, instr=f"{color}->{tray}", steps=ev.steps)
            rows.append(lab)
    succ = sum(r['success'] for r in rows)
    out[robot] = dict(reach_err_m=reach, max_reach_err=max(reach.values()), expert_success=f"{succ}/{len(rows)}",
                      mean_steps_success=float(np.mean([r['steps'] for r in rows if r['success']] or [0])),
                      failures=[r for r in rows if not r['success']], s_per_ep=(time.time() - t0) / len(rows))
    print(robot, "max reach err", out[robot]['max_reach_err'], "worst", max(reach, key=reach.get),
          "| expert", out[robot]['expert_success'], "steps", round(out[robot]['mean_steps_success'], 1),
          "| fails", [(f['instr'], f['primary']) for f in out[robot]['failures']][:8])
json.dump(out, open(args.out, 'w'), indent=1, default=str)
