"""Sawyer rollouts with mistakes and recovery, for the world-model experiment (scripted simulation data).

python scripts/collect_wm.py            # 150 training rollouts (new layouts W000..) + 50 held-out rollouts on the test layouts
Perturbations: (a) per-step Gaussian action noise, (b) occasional 3-step action-variation bursts, (c) the pre-registered
disturbance: at control step FIRE_STEP, if the instructed cube is still on the table and not touched, shift it by a fixed
displacement along y toward the table centre. The expert uses privileged state, so it re-aims and recovers.
"""
import hashlib, json, os, sys, time
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xemb.env import TwoCubeTrays, Layout, Evaluator, COMBOS, HORIZON, image, proprio, encode_jpeg, instruction_text, TABLE_OFFSET, CUBE_HALF  # noqa: E402
from xemb.expert import ScriptedExpert  # noqa: E402

IMG, NOISE, FIRE_STEP, DISP = 384, 0.35, 12, 0.07
OUT = "data/episodes/Sawyer"
_env = {}


def disturbance_delta(layout_y: float) -> np.ndarray:
    """Fixed rule: 7 cm along y, toward the table centre (keeps the cube inside the spawn region: |y| <= 0.12)."""
    return np.array([0.0, DISP if layout_y <= 0 else -DISP])


def run(job):
    lay, color, tray, tag, disturb = job
    if "env" not in _env:
        _env["env"] = TwoCubeTrays("Sawyer", img_size=IMG)
    env = _env["env"]
    rng = np.random.default_rng(lay.seed * 31 + COMBOS.index((color, tray)))
    obs = env.set_layout(lay); h0 = env.state_hash(); ev = Evaluator(env, color, tray)
    ex = ScriptedExpert(env, color, tray, rng=rng, noise=NOISE)
    ims, props, acts, priv = [], [], [], []
    info = dict(layout_id=lay.layout_id, init_state_hash=h0, trigger=f"control step {FIRE_STEP}, cube untouched and on the table", fired=False, step=FIRE_STEP)
    burst = 0
    for t in range(HORIZON):
        if disturb and t == FIRE_STEP and not env.is_grasped(color) and env.cube_pos(color)[2] < TABLE_OFFSET[2] + CUBE_HALF + 0.01:
            p0 = env.cube_pos(color).copy(); d = disturbance_delta(p0[1])
            q = env.sim.data.get_joint_qpos(env.cubes[color].joints[0]).copy(); q[0] += d[0]; q[1] += d[1]
            env.sim.data.set_joint_qpos(env.cubes[color].joints[0], q); env.sim.data.set_joint_qvel(env.cubes[color].joints[0], np.zeros(6))
            env.sim.forward(); obs = env._get_observations(force_update=True)
            info.update(fired=True, displacement_xy=d.tolist(), cube_before=p0.tolist(), cube_after=env.cube_pos(color).tolist())
        a = ex.act(obs)
        if burst > 0:
            a[:3] = np.clip(a[:3] + rng.normal(0, 0.5, 3), -1, 1); burst -= 1
        elif rng.random() < 0.04:
            burst = 3
        ims.append(image(obs)); props.append(proprio(obs)); acts.append(a.astype(np.float32))
        priv.append(np.concatenate([env.cube_pos("red"), env.cube_pos("blue")]))
        obs, *_ = env.step(a)
        if ev.update():
            break
    path = f"{OUT}/{lay.layout_id}_{color}_{tray}.npz"
    jp = [np.frombuffer(encode_jpeg(im), np.uint8) for im in ims]
    np.savez(path, jpeg=np.concatenate(jp), jpeg_offsets=np.cumsum([0] + [len(j) for j in jp]), proprio=np.stack(props), actions=np.stack(acts),
             privileged_cube_pos=np.stack(priv))
    lab = ev.labels()
    return dict(robot="Sawyer", embodiment_id=1, layout_id=lay.layout_id, seed=lay.seed, color=color, tray=tray, instruction=instruction_text(color, tray),
                path=path, sha256=hashlib.sha256(open(path, "rb").read()).hexdigest(), T=len(acts), success=bool(lab["success"]), tag=tag, disturbance=info)


def main():
    os.makedirs("data/manifests", exist_ok=True)
    jobs = []
    for i in range(150):   # training layouts: new seeds, disjoint from the P/S/D/T ranges
        lay = Layout.sample(f"W{i:03d}", 500_000 + i); c, t = COMBOS[i % 4]
        jobs.append((lay, c, t, "wm_train", True))
    for L in json.load(open("data/manifests/eval_layouts.json"))["test"]:   # held-out: test layouts, one seen task (blue -> right)
        lay = Layout(L["layout_id"], L["seed"], tuple(L["red_xy"]), tuple(L["blue_xy"]))
        jobs.append((Layout("W" + lay.layout_id, lay.seed, lay.red_xy, lay.blue_xy), "blue", "right", "wm_heldout", True))
    t0 = time.time()
    with Pool(3) as p:
        rows = []
        for i, r in enumerate(p.imap_unordered(run, jobs, chunksize=2)):
            rows.append(r)
            if i % 25 == 0:
                print(f"{i+1}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)
    man = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), expert_noise=NOISE, fire_step=FIRE_STEP, displacement_m=DISP,
               n_train=sum(r["tag"] == "wm_train" for r in rows), n_heldout=sum(r["tag"] == "wm_heldout" for r in rows),
               disturbance_fired=sum(r["disturbance"]["fired"] for r in rows), episodes=sorted(rows, key=lambda r: r["path"]))
    json.dump(man, open("data/manifests/wm_episodes.json", "w"), indent=1)
    print("done", len(rows), "fired", man["disturbance_fired"], "success", sum(r["success"] for r in rows), f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
