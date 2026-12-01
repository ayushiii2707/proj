"""One-command scripted-expert data collection + frozen manifests.

python scripts/collect.py            # Panda 100 layouts x4, Sawyer 40 layouts x4, dev/test manifests
python scripts/collect.py --small    # tiny pilot
Episodes: data/episodes/<robot>/<layout>_<color>_<tray>.npz (scripted simulation data).
"""
import argparse, hashlib, json, os, sys, time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xemb.env import TwoCubeTrays, Evaluator, COMBOS, HORIZON, instruction_text, image, proprio, encode_jpeg  # noqa: E402
from xemb.expert import ScriptedExpert  # noqa: E402
from xemb.splits import layouts, SPLITS  # noqa: E402

IMG = 384
NOISE = 0.1
MAX_ATTEMPTS = 5
OUT = "data/episodes"
_env = {}


def _get_env(robot):
    if robot not in _env:
        _env[robot] = TwoCubeTrays(robot, img_size=IMG)
    return _env[robot]


def collect_one(job):
    robot, lay, color, tray = job
    env = _get_env(robot)
    path = f"{OUT}/{robot}/{lay.layout_id}_{color}_{tray}.npz"
    rejects = []
    for attempt in range(MAX_ATTEMPTS):
        obs = env.set_layout(lay)
        h0 = env.state_hash()
        ev = Evaluator(env, color, tray)
        ex = ScriptedExpert(env, color, tray, rng=np.random.default_rng(lay.seed * 100 + COMBOS.index((color, tray)) * 10 + attempt), noise=NOISE)
        ims, props, acts, priv = [], [], [], []
        for t in range(HORIZON):
            a = ex.act(obs)
            ims.append(image(obs)); props.append(proprio(obs)); acts.append(a)
            priv.append(np.concatenate([env.cube_pos("red"), env.cube_pos("blue")]))
            obs, *_ = env.step(a)
            if ev.update():
                break
        lab = ev.labels()
        if lab["success"]:
            jp = [np.frombuffer(encode_jpeg(im), np.uint8) for im in ims]
            np.savez(path, jpeg=np.concatenate(jp), jpeg_offsets=np.cumsum([0] + [len(j) for j in jp]),
                     proprio=np.stack(props), actions=np.stack(acts), privileged_cube_pos=np.stack(priv))
            sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
            return dict(robot=robot, embodiment_id=int(robot == "Sawyer"), layout_id=lay.layout_id, seed=lay.seed,
                        color=color, tray=tray, instruction=instruction_text(color, tray), path=path, sha256=sha,
                        T=len(acts), init_state_hash=h0, attempts=attempt + 1, rejected=rejects)
        rejects.append(dict(attempt=attempt, reason=lab["primary"], steps=ev.steps))
    return dict(robot=robot, layout_id=lay.layout_id, color=color, tray=tray, path=None, attempts=MAX_ATTEMPTS, rejected=rejects)


def init_hashes(job):
    robot, lay = job
    env = TwoCubeTrays(robot, use_camera_obs=False) if robot not in _env else _env[robot]
    _env.setdefault(robot, env)
    env.set_layout(lay)
    return lay.layout_id, robot, env.state_hash()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--small", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    n_p, n_s = (8, 6) if a.small else (None, None)
    jobs = [("Panda", L, c, t) for L in layouts("panda_train", n_p) for c, t in COMBOS]
    jobs += [("Sawyer", L, c, t) for L in layouts("sawyer_train", n_s) for c, t in COMBOS]
    n_d, n_t = (4, 4) if a.small else (None, None)
    jobs += [("Sawyer", L, c, t) for L in layouts("dev", n_d) for c, t in COMBOS]
    jobs += [(r, L, c, t) for r in ("Panda", "Sawyer") for L in layouts("test", n_t) for c, t in COMBOS]
    for r in ("Panda", "Sawyer"):
        os.makedirs(f"{OUT}/{r}", exist_ok=True)
    t0 = time.time()
    with Pool(a.workers) as pool:
        rows = []
        for i, r in enumerate(pool.imap_unordered(collect_one, jobs, chunksize=4)):
            rows.append(r)
            if i % 40 == 0:
                print(f"{i+1}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)
        ev_jobs = [(r, L) for s in ("dev", "test") for L in layouts(s) for r in ("Panda", "Sawyer")]
        hashes = pool.map(init_hashes, ev_jobs)
    ok = [r for r in rows if r["path"]]
    failed_attempts = sum(len(r["rejected"]) for r in rows)
    reasons = {}
    for r in rows:
        for x in r["rejected"]:
            reasons[x["reason"]] = reasons.get(x["reason"], 0) + 1
    man = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), data_type="scripted simulation data (privileged-state expert)",
               img_size=IMG, expert_noise=NOISE, splits={k: dict(prefix=v[0], seed_base=v[1], n_layouts=v[2]) for k, v in SPLITS.items()},
               n_jobs=len(jobs), n_accepted=len(ok), n_failed_attempts=failed_attempts, rejection_reasons=reasons,
               unfilled=[r for r in rows if not r["path"]], collection_s=time.time() - t0,
               episodes=sorted(ok, key=lambda r: r["path"]))
    eval_layouts = {}
    for s in ("dev", "test"):
        eval_layouts[s] = [dict(L.to_dict(), init_state_hash={rb: h for lid, rb, h in hashes if lid == L.layout_id}) for L in layouts(s)]
    os.makedirs("data/manifests", exist_ok=True)
    tag = "_small" if a.small else ""
    json.dump(man, open(f"data/manifests/train_episodes{tag}.json", "w"), indent=1)
    json.dump(eval_layouts, open(f"data/manifests/eval_layouts{tag}.json", "w"), indent=1)
    for f in (f"train_episodes{tag}.json", f"eval_layouts{tag}.json"):
        print(f, hashlib.sha256(open(f"data/manifests/{f}", "rb").read()).hexdigest())
    print(f"accepted {len(ok)}/{len(jobs)}, failed attempts {failed_attempts} {reasons}, {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
