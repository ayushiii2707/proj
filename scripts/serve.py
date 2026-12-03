"""Interactive playground server: run the real simulator and the trained policies from a browser.

python scripts/serve.py [--port 8765] [--device cpu|mps]     then open http://localhost:8765/playground.html

What it exposes (everything runs the same code as the experiments, nothing is mocked):
  /api/meta                     trained runs found on disk, the 50 frozen test layouts, instructions
  /api/preview  (POST)          render the first camera frame for a layout (frozen or custom cube positions)
  /api/rollout  (POST)          closed-loop rollout of a trained policy on a layout + instruction; poll /api/job/<id>
  /api/tele/*   (POST)          drive the robot yourself (keyboard); the same referee judges you
  /api/audit                    recompute every headline number from the raw rollout logs + hash the manifests
Simulator and GL calls all happen on ONE worker thread (offscreen rendering is thread-bound).
"""
import argparse, base64, glob, hashlib, json, os, queue, subprocess, sys, threading, time, uuid
import shutil
from concurrent.futures import Future
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

os.environ.setdefault("XEMB_RES", "384")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
import cv2
import numpy as np
import torch

from xemb.backbone import FEAT_DIR, FrozenBackbone  # noqa: E402
from xemb.data import BLANK  # noqa: E402
from xemb.env import COMBOS, HORIZON, Evaluator, Layout, TwoCubeTrays, SPAWN_X, SPAWN_Y, image, jpeg_roundtrip, proprio  # noqa: E402
from xemb.policy import EXEC, XEmbPolicy  # noqa: E402

DEV = "cpu"
_q = queue.Queue()
_state = dict(bb=None, text=None, pol={}, env={})
JOBS, TELE = {}, {}
LAY = json.load(open("data/manifests/eval_layouts.json"))["test"]
LAYMAP = {L["layout_id"]: L for L in LAY}


def hydrate_bundled_checkpoints():
    """Make optional tracked checkpoint artifacts usable by the existing run API.

    Training outputs remain ignored under ``runs/``. When a clean clone ships a
    small set of tracked checkpoints instead, materialize only missing runtime
    copies; never overwrite a locally trained policy.
    """
    bundled = glob.glob("checkpoints/*_s*_best.pt")
    for src in bundled:
        stem = os.path.basename(src).removesuffix("_best.pt")
        try:
            condition, seed = stem.rsplit("_s", 1)
        except ValueError:
            continue
        dest = f"runs/red-right/b0/{condition}/s{seed}"
        os.makedirs(dest, exist_ok=True)
        if not os.path.exists(f"{dest}/best.pt"):
            shutil.copy2(src, f"{dest}/best.pt")
        log = f"checkpoints/{stem}_train_log.json"
        if os.path.exists(log) and not os.path.exists(f"{dest}/train_log.json"):
            shutil.copy2(log, f"{dest}/train_log.json")
    text = "checkpoints/text.pt"
    if os.path.exists(text):
        os.makedirs(FEAT_DIR, exist_ok=True)
        target = f"{FEAT_DIR}/text.pt"
        if not os.path.exists(target):
            shutil.copy2(text, target)


def sim_worker():
    while True:
        fn, fut = _q.get()
        try:
            fut.set_result(fn())
        except BaseException as e:  # noqa: BLE001 - report to the caller, keep the worker alive
            fut.set_exception(e)


def on_sim(fn):
    f = Future(); _q.put((fn, f)); return f


def jpg(img, q=80):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    return base64.b64encode(buf.tobytes()).decode()


def get_env(robot):
    if robot not in _state["env"]:
        _state["env"][robot] = TwoCubeTrays(robot, img_size=384)
    return _state["env"][robot]


def get_models(run):
    if _state["bb"] is None:
        dtype = torch.float16 if DEV == "mps" else torch.float32
        _state["bb"] = FrozenBackbone(device=DEV, dtype=dtype)
        t = torch.load(f"{FEAT_DIR}/text.pt"); _state["text"] = (t["tokens"].float(), t["mask"])
    if run not in _state["pol"]:
        ck = torch.load(f"{run}/best.pt", map_location="cpu")
        m = XEmbPolicy(**ck["cfg"]).to(DEV); m.load_state_dict(ck["state"]); m.eval()
        cond = json.load(open(f"{run}/train_log.json"))["args"]["condition"]
        _state["pol"][run] = (m, cond)
    return _state["bb"], _state["text"], _state["pol"][run]


def make_layout(d):
    if d.get("layout_id") in LAYMAP and not d.get("custom"):
        L = LAYMAP[d["layout_id"]]; return Layout(L["layout_id"], L["seed"], tuple(L["red_xy"]), tuple(L["blue_xy"])), True
    r = (float(np.clip(d["red"][0], *SPAWN_X)), float(np.clip(d["red"][1], *SPAWN_Y)))
    b = (float(np.clip(d["blue"][0], *SPAWN_X)), float(np.clip(d["blue"][1], *SPAWN_Y)))
    return Layout("custom", 0, r, b), False


def recorded(run, layout_id, instr):
    f = "results/rollouts/test_Sawyer_" + run.replace("runs/", "").replace("/", "_") + ".jsonl"
    if not os.path.exists(f): return None
    for l in open(f):
        r = json.loads(l)
        if r["layout_id"] == layout_id and r["instruction"] == instr:
            return dict(success=r["success"], primary=r["primary"], steps=r["steps"])
    return None


def do_rollout(job, d):
    run, instr = d["run"], d["instruction"]; color, tray = instr.split("->")
    lay, frozen = make_layout(d); env = get_env("Sawyer")
    bb, (tt, tm), (pol, cond) = get_models(run)
    obs = env.set_layout(lay); ev = Evaluator(env, color, tray); q = []
    job["status"] = "running"; t0 = time.time()
    for step in range(HORIZON):
        if not q:
            img = jpeg_roundtrip(image(obs))
            ti = torch.tensor([BLANK if cond == "vision_only" else COMBOS.index((color, tray))])
            with torch.no_grad():
                vis = bb.encode_images(img[None]).float()
                prop = torch.from_numpy(proprio(obs)[None]).to(DEV); emb = torch.ones(1, dtype=torch.long, device=DEV)
                act = pol.denorm(pol(vis, tt[ti].to(DEV), tm[ti].to(DEV), prop, emb, None), emb).clamp(-1, 1).cpu().numpy()[0]
            q = list(act[:EXEC])
        job["frames"].append(jpg(image(obs), 72)); job["step"] = step + 1
        obs, *_ = env.step(q.pop(0))
        if ev.update(): break
    job["frames"].append(jpg(image(obs), 72))
    lab = ev.labels(); job["result"] = dict(lab, steps=ev.steps, seconds=round(time.time() - t0, 1), device=DEV)
    job["recorded"] = recorded(run, lay.layout_id, instr) if frozen else None
    job["status"] = "done"


def start_job(d):
    jid = uuid.uuid4().hex[:8]; job = dict(status="queued", frames=[], step=0, result=None, recorded=None, error=None, meta=d); JOBS[jid] = job
    # On macOS a server launched without a GUI-capable renderer can block while
    # creating the first MuJoCo context. Do not leave the browser indefinitely
    # stuck on "queued"; a normal terminal restart restores the worker.
    def expire():
        if job["status"] in {"queued", "running"}:
            job["status"] = "error"
            job["error"] = "Simulator startup timed out. Restart scripts/serve.py from a normal GUI terminal and try again."
    timer = threading.Timer(50, expire)
    timer.daemon = True
    timer.start()
    def work():
        try: do_rollout(job, d)
        except Exception as e:  # noqa: BLE001
            job["status"], job["error"] = "error", f"{type(e).__name__}: {e}"
        finally:
            timer.cancel()
    on_sim(work); return jid


def meta():
    runs = []
    for p in sorted(glob.glob("runs/red-right/b0/*/s*/best.pt")):
        run = os.path.dirname(p); parts = run.split("/")
        runs.append(dict(run=run, condition=parts[3], seed=int(parts[4][1:])))
    return dict(runs=runs, layouts=[dict(id=L["layout_id"], red=L["red_xy"], blue=L["blue_xy"]) for L in LAY],
                spawn=dict(x=SPAWN_X, y=SPAWN_Y), instructions=[f"{c}->{t}" for c, t in COMBOS], heldout="red->right",
                device=DEV, horizon=HORIZON, training_running=bool(subprocess.run(["pgrep", "-f", "scripts/train.py"], capture_output=True).stdout))


def preview(d):
    lay, _ = make_layout(d); env = get_env(d.get("robot", "Sawyer")); return jpg(image(env.set_layout(lay)), 85)


def tele_start(d):
    robot = d.get("robot", "Sawyer"); color, tray = d["instruction"].split("->"); env = get_env(robot); lay, _ = make_layout(d)
    obs = env.set_layout(lay); sid = uuid.uuid4().hex[:8]
    TELE[sid] = dict(env=env, obs=obs, ev=Evaluator(env, color, tray), step=0, done=False)
    return dict(session=sid, frame=jpg(image(obs), 80), horizon=HORIZON)


def tele_step(d):
    s = TELE[d["session"]]
    if s["done"]: return dict(done=True, result=s.get("result"))
    a = np.clip(np.array(d["action"], float), -1, 1)
    s["obs"], *_ = s["env"].step(a); s["step"] += 1
    ok = s["ev"].update(); end = ok or s["step"] >= HORIZON
    out = dict(frame=jpg(image(s["obs"]), 80), step=s["step"], done=end)
    if end:
        s["done"] = True; out["result"] = s["result"] = dict(s["ev"].labels(), steps=s["ev"].steps)
    return out


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def audit():
    rows = []
    for f in sorted(glob.glob("results/rollouts/test_Sawyer_red-right_b0_*.jsonl")):
        r = [json.loads(l) for l in open(f)]; h = [x for x in r if x["is_heldout"]]; se = [x for x in r if not x["is_heldout"]]
        rows.append(dict(file=os.path.basename(f), n=len(r), held=sum(x["success"] for x in h), held_n=len(h), seen=sum(x["success"] for x in se),
                         seen_n=len(se), sha256=sha(f)[:16]))
    return dict(rows=rows, manifests={os.path.basename(p): sha(p) for p in ("data/manifests/train_episodes.json", "data/manifests/eval_layouts.json")},
                expected={"train_episodes.json": "96a0e825d555da06926002c9e6e2ff6f2d66e3d09f2a7d3304cbe5ae5387b5f6", "eval_layouts.json": "ded01bd7661a7bb9f0c776454c770222d32c79544f9d44c1aee9dec88ced43e8"})


class H(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k): super().__init__(*a, directory=os.path.join(ROOT, "dashboard"), **k)
    def log_message(self, *a): pass
    def _send(self, obj, code=200):
        b = json.dumps(obj).encode(); self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/api/meta": return self._send(meta())
        if p == "/api/audit": return self._send(audit())
        if p.startswith("/api/job/"):
            j = JOBS.get(p.split("/")[-1]); cur = int(self.path.split("cursor=")[1]) if "cursor=" in self.path else 0
            if not j: return self._send(dict(error="unknown job"), 404)
            return self._send(dict(status=j["status"], step=j["step"], frames=j["frames"][cur:], next=len(j["frames"]), result=j["result"], recorded=j["recorded"], error=j["error"]))
        return super().do_GET()
    def do_POST(self):
        d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}"); p = self.path
        try:
            if p == "/api/rollout": return self._send(dict(job=start_job(d)))
            if p == "/api/preview": return self._send(dict(frame=on_sim(lambda: preview(d)).result()))
            if p == "/api/tele/start": return self._send(on_sim(lambda: tele_start(d)).result())
            if p == "/api/tele/step": return self._send(on_sim(lambda: tele_step(d)).result())
        except Exception as e:  # noqa: BLE001
            return self._send(dict(error=f"{type(e).__name__}: {e}"), 500)
        self._send(dict(error="not found"), 404)


def main():
    global DEV
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8765); ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    hydrate_bundled_checkpoints()
    busy = bool(subprocess.run(["pgrep", "-f", "scripts/train.py"], capture_output=True).stdout)
    DEV = a.device if a.device != "auto" else ("cpu" if busy or not torch.backends.mps.is_available() else "mps")
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"playground on http://localhost:{a.port}/playground.html  (policy device: {DEV}{' - a training job is running, so CPU is used' if busy and a.device == 'auto' else ''})", flush=True)
    sim_worker()   # macOS requires the GL/MuJoCo renderer on the MAIN thread


if __name__ == "__main__":
    main()
