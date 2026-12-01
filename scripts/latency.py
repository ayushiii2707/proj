"""Inference latency on named hardware: batch 1, after warm-up, backbone+head end-to-end and head only."""
import json, os, platform, subprocess, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xemb.backbone import FEAT_DIR  # noqa: E402
from xemb.backbone import FrozenBackbone
from scripts.evaluate import load_policy, DEV

run = sys.argv[1]
pol = load_policy(f"{run}/best.pt"); bb = FrozenBackbone(device=DEV)
text = torch.load(f"{FEAT_DIR}/text.pt"); tt, tm = text["tokens"].float()[:1].to(DEV), text["mask"][:1].to(DEV)
img = np.random.default_rng(0).integers(0, 255, (1, 256, 256, 3), dtype=np.uint8)
prop = torch.zeros(1, 9, device=DEV); emb = torch.ones(1, dtype=torch.long, device=DEV)
def full():
    v = bb.encode_images(img).float(); return pol.denorm(pol(v, tt, tm, prop, emb), emb).cpu()
v0 = bb.encode_images(img).float()
def head():
    return pol(v0, tt, tm, prop, emb).cpu()
res = {}
for name, fn in (("full", full), ("head", head)):
    with torch.no_grad():
        for _ in range(30): fn()
        ts = []
        for _ in range(200):
            torch.mps.synchronize(); t = time.perf_counter(); fn(); torch.mps.synchronize(); ts.append((time.perf_counter() - t) * 1000)
    res[name] = ts
chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
out = dict(hardware=f"{chip}, 8 GB unified memory, PyTorch {torch.__version__} MPS, backbone fp16, head fp32", warmup=30, n=200,
           p50_ms=float(np.percentile(res["full"], 50)), p95_ms=float(np.percentile(res["full"], 95)),
           head_p50_ms=float(np.percentile(res["head"], 50)), head_p95_ms=float(np.percentile(res["head"], 95)), run=run)
os.makedirs("results/bench", exist_ok=True); json.dump(out, open("results/bench/latency.json", "w"), indent=1); print(out)
