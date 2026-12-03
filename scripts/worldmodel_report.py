"""Summarise the recovery experiment from results/worldmodel/recovery_rollouts.jsonl (paired layout bootstrap)."""
import json, numpy as np
from collections import Counter
rows = [json.loads(l) for l in open("results/worldmodel/recovery_rollouts.jsonl")]
M = ["vla", "wm_real", "wm_shuffled"]; by = {m: {r["layout_id"]: r for r in rows if r["method"] == m} for m in M}
lays = sorted(by["vla"]); rng = np.random.default_rng(0); out = dict(n_layouts=len(lays), methods={}, paired={})
for m in M:
    rs = [by[m][L] for L in lays]; c = Counter(r["primary"] for r in rs if not r["success"])
    out["methods"][m] = dict(success=f"{sum(r['success'] for r in rs)}/{len(rs)}", disturbance_fired=f"{sum(r['disturbance']['fired'] for r in rs)}/{len(rs)}",
        failures=dict(c), candidates=rs[0]["n_candidates"], mean_steps=float(np.mean([r['steps'] for r in rs])),
        vla_ms_per_call_batched=float(np.mean([r["vla_ms_per_call_batched"] for r in rs])), wm_ms_per_call_batched=float(np.mean([r["wm_ms_per_call_batched"] for r in rs])))
def paired(a, b):
    x = np.array([by[a][L]["success"] for L in lays], float); y = np.array([by[b][L]["success"] for L in lays], float)
    idx = rng.integers(0, len(lays), (10000, len(lays))); d = 100 * (x[idx].mean(1) - y[idx].mean(1))
    return dict(diff_pp=100 * (x.mean() - y.mean()), ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                both=int(((x == 1) & (y == 1)).sum()), only_first=int(((x == 1) & (y == 0)).sum()), only_second=int(((x == 0) & (y == 1)).sum()))
for a, b in [("wm_real", "vla"), ("wm_real", "wm_shuffled"), ("wm_shuffled", "vla")]:
    out["paired"][f"{a} - {b}"] = paired(a, b)
lat = json.load(open("results/worldmodel/latency.json")); out["latency_batch1"] = lat
pm = json.load(open("results/worldmodel/prediction_metrics.json")); out["prediction"] = pm
json.dump(out, open("results/worldmodel/summary.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("n_layouts", "methods", "paired")}, indent=1)); print({k: (round(v["p50_ms"], 1), round(v["p95_ms"], 1)) for k, v in lat.items() if isinstance(v, dict)})
