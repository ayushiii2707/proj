"""Fill the results block of README.md from the recorded logs (reads dashboard/data.js, written by make_dashboard_data.py).

python scripts/make_dashboard_data.py && python scripts/update_readme.py
Everything between <!-- RESULTS:START --> and <!-- RESULTS:END --> is replaced; nothing else in the README is touched.
"""
import json, re

NAMES = {"sawyer_only": "Sawyer only (baseline)", "joint_correct": "Joint, correct labels", "joint_shuffled": "Joint, shuffled labels",
         "joint_blank": "Joint, blank labels", "vision_only": "Vision only (no language)", "sawyer_only_matched": "Sawyer only, matched compute"}
SEEDS = [17, 29, 43]
D = json.loads(open("dashboard/data.js").read()[len("window.DATA = "):].rstrip().rstrip(";"))
cells, contrasts = D["cells"], D["contrasts"]


def pc(a, b): return f"{a}/{b} ({100 * a / b:.1f}%)"


rows = ["| Condition | seed 17 | seed 29 | seed 43 | mean held-out success | mean seen-task success |", "|---|---|---|---|---|---|"]
for c, n in NAMES.items():
    cs = [cells.get(f"{c}/{s}") for s in SEEDS]; done = [x for x in cs if x]
    mean = f"{sum(100 * x['held'] / x['held_n'] for x in done) / len(done):.1f}% (k={len(done)})" if done else "not run yet"
    seen = f"{sum(100 * x['seen'] / x['seen_n'] for x in done) / len(done):.1f}%" if done else "–"
    rows.append(f"| {n} | " + " | ".join(pc(x["held"], x["held_n"]) if x else "not run yet" for x in cs) + f" | **{mean}** | {seen} |")

crow = ["| Joint-correct minus | difference (pp) | 95% CI | seeds |", "|---|---|---|---|"]
for c in ("sawyer_only", "joint_shuffled", "joint_blank", "vision_only", "sawyer_only_matched"):
    x = contrasts.get(c)
    crow.append(f"| {NAMES[c]} | " + (f"**{x['diff']:+.1f}** | [{x['lo']:+.1f}, {x['hi']:+.1f}] | {len(x['seeds'])} |" if x else "not run yet | | |"))

done_ctrl = {c: sum(1 for s in SEEDS if cells.get(f"{c}/{s}")) for c in ("vision_only", "sawyer_only_matched")}
block = f"""### Held-out Sawyer task *red → right*, 0 target demos (50 frozen test scenes per seed)

![Held-out success by condition](docs/figures/results.png)

{chr(10).join(rows)}

Paired layout-bootstrap contrasts (10,000 draws, 95% CI, pooled over the seeds that finished; **layout uncertainty only, not training-seed variation**). Per-seed differences are in [`results/REPORT.md`](results/REPORT.md).

{chr(10).join(crow)}

Controls finished so far: vision-only {done_ctrl['vision_only']}/3 seeds, matched compute {done_ctrl['sawyer_only_matched']}/3 seeds (this block is regenerated from the logs by `scripts/update_readme.py`).

**How to read it.** A positive language-transfer claim needs joint-correct to beat **both** joint-shuffled and joint-blank, consistently across seeds, and the controls test whether the gain is explained by extra trajectories or extra updates instead of correct words. The target of +10 pp over Sawyer-only is an engineering target, not an outcome.
"""
p = "README.md"
s = open(p).read()
s = re.sub(r"<!-- RESULTS:START -->.*?<!-- RESULTS:END -->", lambda m: "<!-- RESULTS:START -->\n" + block + "<!-- RESULTS:END -->", s, flags=re.S)
open(p, "w").write(s)
print("README results block updated;", sum(1 for v in cells.values() if v), "of", len(cells), "cells present")
