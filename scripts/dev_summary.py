"""Summarise dev-split rollouts for recipe selection. Uses SEEN combinations only (held-out excluded)."""
import glob, json, sys
from collections import Counter
for f in sorted(glob.glob("results/rollouts/dev_*.jsonl")):
    rows = [json.loads(l) for l in open(f)]
    se = [r for r in rows if not r["is_heldout"]]
    c = Counter(r["primary"] for r in se)
    per = {i: f"{sum(r['success'] for r in se if r['instruction']==i)}/{sum(1 for r in se if r['instruction']==i)}" for i in sorted({r['instruction'] for r in se})}
    print(f"{f.split('/')[-1]:60s} seen {sum(r['success'] for r in se)}/{len(se)} | {per} | {dict(c)}")
