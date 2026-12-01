"""Frozen split definition. Layouts are split BEFORE instruction variants are generated;
all instruction variants of one layout always live in the same split.

Seed ranges are disjoint by construction, so layout IDs never overlap across splits.
"""
from .env import Layout, COMBOS

HELDOUT_DEFAULT = ("red", "right")

SPLITS = {
    # name: (prefix, seed_base, n_layouts)
    "panda_train": ("P", 100_000, 100),   # 100 layouts x 4 instructions = 400 Panda demos (100/combination)
    "sawyer_train": ("S", 200_000, 40),   # 40 layouts x 3 seen instructions = 120 Sawyer demos
    "dev": ("D", 300_000, 20),
    "test": ("T", 400_000, 50),
}
# Held-out-combination Sawyer demos (low-data budgets) are taken from the FIRST k Sawyer
# training layouts, so budgets are nested: 5 ⊂ 20.
HELDOUT_BUDGETS = (0, 5, 20)


def layouts(split: str, n: int | None = None):
    prefix, base, total = SPLITS[split]
    n = total if n is None else min(n, total)
    return [Layout.sample(f"{prefix}{i:03d}", base + i) for i in range(n)]


def seen_combos(heldout=HELDOUT_DEFAULT):
    return [c for c in COMBOS if c != tuple(heldout)]
