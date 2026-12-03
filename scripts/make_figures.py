"""Figures for the README, generated from the recorded logs (nothing typed by hand).

python scripts/make_figures.py        # writes docs/figures/{results,failures,architecture,pipeline}.png
Results and failure charts read results/rollouts/*.jsonl and are regenerated whenever new runs finish.
"""
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = "docs/figures"; os.makedirs(OUT, exist_ok=True)
SEEDS = [17, 29, 43]
NAMES = {"sawyer_only": "Sawyer only (baseline)", "joint_correct": "Joint, correct labels", "joint_shuffled": "Joint, shuffled labels",
         "joint_blank": "Joint, blank labels", "vision_only": "Vision only (no language)", "sawyer_only_matched": "Sawyer only, matched compute"}
COL = {"sawyer_only": "#7a7f9a", "joint_correct": "#2f9e44", "joint_shuffled": "#e8590c", "joint_blank": "#f2b01e", "vision_only": "#1c7ed6", "sawyer_only_matched": "#7048e8"}
INK, MUTE = "#1b1b2f", "#6b6f85"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": MUTE, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTE, "ytick.color": INK})


def load(c, s):
    f = f"results/rollouts/test_Sawyer_red-right_b0_{c}_s{s}.jsonl"
    return [json.loads(l) for l in open(f)] if os.path.exists(f) else None


def results_and_failures():
    R = {c: {s: load(c, s) for s in SEEDS} for c in NAMES}
    held = {c: [sum(x["success"] for x in r if x["is_heldout"]) for s, r in R[c].items() if r] for c in NAMES}
    conds = [c for c in NAMES if held[c]]
    fig, ax = plt.subplots(figsize=(9.2, 0.8 * len(conds) + 1.7), dpi=170)
    for i, c in enumerate(reversed(conds)):
        v = [100 * h / 50 for h in held[c]]; m = float(np.mean(v))
        ax.barh(i, m, color=COL[c], height=0.55, alpha=0.9)
        ax.scatter(v, [i] * len(v), s=46, color="white", edgecolor=INK, zorder=3, linewidth=1.3)
        ax.text(max(v + [m]) + 2.2, i, f"{m:.1f}%  (n={len(v)} seeds)", va="center", fontsize=10, color=INK)
    ax.set_yticks(range(len(conds))); ax.set_yticklabels([NAMES[c] for c in reversed(conds)], fontsize=10.5)
    ax.set_xlim(0, 60); ax.set_xlabel("held-out success, red cube → right tray (%, 50 test scenes per seed)")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.set_title("Held-out Sawyer task, 0 target demos (bars = mean over seeds, dots = individual seeds)", fontsize=11, loc="left", color=INK)
    fig.tight_layout(); fig.savefig(f"{OUT}/results.png"); plt.close(fig)

    labels = {"no_grasp": "never grasped", "dropped": "dropped", "wrong_object": "moved wrong cube", "wrong_tray": "right cube, wrong tray", "timeout": "timed out"}
    tot = {k: 0 for k in labels}; n = 0
    for c in conds:
        for r in R[c].values():
            if not r: continue
            for x in r:
                if x["is_heldout"]:
                    n += 1
                    for k in labels: tot[k] += int(x[k])
    fig, ax = plt.subplots(figsize=(7.5, 3.0), dpi=170)
    ks = list(labels); vals = [100 * tot[k] / n for k in ks]
    ax.barh(range(len(ks)), vals, color="#e8590c", alpha=0.85, height=0.55)
    for i, (k, v) in enumerate(zip(ks, vals)): ax.text(v + 1, i, f"{tot[k]}/{n}", va="center", fontsize=9.5)
    ax.set_yticks(range(len(ks))); ax.set_yticklabels([labels[k] for k in ks]); ax.invert_yaxis(); ax.set_xlim(0, 100)
    ax.set_xlabel("% of held-out rollouts (labels are not exclusive)")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.set_title("How held-out rollouts fail (all conditions and seeds run so far)", fontsize=11, loc="left")
    fig.tight_layout(); fig.savefig(f"{OUT}/failures.png"); plt.close(fig)


def box(ax, x, y, w, h, text, fc="#eef1ff", ec="#4c5bd4", fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, a, b, color=MUTE):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, lw=1.4, color=color))


def architecture():
    fig, ax = plt.subplots(figsize=(13, 6.6), dpi=170); ax.set_xlim(0, 22); ax.set_ylim(0, 11.2); ax.axis("off")
    FROZ, TRAIN, ROBOT = "#e7f5ff", "#ebfbee", "#fff4e6"
    ax.text(0.2, 10.7, "Policy architecture: 11.7 M trainable parameters (SmolVLM2 backbone frozen)", fontsize=13, fontweight="bold", color=INK)
    rows = [(8.3, "Camera image\n384 x 384 RGB\n(JPEG q=90 round-trip)", "SmolVLM2-500M vision encoder\n+ connector (FROZEN)\n-> 36 visual tokens x 960", FROZ, "#1c7ed6"),
            (5.8, "Instruction text\n\"Put the red cube in\nthe right tray.\"", "SmolVLM2 language model\nfirst 16 layers (FROZEN)\n-> text tokens x 960", FROZ, "#1c7ed6"),
            (3.3, "Proprioception (9-D)\neef pos 3 + quat 4\n+ gripper joints 2", "Robot-specific state adapter\nMLP 9 -> d -> d, one per robot\nnormalised with train stats", ROBOT, "#e8590c"),
            (0.8, "Embodiment ID\n0 = Panda, 1 = Sawyer", "Embodiment embedding\n+ 8 learned action queries", TRAIN, "#2f9e44")]
    for y, a, b, fc, ec in rows:
        box(ax, 0.2, y, 3.6, 1.8, a, "#f8f9fa", MUTE, fs=8.6); box(ax, 4.6, y, 4.8, 1.8, b, fc, ec, fs=8.6)
        arrow(ax, (3.8, y + 0.9), (4.6, y + 0.9)); arrow(ax, (9.4, y + 0.9), (10.3, 5.4))
    box(ax, 10.3, 1.6, 5.2, 7.6, "Shared transformer trunk\n(trained from scratch)\n\nLayerNorm + Linear projections to d = 384\n+ learned position and token-type\nembeddings\n\n6 layers, 6 heads, d = 384\npre-norm, GELU MLP (4d), dropout 0.1\n\nfull self-attention over\ntext | vision | state | embodiment |\n8 action queries", TRAIN, "#2f9e44", fs=9)
    box(ax, 16.6, 6.3, 5.0, 2.4, "Robot-specific action head\nLinear(384 -> 4), one per robot\ndenormalised with that robot's stats", ROBOT, "#e8590c", fs=8.6)
    box(ax, 16.6, 2.5, 5.0, 2.7, "Action chunk: 8 steps x 4\n[dx, dy, dz, gripper]\nexecute the first 4, observe, replan\n(OSC_POSITION delta, 20 Hz)", "#fff9db", "#f08c00", fs=8.8, bold=True)
    arrow(ax, (15.5, 7.5), (16.6, 7.5)); arrow(ax, (19.1, 6.3), (19.1, 5.2))
    for k, (fc, ec, t) in enumerate(((FROZ, "#1c7ed6", "frozen pretrained"), (TRAIN, "#2f9e44", "trained, shared"), (ROBOT, "#e8590c", "trained, per robot"))):
        x = 16.6 + 0 * k; y = 1.3 - 0.55 * k
        ax.add_patch(FancyBboxPatch((x, y), 0.5, 0.35, boxstyle="round,pad=0.01", fc=fc, ec=ec)); ax.text(x + 0.75, y + 0.17, t, va="center", fontsize=8.8)
    fig.savefig(f"{OUT}/architecture.png", bbox_inches="tight", facecolor="white"); plt.close(fig)


def pipeline():
    fig, ax = plt.subplots(figsize=(14, 5.4), dpi=170); ax.set_xlim(0, 24.2); ax.set_ylim(0, 9); ax.axis("off")
    ax.text(0.2, 8.5, "Experiment pipeline", fontsize=13, fontweight="bold", color=INK)
    top = [(0.2, "Simulator\nrobosuite 1.4 + MuJoCo 3.1.6\ntwo cubes, two trays,\none overhead camera", "#f8f9fa", MUTE),
           (5.0, "Scripted expert (privileged state)\napproach, descend, grasp, lift,\ntransport, lower, release, retreat\n1,040 demos, 0 rejected", "#e7f5ff", "#1c7ed6"),
           (9.8, "Frozen-backbone features\ncached once at 384 px\n36 tokens x 960 per frame\n120,236 frames", "#e7f5ff", "#1c7ed6"),
           (14.6, "Training conditions\nSawyer-only, joint-correct,\njoint-shuffled, joint-blank,\nvision-only, matched compute", "#fff4e6", "#e8590c"),
           (19.4, "3 seeds each\n8,000 steps, AdamW\nbest checkpoint picked on\ndev layouts only", "#ebfbee", "#2f9e44")]
    for x, t, fc, ec in top:
        box(ax, x, 5.4, 4.4, 2.5, t, fc, ec, fs=8.4)
    for x in (4.6, 9.4, 14.2, 19.0): arrow(ax, (x, 6.65), (x + 0.4, 6.65))
    box(ax, 5.0, 0.9, 6.2, 3.0, "Closed-loop evaluation\n50 frozen test layouts x 4 instructions\n200-step horizon, hash-verified resets\nreferee: in tray, released,\nsettled for 10 steps", "#fff9db", "#f08c00", fs=8.4)
    box(ax, 11.9, 0.9, 5.4, 3.0, "Statistics\nper-seed counts with denominators\npaired layout bootstrap\n(10,000 draws, 95% CI)", "#ebfbee", "#2f9e44", fs=8.4)
    box(ax, 18.0, 0.9, 5.6, 3.0, "Outputs\nREPORT.md, figures, 3D site,\narcade (runs the real policies),\ncheckpoints", "#f8f9fa", MUTE, fs=8.4)
    arrow(ax, (21.6, 5.4), (9.0, 3.9)); arrow(ax, (11.2, 2.4), (11.9, 2.4)); arrow(ax, (17.3, 2.4), (18.0, 2.4))
    fig.savefig(f"{OUT}/pipeline.png", bbox_inches="tight", facecolor="white"); plt.close(fig)


if __name__ == "__main__":
    results_and_failures(); architecture(); pipeline(); print("figures written to", OUT)
