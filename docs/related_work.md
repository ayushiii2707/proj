# Related work and pre-registration

Search date: 2026-12-01. Sources: arXiv / ACL Anthology / ICML pages found through web search.
This list is **not exhaustive**. Entries are the closest work I found, and the
"held out / changed at eval / matched source-language control" columns come
from abstracts and excerpts. Before submission, check them against the full text.

| Paper | What is held out | What changes at evaluation | Cross-embodiment? | Matched source-language control (shuffled / blank labels on the other robot)? |
|---|---|---|---|---|
| SmolVLA, Shukor et al. 2025 ([arXiv:2506.01844](https://arxiv.org/abs/2506.01844)) | Nothing compositional. Standard LIBERO suites | Standard LIBERO init states | No | No |
| LIBERO, Liu et al. 2023 ([arXiv:2306.03310](https://arxiv.org/abs/2306.03310)) | Suite-level task splits (spatial / object / goal / long) | Init states per task | No (Panda only) | No |
| LIBERO-CF, "When Vision Overrides Language" ([arXiv:2602.17659](https://arxiv.org/abs/2602.17659)) | Counterfactual tasks under seen LIBERO layouts (under-observed or unseen) | Instruction only, same layout | No | No. Uses a language-unconditional VA policy for *inference-time* guidance (CAG), not as a training control |
| STAGE / SAT-Bench ([EMNLP Findings 2026](https://aclanthology.org/2026.findings-emnlp.1148.pdf)) | n/a (diagnostic) | Instruction semantics with **fixed observation and robot state** (target swap, relation, compositional, invalid) | No | No |
| RT-X / Open X-Embodiment, 2023 ([arXiv:2310.08864](https://arxiv.org/abs/2310.08864)) | "Emergent skills" present only in another robot's (Bridge/WidowX) data | Evaluated on Google robot | **Yes** | No. Compares against training without the other robots' data, which mixes trajectories with labels |
| ZETA ([arXiv:2609.02546](https://arxiv.org/abs/2609.02546)) | Whole target embodiments (14) | Embodiment | Yes | No. The target robot is unseen, not one task × embodiment cell |
| Robust Skills, Brittle Grounding ([arXiv:2602.24143](https://arxiv.org/abs/2602.24143)) | Object × region pairings (SmolVLA) | Held-out pairing | No | No. Reports 44% → 0% on held-out pairings |
| ACT-VLA ([arXiv:2607.00351](https://arxiv.org/abs/2607.00351)) | Object × target pairings (LIBERO Spatial/Goal-OOD) | Held-out pairing | No | No. Fills the cell with *synthesized* same-robot demos |
| Stable Language Guidance ([ACL 2026](https://aclanthology.org/2026.acl-long.190.pdf)) | Two LIBERO-Goal tasks whose objects still appear elsewhere | Held-out composition | No | No |
| ReGuide ([arXiv:2609.38616](https://arxiv.org/abs/2609.38616)) | Object/destination recompositions | Recomposition | No | No |
| CAST ([arXiv:2508.13446](https://arxiv.org/abs/2508.13446)) | n/a | Distractor scenes | No | Counterfactual relabeling (closest in spirit to a label intervention, but same-robot) |
| Intelligence Across Embodiments ([arXiv:2609.27095](https://arxiv.org/abs/2609.27095)) | Position paper, which names held-out task × embodiment as an evaluation axis | n/a | Yes | n/a |

## Closest overlap

**RT-X "emergent skills"** is the closest experiment: a skill appears only in
another robot's data and is tested on the target robot. **ZETA** is the closest
controlled cross-embodiment study. Within one embodiment, the compositional
held-out-cell setup (Robust Skills/Brittle Grounding, ACT-VLA, Stable Language
Guidance) is well established. None of the work I found isolates *the
labels* on the source robot's trajectories.

## Pre-registered differentiator (fixed before training)

Hold out **one object × destination cell on the target robot (Sawyer: red → right)**
that is filled *only* by source-robot (Panda) demos. Compare correctly labeled
source data against **the identical source trajectories, batch order and
update schedule with (a) balanced-shuffled and (b) blank source instructions**.
Evaluate each test layout under all four instructions from an identical
simulator state, so the instruction is the only variable.

Narrow claim this design can support: *whether correct source-robot language
labels, as opposed to extra source trajectories, cause the target robot to
execute a held-out object–destination composition*, in a controlled two-arm
simulation. I make no priority claim beyond "I did not find this control in
the papers above."

## Pre-registered endpoints

- Primary: Sawyer closed-loop success on red→right at 0 target demos, n/N per seed.
- Primary contrasts: joint-correct minus {Sawyer-only, joint-shuffled, joint-blank}, in pp,
  with paired layout bootstrap (95%). Seeds are reported separately.
- Engineering target (not an outcome): ≥ +10 pp over Sawyer-only.
- A positive language-transfer claim requires joint-correct > joint-shuffled **and**
  > joint-blank under the same evaluation, consistently across seeds.
