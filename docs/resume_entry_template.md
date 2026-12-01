# Resume entry template (Option B: fill ONLY from results/REPORT.md)

Do not put this in the resume until every `{slot}` is filled from a generated report. If a result
is a null or negative one, say so ("found no significant transfer"). Never fill a slot from memory or a target.

**LangBridge – Cross-Robot Language Transfer for Vision-Language-Action Policies** [Github → https://github.com/ayushiii2707/proj]
*Robot Learning · Controlled Two-Robot Simulation Benchmark*

- Built a Franka Panda → Sawyer robosuite/MuJoCo benchmark (scripted expert: **{expert_panda}/{n} and {expert_sawyer}/{n}** test episodes, {n_layouts} frozen layout-disjoint scenes) to test whether a Sawyer can execute a held-out instruction combination demonstrated only on the Panda; **{held_out_joint} vs {held_out_sawyer_only}** held-out success (**{diff_pp:+.1f} pp**, 95% CI [{lo}, {hi}], {n_layouts} layouts × {n_seeds} seeds).
- Isolated language transfer from extra-trajectory effects with matched source-label controls on identical trajectories: correct **{correct}** vs shuffled **{shuffled}** vs blank **{blank}** held-out success; {n_rollouts} rollouts per condition, seed-level results reported separately.
- Reproduced public SmolVLA on LIBERO-Spatial (**85/100** episodes); trained a PyTorch action head on a frozen SmolVLM2 backbone ({trainable_params}M trainable params, p50 {p50_ms} ms / p95 {p95_ms} ms inference on {hardware}).

Link checklist when swapping into the PDF: keep LinkedIn, GitHub, Portfolio, ADIS [Github], Hybrid RAG [Github];
remove Flourish's [Live Demo] and [Github]; verify every link in the output PDF; confirm the repo contains the code.
