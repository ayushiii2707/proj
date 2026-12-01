# Embodiments, control interface, scene frame

Measured values are logged in `results/bench/embodiments.json` (probe script output, 2026-12-01).

| | Panda (source, embodiment ID 0) | Sawyer (target, embodiment ID 1) |
|---|---|---|
| Arm DoF | 7 | 7 |
| Gripper model | PandaGripper | RethinkGripper |
| Controller | robosuite 1.4 `OSC_POSITION` (delta) | same |
| Action vector | 4-D `[dx, dy, dz, grip]` | 4-D `[dx, dy, dz, grip]` |
| Action input range | [-1, 1] | [-1, 1] |
| Translation scaling | ±1 → ±0.05 m target offset per step, world frame | same |
| Measured eef motion for dx=+1, one step | +4.9 mm | +4.4 mm |
| Control frequency | 20 Hz | 20 Hz |
| Gripper command polarity | −1 open, +1 close | −1 open, +1 close |
| Gripper joint qpos, open → closed | (+0.039, −0.039) → (+0.001, −0.001) | (+0.011, −0.011) → (−0.012, +0.012), **sign flips** |
| Base position | (−0.56, 0, 0) | (−0.56, 0, 0) |
| Start eef position | (−0.104, 0.000, 1.010) | (−0.111, **+0.159**, 1.019) |

The action vectors have the same size, but the arms are treated as **two embodiments**. Each has its
own proprio/action normalization (fit on training data only), its own state adapter, and its own action head.
The two arms differ in step response, gripper joint convention, and start pose.

Policy proprioception (9-D): eef position (3), eef quaternion (4), gripper joint qpos (2).

## Scene frame

- Origin: robosuite world origin. The table top is at z = 0.80 m.
- +x points away from the robot base across the table, and **+y is the robot's left**.
- **Left tray** = tray centered at (0.10, +0.24). **Right tray** = tray centered at (0.10, −0.24).
  The trays are identical grey boxes (inner 12 × 12 cm, 3 cm walls), so only position distinguishes them.
- Cubes: 4 cm, red and blue, spawned independently and uniformly in x ∈ [0.00, 0.17], y ∈ [−0.12, 0.12],
  ≥ 8 cm apart. Colour is independent of location.
- Shared camera `sharedview`: pos (−0.12, 0, 1.85), looking at (0.12, 0, 0.80), fovy 38°, 256 × 256 px.
  It sits above and slightly behind the workspace, so **scene-left (+y) is image-left**
  (`docs/camera_check.png`: left panel Panda, right panel Sawyer, same layout).

## Engineering fixes (needed before any data was collected)

1. **MuJoCo version.** robosuite 1.4.0's Sawyer head mesh is rejected by MuJoCo 3.8 ("mesh volume is too
   small"). MuJoCo is pinned to 3.1.6.
2. **Sawyer joint 0 locked.** Under MuJoCo 3.1.6 the static `right_arm_base_link` geom touches `right_l0`, and the
   contact friction holds joint 0 (base yaw) at 0. Before the fix, Sawyer could not reach the −y half of the
   workspace (16–25 cm error), and the scripted expert succeeded 0/20. The fix adds an explicit contact exclusion for that body pair.
   After the fix, the worst reach error is 1.8 mm and the expert succeeds 20/20.
3. **Tray rendering.** robosuite hides geom group 0 in renders, so tray geoms use group 1. They still collide.
4. **Camera sample timing.** robosuite samples the camera observation inside the physics substep loop, so it differs
   slightly from a manual render after the step. Training and evaluation both use the camera-observation path,
   followed by the same JPEG(q=90) round-trip.

5. **Gripper command state leaked across resets (found 2026-12-02, data v1 invalidated).** robosuite grippers
   accumulate their command in a Python attribute (`gripper.current_action`, ±0.01 per step) that `env.reset()`
   does not clear, and the simulator-state hash did not cover it. Effects:
   (a) In eval, a rollout that ended with the gripper closed started the next rollout closed. On dev, the pilot
   policy then commanded "close" at step 4, ~15 cm from the cube, on 8 of 10 rollouts. On the first rollout in a fresh
   env, it closed ~1 cm from the cube.
   (b) In training data, each episode's start depended on the worker's previous episode.
   Fix: `set_layout()` zeroes the accumulator (the fresh-env value), and `state_hash()` now includes it.
   A reused env now hashes identically to a fresh env on both arms. All v1 episodes, features, runs
   and rollouts were discarded. Data v2 was re-collected with the fix, and frames are now stored at 384 px.
   v1 manifests are kept in `data/_invalid_v1/` for the record. Pilot numbers reported earlier were v1 and are void.

## Success (privileged, evaluator only)

Success means the requested cube is inside the requested tray footprint and below the tray wall top + 3 cm, is not
grasped (gripper–cube contact check), and has speed < 2 cm/s, all holding for 10 consecutive control steps
within a 200-step horizon. The definition and code (`xemb/env.py:Evaluator`) are the same for both arms.
The policy never sees object poses, the instruction-dependent state, the episode ID, or the layout ID.
