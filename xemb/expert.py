"""Scripted expert using privileged simulator state (labelled scripted simulation data).

Phases: approach -> descend -> grasp -> lift -> transport -> lower -> release -> retreat.
Action space for both arms: OSC_POSITION delta [dx, dy, dz] in [-1, 1] (x0.05 m) + gripper
(-1 = open, +1 = close).
"""
import numpy as np

from .env import TABLE_OFFSET, TRAY_CENTERS

TOP = TABLE_OFFSET[2]
PHASES = ["approach", "descend", "grasp", "lift", "transport", "lower", "release", "retreat"]


class ScriptedExpert:
    def __init__(self, env, color, tray, rng=None, noise=0.0, gain=0.7):
        self.env, self.color, self.tray = env, color, tray
        self.rng = rng or np.random.default_rng(0)
        self.noise, self.gain = noise, gain
        self.phase, self.t_phase = 0, 0
        # small per-episode waypoint jitter for demonstration diversity
        self.lift_h = 0.15 + self.rng.uniform(-0.02, 0.02)
        self.tray_off = self.rng.uniform(-0.015, 0.015, size=2)

    def _move(self, eef, target, grip, noisy=True):
        a = np.clip(self.gain * (target - eef) / 0.05, -1, 1)
        if noisy and self.noise > 0:
            a = np.clip(a + self.rng.normal(0, self.noise, 3), -1, 1)
        return np.concatenate([a, [grip]]), np.linalg.norm(target - eef)

    def act(self, obs):
        eef = obs["robot0_eef_pos"]
        cube = self.env.cube_pos(self.color)
        tray = np.array([*(TRAY_CENTERS[self.tray] + self.tray_off), 0.0])
        ph = PHASES[self.phase]
        self.t_phase += 1
        nxt = False
        if ph == "approach":
            a, err = self._move(eef, cube + [0, 0, 0.10], -1)
            nxt = err < 0.015 or self.t_phase > 60
        elif ph == "descend":
            a, err = self._move(eef, cube + [0, 0, -0.005], -1, noisy=False)
            nxt = err < 0.008 or self.t_phase > 30
        elif ph == "grasp":
            a, _ = self._move(eef, cube + [0, 0, -0.005], 1, noisy=False)
            nxt = self.t_phase >= 12
        elif ph == "lift":
            a, err = self._move(eef, np.array([eef[0], eef[1], TOP + self.lift_h]), 1, noisy=False)
            nxt = eef[2] > TOP + self.lift_h - 0.02 or self.t_phase > 40
        elif ph == "transport":
            a, err = self._move(eef, tray + [0, 0, TOP + self.lift_h], 1)
            nxt = np.linalg.norm((tray[:2] - eef[:2])) < 0.015 or self.t_phase > 60
        elif ph == "lower":
            a, err = self._move(eef, tray + [0, 0, TOP + 0.075], 1, noisy=False)
            nxt = err < 0.015 or self.t_phase > 25
        elif ph == "release":
            a, _ = self._move(eef, tray + [0, 0, TOP + 0.075], -1, noisy=False)
            nxt = self.t_phase >= 10
        else:  # retreat
            a, _ = self._move(eef, tray + [0, 0, TOP + 0.20], -1, noisy=False)
        if nxt and self.phase < len(PHASES) - 1:
            self.phase += 1
            self.t_phase = 0
        return a.astype(np.float32)
