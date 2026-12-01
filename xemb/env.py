"""Two-cube / two-tray tabletop benchmark shared by Panda (source) and Sawyer (target).

Scene frame (robosuite world frame):
  +x : away from the robot base, across the table
  +y : the robot's LEFT
  +z : up
"left tray"  is the tray at +y, "right tray" is the tray at -y.
The shared camera `sharedview` sits behind and above the robot, looking along +x,
so scene-left (+y) appears on the LEFT of the image (verified in docs/camera_check.png).

Both trays are the same grey colour and are fixed in the scene. The only thing that
distinguishes them is position. Cube colours are independent of cube location.
Nothing in the observation depends on the instruction.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, asdict

import numpy as np
import robosuite.utils.transform_utils as T
from robosuite import load_controller_config
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import BoxObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import new_body, new_geom

TABLE_OFFSET = np.array((0.0, 0.0, 0.8))
TABLE_SIZE = (0.8, 0.8, 0.05)
CUBE_HALF = 0.02
TRAY_HALF = 0.06          # inner half-width of tray floor
TRAY_WALL_H = 0.03
TRAY_CENTERS = {"left": np.array([0.10, 0.24]), "right": np.array([0.10, -0.24])}
SPAWN_X = (0.00, 0.17)
SPAWN_Y = (-0.12, 0.12)
MIN_CUBE_SEP = 0.08
CONTROL_FREQ = 20
HORIZON = 200
SETTLE_STEPS = 10

COLORS = ("red", "blue")
TRAYS = ("left", "right")
COMBOS = [(c, t) for c in COLORS for t in TRAYS]


def instruction_text(color: str, tray: str) -> str:
    return f"Put the {color} cube in the {tray} tray."


@dataclass(frozen=True)
class Layout:
    layout_id: str
    seed: int
    red_xy: tuple
    blue_xy: tuple

    @staticmethod
    def sample(layout_id: str, seed: int) -> "Layout":
        rng = np.random.default_rng(seed)
        while True:
            a = np.array([rng.uniform(*SPAWN_X), rng.uniform(*SPAWN_Y)])
            b = np.array([rng.uniform(*SPAWN_X), rng.uniform(*SPAWN_Y)])
            if np.linalg.norm(a - b) >= MIN_CUBE_SEP:
                return Layout(layout_id, seed, tuple(np.round(a, 5)), tuple(np.round(b, 5)))

    def to_dict(self):
        return asdict(self)


def _lookat_quat_wxyz(pos, target, up=(0, 0, 1)):
    f = np.asarray(target, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    r = np.cross(f, up); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    R = np.stack([r, u, -f], axis=1)  # mujoco camera looks along -z, +y up
    q = T.mat2quat(R)  # xyzw
    return np.array([q[3], q[0], q[1], q[2]])


CAMERA_POS = np.array([-0.12, 0.0, 1.85])
CAMERA_TARGET = np.array([0.12, 0.0, 0.80])


class TwoCubeTrays(ManipulationEnv):
    def __init__(self, robots, img_size=128, use_camera_obs=True, **kw):
        cfg = load_controller_config(default_controller="OSC_POSITION")
        self.img_size = img_size
        super().__init__(
            robots=robots,
            controller_configs=cfg,
            gripper_types="default",
            initialization_noise=None,          # deterministic robot start
            use_camera_obs=use_camera_obs,
            has_renderer=False,
            has_offscreen_renderer=True,
            camera_names="sharedview",
            camera_heights=img_size,
            camera_widths=img_size,
            control_freq=CONTROL_FREQ,
            horizon=HORIZON,
            ignore_done=True,
            hard_reset=False,
            **kw,
        )

    # ------------------------------------------------------------------ model
    def _load_model(self):
        super()._load_model()
        robot = self.robots[0]
        robot.robot_model.set_base_xpos(robot.robot_model.base_xpos_offset["table"](TABLE_SIZE[0]))
        arena = TableArena(table_full_size=TABLE_SIZE, table_offset=TABLE_OFFSET)
        arena.set_origin([0, 0, 0])
        arena.set_camera("sharedview", pos=CAMERA_POS.tolist(), quat=_lookat_quat_wxyz(CAMERA_POS, CAMERA_TARGET).tolist(), camera_attribs={"fovy": "38"})
        top = TABLE_OFFSET[2]
        grey = [0.55, 0.55, 0.55, 1]
        for name, c in TRAY_CENTERS.items():
            body = new_body(name=f"{name}_tray", pos=[c[0], c[1], top])
            th, wt = 0.004, 0.006
            body.append(new_geom(name=f"{name}_tray_floor", type="box", size=[TRAY_HALF + wt, TRAY_HALF + wt, th],
                                 pos=[0, 0, th], rgba=grey, group=1))
            for i, (dx, dy, sx, sy) in enumerate([(TRAY_HALF + wt / 2, 0, wt / 2, TRAY_HALF + wt),
                                                  (-TRAY_HALF - wt / 2, 0, wt / 2, TRAY_HALF + wt),
                                                  (0, TRAY_HALF + wt / 2, TRAY_HALF + wt, wt / 2),
                                                  (0, -TRAY_HALF - wt / 2, TRAY_HALF + wt, wt / 2)]):
                body.append(new_geom(name=f"{name}_tray_wall{i}", type="box", size=[sx, sy, TRAY_WALL_H / 2],
                                     pos=[dx, dy, TRAY_WALL_H / 2], rgba=grey, group=1))
            arena.worldbody.append(body)
        self.cubes = {
            "red": BoxObject(name="red_cube", size=[CUBE_HALF] * 3, rgba=[0.85, 0.1, 0.1, 1], density=500),
            "blue": BoxObject(name="blue_cube", size=[CUBE_HALF] * 3, rgba=[0.1, 0.2, 0.85, 1], density=500),
        }
        self.model = ManipulationTask(mujoco_arena=arena, mujoco_robots=[robot.robot_model],
                                      mujoco_objects=list(self.cubes.values()))
        # Sawyer fix: under MuJoCo 3.x the static arm-base geom touches link0 and its contact
        # friction locks joint 0 (base yaw). Parent filtering does not apply to static parents,
        # so exclude the pair explicitly. Logged in docs/embodiments.md.
        if robot.name == "Sawyer":
            import xml.etree.ElementTree as ET
            contact = self.model.root.find("contact")
            if contact is None:
                contact = ET.SubElement(self.model.root, "contact")
            ET.SubElement(contact, "exclude", body1="robot0_right_arm_base_link", body2="robot0_right_l0")

    def _setup_references(self):
        super()._setup_references()
        self.cube_body_id = {k: self.sim.model.body_name2id(v.root_body) for k, v in self.cubes.items()}

    def _reset_internal(self):
        super()._reset_internal()
        # placeholder placement; real placement set in set_layout()
        for i, (k, cube) in enumerate(self.cubes.items()):
            self.sim.data.set_joint_qpos(cube.joints[0], np.array([0.0, 0.1 * (2 * i - 1), TABLE_OFFSET[2] + CUBE_HALF, 1, 0, 0, 0]))

    def reward(self, action=None):
        return 0.0

    # ------------------------------------------------------------- scene API
    def set_layout(self, layout: Layout):
        """Deterministically reset to the given layout. Returns fresh observation."""
        self.reset()
        z = TABLE_OFFSET[2] + CUBE_HALF + 0.001
        for k, xy in (("red", layout.red_xy), ("blue", layout.blue_xy)):
            self.sim.data.set_joint_qpos(self.cubes[k].joints[0], np.array([xy[0], xy[1], z, 1, 0, 0, 0]))
        self.sim.data.qvel[:] = 0
        self.sim.forward()
        for _ in range(5):  # let cubes settle without moving the robot
            self.sim.step()
        self.sim.data.qvel[:] = 0
        self.sim.forward()
        # robosuite grippers accumulate their command in a Python attribute (`current_action`)
        # that reset() does NOT clear: without this line a rollout starts with whatever gripper
        # command the previous rollout left behind. Canonical start = fresh-env value (zeros).
        g = self.robots[0].gripper
        g.current_action = np.zeros(g.dof)
        return self._get_observations(force_update=True)

    def state_hash(self) -> str:
        s = self.sim.get_state().flatten()
        acc = np.asarray(self.robots[0].gripper.current_action, float)
        return hashlib.sha1(np.round(np.concatenate([s, acc]), 6).tobytes()).hexdigest()[:16]

    def cube_pos(self, color):
        return np.array(self.sim.data.body_xpos[self.cube_body_id[color]])

    def cube_vel(self, color):
        return np.array(self.sim.data.get_joint_qvel(self.cubes[color].joints[0])[:3])

    def is_grasped(self, color) -> bool:
        return bool(self._check_grasp(gripper=self.robots[0].gripper, object_geoms=self.cubes[color]))

    def in_tray(self, color) -> str | None:
        p = self.cube_pos(color)
        for name, c in TRAY_CENTERS.items():
            if abs(p[0] - c[0]) < TRAY_HALF and abs(p[1] - c[1]) < TRAY_HALF and p[2] < TABLE_OFFSET[2] + TRAY_WALL_H + 0.03:
                return name
        return None


def proprio(obs) -> np.ndarray:
    """Robot proprioception given to the policy (9-D): eef pos, eef quat, gripper qpos."""
    return np.concatenate([obs["robot0_eef_pos"], obs["robot0_eef_quat"], obs["robot0_gripper_qpos"]]).astype(np.float32)


def image(obs) -> np.ndarray:
    # robosuite renders upside down (OpenGL convention); flip to normal image orientation
    return obs["sharedview_image"][::-1].copy()


class Evaluator:
    """Privileged success / failure tracking. Never exposed to the policy."""

    def __init__(self, env: TwoCubeTrays, color: str, tray: str):
        self.env, self.color, self.tray = env, color, tray
        self.other = "blue" if color == "red" else "red"
        self.settled = 0
        self.success = False
        self.ever_grasped = False
        self.other_ever_grasped = False
        self.other_start = env.cube_pos(self.other).copy()
        self.steps = 0

    def update(self):
        e = self.env
        self.steps += 1
        g = e.is_grasped(self.color)
        self.ever_grasped |= g
        self.other_ever_grasped |= e.is_grasped(self.other)
        ok = (e.in_tray(self.color) == self.tray and not g and np.linalg.norm(e.cube_vel(self.color)) < 0.02)
        self.settled = self.settled + 1 if ok else 0
        if self.settled >= SETTLE_STEPS:
            self.success = True
        return self.success

    def labels(self) -> dict:
        e = self.env
        if self.success:
            return dict(success=True, wrong_object=False, wrong_tray=False, no_grasp=False, dropped=False, timeout=False, primary="success")
        moved_other = np.linalg.norm(e.cube_pos(self.other)[:2] - self.other_start[:2]) > 0.03
        wrong_object = bool(self.other_ever_grasped or e.in_tray(self.other) is not None or moved_other)
        final_tray = e.in_tray(self.color)
        wrong_tray = final_tray is not None and final_tray != self.tray
        no_grasp = not self.ever_grasped
        dropped = self.ever_grasped and final_tray is None and not e.is_grasped(self.color)
        timeout = not (wrong_object or wrong_tray or no_grasp or dropped)
        lab = dict(success=False, wrong_object=wrong_object, wrong_tray=bool(wrong_tray), no_grasp=bool(no_grasp),
                   dropped=bool(dropped), timeout=bool(timeout))
        for k in ("wrong_object", "wrong_tray", "dropped", "no_grasp", "timeout"):
            if lab[k]:
                lab["primary"] = k
                break
        return lab


JPEG_QUALITY = 90


def jpeg_roundtrip(img: np.ndarray) -> np.ndarray:
    """Training frames are stored as JPEG; evaluation applies the same round-trip so the
    policy sees identically processed pixels at train and test time."""
    import cv2
    ok, buf = cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1]


def encode_jpeg(img: np.ndarray) -> bytes:
    import cv2
    return cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1].tobytes()


def decode_jpeg(b: bytes) -> np.ndarray:
    import cv2
    return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
