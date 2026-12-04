# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License. You may
# obtain a copy of the License at:
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
"""Measure ground-pick low poses on the tutorial Microduck.

The training neck/head ranges match the production robot. These probes explore
low poses for the production-style near-floor reach; they do not define a trunk
pitch reference or prove that a passive pose is a closed-loop policy solution.

This probe deliberately distinguishes two measurements:

* pinned geometry -- impose the trunk attitude and let contacts choose height.
  This is useful for geometry, but it does NOT prove that the pose is reachable
  under free-root dynamics.
* free transition -- start from STAND, ramp the joint target down over the real
  1.5 s descent, then hold it open-loop for the same 0.2 s as the training low
  hold. This is a diagnostic of the transition, NOT proof of passive stability:
  the trained policy still has to supply balance feedback.

Usage:
    uv run python scripts/measure_ground_pick_reach.py --backend bam
    uv run python scripts/measure_ground_pick_reach.py --backend bam --search
    uv run python scripts/measure_ground_pick_reach.py --backend both
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.utils.lab_api.math import quat_apply_inverse  # noqa: E402

from mjlab_microduck.robot.microduck_constants import (  # noqa: E402
    MICRODUCK_ALLCOLLISION_ROBOT_CFG,
    MICRODUCK_ALLCOLLISIONS_XML,
)
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (  # noqa: E402
    make_microduck_velocity_env_cfg,
)

JOINT_ORDER = [
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
]

_SCENE_XML = MICRODUCK_ALLCOLLISIONS_XML.parent / "scene.xml"

# HOME / STAND2, absolute radians. Same values as HOME_FRAME.
STAND = np.array([
    0.0, -0.0873, -0.4579, -0.0049, 0.4530,
    0.3491, 0.3491, 0.0, 0.0,
    0.0, 0.0873, 0.4579, 0.0049, -0.4530,
], dtype=np.float64)

# Candidate folded-knee bow using the reference chin-tuck anchor.
SIT_BOW = np.array([
    0.0, 0.0, -0.5500, 1.4500, 0.0500,
    -1.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 0.5500, -1.4500, -0.0500,
], dtype=np.float64)


def _quat_from_pitch(pitch_deg: float) -> list[float]:
    ry = math.radians(pitch_deg)
    return [math.cos(ry / 2), 0.0, math.sin(ry / 2), 0.0]


def _pitch_deg(quat) -> float:
    w, x, y, z = np.asarray(quat, dtype=np.float64)
    return math.degrees(math.atan2(2.0 * (x * z + w * y), 1.0 - 2.0 * (x * x + y * y)))


class XmlProbe:
    """Pinned-geometry reference on scene.xml with XML position actuators."""

    def __init__(self) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(_SCENE_XML))
        self.data = mujoco.MjData(self.model)
        self.dt = self.model.opt.timestep
        self.mouth = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "mouth_tip")
        self.lfoot = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
        self.rfoot = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "right_foot")
        self.qadr = [
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]
            for n in JOINT_ORDER
        ]
        self.lo, self.hi = self.model.actuator_ctrlrange[:, 0], self.model.actuator_ctrlrange[:, 1]

    def measure(self, target, pitch_deg: float, seconds: float = 2.0) -> dict:
        m, d = self.model, self.data
        target = np.asarray(target, dtype=np.float64)
        quat = _quat_from_pitch(pitch_deg)
        d.qpos[:] = 0.0
        d.qvel[:] = 0.0
        d.qpos[0:3] = [0.0, 0.0, 0.08]
        d.qpos[3:7] = quat
        for adr, value in zip(self.qadr, target):
            d.qpos[adr] = value
        d.ctrl[:] = np.clip(target, self.lo, self.hi)
        mujoco.mj_forward(m, d)

        n = int(seconds / self.dt)
        mouth_hist: list[float] = []
        for step in range(n):
            # Geometry only: attitude and xy are imposed every physics step.
            d.qpos[0:2] = 0.0
            d.qpos[3:7] = quat
            d.qvel[0:2] = 0.0
            d.qvel[3:6] = 0.0
            mujoco.mj_step(m, d)
            if step >= n - int(0.5 / self.dt):
                mouth_hist.append(float(d.site_xpos[self.mouth][2]))

        return {
            "pitch": float(pitch_deg),
            "mouth_z": float(np.mean(mouth_hist)),
            "root_z": float(d.qpos[2]),
            "foot_z": float(min(d.site_xpos[self.lfoot][2], d.site_xpos[self.rfoot][2])),
        }


def build_bam_env(device: str) -> ManagerBasedRlEnv:
    """Training-equivalent single env: BAM M6 + all-collision solver settings."""
    cfg = make_microduck_velocity_env_cfg()
    cfg.scene.entities = {"robot": MICRODUCK_ALLCOLLISION_ROBOT_CFG}
    cfg.scene.num_envs = 1
    cfg.sim.nconmax = 200
    cfg.sim.njmax = 1024
    cfg.sim.mujoco.iterations = 30
    cfg.sim.mujoco.ls_iterations = 50
    for name in list(cfg.events):
        del cfg.events[name]
    for name in list(cfg.terminations):
        del cfg.terminations[name]
    cfg.episode_length_s = 10_000.0
    env = ManagerBasedRlEnv(cfg, device=device)
    env.reset()
    return env


def _foot_tilt(robot) -> float:
    gravity = torch.zeros_like(robot.data.site_quat_w[:, 0, :3])
    gravity[:, 2] = -1.0
    tilts = []
    for foot_id in robot.find_sites("left_foot")[0] + robot.find_sites("right_foot")[0]:
        local = quat_apply_inverse(robot.data.site_quat_w[:, foot_id], gravity)
        tilts.append(torch.linalg.norm(local[:, :2], dim=-1))
    return float(torch.stack(tilts, dim=-1).max())


def measure_free_transition(
    env: ManagerBasedRlEnv,
    target,
    *,
    spawn_z: float = 0.115,
    descent_s: float = 1.5,
    hold_s: float = 0.2,
) -> dict:
    """STAND -> smooth joint-target ramp -> open-loop hold, all dynamics free."""
    robot = env.scene["robot"]
    env_ids = torch.zeros(1, dtype=torch.long, device=env.device)
    origin = env.scene.terrain.env_origins
    default = robot.data.default_joint_pos[0, :14].to(env.device).clone()
    target_t = torch.asarray(target, dtype=torch.float32, device=env.device).clone()
    delta = target_t - default

    root_pose = torch.tensor(
        [[0.0, 0.0, spawn_z, 1.0, 0.0, 0.0, 0.0]], device=env.device
    )
    robot.data.write_root_pose(root_pose, env_ids)
    robot.data.write_root_velocity(torch.zeros(1, 6, device=env.device), env_ids)
    stand_t = default.to(torch.float32)
    robot.data.write_joint_state(
        stand_t[None], torch.zeros(1, 14, device=env.device), None, env_ids
    )

    descent_steps = max(1, int(round(descent_s / env.step_dt)))
    hold_steps = max(1, int(round(hold_s / env.step_dt)))
    total_steps = descent_steps + hold_steps
    tail_start = descent_steps

    hist = {key: [] for key in ("mouth_z", "root_z", "foot_z", "foot_tilt", "root_speed", "joint_speed")}
    contact_hist: list[torch.Tensor] = []
    finite = True

    for step in range(total_steps):
        if step < descent_steps:
            u = step / max(descent_steps - 1, 1)
            u = u * u * (3.0 - 2.0 * u)
        else:
            u = 1.0
        env.step(delta[None] * u)

        if not bool(torch.isfinite(robot.data.root_link_pos_w).all()):
            finite = False
            break
        if step >= tail_start:
            mouth_id = int(robot.find_sites("mouth_tip")[0][0])
            lf = int(robot.find_sites("left_foot")[0][0])
            rf = int(robot.find_sites("right_foot")[0][0])
            hist["mouth_z"].append(float(robot.data.site_pos_w[0, mouth_id, 2] - origin[0, 2]))
            hist["root_z"].append(float(robot.data.root_link_pos_w[0, 2] - origin[0, 2]))
            hist["foot_z"].append(float(min(robot.data.site_pos_w[0, lf, 2], robot.data.site_pos_w[0, rf, 2]) - origin[0, 2]))
            hist["foot_tilt"].append(_foot_tilt(robot))
            hist["root_speed"].append(float(torch.linalg.norm(robot.data.root_link_lin_vel_w[0])))
            hist["joint_speed"].append(float(torch.linalg.norm(robot.data.joint_vel[0, :14])))
            contact_hist.append(env.scene.sensors["feet_ground_contact"].data.found[0].detach().clone())

    if not finite or not hist["mouth_z"]:
        return {"finite": False}

    contacts = torch.stack(contact_hist)
    return {
        "finite": True,
        "pitch": _pitch_deg(robot.data.root_link_quat_w[0].detach().cpu().numpy()),
        "mouth_z": float(np.mean(hist["mouth_z"])),
        "root_z": float(np.mean(hist["root_z"])),
        "foot_z": float(np.mean(hist["foot_z"])),
        "foot_tilt": float(np.mean(hist["foot_tilt"])),
        "root_speed": float(np.mean(hist["root_speed"])),
        "joint_speed": float(np.mean(hist["joint_speed"])),
        "contacts": bool((contacts > 0).all()),
        "actual_joints": robot.data.joint_pos[0, :14].detach().cpu().tolist(),
    }


def _mirrored(left_leg, neck_head) -> np.ndarray:
    hy, hr, hp, knee, ankle = left_leg
    neck, head = neck_head
    return np.array([
        hy, hr, hp, knee, ankle,
        neck, head, 0.0, 0.0,
        hy, -hr, -hp, -knee, -ankle,
    ], dtype=np.float64)


def _print_row(name: str, result: dict) -> None:
    if not result.get("finite", False):
        print(f"{name:28s} NOT FINITE")
        return
    print(
        f"{name:28s} pitch={result['pitch']:+6.1f} mouth={result['mouth_z']:.4f} "
        f"z={result['root_z']:.4f} foot={result['foot_z']:.4f} "
        f"tilt={result['foot_tilt']:.3f} v={result['root_speed']:.4f} "
        f"qdot={result['joint_speed']:.3f} contact={int(result['contacts'])}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backend", choices=("xml", "bam", "both"), default="bam")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--descent", type=float, default=1.5)
    ap.add_argument("--hold", type=float, default=0.2)
    ap.add_argument("--search", action="store_true", help="scan a small folded-knee/neck grid")
    args = ap.parse_args()

    print(f"scene: {_SCENE_XML}")
    model = mujoco.MjModel.from_xml_path(str(_SCENE_XML))
    for name in ("neck_pitch", "head_pitch"):
        print(f"{name} range: {model.jnt_range[model.joint(name).id]}")
    print("HOME: neck_pitch/head_pitch 0.3491 rad")
    print(f"free mode: STAND -> smooth {args.descent:.1f} s target ramp -> "
          f"{args.hold:.1f} s open-loop hold (diagnostic, not passive stability)")

    if args.backend in ("xml", "both"):
        probe = XmlProbe()
        print("\n=== pinned geometry (NOT a reachability proof) ===")
        for pitch in (0.0, 30.0, 35.0, 40.0, 42.0, 45.0, 50.0):
            _print_row(f"SIT_BOW pinned {pitch:+.0f}", probe.measure(SIT_BOW, pitch))

    if args.backend in ("bam", "both"):
        env = build_bam_env(args.device)
        print("\n=== free transition (diagnostic candidates, not reward targets) ===")
        candidates = [
            ("stand", STAND),
            ("sit_legs_neck_home", _mirrored([0, 0, -0.408, 1.35, 0], [0.3491, 0.3491])),
            ("deep_neck_down", _mirrored([0, 0, -0.408, 1.35, 0], [0.10, 0.40])),
            ("reference_tuck", _mirrored([0, 0, -0.55, 1.45, 0.05], [-1.0, 1.0])),
            ("SIT_BOW", SIT_BOW),
        ]
        for name, target in candidates:
            _print_row(name, measure_free_transition(
                env, target, descent_s=args.descent, hold_s=args.hold
            ))

        if args.search:
            print("\n=== bounded free-transition candidates (diagnostic) ===")
            rows = []
            for hp in (-0.20, -0.35, -0.50, -0.65, -0.80, -0.95):
                for knee in (0.0, 0.40, 0.80, 1.20):
                    for ankle in (-0.10, 0.05, 0.20):
                        for neck, head in (
                            (0.3491, 0.3491), (-1.0, 1.0), (-1.2, 0.8),
                            (model.jnt_range[model.joint("neck_pitch").id][0],
                             model.jnt_range[model.joint("head_pitch").id][1]),
                        ):
                            target = _mirrored([0, 0, hp, knee, ankle], [neck, head])
                            r = measure_free_transition(
                                env, target, descent_s=args.descent, hold_s=args.hold
                            )
                            if not r.get("finite", False):
                                continue
                            near_floor = -0.01 <= r["mouth_z"] <= 0.06
                            bounded = (
                                0.0 < r["pitch"] < 80.0
                                and near_floor
                                and r["root_z"] > 0.045
                                and r["foot_tilt"] < 0.20
                                and r["root_speed"] < 0.30
                                and r["joint_speed"] < 1.5
                                and r["contacts"]
                            )
                            if bounded:
                                rows.append((r["mouth_z"], hp, knee, ankle, neck, head, r))
            for _, hp, knee, ankle, neck, head, r in sorted(rows, key=lambda x: x[0]):
                name = f"h={hp:+.2f} k={knee:.2f} a={ankle:+.2f} n={neck:.2f}/{head:.2f}"
                _print_row(name, r)
                print("  actual=" + " ".join(f"{v:+.4f}" for v in r["actual_joints"]))


if __name__ == "__main__":
    main()
