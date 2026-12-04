# Copyright 2026 Marc Duclusaud

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:

#     http://www.apache.org/licenses/LICENSE-2.0

"""Measure rest heights / tilts on the all-collision Microduck model.

The posture tasks (sitstand, standup, ground_pick) hard-code rest heights and
seated keyframe joint targets in their env cfgs. Those numbers are
model-specific: a few centimetres of error turns a reward target into something
the robot can never reach, so they must be MEASURED on the model that is
actually trained and never copied from another revision.

Two interchangeable probes report the same table of poses:

  xml  plain MuJoCo on scene.xml with the XML position actuators. Exact joint
       semantics, no RL stack, fast - the geometric reference.

  bam  the mjlab training env (BAM M6 actuator, posture solver settings).
       Slower, but it is the model the policy is trained on and it exposes the
       friction / voltage limits, so it also doubles as a NaN check.

Two protocols per probe:

  pinned  the trunk attitude is re-imposed every physics step while its height
          is free, so contacts decide the settled height. This isolates the
          GEOMETRY of a pose (how high the trunk sits, where the mouth ends up)
          from the balance problem, which the RL policy owns.

  free    nothing is imposed: the pose is held open-loop and we check whether it
          is passively survivable (no NaN, no runaway tilt). Standing on this
          robot is NOT passively stable - it needs the policy - so "free" is a
          stability/NaN probe, not a height measurement.

Usage:
    uv run python scripts/measure_posture_heights.py [--backend xml|bam|both]
"""

from __future__ import annotations

import argparse
import math

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv

from mjlab_microduck.robot.microduck_constants import MICRODUCK_ALLCOLLISIONS_XML
from mjlab_microduck.robot.microduck_constants import MICRODUCK_ALLCOLLISION_ROBOT_CFG
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    make_microduck_velocity_env_cfg,
)

# Servo joint order shared by every 14-wide index in the training repo.
JOINT_ORDER = [
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
]

# Spawn / pinned root orientation as (roll_deg, pitch_deg) about the world axes.
FACE_UP = (0.0, 0.0)
PRONE = (0.0, 90.0)      # belly down, head toward the floor
SUPINE = (0.0, -90.0)    # on the back
LEFT_DOWN = (90.0, 0.0)
RIGHT_DOWN = (-90.0, 0.0)


def build_env(device: str) -> ManagerBasedRlEnv:
    cfg = make_microduck_velocity_env_cfg()
    cfg.scene.entities = {"robot": MICRODUCK_ALLCOLLISION_ROBOT_CFG}
    cfg.scene.num_envs = 1
    # Body-vs-terrain contacts are stiff: the velocity task's default solver
    # settings NaN out on the seated / fallen poses (same setting as the
    # posture cfgs that consume the numbers printed here). nconmax/njmax live
    # on SimulationCfg, NOT on MujocoCfg - the solver caps the contact count
    # ("nefc overflow - please increase njmax") if they are set in the wrong
    # place, which silently changes every measured height.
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


def pose_lr(left_leg, head, right_leg) -> torch.Tensor:
    """Absolute 14-joint target from explicit left / head / right groups."""
    p = torch.zeros(14, dtype=torch.float32)
    p[0:5] = torch.tensor(left_leg, dtype=torch.float32)
    p[5:9] = torch.tensor(head, dtype=torch.float32)
    p[9:14] = torch.tensor(right_leg, dtype=torch.float32)
    return p


def mirrored(left_leg, head) -> torch.Tensor:
    """Seated pose with the right leg mirrored about the sagittal plane."""
    hip_yaw, hip_roll, hip_pitch, knee, ankle = [float(v) for v in left_leg]
    return pose_lr(
        [hip_yaw, hip_roll, hip_pitch, knee, ankle],
        head,
        [hip_yaw, -hip_roll, -hip_pitch, -knee, -ankle],
    )


def keyframe(key_name: str) -> tuple[torch.Tensor, float]:
    """(absolute 14-joint target, root z) of an XML keyframe in scene.xml.

    mjlab builds the training model from the spec and does not carry the XML
    keyframes over, so they are read from the file directly.
    """
    scene_xml = _SCENE_XML
    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    hinge_names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        for j in range(model.njnt)
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
    ]
    for i in range(model.nkey):
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_KEY, i) or "") != key_name:
            continue
        qpos = np.asarray(model.key_qpos[i])
        dof = qpos[7 : 7 + len(hinge_names)]
        values = dict(zip(hinge_names, dof.tolist()))
        target = torch.tensor([values[n] for n in JOINT_ORDER], dtype=torch.float32)
        return target, float(qpos[2])
    raise KeyError(f"keyframe {key_name!r} missing in {scene_xml}")


def quat_from_rpy(roll_deg: float, pitch_deg: float) -> torch.Tensor:
    rx, ry = math.radians(roll_deg), math.radians(pitch_deg)
    # wxyz for R = Ry(pitch) @ Rx(roll)
    qw = math.cos(rx / 2) * math.cos(ry / 2)
    qx = math.sin(rx / 2) * math.cos(ry / 2)
    qy = math.cos(rx / 2) * math.sin(ry / 2)
    qz = -math.sin(rx / 2) * math.sin(ry / 2)
    return torch.tensor([qw, qx, qy, qz], dtype=torch.float32)


def rpy_from_quat(quat) -> tuple[float, float]:
    w, x, y, z = quat.double().cpu().tolist()
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    return math.degrees(roll), math.degrees(pitch)


class XmlProbe:
    """Plain-MuJoCo probe on scene.xml (XML position actuators)."""

    def __init__(self, seconds: float = 3.0, tail: float = 1.0):
        self.model = mujoco.MjModel.from_xml_path(str(_SCENE_XML))
        self.data = mujoco.MjData(self.model)
        self.dt = self.model.opt.timestep
        self.seconds = seconds
        self.tail = tail
        self.mouth = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "mouth_tip")
        self.lfoot = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
        self.rfoot = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "right_foot")
        self.qadr = [
            self.model.jnt_qposadr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)
            ]
            for n in JOINT_ORDER
        ]
        self.lo, self.hi = self.model.actuator_ctrlrange[:, 0], self.model.actuator_ctrlrange[:, 1]

    def measure(self, target, root_z, rpy=FACE_UP, pin_attitude=True) -> dict:
        m, d = self.model, self.data
        target = np.asarray(target.cpu().tolist(), dtype=np.float64)
        quat = np.asarray(quat_from_rpy(*rpy).numpy(), dtype=np.float64)
        d.qpos[:] = 0.0
        d.qvel[:] = 0.0
        d.qpos[0:3] = [0.0, 0.0, root_z]
        d.qpos[3:7] = quat
        for adr, v in zip(self.qadr, target):
            d.qpos[adr] = v
        d.ctrl[:] = np.clip(target, self.lo, self.hi)
        mujoco.mj_forward(m, d)

        n = int(self.seconds / self.dt)
        n_tail = int(self.tail / self.dt)
        z_hist: list[float] = []
        for step in range(n):
            if pin_attitude:
                # Keep xy / yaw / attitude frozen, let the contacts set z.
                d.qpos[0:2] = 0.0
                d.qpos[3:7] = quat
                d.qvel[0:2] = 0.0
                d.qvel[3:6] = 0.0
            mujoco.mj_step(m, d)
            if step >= n - n_tail:
                z_hist.append(d.qpos[2])

        q = d.qpos[3:7]
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2.0 * (q[0] * q[2] - q[3] * q[1])))))
        roll = math.degrees(
            math.atan2(2.0 * (q[0] * q[1] + q[2] * q[3]), 1.0 - 2.0 * (q[1] ** 2 + q[2] ** 2))
        )
        feet = min(d.site_xpos[self.lfoot][2], d.site_xpos[self.rfoot][2])
        return {
            "z_mean": float(np.mean(z_hist)),
            "z_std": float(np.std(z_hist)),
            "z_final": float(d.qpos[2]),
            "roll": roll,
            "pitch": pitch,
            "mouth_z": float(d.site_xpos[self.mouth][2]),
            "mouth_x": float(d.site_xpos[self.mouth][0]),
            "foot_z": float(feet),
            "finite": bool(np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel))),
            "joints": " ".join(f"{v:+.3f}" for v in target.tolist()),
        }


_SCENE_XML = MICRODUCK_ALLCOLLISIONS_XML.parent / "scene.xml"


def measure(
    env: ManagerBasedRlEnv,
    target: torch.Tensor,
    root_z: float,
    rpy: tuple[float, float] = FACE_UP,
    hold_steps: int = 400,
    tail_steps: int = 150,
    pin_attitude: bool = True,
) -> dict:
    """Hold ``target`` open-loop and characterise the resulting state."""
    robot = env.scene["robot"]
    env_ids = torch.zeros(1, dtype=torch.long, device=env.device)
    origin = env.scene.terrain.env_origins
    quat = quat_from_rpy(*rpy).to(env.device)
    root_xy = torch.zeros(3, device=env.device)
    root_xy[2] = root_z

    root_pose = torch.cat([root_xy[None], quat[None]], dim=-1)
    robot.data.write_root_pose(root_pose, env_ids)
    robot.data.write_root_velocity(torch.zeros(1, 6, device=env.device), env_ids)
    robot.data.write_joint_state(
        target.to(env.device)[None], torch.zeros(1, 14, device=env.device), None, env_ids
    )

    # JointPositionAction is relative to the HOME_FRAME default with scale 1.0.
    action = (target.to(env.device) - robot.data.default_joint_pos[0, :14])[None]

    z_hist: list[float] = []
    for step in range(hold_steps):
        if pin_attitude:
            # Re-impose the attitude and clamp xy / yaw motion, but leave the
            # vertical degree of freedom to the contacts.
            z_keep = robot.data.root_link_pos_w[0, 2]
            robot.data.write_root_pose(
                torch.cat(
                    [torch.tensor([0.0, 0.0, float(z_keep)], device=env.device)[None], quat[None]],
                    dim=-1,
                ),
                env_ids,
            )
            vel = torch.zeros(1, 6, device=env.device)
            vel[0, 2] = robot.data.root_link_lin_vel_w[0, 2]
            robot.data.write_root_velocity(vel, env_ids)
        env.step(action)
        if step >= hold_steps - tail_steps:
            z_hist.append(float(robot.data.root_link_pos_w[0, 2] - origin[0, 2]))

    z_now = float(robot.data.root_link_pos_w[0, 2] - origin[0, 2])
    roll, pitch = rpy_from_quat(robot.data.root_link_quat_w[0])
    mouth_id = int(robot.find_sites("mouth_tip")[0][0])
    mouth_z = float(robot.data.site_pos_w[0, mouth_id, 2] - origin[0, 2])
    mouth_x = float(robot.data.site_pos_w[0, mouth_id, 0])
    lf = int(robot.find_sites("left_foot")[0][0])
    rf = int(robot.find_sites("right_foot")[0][0])
    foot_z = float(
        min(robot.data.site_pos_w[0, lf, 2], robot.data.site_pos_w[0, rf, 2]) - origin[0, 2]
    )
    finite = bool(torch.isfinite(robot.data.root_link_pos_w[0]).all())
    return {
        "z_mean": float(np.mean(z_hist)),
        "z_std": float(np.std(z_hist)),
        "z_final": z_now,
        "roll": roll,
        "pitch": pitch,
        "mouth_z": mouth_z,
        "mouth_x": mouth_x,
        "foot_z": foot_z,
        "finite": finite,
        "joints": " ".join(f"{v:+.3f}" for v in target.tolist()),
    }


def table(probe, cases, pin: bool, seconds_note: str) -> None:
    mode = "pinned (attitude imposed, height from contacts)" if pin \
        else "free (open-loop hold: passive stability probe)"
    print(f"\n=== {seconds_note} / {mode} ===")
    print(f"{'case':24s} {'z_mean':>8s} {'z_std':>7s} {'roll':>7s} {'pitch':>7s} "
          f"{'mouth':>7s} {'mx':>7s} {'foot':>7s}")
    for label, target, spawn_z, rpy in cases:
        r = probe.measure(target, spawn_z, rpy, pin_attitude=pin)
        flag = "" if r["finite"] else "  NOT FINITE"
        print(
            f"{label:24s} {r['z_mean']:+8.4f} {r['z_std']:7.4f} "
            f"{r['roll']:+7.1f} {r['pitch']:+7.1f} {r['mouth_z']:+7.4f} "
            f"{r['mouth_x']:+7.3f} {r['foot_z']:+7.4f}{flag}"
        )
        print(f"{'':24s} joints={r['joints']}")


def neck_sweep(probe, stand: torch.Tensor) -> None:
    """Mouth reach as a function of the neck / head pitch, trunk held upright."""
    print("\n=== neck / head reach, trunk pinned upright at the standing height ===")
    print(f"{'pose':34s} {'mouth_z':>9s} {'mouth_x':>9s}")
    for name, dneck, dhead in (
        ("neck -0.6", -0.6, 0.0), ("neck -0.9", -0.9, 0.0), ("neck -1.2", -1.2, 0.0),
        ("head -0.6", 0.0, -0.6), ("head -0.9", 0.0, -0.9), ("head -1.2", 0.0, -1.2),
        ("neck -0.9 head -0.6", -0.9, -0.6), ("neck -1.2 head -1.2", -1.2, -1.2),
        ("neck +0.6 head +0.6 (look up)", 0.6, 0.6),
    ):
        target = stand.clone()
        target[5] += dneck
        target[6] += dhead
        r = probe.measure(target, 0.115, FACE_UP, pin_attitude=True)
        print(f"{name:34s} {r['mouth_z']:+9.4f} {r['mouth_x']:+9.3f}")
    # Same, from the seated pose (knees folded, trunk low).
    sit = mirrored([0.0, 0.0, -0.4079, 1.35, 0.0], stand[5:9].tolist())
    for dneck in (0.0, -0.6, -1.2):
        target = sit.clone()
        target[5] += dneck
        r = probe.measure(target, 0.061, FACE_UP, pin_attitude=True)
        print(f"{'seated neck ' + f'{dneck:+.1f}':34s} {r['mouth_z']:+9.4f} "
              f"{r['mouth_x']:+9.3f}  (trunk {r['z_mean']:.4f})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--backend", choices=("xml", "bam", "both"), default="xml")
    ap.add_argument("--hold-steps", type=int, default=400)
    ap.add_argument("--seconds", type=float, default=3.0)
    args = ap.parse_args()

    probes: list[tuple[str, object]] = []
    stand: torch.Tensor | None = None
    if args.backend in ("xml", "both"):
        probes.append(("xml", XmlProbe(seconds=args.seconds, tail=args.seconds / 3)))
    if args.backend in ("bam", "both"):
        env = build_env(args.device)
        stand = env.scene["robot"].data.default_joint_pos[0, :14].cpu().clone()
        probes.append(("bam", _BamAdapter(env, args.hold_steps)))
    if stand is None:
        # Same numbers as HOME_FRAME, taken from the XML STAND keyframe.
        stand = keyframe("STAND")[0]

    print("HOME_FRAME / default joint pos (STAND2):")
    print("  " + " ".join(f"{n}={v:+.4f}" for n, v in zip(JOINT_ORDER, stand.tolist())))

    sit_kf, sit_kf_z = keyframe("SIT")
    fold_kf, fold_kf_z = keyframe("FOLD")
    print(f"XML SIT   z={sit_kf_z:.3f} {sit_kf.tolist()}")
    print(f"XML FOLD  z={fold_kf_z:.3f} {fold_kf.tolist()}")

    neck_stand = stand[5:9].tolist()

    # (label, joint target, spawn z, attitude)
    cases: list[tuple[str, torch.Tensor, float, tuple[float, float]]] = [
        ("stand_default", stand, 0.12, FACE_UP),
        ("sit_xml_keyframe", sit_kf, sit_kf_z, FACE_UP),
        ("sit_fold_keyframe", fold_kf, fold_kf_z, FACE_UP),
        ("sit_rl_legs_neck_stand", mirrored([0.0, 0.0, -0.4079, 1.35, 0.0], neck_stand),
         0.08, FACE_UP),
        ("sit_xml_legs_neck_stand", mirrored([0.0, 0.0, -0.5236, 1.0472, 0.0], neck_stand),
         0.08, FACE_UP),
        ("sit_mid_neck_stand", mirrored([0.0, 0.0, -0.46, 1.20, 0.0], neck_stand),
         0.08, FACE_UP),
        ("sit_deep_neck_down", mirrored([0.0, 0.0, -0.4079, 1.35, 0.0], [0.0, 0.4, 0.0, 0.0]),
         0.08, FACE_UP),
        ("sit_folded_neck_down", mirrored([0.0, 0.0, -0.30, 1.60, -0.30], [-0.2, 0.6, 0.0, 0.0]),
         0.06, FACE_UP),
        ("sit_rounder", mirrored([0.0, 0.0, -0.55, 1.45, 0.05], [-0.3, 0.9, 0.0, 0.0]),
         0.07, FACE_UP),
        ("sit_lean_back_20", stand + torch.tensor(
            [0, 0, -0.10, 0.25, -0.15, 0, 0, 0, 0, 0, 0, 0.10, -0.25, 0.15],
            dtype=torch.float32), 0.10, FACE_UP),
        # fallen attitudes, legs relaxed in the stand pose (standup spawns)
        ("prone_stand", stand, 0.10, PRONE),
        ("supine_stand", stand, 0.10, SUPINE),
        ("left_down_stand", stand, 0.10, LEFT_DOWN),
        ("right_down_stand", stand, 0.10, RIGHT_DOWN),
        ("prone_sit", mirrored([0.0, 0.0, -0.4079, 1.35, 0.0], neck_stand), 0.10, PRONE),
        ("supine_sit", mirrored([0.0, 0.0, -0.4079, 1.35, 0.0], neck_stand), 0.10, SUPINE),
        # pecking: trunk pitched forward over the mouth (ground_pick low phase)
        ("peck_pitch30", stand + torch.tensor(
            [0, 0, -0.10, 0.3, -0.2, -0.6, -0.4, 0, 0, 0, 0, 0.10, -0.3, 0.2],
            dtype=torch.float32), 0.10, (0.0, 30.0)),
        ("peck_pitch45_crouch", stand + torch.tensor(
            [0, 0, -0.20, 0.55, -0.35, -0.6, -0.4, 0, 0, 0, 0, 0.20, -0.55, 0.35],
            dtype=torch.float32), 0.09, (0.0, 45.0)),
        ("peck_pitch60_crouch", stand + torch.tensor(
            [0, 0, -0.20, 0.55, -0.35, -0.6, -0.4, 0, 0, 0, 0, 0.20, -0.55, 0.35],
            dtype=torch.float32), 0.08, (0.0, 60.0)),
    ]

    for name, probe in probes:
        table(probe, cases, pin=True, seconds_note=name)
        table(probe, cases, pin=False, seconds_note=name)
        neck_sweep(probe, stand)


class _BamAdapter:
    """Expose the env probe through the same ``measure`` signature."""

    def __init__(self, env: ManagerBasedRlEnv, hold_steps: int):
        self.env = env
        self.hold_steps = hold_steps

    def measure(self, target, root_z, rpy=FACE_UP, pin_attitude=True) -> dict:
        return measure(self.env, target, root_z, rpy, hold_steps=self.hold_steps,
                       pin_attitude=pin_attitude)


if __name__ == "__main__":
    main()
