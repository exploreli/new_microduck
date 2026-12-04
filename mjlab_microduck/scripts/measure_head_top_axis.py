# Copyright 2026 Marc Duclusaud

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:

#     http://www.apache.org/licenses/LICENSE-2.0

"""Measure where the flat top of the head points for a given trunk pitch.

The roulade's head-pivot shaping (tasks/mdp.py:_head_top_down) is strongest when
the head-top axis of jaw_soft's local frame points at the floor, i.e. when
``dot(axis_world, -z) > 0.3``. This orientation is a preference, not a hard phase
latch: head contact plus supported rotation opens the pivot. Which neck/head
commands can produce the preferred orientation is a property of the JOINT LIMITS,
not of the reward design, so it has to be measured on the model the task trains in.

Usage (from mjlab_microduck/):

    uv run python scripts/measure_head_top_axis.py \
        src/mjlab_microduck/robot/microduck/robot_allcollisions.xml

Trunk pitch is applied by teleporting the floating base (the duck is not
supported by anything here; only the kinematic chain matters), legs at HOME,
and the neck/head at the configuration named on each output line.
"""

import sys

import mujoco
import numpy as np

# Head-top axis expressed in jaw_soft's LOCAL frame, as measured on the
# reference robot (see mdp._HEAD_TOP_AXIS).
AXIS = np.array([0.882, 0.0, 0.471])
DOWN_MIN = 0.3  # mdp._HEAD_TOP_DOWN_MIN

# STAND2 / HOME keyframe, same values as robot/microduck_constants.HOME_FRAME.
HOME = {
    "left_hip_yaw": 0.0, "left_hip_roll": -0.0873, "left_hip_pitch": -0.4579,
    "left_knee": -0.0049, "left_ankle": 0.4530,
    "neck_pitch": 0.3491, "head_pitch": 0.3491, "head_yaw": 0.0, "head_roll": 0.0,
    "right_hip_yaw": 0.0, "right_hip_roll": 0.0873, "right_hip_pitch": 0.4579,
    "right_knee": 0.0049, "right_ankle": -0.4530,
}

PITCHES_DEG = (60, 90, 100, 110, 120, 140, 160)


def head_top_axis_world_z(
    model: mujoco.MjModel, data: mujoco.MjData, pitch_deg: float, neck: float, head: float
) -> float:
    """+1 = head top pointing up, -1 = flat top pressed at the floor."""
    theta = np.radians(pitch_deg)
    data.qpos[:] = 0.0
    data.qpos[2] = 0.12
    # Face-down is +90 deg pitch = rotation about body +y (the mdp convention).
    data.qpos[3:7] = [np.cos(theta / 2), 0.0, np.sin(theta / 2), 0.0]
    for name, value in HOME.items():
        data.qpos[model.jnt_qposadr[model.joint(name).id]] = value
    data.qpos[model.jnt_qposadr[model.joint("neck_pitch").id]] = neck
    data.qpos[model.jnt_qposadr[model.joint("head_pitch").id]] = head
    mujoco.mj_kinematics(model, data)
    w, x, y, z = data.xquat[model.body("jaw_soft").id]
    a, b, c = AXIS
    return 2 * (x * z - w * y) * a + 2 * (y * z + w * x) * b + (1 - 2 * (x * x + y * y)) * c


def _soft(jnt_range, factor: float) -> tuple[float, float]:
    """The range shrunk about its mid-point by ``factor`` (mjlab's soft limits)."""
    lo, hi = float(jnt_range[0]), float(jnt_range[1])
    mid = 0.5 * (lo + hi)
    return mid - factor * 0.5 * (hi - lo), mid + factor * 0.5 * (hi - lo)


def main() -> None:
    paths = sys.argv[1:] or ["src/mjlab_microduck/robot/microduck/robot_allcollisions.xml"]
    for path in paths:
        model = mujoco.MjModel.from_xml_path(path)
        data = mujoco.MjData(model)
        neck_rng = model.jnt_range[model.joint("neck_pitch").id]
        head_rng = model.jnt_range[model.joint("head_pitch").id]
        print(f"\n### {path}")
        print(f"    neck_pitch range {neck_rng}, head_pitch range {head_rng}")

        # The flexion direction that tucks the chin is the one that LOWERS the
        # head-top axis, so probe both ends of each joint instead of assuming a
        # sign: (min, max), (max, min) and the two single-joint extremes.
        configs = [
            ("HOME (passive face-plant)", HOME["neck_pitch"], HOME["head_pitch"]),
            ("neck min / head max", neck_rng[0], head_rng[1]),
            ("neck max / head min", neck_rng[1], head_rng[0]),
            ("neck min / head HOME", neck_rng[0], HOME["head_pitch"]),
            ("neck HOME / head max", HOME["neck_pitch"], head_rng[1]),
            # The same corner shrunk by this package's soft_joint_pos_limit_factor
            # (0.9 about the mid-range): what a policy could hold if an action
            # were ever clipped to the soft band. The reference tuck (-1.0 / +1.0)
            # sits inside the hard limits, so this row shows the remaining soft-band
            # margin rather than a clamp at the anchor.
            ("0.9 soft band", _soft(neck_rng, 0.9)[0], _soft(head_rng, 0.9)[1]),
            ("0.8 soft band", _soft(neck_rng, 0.8)[0], _soft(head_rng, 0.8)[1]),
            ("reference tuck (-1.0 / +1.0)", -1.0, 1.0),
        ]
        for label, neck, head in configs:
            marks = []
            for pitch in PITCHES_DEG:
                z = head_top_axis_world_z(model, data, pitch, neck, head)
                latch = "LATCH" if -z > DOWN_MIN else "     "
                marks.append(f"{pitch}°:{z:+.2f} {latch}")
            clamped = (
                f"neck {neck:+.2f} head {head:+.2f}"
                if neck_rng[0] <= neck <= neck_rng[1] and head_rng[0] <= head <= head_rng[1]
                else f"neck {neck:+.2f} head {head:+.2f}  [OUT OF LIMITS]"
            )
            print(f"  {label:30s} {clamped:34s} " + "  ".join(marks))


if __name__ == "__main__":
    main()
