# Copyright 2026 Marc Duclusaud

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:

#     http://www.apache.org/licenses/LICENSE-2.0

"""Microduck stand environment.

Standing policy for the `stand` slot: the robot holds the nominal stance under
pushes while continuing to track head-pose commands, WITHOUT ever stepping.
Derived from the proven velocity recipe:

  - twist command is identically zero (all envs are standing envs), so the
    tracking rewards degenerate to "stay still"
  - gait-phase rewards (air_time / foot_clearance / foot_swing_height) are
    turned off and the in-air penalty (no_stepping) is active from step 0
  - head_pose command + tracking rewards and the FULL 61D observation
    contract are inherited unchanged, so the runtime can feed walk.onnx and
    stand.onnx through the same observation buffer.
"""

from copy import deepcopy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg

from .microduck_velocity_env_cfg import (
    make_microduck_velocity_env_cfg,
    MicroduckVelocityRlCfg,
)


def make_microduck_stand_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_velocity_env_cfg(play=play)

    #---------------------------- Commands --------------------------
    # Zero twist command in every env: stand.onnx is selected at deployment
    # precisely when the user command is below the standing threshold, and the
    # policy must have seen that operating point in training.
    command = cfg.commands["twist"]
    command.rel_standing_envs = 0.0
    command.rel_heading_envs = 0.0
    command.rel_rotation_envs = 0.0
    command.ranges.lin_vel_x = (0.0, 0.0)
    command.ranges.lin_vel_y = (0.0, 0.0)
    command.ranges.ang_vel_z = (0.0, 0.0)
    command.rotation_env_ang_vel_range = (0.0, 0.0)

    #---------------------------- Rewards ----------------------------
    # No stepping: the in-air penalty is active from step 0 and the gait-phase
    # bonuses are switched off.
    cfg.rewards["air_time"].weight = 0.0
    if "foot_clearance" in cfg.rewards:
        cfg.rewards["foot_clearance"].weight = 0.0
    if "foot_swing_height" in cfg.rewards:
        cfg.rewards["foot_swing_height"].weight = 0.0
    cfg.rewards["no_stepping"].weight = -1.0

    #---------------------------- Curriculum ------------------------
    # Drop the velocity recipe's staged curriculum: at iter 3000 it widens the
    # twist command ranges and re-arms the air_time gait bonus, i.e. it would
    # silently un-zero this task's commands. Stand trains with fixed zero
    # commands and the stepping penalty from step 0; only the head-pose
    # curriculum (command range + bias weight ramp) is kept.
    cfg.curriculum.pop("staged_curriculum", None)

    # Head-pose tracking (inherited): stand.onnx must answer head commands too,
    # so idle look-around / emotion keyframes work while standing.
    return cfg


MicroduckStandRlCfg: RslRlOnPolicyRunnerCfg = deepcopy(MicroduckVelocityRlCfg)
MicroduckStandRlCfg.experiment_name = "mjlab_microduck_stand"
MicroduckStandRlCfg.max_iterations = 8_000
