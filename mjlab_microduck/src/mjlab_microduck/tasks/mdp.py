# Copyright 2026 Marc Duclusaud

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:

#     http://www.apache.org/licenses/LICENSE-2.0

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from mjlab.entity import Entity
from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import (
    matrix_from_quat,
    quat_apply,
    quat_apply_inverse,
    quat_from_angle_axis,
)
from mjlab.tasks.velocity.mdp.velocity_command import (
    UniformVelocityCommand,
    UniformVelocityCommandCfg,
)


############################ COMMANDS #############################

class UniformVelocityCommandWithRotation(UniformVelocityCommand):
    """Extends UniformVelocityCommand with a `rel_rotation_envs` fraction.

    Rotation-only environments receive zero linear velocity and a non-zero angular 
    velocity in [`cfg.rotation_env_ang_vel_range[0]`, `cfg.rotation_env_ang_vel_range[1]`], 
    with an absolute value of at least `cfg.rotation_min_ang_vel`.
    """

    cfg: "UniformVelocityCommandWithRotationCfg"

    def __init__(self, cfg: "UniformVelocityCommandWithRotationCfg", env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.is_rotation_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)

        rel_rotation_envs = getattr(self.cfg, "rel_rotation_envs", 0.0)

        r = torch.empty(len(env_ids), device=self.device)
        self.is_rotation_env[env_ids] = r.uniform_(0.0, 1.0) <= rel_rotation_envs

        rot_ids = env_ids[self.is_rotation_env[env_ids]]
        if len(rot_ids) == 0:
            return

        self.vel_command_b[rot_ids, 0] = 0.0
        self.vel_command_b[rot_ids, 1] = 0.0

        # Sample angular velocity from the rotation-specific range if provided,
        # otherwise reuse what the parent sampled from cfg.ranges.ang_vel_z.
        if self.cfg.rotation_env_ang_vel_range is not None:
            ang = torch.empty(len(rot_ids), device=self.device).uniform_(
                *self.cfg.rotation_env_ang_vel_range
            )
        else:
            ang = self.vel_command_b[rot_ids, 2]

        # Ensure non-zero angular velocity.
        min_abs_ang = self.cfg.rotation_min_ang_vel
        too_small = ang.abs() < min_abs_ang
        if too_small.any():
            signs = torch.where(
                torch.rand(too_small.sum(), device=self.device) > 0.5,
                torch.ones(too_small.sum(), device=self.device),
                -torch.ones(too_small.sum(), device=self.device),
            )
            ang[too_small] = signs * min_abs_ang
        self.vel_command_b[rot_ids, 2] = ang

@dataclass(kw_only=True)
class UniformVelocityCommandWithRotationCfg(UniformVelocityCommandCfg):
    """Configuration for UniformVelocityCommandWithRotation."""

    rel_rotation_envs: float = 0.0
    """Fraction of environments that receive pure-rotation commands
    (zero linear velocity, non-zero angular velocity)."""

    rotation_min_ang_vel: float = 0.3
    """Minimum absolute angular velocity assigned to rotation-only environments."""

    rotation_env_ang_vel_range: tuple[float, float] | None = None
    """Angular velocity range for rotation-only environments.
    If None, uses cfg.ranges.ang_vel_z (same range as normal environments)."""

    def build(self, env: ManagerBasedRlEnv) -> UniformVelocityCommandWithRotation:
        return UniformVelocityCommandWithRotation(self, env)
    

############################ REWARDS ##############################

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")

# Foot sites, in (left, right) order — the site order the foot sensors use too.
_FEET_SITE_CFG = SceneEntityCfg("robot", site_names=("left_foot", "right_foot"))


def _mount_quat_tensor(
    env: ManagerBasedRlEnv,
    mount_quat: tuple[float, float, float, float],
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return a per-env quaternion tensor for a fixed physical IMU mount."""
    q = torch.tensor(mount_quat, dtype=dtype, device=env.device)
    q = q / q.norm().clamp(min=1e-8)
    return q.unsqueeze(0).expand(env.num_envs, -1)


def mounted_projected_gravity(
    env: ManagerBasedRlEnv,
    mount_quat: tuple[float, float, float, float],
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Projected gravity as seen in the physically mounted IMU frame.

    DEPRECATED: kept only for reproducing the legacy 51D mounted-frame models.
    The 61D contract trains in the trunk body frame with per-env mounting-error
    randomization (see ``projected_gravity_imu_misaligned``).

    The measured GY-BNO080 mount is modeled at the observation layer because the
    policy uses generated observation terms, not the XML IMU site directly.
    """
    asset: Entity = env.scene[asset_cfg.name]
    gravity_b = asset.data.projected_gravity_b
    q = _mount_quat_tensor(env, mount_quat, gravity_b.dtype)
    return quat_apply(q, gravity_b)


def mounted_base_ang_vel(
    env: ManagerBasedRlEnv,
    mount_quat: tuple[float, float, float, float],
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Base angular velocity as seen in the same mounted IMU frame."""
    asset: Entity = env.scene[asset_cfg.name]
    ang_vel_b = asset.data.root_link_ang_vel_b
    q = _mount_quat_tensor(env, mount_quat, ang_vel_b.dtype)
    return quat_apply(q, ang_vel_b)


def mounted_body_projected_gravity(
    env: ManagerBasedRlEnv,
    mount_quat: tuple[float, float, float, float],
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Projected up-vector in the frame of a physical IMU mounted on a body.

    DEPRECATED: kept only for reproducing the legacy 51D mounted-frame models.

    Deployment computes quat_apply_inverse(real_imu_quat, [0, 0, 1]). MjLab's
    gravity vector points downward, so negate it here to keep train/deploy
    observation signs identical.
    """
    asset: Entity = env.scene[asset_cfg.name]
    if asset_cfg.body_ids:
        body_quat_w = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :].squeeze(1)
        gravity_b = quat_apply_inverse(body_quat_w, asset.data.gravity_vec_w)
    else:
        gravity_b = asset.data.projected_gravity_b
    gravity_b = -gravity_b
    q = _mount_quat_tensor(env, mount_quat, gravity_b.dtype)
    return quat_apply(q, gravity_b)


def mounted_body_ang_vel(
    env: ManagerBasedRlEnv,
    mount_quat: tuple[float, float, float, float],
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Angular velocity in the frame of a physical IMU mounted on a body."""
    asset: Entity = env.scene[asset_cfg.name]
    if asset_cfg.body_ids:
        body_id = asset_cfg.body_ids[0]
        body_quat_w = asset.data.body_link_quat_w[:, body_id, :]
        ang_vel_w = asset.data.body_link_ang_vel_w[:, body_id, :]
        ang_vel_b = quat_apply_inverse(body_quat_w, ang_vel_w)
    else:
        ang_vel_b = asset.data.root_link_ang_vel_b
    q = _mount_quat_tensor(env, mount_quat, ang_vel_b.dtype)
    return quat_apply(q, ang_vel_b)


def action_target_limits_l2(
    env: ManagerBasedRlEnv,
    action_name: str = "joint_pos",
    overshoot: float = 0.3,
) -> torch.Tensor:
    """Penalize command targets beyond hard joint limits.

    This mirrors the existing Microduck training-side regularizer: discourage
    simulator-only overdrive without clipping deployment actions.
    """
    term = env.action_manager.get_term(action_name)
    target = term.raw_action * term.scale + term.offset
    hard = env.scene["robot"].data.joint_pos_limits[:, term.target_ids]
    lo = hard[..., 0] - overshoot
    hi = hard[..., 1] + overshoot
    over = (target - hi).clip(min=0.0) + (lo - target).clip(min=0.0)
    return torch.sum(over, dim=-1)


class upright:
    """Reward for keeping the base at a target pitch orientation.

    Penalizes deviation from a given pitch angle (in radians) rather than
    always rewarding a perfectly vertical posture.

    Args:
        std: Standard deviation of the Gaussian kernel (controls reward sharpness).
        pitch: Target pitch angle in radians. 0.0 = perfectly upright.
               Positive values mean leaning forward.
        asset_cfg: Scene entity configuration for the robot body to track.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        pass

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        std: float,
        pitch: float = 0.0,
        asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    ) -> torch.Tensor:
        asset: Entity = env.scene[asset_cfg.name]

        if asset_cfg.body_ids:
            body_quat_w = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :].squeeze(1)
        else:
            body_quat_w = asset.data.root_link_quat_w

        gravity_w = asset.data.gravity_vec_w
        projected_gravity_b = quat_apply_inverse(body_quat_w, gravity_w)

        # Normalize to unit vector so the error is scale-independent.
        gravity_norm = projected_gravity_b.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        projected_gravity_b_unit = projected_gravity_b / gravity_norm

        # At pitch angle θ, the normalised gravity unit vector in body frame has
        # x = sin(θ), y = 0 (assuming flat ground, no roll, no terrain slope).
        target_gx = math.sin(pitch)
        xy_error = (
            torch.square(projected_gravity_b_unit[:, 0] - target_gx)
            + torch.square(projected_gravity_b_unit[:, 1])
        )
        return torch.exp(-xy_error / std**2)

    def reset(self, env_ids: torch.Tensor) -> None:
        del env_ids  # Unused.


def feet_distance_penalty(
    env: ManagerBasedRlEnv,
    min_dist: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize the feet getting too close to each other in the horizontal plane.

    Discourages the robot from stepping on its own feet by adding a smooth,
    anticipatory cost as soon as the horizontal distance between the two foot
    sites drops below ``min_dist``. Above the threshold the cost is zero.

    Returns ``clamp(min_dist - d, min=0)`` per env (use with a negative weight),
    where ``d`` is the horizontal (xy) distance between the two foot sites.

    Args:
        min_dist: Minimum desired horizontal distance between feet, in meters.
        asset_cfg: Scene entity configuration whose ``site_names`` select exactly
            the two foot sites.
    """
    asset: Entity = env.scene[asset_cfg.name]
    foot_pos_xy = asset.data.site_pos_w[:, asset_cfg.site_ids, :2]  # [B, 2, 2]
    dist = torch.norm(foot_pos_xy[:, 0] - foot_pos_xy[:, 1], dim=-1)  # [B]
    return torch.clamp(min_dist - dist, min=0.0)


def no_stepping_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str = "twist",
    command_threshold: float = 0.01,
) -> torch.Tensor:
    """
    Penalizes feet in the air when the commanded speed is below threshold.
    Discourages marching in place when the robot should stand still.
    Returns the count of airborne feet per environment (use with a negative weight).
    """
    command = env.command_manager.get_command(command_name)  # (N, 3)
    cmd_speed = torch.norm(command[:, :2], dim=-1) + torch.abs(command[:, 2])
    below_threshold = cmd_speed < command_threshold

    sensor = env.scene.sensors[sensor_name]
    found = sensor.data.found  # (N, num_feet) or (N, num_feet, num_slots)
    if found.dim() == 3:
        found = found.any(dim=-1)  # (N, num_feet)
    in_air = ~found.bool()

    return in_air.float().sum(dim=-1) * below_threshold.float()


########################## CURRICULUM #############################

class step_based_staged_curriculum:
    """
    Curriculum based on step count stages. Each stage is applied once when
    env.common_step_counter reaches the stage's step threshold.

    Stage definitions example:
    stages = [
        {
            "name": "stage 1",
            "step": 10_000 * 24,
            "apply": lambda env: env.reward_manager.get_term_cfg("term_name").weight = 1.0,
        },
        ...
    ]
    """

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv):
        self.current_stage = 0

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor,
        stages: list[dict],
    ) -> dict[str, torch.Tensor]:
        del env_ids
        if (
            self.current_stage < len(stages)
            and env.common_step_counter >= stages[self.current_stage]["step"]
        ):
            stage = stages[self.current_stage]
            print(
                f"Curriculum stage {self.current_stage + 1}: {stage['name']} at step {env.common_step_counter}"
            )
            stage["apply"](env)
            self.current_stage += 1

        return {"stage": self.current_stage}

class reward_based_staged_curriculum:
    """
    Curriculum based on stages ending while a reward component gets its mean 
    episode reward accross all environments above a threshold.

    Stage definitions example:
    stages = [
        {
            "name": "stage 1",
            "reward_term_name": "term_name",
            "threshold": 0.5,
            "apply": lambda env: env.reward_manager.get_term_cfg("term_name").weight = 1.0,
        },
        ...
    ]
    """

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv):
        self.rewards = torch.zeros(env.num_envs, device=env.device)
        self.current_stage = 0
        self.stage_first_step = 0
        
    def __call__(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor,
        stages: list[dict],
    ) -> dict[str, torch.Tensor]:
        self.rewards[env_ids] = (
            env.reward_manager._episode_sums[stages[self.current_stage]["reward_term_name"]][env_ids]
            / env.max_episode_length_s
        )
        mean_reward = self.rewards.mean().item()

        if (
            self.current_stage < len(stages)
            and mean_reward >= stages[self.current_stage]["threshold"]
            and env.common_step_counter >= self.stage_first_step + 100 * 24
        ):
            stage = stages[self.current_stage]
            print(
                f"Curriculum stage {self.current_stage + 1}: {stage['name']} at step {env.common_step_counter} (mean episode reward: {mean_reward:.4f})"
            )
            stage["apply"](env)
            self.current_stage += 1
            self.stage_first_step = env.common_step_counter
            self.rewards.zero_()  # Reset rewards to avoid immediately triggering the next stage

        return {"stage": self.current_stage}

class reward_based_curriculum:
    """
    Curriculum based on the mean episode reward of a specific term accross all environments.
    Once the mean reward across envs exceeds a threshold, a new curriculum stage is applied.
    """

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv):
        self.rewards = torch.zeros(env.num_envs, device=env.device)
        self.current_stage = 0
        self.stage_first_step = 0
        
    def __call__(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor,
        reward_term_name: str,
        stages: list[dict],
    ) -> dict[str, torch.Tensor]:
        self.rewards[env_ids] = (
            env.reward_manager._episode_sums[reward_term_name][env_ids]
            / env.max_episode_length_s
        )
        mean_reward = self.rewards.mean().item()

        if (
            self.current_stage < len(stages)
            and mean_reward >= stages[self.current_stage]["threshold"]
            and env.common_step_counter >= self.stage_first_step + 100 * 24
        ):
            stage = stages[self.current_stage]
            print(
                f"Curriculum stage {self.current_stage + 1}: {stage['name']} at step {env.common_step_counter} (mean episode reward: {mean_reward:.4f})"
            )
            stage["apply"](env)
            self.current_stage += 1
            self.stage_first_step = env.common_step_counter
        
        return {"stage": self.current_stage}

def set_command_velocity(
        env, 
        lin_vel_x=None, 
        lin_vel_y=None, 
        ang_vel_z=None, 
        rotation_env_ang_vel_z=None,
) -> None:
    """
    Helper function to set the command velocity parameters in the environment.
    """
    cmd = env.command_manager.get_term_cfg("twist")
    if lin_vel_x is not None:
        cmd.ranges.lin_vel_x = lin_vel_x
    if lin_vel_y is not None:
        cmd.ranges.lin_vel_y = lin_vel_y
    if ang_vel_z is not None:
        cmd.ranges.ang_vel_z = ang_vel_z
    if rotation_env_ang_vel_z is not None:
        cmd.rotation_env_ang_vel_range = rotation_env_ang_vel_z

def set_stepping_parameters(
    env,
    air_time_weight: float | None = None,
    no_stepping_penalty_weight: float | None = None,
    rel_standing_envs: float | None = None,
    rel_rotation_envs: float | None = None,
) -> None:
    """
    Helper function to set stepping/standing curriculum parameters.
    """
    if air_time_weight is not None:
        env.reward_manager.get_term_cfg("air_time").weight = air_time_weight
    if no_stepping_penalty_weight is not None:
        env.reward_manager.get_term_cfg("no_stepping").weight = no_stepping_penalty_weight
    if rel_standing_envs is not None:
        env.command_manager.get_term_cfg("twist").rel_standing_envs = rel_standing_envs
    if rel_rotation_envs is not None:
        env.command_manager.get_term_cfg("twist").rel_rotation_envs = rel_rotation_envs

def set_push_parameters(
    env,
    velocity_range: dict[str, tuple[float, float]] | None = None,
    interval_range: tuple[float, float] | None = None,
) -> None:
    """
    Helper function to set push event parameters.
    Returns a dict of the current (post-update) values for wandb logging.
    """
    push_event_cfg = env.event_manager.get_term_cfg("push_robot")
    if velocity_range is not None:
        push_event_cfg.params["velocity_range"] = velocity_range
    if interval_range is not None:
        push_event_cfg.params["interval_range"] = interval_range

def penalize_stepping_while_standing(
    env: ManagerBasedRlEnv,
    air_time_weight: float,
    no_stepping_penalty_weight: float,
) -> torch.Tensor:
    """
    Updating the air_time and no_stepping reward weights to penalize stepping while standing.
    """
    env.reward_manager.get_term_cfg("air_time").weight = air_time_weight
    env.reward_manager.get_term_cfg("no_stepping").weight = no_stepping_penalty_weight

def stepping_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    air_time_weight: float,
    no_stepping_penalty_weight: float,
    rel_standing_envs: float = 0.0,
    rel_rotation_envs: float = 0.0,
    step: int = 10000 * 24,
) -> dict[str, torch.Tensor]:
    """
    Updating the air_time and no_stepping reward weights to penalize stepping while standing
    after a certain number of iterations.
    """
    del env_ids  # Unused.

    if env.common_step_counter >= step: 
        env.reward_manager.get_term_cfg("air_time").weight = air_time_weight
        env.reward_manager.get_term_cfg("no_stepping").weight = no_stepping_penalty_weight
        env.command_manager.get_term_cfg("twist").rel_standing_envs = rel_standing_envs
        env.command_manager.get_term_cfg("twist").rel_rotation_envs = rel_rotation_envs

    return {
        "air_time_weight": torch.tensor(env.reward_manager.get_term_cfg("air_time").weight),
        "no_stepping_penalty_weight": torch.tensor(env.reward_manager.get_term_cfg("no_stepping").weight),
        "rel_standing_envs": torch.tensor(env.command_manager.get_term_cfg("twist").rel_standing_envs),
        "rel_rotation_envs": torch.tensor(env.command_manager.get_term_cfg("twist").rel_rotation_envs),
    }


########################### 61D CONTRACT (ported from microduck_rl) ##########################
# Observation/command/reward infrastructure for the unified 61D observation
# contract shared with the full microduck_rl package:
#   actor obs = base_ang_vel(3) + projected_gravity(3) + joint_pos(14)
#             + joint_vel(14) + last_action(14) + command(13)
#   command(13) = twist(3) + head_pose(4) + body_pose(6)
# IMU terms are in the TRUNK body frame (no baked BNO080 mount quaternion);
# deployment rotates the raw sensor reading back to trunk frame. A per-env
# constant mounting misalignment (±6 deg) is randomized at the obs level.
#
# Name patterns matching the 4 neck/head actuated joints, used by the head-pose
# tracking reward. Order defines the 4D command layout.
_NECK_JOINT_PATTERNS = [r".*neck_pitch.*", r".*head_pitch.*", r".*head_yaw.*", r".*head_roll.*"]


def _imu_misalignment_quat(env: ManagerBasedRlEnv, max_angle_rad: float) -> torch.Tensor:
    """Per-env constant IMU mounting-misalignment rotation (sampled once).

    Models a fixed small mounting/calibration error of the IMU on each robot.
    Sampled lazily on first use and cached — constant per env for the whole run
    (like a startup randomization), so it's a *systematic per-robot bias*, not
    per-step noise.

    Returns a (num_envs, 4) unit quaternion (w, x, y, z).
    """
    q = getattr(env, "_imu_misalign_quat", None)
    if q is None:
        n = env.num_envs
        axis = torch.randn(n, 3, device=env.device)
        axis = axis / (torch.norm(axis, dim=-1, keepdim=True) + 1e-8)
        angle = torch.rand(n, device=env.device) * max_angle_rad  # [0, max]
        q = quat_from_angle_axis(angle, axis)
        env._imu_misalign_quat = q
    return q


def projected_gravity_imu_misaligned(
    env: ManagerBasedRlEnv,
    max_angle_deg: float = 6.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """projected_gravity (trunk frame) with a per-env constant IMU misalignment."""
    asset: Entity = env.scene[asset_cfg.name]
    q = _imu_misalignment_quat(env, math.radians(max_angle_deg))
    return quat_apply(q, asset.data.projected_gravity_b)


def base_ang_vel_imu_misaligned(
    env: ManagerBasedRlEnv,
    max_angle_deg: float = 6.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """base angular velocity with the SAME per-env IMU misalignment as gravity."""
    asset: Entity = env.scene[asset_cfg.name]
    q = _imu_misalignment_quat(env, math.radians(max_angle_deg))
    return quat_apply(q, asset.data.root_link_ang_vel_b)


class UniformPoseCommand(CommandTerm):
    """Generic N-dim uniform pose command.

    Samples each dim independently uniform in cfg.ranges[i] = (lo, hi) and holds
    the value between resamples. No metrics, no debug viz — keep it lightweight
    since we have many of these.
    """

    cfg: "UniformPoseCommandCfg"

    def __init__(self, cfg: "UniformPoseCommandCfg", env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.dim = len(cfg.ranges)
        self._command = torch.zeros(self.num_envs, self.dim, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self._command

    def _update_metrics(self) -> None:
        pass

    def _update_command(self) -> None:
        pass

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        if n == 0:
            return
        r = torch.empty(n, device=self.device)
        for i, (lo, hi) in enumerate(self.cfg.ranges):
            self._command[env_ids, i] = r.uniform_(lo, hi)
        # Explicit zero-command bucket. Uniform sampling essentially never
        # produces the all-zero command, so the deployment idle case ("hold the
        # nominal pose") would otherwise be absent from training.
        if self.cfg.zero_command_prob > 0.0:
            zero_mask = torch.rand(n, device=self.device) < self.cfg.zero_command_prob
            self._command[env_ids[zero_mask]] = 0.0


@dataclass(kw_only=True)
class UniformPoseCommandCfg(CommandTermCfg):
    """Per-dim uniform ranges; builds a UniformPoseCommand."""

    # Tuple of (lo, hi) per dim. Length defines the command dim.
    ranges: tuple[tuple[float, float], ...] = ()
    # Probability that a resample yields the exact all-zero command.
    zero_command_prob: float = 0.0

    def build(self, env: ManagerBasedRlEnv) -> "UniformPoseCommand":
        return UniformPoseCommand(self, env)


def head_pose_tracking(
    env: ManagerBasedRlEnv,
    command_name: str = "head_pose",
    std: float = 0.5,
    fine_std: float | None = None,
    fine_weight: float = 0.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Per-joint Gaussian reward for matching commanded neck/head deltas.

    Mean over the 4 neck/head joints of exp(-(err/std)^2). Result is (N,) in
    [0, 1]. Mean form (vs sum-of-squares) keeps gradient alive when only one
    joint is off.

    cmd has shape (N, 4) = deltas from default joint positions in the order
    [neck_pitch, head_pitch, head_yaw, head_roll].
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)  # (N, 4)

    if not hasattr(env, "_head_pose_neck_ids"):
        ids, _names = asset.find_joints_by_actuator_names(_NECK_JOINT_PATTERNS)
        env._head_pose_neck_ids = torch.tensor(ids, device=env.device, dtype=torch.long)

    neck_ids = env._head_pose_neck_ids
    actual = asset.data.joint_pos[:, neck_ids] - asset.data.default_joint_pos[:, neck_ids]
    err = actual - cmd
    per_joint = torch.exp(-(err / std) ** 2)
    if fine_std is not None:
        per_joint = (1.0 - fine_weight) * per_joint + fine_weight * torch.exp(
            -(err / fine_std) ** 2
        )
    return per_joint.mean(dim=-1)


def head_pose_bias_penalty(
    env: ManagerBasedRlEnv,
    command_name: str = "head_pose",
    tau_s: float = 1.0,
    gate_height_low: float | None = None,
    gate_height_high: float = 0.11,
    gate_tilt_full_deg: float = 20.0,
    gate_tilt_zero_deg: float = 45.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize the time-averaged (DC) neck/head tracking error: -mean(|EMA(err)|).

    Companion to ``head_pose_tracking``, which scores the INSTANTANEOUS error.
    Walking unavoidably shakes the heavy head, so a tight instantaneous term
    taxes walking unescapably; the steady-state droop IS escapable (bias the
    neck command up to cancel gravity sag). Averaging over ``tau_s`` lets the
    oscillation cancel and prices only the bias. L1 (not Gaussian) on purpose:
    the gradient stays constant at large bias.

    ``gate_height_low`` (optional): upright gate for recovery envs (standup /
    velstand), same smoothstep shape and semantics as ``body_ang_vel_at_height``
    — zero below ``gate_height_low`` or beyond ``gate_tilt_zero_deg`` tilt, full
    above ``gate_height_high`` and inside ``gate_tilt_full_deg``. The gate
    multiplies the ERROR feeding the EMA (not just the output): while
    fallen/rising the EMA sees zero and decays, so arriving upright starts the
    bias clock from ~0 instead of charging the whole ground phase's accumulated
    error at the finish line. Without this, standup pays a flat tax on being
    prone that the policy can't cancel and that fights the recovery gradient.
    Passing ``None`` (the default) preserves the original ungated behaviour
    used by the pure velocity env.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)  # (N, 4)

    if not hasattr(env, "_head_pose_neck_ids"):
        # Share the id cache with head_pose_tracking (either may run first).
        head_pose_tracking(env, command_name=command_name, asset_cfg=asset_cfg)

    neck_ids = env._head_pose_neck_ids
    err = (
        asset.data.joint_pos[:, neck_ids] - asset.data.default_joint_pos[:, neck_ids]
    ) - cmd

    gate: torch.Tensor | None = None
    if gate_height_low is not None:
        z = torch.nan_to_num(
            asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2],
            nan=0.0,
        )
        t = torch.clamp(
            (z - gate_height_low) / max(gate_height_high - gate_height_low, 1e-6),
            0.0,
            1.0,
        )
        gate = t * t * (3.0 - 2.0 * t)
        quat = asset.data.root_link_quat_w
        cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
        tilt_deg = torch.rad2deg(torch.acos(cos_tilt.clamp(-1.0, 1.0)))
        st = torch.clamp(
            (gate_tilt_zero_deg - tilt_deg)
            / max(gate_tilt_zero_deg - gate_tilt_full_deg, 1e-6),
            0.0,
            1.0,
        )
        gate = gate * (st * st * (3.0 - 2.0 * st))
        err = err * gate.unsqueeze(-1)

    if not hasattr(env, "_head_bias_ema"):
        env._head_bias_ema = torch.zeros_like(err)
    # Freshly reset envs: drop the previous episode's accumulated bias.
    fresh = env.episode_length_buf <= 1
    env._head_bias_ema[fresh] = 0.0

    alpha = min(1.0, float(env.step_dt) / max(tau_s, 1e-6))
    env._head_bias_ema = (1.0 - alpha) * env._head_bias_ema + alpha * err
    out = -env._head_bias_ema.abs().mean(dim=-1)
    if gate is not None:
        out = out * gate
    return out


def upright_progress(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Potential-based upright shaping: Δcos(tilt) per step.

    Pays for PROGRESS toward upright, charges for progress toward fallen, and
    pays exactly ZERO for holding any pose — so no state can farm it (the
    gated state-rewards it complements were farmed from sitting, lying flat,
    and head-tripod leans). Potential-based shaping is policy-invariant
    (Ng et al. 1999): it accelerates learning of recovery WITHOUT creating
    new optima. A full prone→stand recovery collects Δ ≈ +1 total (× weight);
    a fall costs the same on the way down.

    This is the missing bootstrap on the tutorial standup: with only
    destination Gaussians + a small com_upward_velocity term, the policy
    plateaus at a low crouch (``standing_composite`` stuck at ~0.3, raw vz
    averaging ~0) because no reward pushes on the intermediate poses along
    the flip/rise path.
    """
    asset: Entity = env.scene[asset_cfg.name]
    quat = asset.data.root_link_quat_w
    cos_tilt = torch.nan_to_num(
        1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2), nan=1.0
    )
    if not hasattr(env, "_upright_potential_prev"):
        env._upright_potential_prev = cos_tilt.clone()
    # Freshly reset envs: no spurious delta from the previous episode's pose.
    fresh = env.episode_length_buf <= 1
    env._upright_potential_prev[fresh] = cos_tilt[fresh]
    delta = cos_tilt - env._upright_potential_prev
    env._upright_potential_prev = cos_tilt.clone()
    return delta


def height_progress(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    ceiling: float = 0.115,
) -> torch.Tensor:
    """Potential-based height shaping: Δ min(trunk z, ceiling) per step.

    The z-axis companion to ``upright_progress``: the last mile of a recovery
    — extending the knees out of a deep crouch — is mostly a HEIGHT change at
    modest tilt, exactly where the Gaussian upright/pose rewards are flat and
    Δcos(tilt) is tiny. Rising pays, falling charges, holding pays zero, so
    gait bobbing nets zero and nothing can farm it. Capped at ``ceiling``
    (just below full-stand trunk z ≈ 0.111) so hopping above stance height
    pays nothing extra.
    """
    asset: Entity = env.scene[asset_cfg.name]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    pot = torch.clamp(z, max=ceiling)
    if not hasattr(env, "_height_potential_prev"):
        env._height_potential_prev = pot.clone()
    fresh = env.episode_length_buf <= 1
    env._height_potential_prev[fresh] = pot[fresh]
    delta = pot - env._height_potential_prev
    env._height_potential_prev = pot.clone()
    return delta


def pose_command_range_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    command_name: str,
    range_stages: list[dict],
) -> torch.Tensor:
    """Ramp a UniformPoseCommand's per-dim ranges over training.

    range_stages: list of {step: int, ranges: tuple[(lo, hi), ...]}.
    The first stage applies before its step; latest passed stage wins.
    Always uses the live CommandManager term cfg (NOT env.cfg.commands) so
    updates take effect — CommandManager keeps its own term refs and reads
    `term.cfg.ranges` each resample.
    """
    del env_ids

    term = env.command_manager.get_term(command_name)
    assert term is not None, f"Command term '{command_name}' not found"
    cfg = term.cfg  # type: ignore[assignment]

    current = range_stages[0]["ranges"]
    for stage in range_stages:
        if env.common_step_counter >= stage["step"]:
            current = stage["ranges"]

    cfg.ranges = tuple(current)
    # Return the max abs range as a scalar for wandb visibility.
    max_abs = max((max(abs(lo), abs(hi)) for lo, hi in current), default=0.0)
    return torch.tensor(max_abs)


def reward_weight(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    reward_name: str,
    weight_stages: list[dict],
) -> torch.Tensor:
    """Step-staged reward weight curriculum.

    mjlab 1.3.0 dropped the built-in ``mdp.reward_weight`` helper, so microduck
    provides its own. ``weight_stages`` is a list of ``{"step": int, "weight":
    float}`` dicts; the weight of the latest stage whose step has elapsed is
    applied. Mutates the live RewardManager term cfg (not env.cfg, which is a
    deepcopy at manager init).
    """
    del env_ids
    term_cfg = env.reward_manager.get_term_cfg(reward_name)
    for stage in weight_stages:
        if env.common_step_counter > stage["step"]:
            term_cfg.weight = stage["weight"]
    return torch.tensor([term_cfg.weight])


@requires_model_fields("dof_frictionloss", "dof_damping")
def expand_bam_friction_fields(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
):
    """No-op startup event whose only purpose is the decorator above.

    bam's BamActuator writes a per-env friction budget into MuJoCo's
    dof_frictionloss/dof_damping every step, which requires those model fields
    to be expanded per world. mjlab expands exactly the fields declared by
    event functions via requires_model_fields, so every env using the BAM
    actuator must register this event.
    """


def randomize_bam_friction(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    scale_range: tuple[float, float],
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
):
    """Per-episode joint-friction randomization for the BAM actuator (non-accumulating).

    Under BAM, MuJoCo's dof_frictionloss is zeroed (BAM computes friction in
    compute()), so stock dr.joint_friction is a no-op. Instead this samples a
    per-env scalar in ``scale_range`` and applies it to the
    FrictionDRBamActuator's ``friction_scale``, which multiplies BAM's
    velocity-independent friction budget (Coulomb + Stribeck + load). Restores
    nominal (1.0) first to avoid accumulation. No-op on actuators without a
    friction_scale hook.
    """
    from mjlab_microduck.actuator.friction_dr_bam import FrictionDRBamActuator

    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    else:
        env_ids = env_ids.to(env.device, dtype=torch.int)

    asset: Entity = env.scene[asset_cfg.name]
    lo, hi = scale_range
    for actuator in asset.actuators:
        if isinstance(actuator, FrictionDRBamActuator):
            actuator.reset_friction_scale(env_ids)
            samples = torch.rand(len(env_ids), 1, device=env.device) * (hi - lo) + lo
            actuator.set_friction_scale(env_ids, samples)



############################ POSTURE TASKS: sitstand / ground_pick / standup ############################
# Helpers for the three posture tasks, ported from the full microduck_rl training
# repo (same mjlab 1.3.0 API, same 61D contract, same STAND2 home pose). Some
# docstrings quote design lessons measured there on runs of the same robot; they
# reference that repo's experiments (sit / standup / velstand envs) rather than
# local ones, and the numbers behind SIT_Z / STAND_Z were re-measured here with
# scripts/measure_posture_heights.py before being reused.
#
# Conventions worth keeping in mind when editing:
#   * joint indices are SERVO indices in the canonical 14-joint layout
#     (0-4 left leg, 5-8 neck/head, 9-13 right leg), taken through _servo_*
#     so models with extra passive_* joints keep working;
#   * the *_penalty / *_l1 helpers below already return a NEGATIVE value (or a
#     positive cost, as noted) and are paired with the sign written in the env
#     cfg - flipping both re-enables the crash-style exploit they were added
#     against.
# ==============================================================================================
def _servo_joint_ids(env: "ManagerBasedRlEnv", asset: Entity) -> list:
    """Entity-local indices of the servo (non-``passive_``) joints, cached.

    All joint-index-based reward/event params in this module (``joint_indices``,
    ``target_overrides``, qpos-column math) are written against the canonical
    14-servo layout. On models with extra unactuated joints (named
    ``passive_*``) the entity joint array is wider and interleaved, so raw
    indices would select the wrong joints; index through this list to recover
    the servo-only view. On robot_walk.xml / robot_allcollisions.xml, which
    only have the 14 servos, it is the identity.
    """
    cache = env.__dict__.setdefault("_servo_joint_ids_cache", {})
    key = id(asset)
    ids = cache.get(key)
    if ids is None:
        ids, _ = asset.find_joints(r"^(?!passive_).*")
        cache[key] = ids
    return ids


def _servo_joint_pos(env: "ManagerBasedRlEnv", asset: Entity) -> torch.Tensor:
    return asset.data.joint_pos[:, _servo_joint_ids(env, asset)]


def _servo_joint_vel(env: "ManagerBasedRlEnv", asset: Entity) -> torch.Tensor:
    return asset.data.joint_vel[:, _servo_joint_ids(env, asset)]


def _servo_default_joint_pos(env: "ManagerBasedRlEnv", asset: Entity) -> torch.Tensor:
    return asset.data.default_joint_pos[:, _servo_joint_ids(env, asset)]


def reset_action_history(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
):
    """
    Reset cached action history for environments that are being reset.
    This is critical for action rate and acceleration penalty terms.

    This function should be called in the post_reset callback or at episode termination.

    Args:
        env: The environment
        env_ids: Indices of environments being reset
        asset_cfg: Asset configuration
    """
    if len(env_ids) == 0:
        return

    asset: Entity = env.scene[asset_cfg.name]

    # Reset leg action rate cache
    if hasattr(env, '_prev_leg_actions'):
        # Set to current action (or zero if no action yet)
        if hasattr(env, 'action_manager') and env.action_manager.action is not None:
            leg_joint_indices = list(range(0, 5)) + list(range(9, 14))
            env._prev_leg_actions[env_ids] = env.action_manager.action[env_ids][:, leg_joint_indices]
        else:
            env._prev_leg_actions[env_ids] = 0.0

    # Reset neck action rate cache
    if hasattr(env, '_prev_neck_actions'):
        if hasattr(env, 'action_manager') and env.action_manager.action is not None:
            neck_joint_indices = list(range(5, 9))
            env._prev_neck_actions[env_ids] = env.action_manager.action[env_ids][:, neck_joint_indices]
        else:
            env._prev_neck_actions[env_ids] = 0.0

    # Reset leg action acceleration cache
    if hasattr(env, '_prev_leg_actions_for_acc'):
        if hasattr(env, 'action_manager') and env.action_manager.action is not None:
            leg_joint_indices = list(range(0, 5)) + list(range(9, 14))
            current_action = env.action_manager.action[env_ids][:, leg_joint_indices]
            env._prev_leg_actions_for_acc[env_ids] = current_action
            env._prev_prev_leg_actions_for_acc[env_ids] = current_action
        else:
            env._prev_leg_actions_for_acc[env_ids] = 0.0
            env._prev_prev_leg_actions_for_acc[env_ids] = 0.0

    # Reset neck action acceleration cache
    if hasattr(env, '_prev_neck_actions_for_acc'):
        if hasattr(env, 'action_manager') and env.action_manager.action is not None:
            neck_joint_indices = list(range(5, 9))
            current_action = env.action_manager.action[env_ids][:, neck_joint_indices]
            env._prev_neck_actions_for_acc[env_ids] = current_action
            env._prev_prev_neck_actions_for_acc[env_ids] = current_action
        else:
            env._prev_neck_actions_for_acc[env_ids] = 0.0
            env._prev_prev_neck_actions_for_acc[env_ids] = 0.0

    # Reset joint velocity cache for joint accelerations
    if hasattr(asset.data, '_prev_joint_vel'):
        # Get current joint velocities for reset environments
        joint_vel = asset.data.joint_vel[env_ids, :][:, asset_cfg.joint_ids]
        asset.data._prev_joint_vel[env_ids] = joint_vel

    # Reset contact frequency tracking
    if hasattr(env, '_contact_change_count'):
        env._contact_change_count[env_ids] = 0.0
    if hasattr(env, '_contact_change_timer'):
        env._contact_change_timer[env_ids] = 0.0
    if hasattr(env, '_prev_contacts_for_freq'):
        if "feet_ground_contact" in env.scene.sensors:
            contacts = env.scene.sensors["feet_ground_contact"].data.found[env_ids, :2]
            env._prev_contacts_for_freq[env_ids] = contacts

    # Reset foot force smoothness tracking
    if hasattr(env, '_prev_foot_forces'):
        if "feet_ground_contact" in env.scene.sensors:
            forces = env.scene.sensors["feet_ground_contact"].data.found[env_ids, :2].squeeze(-1)
            env._prev_foot_forces[env_ids] = forces

    # Reset actuator torque rate tracking
    if hasattr(env, '_prev_actuator_forces'):
        env._prev_actuator_forces[env_ids] = asset.data.actuator_force[env_ids].clone()


def neck_action_rate_l2(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    """
    Penalize the rate of change of neck actions (action_t - action_{t-1}).
    Neck joints are indices 5-8 (4 joints total).

    Args:
        env: The environment
        asset_cfg: Asset configuration

    Returns:
        Penalty tensor of shape (num_envs,)
    """
    # Get neck joint indices
    neck_joint_indices = list(range(5, 9))

    # Get current and previous actions for neck joints only
    if not hasattr(env, 'action_manager'):
        return torch.zeros(env.num_envs, device=env.device)

    actions = env.action_manager.action
    if actions.shape[1] < 14:
        return torch.zeros(env.num_envs, device=env.device)

    neck_actions = actions[:, neck_joint_indices]

    if not hasattr(env, '_prev_neck_actions'):
        env._prev_neck_actions = neck_actions.clone()
        return torch.zeros(env.num_envs, device=env.device)

    action_rate = neck_actions - env._prev_neck_actions
    env._prev_neck_actions = neck_actions.clone()

    return torch.sum(torch.square(action_rate), dim=1)


def _fallen_mask(
    env: ManagerBasedRlEnv,
    asset,
    gate_z_below: float,
    gate_tilt_above_deg: float,
) -> torch.Tensor:
    """Per-env float mask: 1.0 where the robot counts as FALLEN — trunk height
    below `gate_z_below` OR tilt beyond `gate_tilt_above_deg`. Used to gate the
    recovery rewards so they only steer while actually fallen and contribute
    exactly zero during clean walking (no walk tax / bounce farming)."""
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    quat = asset.data.root_link_quat_w
    # cos(tilt) = R22 = 1 - 2(qx² + qy²)
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    fallen = (z < gate_z_below) | (cos_tilt < math.cos(math.radians(gate_tilt_above_deg)))
    return fallen.float()


def body_upright_linear(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    gate_z_below: float | None = None,
    gate_tilt_above_deg: float = 40.0,
) -> torch.Tensor:
    """Linear reward for body uprightness — provides gradient at every tilt angle.

    Returns +1 when fully upright, 0 when horizontal (prone/supine), -1 when inverted.
    Unlike flat_orientation (Gaussian), this has non-zero gradient everywhere, so the
    robot always has a signal to rotate toward upright even when starting from prone.

    Computed as the z-component of the body's local Z-axis expressed in world frame,
    which equals R[2,2] = 1 - 2*(qx² + qy²) for quaternion [w, x, y, z].
    """
    asset: Entity = env.scene[asset_cfg.name]
    quat = asset.data.root_link_quat_w  # (N, 4): [w, x, y, z]
    qx = quat[:, 1]
    qy = quat[:, 2]
    reward = 1.0 - 2.0 * (qx * qx + qy * qy)
    if gate_z_below is not None:
        # Recovery-gated variant (velstand): active only while fallen, exactly
        # zero during clean walking so it can't dilute the tracking rewards.
        reward = reward * _fallen_mask(env, asset, gate_z_below, gate_tilt_above_deg)
    return reward


def upright_gaussian_at_height(
    env: ManagerBasedRlEnv,
    std: float,
    height_low: float,
    height_high: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """``body_upright_gaussian`` weighted by smoothstep on trunk z.

    Full Gaussian-upright reward when ``z >= height_high``, zero when
    ``z <= height_low``, smoothstep in between. Use this when the upright
    incentive should only apply at the target standing height — otherwise
    the policy can find a "crouch low and vertical" local optimum that
    collects upright reward without ever rising.
    """
    asset = env.scene[asset_cfg.name]
    quat = asset.data.root_link_quat_w
    qx = quat[:, 1]
    qy = quat[:, 2]
    tilt_sq = 2.0 * (qx * qx + qy * qy)
    upright_g = torch.exp(-tilt_sq / (std * std))
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    t = torch.clamp((z - height_low) / max(height_high - height_low, 1e-6), 0.0, 1.0)
    smooth = t * t * (3.0 - 2.0 * t)
    return upright_g * smooth


def body_ang_vel_at_height(
    env: ManagerBasedRlEnv,
    height_low: float,
    height_high: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    tilt_full_deg: float | None = None,
    tilt_zero_deg: float = 45.0,
) -> torch.Tensor:
    """Trunk ``sum(ω_xy²)`` penalty gated by trunk z (and optionally tilt).

    Height-gated arrival damper: zero below ``height_low`` (ground recovery —
    flips/rolls need large trunk rotation and must stay free), full above
    ``height_high``. Same formula as mjlab's body_angular_velocity_penalty
    (world-frame ω_xy, z-rotation free) but returns the gated POSITIVE cost;
    use a negative weight.

    ``tilt_full_deg`` (optional but STRONGLY recommended): additionally gate
    by tilt — full cost only when tilt ≤ tilt_full_deg, zero when
    ≥ tilt_zero_deg, smoothstep between. LESSON (2026-07 run that broke
    front-recovery): with a height gate alone, the final straighten of a
    bent-over rise (tilt 60°→0 happening INSIDE the z gate) is itself a
    large trunk rotation — taxing it builds a reward wall right before the
    finish, and the policy parks bent-over below the gate instead. With the
    tilt gate, the approach TO vertical is free; only residual wobble
    AROUND vertical (the overshoot→tip→retry oscillation) is damped.
    """
    asset = env.scene[asset_cfg.name]
    ang_vel = asset.data.body_link_ang_vel_w[:, asset_cfg.body_ids, :].squeeze(1)
    cost = torch.sum(torch.square(ang_vel[:, :2]), dim=1)
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    t = torch.clamp((z - height_low) / max(height_high - height_low, 1e-6), 0.0, 1.0)
    gate = t * t * (3.0 - 2.0 * t)
    if tilt_full_deg is not None:
        quat = asset.data.root_link_quat_w
        cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
        tilt_deg = torch.rad2deg(torch.acos(cos_tilt.clamp(-1.0, 1.0)))
        s = torch.clamp(
            (tilt_zero_deg - tilt_deg) / max(tilt_zero_deg - tilt_full_deg, 1e-6),
            0.0,
            1.0,
        )
        gate = gate * (s * s * (3.0 - 2.0 * s))
    return cost * gate


def standing_composite_score(
    env: ManagerBasedRlEnv,
    target_height: float,
    height_std: float,
    upright_std: float,
    pose_std: float,
    joint_indices: list,
    target_overrides: Optional[dict] = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Smooth multiplicative goal-state score (product of three Gaussians).

    Returns ``height_score * upright_score * pose_score``, each ∈ [0, 1].
    Because the factors *multiply*, a deficiency in any one term collapses
    the whole reward — the policy can't claim 80% of this by being perfect
    on 2-of-3. Gradient is non-zero everywhere, so the score works during
    the rise (not just at the goal like a binary bonus would).

    Use to break Nash-equilibrium compromises (e.g., a "lean trunk at the
    right height" basin that satisfies the additive rewards' partial sums).
    """
    asset = env.scene[asset_cfg.name]

    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    height_score = torch.exp(-((z - target_height) / height_std) ** 2)

    quat = asset.data.root_link_quat_w
    qx = quat[:, 1]
    qy = quat[:, 2]
    tilt_sq = 2.0 * (qx * qx + qy * qy)
    upright_score = torch.exp(-tilt_sq / (upright_std * upright_std))

    target = _servo_default_joint_pos(env, asset).clone()
    if target_overrides:
        for idx, val in target_overrides.items():
            target[:, idx] = val
    joint_pos = _servo_joint_pos(env, asset)[:, joint_indices]
    target = target[:, joint_indices]
    pose_err_sq = ((joint_pos - target) ** 2).mean(dim=-1)
    pose_score = torch.exp(-pose_err_sq / (pose_std * pose_std))

    return height_score * upright_score * pose_score


def com_upward_velocity(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    max_height: float = 0.08,
    gate_z_below: float | None = None,
    gate_tilt_above_deg: float = 40.0,
    max_vz: float | None = None,
) -> torch.Tensor:
    """Reward upward CoM velocity to incentivize dynamic standup motion.

    Gated by height: only active while the CoM is below `max_height` (the
    standing target). Once standing, the reward is zero so the robot has no
    incentive to keep squatting to farm upward-velocity reward.

    ``max_vz`` (optional): cap the rewarded velocity. Uncapped, the reward is
    proportional to vz, which pays MORE per step for an explosive launch —
    a violent-rise incentive. With a cap, any rise ≥ max_vz earns the same,
    so the gentlest rise that reaches the cap is optimal (the |a_z| penalty
    then picks the smooth one). The bootstrap property is preserved: any
    upward motion still pays immediately.
    """
    asset: Entity = env.scene[asset_cfg.name]
    # nan_to_num: MuJoCo can produce NaN on contact instability; treat as z=0
    com_z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    vz = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, 2], nan=0.0)
    below_target = (com_z < max_height).float()
    reward = torch.clamp(vz, min=0.0, max=max_vz) * below_target
    if gate_z_below is not None:
        # Recovery-gated (velstand): without the gate this pays for dip-and-rise
        # during gait whenever the trunk crosses max_height → bounce incentive.
        reward = reward * _fallen_mask(env, asset, gate_z_below, gate_tilt_above_deg)
    return reward


def _sustained(env: ManagerBasedRlEnv, mask: torch.Tensor, hold_s: float, key: str) -> torch.Tensor:
    """True once ``mask`` has been held for ``hold_s`` of DECAYING time.

    A leaky accumulator (+dt inside, -2*dt outside) rather than a hard reset, so
    a one-frame dip of a wobbling stand does not throw the credit away — the
    production run-3 lesson says a real stand oscillates 0.084-0.096 m — while a
    state that only passes THROUGH the gate never banks it. This is what keeps the
    standup bounty from being farmed by the ballistic half-second the fallen spawn
    gets for free: measured (/tmp/gate_dwell_probe.py) the no-policy pass through
    the START gate lasts 0.09 s on average, and a finished stand holds it.

    ``hold_s <= 0`` returns the raw mask, so callers that do not ask for a dwell
    allocate no state and behave exactly as before.
    """
    if hold_s <= 0.0:
        return mask
    attr = f"_sustained_{key}_s"
    acc = getattr(env, attr, None)
    if acc is None or acc.shape[0] != env.num_envs:
        acc = torch.zeros(env.num_envs, device=env.device)
    acc = torch.where(mask, acc + env.step_dt, (acc - 2.0 * env.step_dt).clamp(min=0.0))
    acc[env.episode_length_buf <= 1] = 0.0
    setattr(env, attr, acc)
    return acc >= hold_s


def fallen_state_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    gate_tilt_above_deg: float = 40.0,
    release_tilt_below_deg: float | None = None,
    release_z_above: float | None = None,
    release_vz_abs_max: float = 0.0,
    release_hold_s: float = 0.0,
) -> torch.Tensor:
    """1.0 while FALLEN (weight it negative): a flat per-step tax on staying
    down. Ported from the production velstand recipe (runs 1-7 lesson #3).

    Without it, lying still costs ~0 per step while a recovery attempt pays the
    action-rate / torque regularisers, so "wait for the episode to time out"
    beats "try" for every state the policy has not yet mastered. (Penalties on
    bad states are safe; it is POSITIVE rewards gated on bad states that get
    farmed -- see the sitting / lying / head-tripod farms in the production
    comments.)

    With ``release_*`` set the tax has HYSTERESIS: a fall arms it and it keeps
    charging until the robot is genuinely up (tilt < release_tilt AND
    z > release_z), not merely back under the arming gate. Without that, a
    crouch just below the 40 deg gate is a zero-cost rest state and recoveries
    learn to park there instead of finishing the stand. Arms only on a genuine
    fall, so gait-cycle tilt wobble is never taxed.

    ``release_vz_abs_max`` / ``release_hold_s`` harden the release for envs that
    FLY through the release state; see ``recovery_success``, where the same two
    values describe the same decision and must agree with this one.
    """
    asset: Entity = env.scene[asset_cfg.name]
    fallen = _fallen_mask(env, asset, 0.0, gate_tilt_above_deg).bool()
    if release_tilt_below_deg is None:
        return fallen.float()
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    quat = asset.data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    up = cos_tilt > math.cos(math.radians(release_tilt_below_deg))
    if release_z_above is not None:
        up &= z > release_z_above
    if release_vz_abs_max > 0.0:
        vz = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, 2], nan=0.0)
        up &= vz.abs() < release_vz_abs_max
    up = _sustained(env, up, release_hold_s, "fallen_tax_release")
    if not hasattr(env, "_fallen_tax_armed"):
        env._fallen_tax_armed = torch.zeros(
            env.num_envs, dtype=torch.bool, device=env.device
        )
    fresh = env.episode_length_buf <= 1
    env._fallen_tax_armed[fresh] = False
    env._fallen_tax_armed |= fallen
    env._fallen_tax_armed &= ~up
    return env._fallen_tax_armed.float()


def recovery_success(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    fallen_tilt_deg: float = 40.0,
    min_fallen_s: float = 0.5,
    up_tilt_deg: float = 25.0,
    up_z: float = 0.09,
    up_vz_abs_max: float = 0.0,
    up_hold_s: float = 0.0,
) -> torch.Tensor:
    """One-shot bounty on a COMPLETED recovery: fires on the frame where an env
    that has been fallen (tilt > ``fallen_tilt_deg`` for at least
    ``min_fallen_s``) becomes genuinely upright (tilt < ``up_tilt_deg`` AND
    trunk z > ``up_z``). Hysteresis: it re-arms only by falling again, so
    oscillating around the gate pays nothing.

    Ported from the production velstand recipe. This is the strong endpoint
    signal the dense gated recovery terms lack: with destination Gaussians only,
    a prone episode's arrival is both small per step and far outside the gamma
    horizon, so the policy stalls in a low-crouch "do nothing" basin. Note the
    standup env spawns already fallen, so ``min_fallen_s`` arms the bounty within
    the first few steps of every prone episode -- no walking phase to protect.
    ``up_z`` must sit INSIDE the policy's real standing envelope (production
    run-3 lesson: demanding 0.105 when a wobbling stand measures 0.084-0.096
    meant the bounty never fired and recoveries stopped short).

    ``up_vz_abs_max`` / ``up_hold_s`` exist because the standup env's fallen
    spawn is BORN MOVING: the tucked legs plus the pitch rate throw the duck into
    a half-somersault that passes through every tilt/height gate on the way up
    and lands flat again. Measured with no policy at all, 23 of 64 envs entered
    the START gate and the dwell averaged 0.09 s (/tmp/gate_dwell_probe.py) -- an
    episode that pays a +30 bounty for a ballistic flight is worse than one that
    pays nothing, because it teaches the flip that production spent 7000
    iterations failing to find. Requiring the state to be SUSTAINED and not
    vertical-moving turns the bounty back into a statement about standing.
    """
    asset: Entity = env.scene[asset_cfg.name]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    quat = asset.data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    fallen = cos_tilt < math.cos(math.radians(fallen_tilt_deg))
    up = (cos_tilt > math.cos(math.radians(up_tilt_deg))) & (z > up_z)
    if up_vz_abs_max > 0.0:
        vz = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, 2], nan=0.0)
        up &= vz.abs() < up_vz_abs_max
    up = _sustained(env, up, up_hold_s, "recovery_success_up")
    if not hasattr(env, "_recovery_fallen_s"):
        env._recovery_fallen_s = torch.zeros(env.num_envs, device=env.device)
        env._recovery_armed = torch.zeros(
            env.num_envs, dtype=torch.bool, device=env.device
        )
    fresh = env.episode_length_buf <= 1
    env._recovery_fallen_s[fresh] = 0.0
    env._recovery_armed[fresh] = False
    env._recovery_fallen_s = torch.where(
        fallen,
        env._recovery_fallen_s + env.step_dt,
        torch.zeros_like(env._recovery_fallen_s),
    )
    env._recovery_armed |= env._recovery_fallen_s >= min_fallen_s
    fired = env._recovery_armed & up
    env._recovery_armed &= ~fired
    return fired.float()


def robot_state_is_nan(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    sensor_names: tuple[str, ...] = (),
) -> torch.Tensor:
    """Terminate environments where MuJoCo produced NaN joint positions.

    MuJoCo's contact solver can overflow to NaN under extreme penetration or
    impulse (e.g. robot landing at high velocity). A NaN simulation state
    propagates into observations, corrupting the policy network weights.

    Terminating immediately resets the environment before the cascade spreads:
    - The observation returned to the runner is from the valid reset state.
    - NaN rewards are avoided on subsequent steps.

    Note: the reward at THIS terminal step may still be NaN from the simulation;
    mjlab computes rewards before resetting (see manager_based_rl_env.py step()).
    Our custom reward functions guard against NaN internally with nan_to_num,
    but standard mjlab rewards can still be NaN here. One NaN reward is
    tolerable because done=True prevents it propagating backward through GAE.

    Covers the WHOLE physical state, not just joint_pos: a diverging contact
    usually blows up the base FREE JOINT (position / orientation / velocity)
    before the actuated joints do. Those quantities feed critic observation
    terms (base_lin_vel, base_ang_vel, projected_gravity); if they are not
    watched the env is never reset and the NaN reaches the observation, where
    rsl_rl's check_nan aborts the whole run. Non-finitude is tested (NaN AND
    inf, since inf turns into NaN downstream in the projected-gravity
    normalisation).
    """
    asset: Entity = env.scene[asset_cfg.name]
    d = asset.data
    bad = ~torch.isfinite(d.joint_pos).all(dim=1)
    bad |= ~torch.isfinite(d.joint_vel).all(dim=1)
    bad |= ~torch.isfinite(d.root_link_pos_w).all(dim=1)
    bad |= ~torch.isfinite(d.root_link_quat_w).all(dim=1)
    bad |= ~torch.isfinite(d.root_link_lin_vel_w).all(dim=1)
    bad |= ~torch.isfinite(d.root_link_ang_vel_w).all(dim=1)

    # Contact FORCES can blow up a step before qpos/qvel do: MuJoCo resolves a
    # degenerate contact into an inf/NaN impulse while the integrated state is
    # still finite. That force feeds the critic-only `foot_contact_forces` obs
    # (sign(F)*log1p(|F|)), which the state checks above do NOT cover — so the
    # env was not reset and the NaN reached the runner's check_nan, killing the
    # whole run (crash 2026-08-21, Velocity2-Rough-Backlash with hfield slopes).
    for name in sensor_names:
        if name not in env.scene.sensors:
            continue
        force = getattr(env.scene.sensors[name].data, "force", None)
        if force is not None:
            bad |= ~torch.isfinite(force).flatten(start_dim=1).all(dim=1)
    return bad


def root_height_below_terrain_minimum(
    env: ManagerBasedRlEnv,
    minimum_height: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """``mjlab.envs.mdp.root_height_below_minimum`` with the terrain patch added.

    The stock term compares the trunk's ABSOLUTE world z against the threshold.
    That is exact on a flat plane, where every ``terrain.env_origins`` z is 0, but
    it silently mis-arms on generated terrain: the rough grid puts patches between
    about -1.5 cm and +1.5 cm tall (and heightfield slopes higher still), so the
    same 0.10 m gate would fire immediately in a low patch and never in a high one
    -- a fallen duck in the easy column would keep its episode, and one that stood
    up correctly in the hard column would be terminated for being down.

    Every height-based reward in this repository already measures the trunk against
    ``terrain.env_origins``; this makes the termination measure it the same way, so
    a flat-terrain run is bit-identical and a rough run gets the same gate in every
    column.
    """
    asset: Entity = env.scene[asset_cfg.name]
    z = asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
    return torch.nan_to_num(z, nan=0.0) < minimum_height


def feet_flat_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _FEET_SITE_CFG,
    sensor_name: str | None = None,
) -> torch.Tensor:
    """Penalize foot sites not being parallel to the ground.

    The foot site frame has Z+ pointing up when flat. We project a unit gravity
    vector (pointing down) into each foot site's local frame. When flat, gravity
    maps to [0,0,-1] in site frame (xy=0, penalty=0). Any tilt rotates Z away
    from world-up, giving nonzero xy components.

    Max value ≈ 2.0 per foot (foot fully sideways), total ≈ 4.0.

    When ``sensor_name`` is given, each foot's penalty is GATED by that foot's
    own ground contact: the airborne (swing) foot is free to tilt, only the
    stance foot is asked to stay flat. Without the gate the penalty fights the
    foot lift a stride needs. Assumes the site order (left, right) matches the
    sensor slot order — both left-first in this model.

    Bug note: must normalize gravity PER ENV with dim=-1. Using torch.norm()
    without dim computes a scalar over all envs × 3 dims, making the vector
    ~1/sqrt(num_envs) in magnitude → penalty ~num_envs times too small.
    """
    from mjlab.utils.lab_api.math import quat_apply_inverse
    import torch.nn.functional as F

    asset: Entity = env.scene[asset_cfg.name]
    gravity_w_n = F.normalize(asset.data.gravity_vec_w, dim=-1)  # (B, 3), unit vector per env

    foot_quats = asset.data.site_quat_w[:, asset_cfg.site_ids, :]  # (B, N_feet, 4)
    per_foot = torch.zeros(env.num_envs, foot_quats.shape[1], device=env.device)
    for i in range(foot_quats.shape[1]):
        proj = quat_apply_inverse(foot_quats[:, i, :], gravity_w_n)  # (B, 3)
        per_foot[:, i] = torch.sum(torch.square(proj[:, :2]), dim=1)  # xy² only

    if sensor_name is not None:
        from mjlab.sensor import ContactSensor
        sensor: ContactSensor = env.scene[sensor_name]
        contact_time = sensor.data.current_contact_time  # (B, N_feet)
        assert contact_time is not None
        per_foot = per_foot * (contact_time > 0.0).float()

    return per_foot.sum(dim=1)


def joint_torques_l2(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
    """
    Penalize actuator forces (torques) to encourage energy-efficient motion.

    Args:
        env: The environment
        asset_cfg: Asset configuration

    Returns:
        Penalty tensor of shape (num_envs,) - sum of squared actuator forces
    """
    asset: Entity = env.scene[asset_cfg.name]

    # Get actuator forces (scalar actuation in actuation space)
    actuator_forces = asset.data.actuator_force

    # Return L2 squared norm
    return torch.sum(torch.square(actuator_forces), dim=1)


def joint_torque_rate_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize rate of change in actuator torques (proxy for gearbox shock).

    Sudden torque spikes occur when the robot impacts the ground and actuators
    resist the impulse. Penalising this rate encourages soft landings and smooth
    force transitions that protect gearboxes.

    Returns the sum of squared torque differences from the previous step.
    """
    asset: Entity = env.scene[asset_cfg.name]
    current = asset.data.actuator_force  # (num_envs, num_actuators)

    if not hasattr(env, '_prev_actuator_forces'):
        env._prev_actuator_forces = current.clone()
        return torch.zeros(env.num_envs, device=env.device)

    rate = current - env._prev_actuator_forces
    env._prev_actuator_forces = current.clone()
    return torch.sum(torch.square(rate), dim=1)


def feet_grounded_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str,
) -> torch.Tensor:
    """Positive reward for feet contacting the ground (0, +0.5, or +1.0).

    Uses the contact sensor's `found` field. For the feet_ground_contact sensor
    which has 2 primary foot geoms, `found` has shape (num_envs, 2) with per-foot
    binary contact. We sum and normalize to [0, 1].
    """
    if sensor_name not in env.scene.sensors:
        return torch.zeros(env.num_envs, device=env.device)
    sensor = env.scene.sensors[sensor_name]
    found = sensor.data.found  # (num_envs, num_feet) or (num_envs, 1)
    if found.dim() > 1:
        found = found.sum(dim=-1)  # collapse foot dimension
    return torch.clamp(found, 0.0, 2.0) / 2.0


def body_impact_cost(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    threshold: float = 1.0,
) -> torch.Tensor:
    """Penalize terrain contact forces above a threshold on protected body parts.

    Used to discourage slamming the trunk shell or head into the ground during
    falls. The sensor should cover the relevant body or subtree with
    reduce='netforce'. Forces below threshold are free; above that the penalty
    grows linearly.

    Args:
        sensor_name: Name of a ContactSensorCfg with fields=("force",),
            reduce="netforce".
        threshold: Contact force (N) below which no penalty is applied.

    Returns:
        Penalty tensor (num_envs,) — N above threshold per step.
    """
    if sensor_name not in env.scene.sensors:
        return torch.zeros(env.num_envs, device=env.device)

    sensor = env.scene.sensors[sensor_name]
    forces = sensor.data.force  # (num_envs, N_bodies, 3)
    total_force = forces.sum(dim=1)  # sum over bodies in the subtree
    force_mag = torch.norm(total_force, dim=1)
    return torch.clamp(force_mag - threshold, min=0.0)


def pose_target_match(
    env: ManagerBasedRlEnv,
    target_overrides: Optional[dict] = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    std: float = 0.3,
    joint_indices: Optional[list] = None,
) -> torch.Tensor:
    """Gaussian pose-match against a single fixed target.

    target = ``default_joint_pos`` with the per-index overrides applied. No
    waypoints, no episode-progress interpolation — the same target is rewarded
    from t=0 to the end of the episode.
    """
    asset = env.scene[asset_cfg.name]
    target = _servo_default_joint_pos(env, asset).clone()
    if target_overrides:
        for idx, val in target_overrides.items():
            target[:, idx] = val
    joint_pos = _servo_joint_pos(env, asset)
    if joint_indices is not None:
        joint_pos = joint_pos[:, joint_indices]
        target = target[:, joint_indices]
    return torch.exp(-((joint_pos - target) / std) ** 2).mean(dim=-1)


def pose_l1_penalty(
    env: ManagerBasedRlEnv,
    target_overrides: Optional[dict] = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    joint_indices: Optional[list] = None,
) -> torch.Tensor:
    """L1 companion to ``pose_target_match`` (constant gradient toward target)."""
    asset = env.scene[asset_cfg.name]
    target = _servo_default_joint_pos(env, asset).clone()
    if target_overrides:
        for idx, val in target_overrides.items():
            target[:, idx] = val
    joint_pos = _servo_joint_pos(env, asset)
    if joint_indices is not None:
        joint_pos = joint_pos[:, joint_indices]
        target = target[:, joint_indices]
    return -torch.abs(joint_pos - target).mean(dim=-1)


def height_target_gaussian(
    env: ManagerBasedRlEnv,
    target_height: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    std: float = 0.02,
) -> torch.Tensor:
    """Gaussian on trunk z against a single fixed target."""
    asset = env.scene[asset_cfg.name]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    return torch.exp(-((z - target_height) / std) ** 2)


def height_l1_penalty(
    env: ManagerBasedRlEnv,
    target_height: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """L1 companion to ``height_target_gaussian``."""
    asset = env.scene[asset_cfg.name]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    return -torch.abs(z - target_height)


def trunk_vertical_accel_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalty proportional to ``|a_z|`` of the trunk (finite-diff of v_z).

    Captures hard impacts (large deceleration spike on landing) AND incentivises
    a smooth quasi-static descent (constant velocity → a_z ≈ 0). At rest a_z is
    zero so the seated robot pays no cost.

    State is kept on the env in ``_prev_trunk_vz``; at episode reset the
    accel is zeroed to avoid a transient from the previous episode's final
    state leaking into the new one.
    """
    asset = env.scene[asset_cfg.name]
    vz = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, 2], nan=0.0)
    prev = getattr(env, "_prev_trunk_vz", None)
    if prev is None or prev.shape[0] != vz.shape[0]:
        prev = vz.detach().clone()
    a_z = (vz - prev) / env.step_dt
    # Zero out a_z at reset steps to suppress the cross-episode transient.
    if hasattr(env, "episode_length_buf"):
        reset_mask = env.episode_length_buf <= 1
        a_z = torch.where(reset_mask, torch.zeros_like(a_z), a_z)
    env._prev_trunk_vz = vz.detach().clone()
    return -torch.abs(a_z)


def trunk_downward_velocity_penalty(
    env: ManagerBasedRlEnv,
    max_down_vel: float = 0.05,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalty on downward trunk velocity beyond ``max_down_vel``.

    Caps descent SPEED, which ``trunk_vertical_accel_penalty`` alone cannot:
    a fast constant-velocity drop has a_z ≈ 0 the whole way down and pays only
    one impact spike at the bottom — cheap relative to arriving at the target
    pose sooner. This term makes every step of a too-fast descent cost reward,
    so the gentlest descent that stays under the cap is optimal. Zero at rest
    and for any motion slower than the cap (including all upward motion).
    """
    asset = env.scene[asset_cfg.name]
    vz = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, 2], nan=0.0)
    return -torch.clamp(-vz - max_down_vel, min=0.0)


def upright_while_tall(
    env: ManagerBasedRlEnv,
    height_low: float,
    height_high: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Linear upright reward weighted by a smoothstep on trunk z.

    Returns ``body_upright_linear * smoothstep((z - low)/(high - low))`` so the
    upright incentive is full while the robot is still standing tall, and
    fades to zero once it has committed to the lower sit configuration (where
    butt-on-ground orientation is fine). Prevents the policy from learning to
    tip backward while still high (which would otherwise farm the descent
    reward via a controlled fall).
    """
    asset = env.scene[asset_cfg.name]
    quat = asset.data.root_link_quat_w
    qx = quat[:, 1]
    qy = quat[:, 2]
    upright = 1.0 - 2.0 * (qx * qx + qy * qy)
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    t = torch.clamp((z - height_low) / max(height_high - height_low, 1e-6), 0.0, 1.0)
    smooth = t * t * (3.0 - 2.0 * t)
    return upright * smooth


def phase_pose_blend(
    phase: torch.Tensor,
    descent_end: float,
    hold_end: float,
    rise_end: float,
) -> torch.Tensor:
    """Blend 0..1 along the phase [0,1) — 0 = STAND pose, 1 = DOWN pose.

    [0, descent_end)       : 0 -> 1  (going down)
    [descent_end, hold_end): 1       (low / peck hold)
    [hold_end, rise_end)   : 1 -> 0  (coming back up)
    [rise_end, 1.0)        : 0       (upright / rest)
    """
    b = torch.zeros_like(phase)
    descend = phase < descent_end
    b = torch.where(descend, phase / descent_end, b)
    low = (phase >= descent_end) & (phase < hold_end)
    b = torch.where(low, torch.ones_like(phase), b)
    rise = (phase >= hold_end) & (phase < rise_end)
    b = torch.where(rise, 1.0 - (phase - hold_end) / (rise_end - hold_end), b)
    return b


def phase_rise_gate(
    phase: torch.Tensor, hold_end: float, rise_end: float
) -> torch.Tensor:
    """Rising gate for the RETURN leg: 0 before hold_end, 0->1 over
    [hold_end, rise_end), 1 afterwards (upright rest)."""
    g = torch.zeros_like(phase)
    rising = (phase >= hold_end) & (phase < rise_end)
    g = torch.where(rising, (phase - hold_end) / (rise_end - hold_end), g)
    g = torch.where(phase >= rise_end, torch.ones_like(phase), g)
    return g


def _gp_phase(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)
    return (torch.atan2(cmd[:, 1], cmd[:, 0]) / (2 * torch.pi)) % 1.0


def mouth_ground_proximity_phased(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", site_names=["mouth_tip"]),
    std: float = 0.10,
    target_height: float = 0.0,
    command_name: str = "twist",
    descent_end: float = 0.25,
    hold_end: float = 0.35,
    rise_end: float = 0.60,
) -> torch.Tensor:
    """Production floor-reach objective, gated by descent and the low hold.

    The Gaussian is centred on the terrain-relative target (normally z=0), so
    lowering the bill always improves the score until the separate head-impact
    penalty makes contact too expensive.
    """
    asset = env.scene[asset_cfg.name]
    mouth_z = torch.nan_to_num(
        asset.data.site_pos_w[:, asset_cfg.site_ids[0], 2]
        - env.scene.terrain.env_origins[:, 2],
        nan=0.0,
    )
    proximity = torch.exp(-((mouth_z - target_height) / std) ** 2)
    gate = phase_pose_blend(_gp_phase(env, command_name), descent_end, hold_end, rise_end)
    return gate * proximity


def mouth_perpendicular_phased(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", site_names=["mouth_tip"]),
    command_name: str = "twist",
    descent_end: float = 0.25,
    hold_end: float = 0.35,
    rise_end: float = 0.60,
) -> torch.Tensor:
    """mouth_perpendicular_to_ground gated by the segmented down-gate."""
    asset = env.scene[asset_cfg.name]
    q = asset.data.site_quat_w[:, asset_cfg.site_ids[0], :]
    w, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    x_axis_z = 2.0 * (qx * qz - w * qy)
    alignment = -x_axis_z  # 1 = bouche pointe droit vers le bas
    gate = phase_pose_blend(_gp_phase(env, command_name), descent_end, hold_end, rise_end)
    return gate * alignment


def ground_pick_return_pose_phased(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    std: float = 0.3,
    command_name: str = "twist",
    joint_indices: Optional[list] = None,
    hold_end: float = 0.35,
    rise_end: float = 0.60,
) -> torch.Tensor:
    """ground_pick_return_pose gated by the segmented up-gate (rise + rest)."""
    asset = env.scene[asset_cfg.name]
    joint_pos = _servo_joint_pos(env, asset)
    default_pos = _servo_default_joint_pos(env, asset)
    if joint_indices is not None:
        joint_pos = joint_pos[:, joint_indices]
        default_pos = default_pos[:, joint_indices]
    pose_reward = torch.exp(-((joint_pos - default_pos) / std) ** 2).mean(dim=-1)
    gate = phase_rise_gate(_gp_phase(env, command_name), hold_end, rise_end)
    return gate * pose_reward


def ground_pick_return_upright_phased(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    std: float = 0.4,
    command_name: str = "twist",
    hold_end: float = 0.35,
    rise_end: float = 0.60,
) -> torch.Tensor:
    """ground_pick_return_upright gated by the segmented up-gate."""
    asset: Entity = env.scene[asset_cfg.name]
    quat = asset.data.root_link_quat_w
    tilt_sq = 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    upright = torch.exp(-tilt_sq / (std * std))
    gate = phase_rise_gate(_gp_phase(env, command_name), hold_end, rise_end)
    return gate * upright


def neck_vel_descent_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    command_name: str = "twist",
    joint_indices: Optional[list] = None,
    hold_end: float = 0.35,
) -> torch.Tensor:
    """Penalise neck/head speed during descent and the low hold.

    Cost = mean(joint_vel^2) over the selected joints. The gate closes at
    ``hold_end`` so the return stroke is not restrained. Returns a POSITIVE cost;
    use a negative weight.
    """
    asset = env.scene[asset_cfg.name]
    vel = _servo_joint_vel(env, asset)
    if joint_indices is not None:
        vel = vel[:, joint_indices]
    cost = (vel ** 2).mean(dim=-1)
    phase = _gp_phase(env, command_name)
    gate = (phase < hold_end).to(vel.dtype)
    return gate * cost


def push_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    event_name: str,
    push_stages: list[dict],
) -> torch.Tensor:
    """Update push velocity range based on training progress.

    Starts with no/small pushes to learn clean walking, then gradually increases
    to build robustness without disrupting early learning.

    Args:
        env: The RL environment
        env_ids: Environment IDs (unused, but required by curriculum interface)
        event_name: Name of the push event term (e.g., "push_robot")
        push_stages: List of dicts with 'step' and 'velocity_range' keys
            Example: [
                {"step": 0, "velocity_range": {"x": (0.0, 0.0), "y": (0.0, 0.0)}},
                {"step": 250, "velocity_range": {"x": (-0.15, 0.15), "y": (-0.15, 0.15)}},
                {"step": 500, "velocity_range": {"x": (-0.3, 0.3), "y": (-0.3, 0.3)}},
            ]

    Returns:
        Current max push magnitude as a tensor
    """
    del env_ids  # Unused

    # NOTE: must update the live EventManager term_cfg, not env.cfg.events —
    # EventManager.__init__ does deepcopy(cfg), so mutating env.cfg.events is a no-op.
    event_cfg = env.event_manager.get_term_cfg(event_name)

    # Update velocity_range based on current step
    current_range = push_stages[0]["velocity_range"]  # Default to first stage

    for stage in push_stages:
        if env.common_step_counter > stage["step"]:
            current_range = stage["velocity_range"]

    # Update the event configuration's velocity_range parameter
    event_cfg.params["velocity_range"] = current_range

    # Return max magnitude for logging
    max_push = max(abs(current_range["x"][0]), abs(current_range["x"][1]))
    return torch.tensor([max_push])


def _apply_body_log_roll(quat: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Rotate a batch of quaternions by ``theta`` about the body's LONG axis.

    The long axis is body z (the spine: trunk z points up when standing →
    horizontal when lying), which is what turns a flat supine / prone pose into
    an on-the-side one. NOT body x — with the robot on its back body x points
    skyward, so an x-roll would only spin the robot in place like the yaw noise
    already does. Body-frame rotation → right-multiply: q ⊗ [ct, 0, 0, st].
    """
    ct = torch.cos(theta * 0.5)
    st = torch.sin(theta * 0.5)
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    return torch.stack(
        [w * ct - z * st, x * ct + y * st, y * ct - x * st, w * st + z * ct], dim=1
    )


def _lie_quat(cy: torch.Tensor, sy: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    """wxyz quaternion of ``qz(yaw) ⊗ qy(phi)`` for half-angle pairs (cy, sy).

    ``phi`` is the pitch away from vertical: +90 deg is belly-down, -90 deg is on
    the back, and the magnitude of phi IS the trunk tilt (the angle the
    upright-progress potential has to close), which is what makes it a usable
    difficulty knob -- see ``_sampled_lie_angle``.
    """
    c, sn = torch.cos(phi * 0.5), torch.sin(phi * 0.5)
    return torch.stack([cy * c, -sy * sn, cy * sn, sy * c], dim=1)


def _sampled_lie_angle(
    num: int, device, tilt_min: float, tilt_max: float = np.pi / 2
) -> torch.Tensor:
    """Pitch magnitude (rad) of a lying spawn, uniform in [tilt_min, tilt_max].

    With no band requested (the defaults: tilt_min 0, tilt_max 90 deg) this is
    exactly 90 deg, i.e. the historical flat-prone / flat-supine spawn.

    THE TILT-AXIS CURRICULUM. ``face_*_roll_max`` above rolls the spawn about
    the body's long axis, which by construction leaves the tilt untouched (it
    changes WHICH SIDE is down, so the push-off geometry varies but the distance
    to upright does not). This one moves the climb length itself, at BOTH ends:
    ``tilt_min`` shortens the climb so the last mile is trainable before the
    flat-prone version is ever solved, and ``tilt_max`` is the difficulty ceiling
    that can be raised later once the short climbs actually pay off. Keep the
    floor of the band above the "genuinely fallen" gate, or the easy spawns stop
    being recoveries at all.
    """
    tilt_max = min(max(tilt_max, 0.0), np.pi / 2)
    tilt_min = min(max(tilt_min, 0.0), tilt_max)
    if tilt_min <= 0.0 and tilt_max >= np.pi / 2:
        return torch.full((num,), np.pi / 2, device=device)
    return tilt_min + (tilt_max - tilt_min) * torch.rand(num, device=device)


def set_random_ground_state(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    face_down_prob: float = 0.4,
    face_up_prob: float = 0.4,
    sitting_prob: float = 0.2,
    standing_prob: float = 0.0,
    prone_z_min: float = 0.20,
    prone_z_max: float = 0.25,
    sitting_z_min: float = 0.07,
    sitting_z_max: float = 0.09,
    standing_z_min: float = 0.11,
    standing_z_max: float = 0.12,
    sitting_joint_overrides: Optional[dict] = None,
    sitting_joint_noise_std: float = 0.0,
    sitting_tilt_max: float = 0.0,
    face_up_roll_max: float = 0.0,
    face_down_roll_max: float = 0.0,
    face_up_tilt_min: float = 0.0,
    face_down_tilt_min: float = 0.0,
    face_up_tilt_max: float = np.pi / 2,
    face_down_tilt_max: float = np.pi / 2,
    fallen_joint_overrides: Optional[dict] = None,
    fallen_tuck_factor_range: tuple = (0.3, 1.0),
    fallen_joint_noise_std: float = 0.0,
    fallen_omega_range: tuple = (0.0, 0.0),
    face_up_omega_range: tuple = (0.0, 0.0),
):
    """Reset to a random ground state: face-down, face-up, sitting, or standing.

    Broader than ``set_random_prone_orientation`` — used by the stand-up env so
    the policy learns to recover from any plausible pose, including the sitting
    keyframe (rest state of the sit policy) and an already-standing pose (so it
    also learns to *hold* a stand, not only to rise).

    Modes (probabilities are normalized; they need not sum to 1.0):
      - face-down (belly to floor): pitch uniform in
        [``face_down_tilt_min``, ``face_down_tilt_max``] (default: exactly 90 deg),
        random yaw, z in [prone_z_min, prone_z_max].
        With ``face_down_roll_max`` the pose is additionally rolled off-axis by
        uniform ±max, so a fraction of the spawns start near-on-side instead of
        perfectly flat on the belly (reverse curriculum, see below).
      - face-up   (back to floor):  the same band, negated
        ([-``face_up_tilt_max``, -``face_up_tilt_min``]), random yaw, same z band.
        Same partial-roll treatment via ``face_up_roll_max``.
      - sitting:                    upright (±``sitting_tilt_max``), random yaw, z low,
                                    joints set to ``sitting_joint_overrides``.
      - standing:                   upright (±``sitting_tilt_max``), random yaw, z in
                                    [standing_z_min, standing_z_max], joints left at
                                    HOME (whatever ``reset_robot_joints`` set).

    Args:
        sitting_joint_overrides: ``{qpos_joint_index: angle_rad}`` to write into
            ``qpos[7+idx]`` for envs sampled into the sitting bucket. ``None``
            keeps joints at whatever ``reset_robot_joints`` already set.
        fallen_joint_overrides: ``{qpos_joint_index: angle_rad}`` to lerp BOTH
            down buckets (face-down and face-up) towards, from whatever
            ``reset_robot_joints`` left in the joints (HOME), scaled per env by
            ``fallen_tuck_factor_range`` and jittered by
            ``fallen_joint_noise_std``. ``None`` keeps joints at HOME. Measured
            (2026-11, ``/tmp/feasible_band_probe.py``): with straight legs the
            duck has NO stable posture between upright and flat — a 15 deg belly
            spawn collapses to 82.9 deg within 2 s — and no held or searched
            joint target gets the trunk under 58 deg tilt. A flat-prone start
            with folded legs is a different physical problem (see
            ``fallen_omega_range``). The depth is lerped rather than forced so
            the spawn covers both partial and full production tucks; after the
            neck-range update a full-depth tuck was re-measured without the old
            reset catapult.
        ``fallen_tuck_factor_range`` / ``fallen_joint_noise_std``: per-env lerp factor
            and joint jitter for the down buckets; the production roulade's own
            mid-roll birth uses (0.3, 1.0) and 0.08.
        fallen_omega_range / face_up_omega_range: body-frame pitch rate
            (``qvel[root, 4]`` - free-joint columns 3:6 are the body angular
            velocity, so index 4 is the y axis, + = nose down) sampled uniformly
            for the two down buckets. Zero means the passive "placed on the
            floor" start; positive means the duck arrives ROLLING, which is the
            only fallen start this actuator authority can get out of: an
            open-loop search over joint targets crossed the recovery gate (tilt
            < 40 deg AND z > 0.070 m) in 1003 of 57 600 sampled states from a
            tucked 90 deg spawn entering at 2 rad/s, and in 0 of them from the
            same spawn at 0 rad/s (``/tmp/elan_probe.py``). A trip while walking
            has this momentum; a duck set down on its belly does not, and is out
            of scope.
    """
    if env_ids is None or len(env_ids) == 0:
        return
    env_ids = env_ids.to(env.device, dtype=torch.int)
    num = len(env_ids)

    total = face_down_prob + face_up_prob + sitting_prob + standing_prob
    p_fd  = face_down_prob / total
    p_fu  = (face_down_prob + face_up_prob) / total
    p_sit = (face_down_prob + face_up_prob + sitting_prob) / total

    yaw = torch.rand(num, device=env.device) * 2 * np.pi - np.pi
    cy = torch.cos(yaw * 0.5)
    sy = torch.sin(yaw * 0.5)
    # qz(yaw) ⊗ qy(phi): phi = +90 deg is belly-down, -90 deg is on the back.
    # ``_sampled_lie_angle`` turns phi into a band when asked.
    face_down = _lie_quat(
        cy, sy,
        _sampled_lie_angle(num, env.device, face_down_tilt_min, face_down_tilt_max),
    )
    face_up = _lie_quat(
        cy, sy,
        -_sampled_lie_angle(num, env.device, face_up_tilt_min, face_up_tilt_max),
    )
    # Upright sitting: yaw-only by default, with optional ±sitting_tilt_max
    # pitch/roll noise so the policy doesn't overfit to perfectly-upright starts.
    if sitting_tilt_max > 0.0:
        pitch = (torch.rand(num, device=env.device) * 2 - 1) * sitting_tilt_max
        roll  = (torch.rand(num, device=env.device) * 2 - 1) * sitting_tilt_max
        cp = torch.cos(pitch * 0.5); sp = torch.sin(pitch * 0.5)
        cr = torch.cos(roll  * 0.5); sr = torch.sin(roll  * 0.5)
        # ZYX intrinsic Euler → quaternion (yaw * pitch * roll).
        sit_w = cr * cp * cy + sr * sp * sy
        sit_x = sr * cp * cy - cr * sp * sy
        sit_y = cr * sp * cy + sr * cp * sy
        sit_z = cr * cp * sy - sr * sp * cy
        sitting = torch.stack([sit_w, sit_x, sit_y, sit_z], dim=1)
    else:
        sitting = torch.stack([cy, torch.zeros_like(cy), torch.zeros_like(cy), sy], dim=1)

    u = torch.rand(num, device=env.device)
    is_fd    = u < p_fd
    is_fu    = (u >= p_fd) & (u < p_fu)
    is_sit   = (u >= p_fu) & (u < p_sit)
    is_stand = u >= p_sit

    # Face-up partial-roll noise: rotate the supine pose about the body's long
    # axis by uniform ±face_up_roll_max. WHY (2026-07, back-recovery was
    # seed-lucky): the reward landscape between supine and prone is FLAT —
    # upright_linear (cos tilt) is ≈0 through the whole roll, height doesn't
    # change — so rolling off the back only pays via the front-rise path that
    # follows, a long-horizon dependency that noisy exploration rarely finds
    # from a perfectly flat supine start. With roll noise, a fraction of
    # face-up spawns start near-on-side (partway along the roll): the policy
    # learns roll-completion from easy starts and generalizes back to flat
    # supine — a built-in reverse curriculum. Uniform sampling keeps every
    # difficulty represented (flat back |roll|<15° ≈ 17% at ±90°), so no
    # annealing schedule is needed, and varied post-fall poses are realistic
    # DR for deployment anyway.
    if face_up_roll_max > 0.0:
        theta = (torch.rand(num, device=env.device) * 2 - 1) * face_up_roll_max
        face_up = _apply_body_log_roll(face_up, theta)
    # Same partial-roll noise for the face-down bucket (2026-11, added together
    # with the recovery economics below). WHY: the forward-flip half of the
    # recovery was the half that never got discovered -- from a perfectly flat
    # belly-down start every dense term is flat until the roll through the side
    # completes, so the batch is full of "lie still" data. Rolling the spawn
    # ±90° about the spine puts most face-down envs already partway through that
    # roll (flat-prone |roll| < 15° stays ~17% of the bucket), i.e. a built-in
    # reverse curriculum for exactly the missing motion, with the hard flat
    # starts still represented and no annealing schedule to tune.
    if face_down_roll_max > 0.0:
        theta = (torch.rand(num, device=env.device) * 2 - 1) * face_down_roll_max
        face_down = _apply_body_log_roll(face_down, theta)

    # Sitting and standing share the same upright orientation (identity + optional
    # ±sitting_tilt_max); they differ only in trunk height and joint pose.
    new_quat = face_down.clone()
    new_quat[is_fu]    = face_up[is_fu]
    new_quat[is_sit]   = sitting[is_sit]
    new_quat[is_stand] = sitting[is_stand]

    # Random z per env: prone heights for face-down/up, low for sit, ~standing for stand.
    z_prone = torch.rand(num, device=env.device) * (prone_z_max - prone_z_min) + prone_z_min
    z_sit   = torch.rand(num, device=env.device) * (sitting_z_max - sitting_z_min) + sitting_z_min
    z_stand = torch.rand(num, device=env.device) * (standing_z_max - standing_z_min) + standing_z_min
    new_z = z_prone.clone()
    new_z = torch.where(is_sit, z_sit, new_z)
    new_z = torch.where(is_stand, z_stand, new_z)

    # The heights above are HEIGHTS ABOVE THE GROUND, so they are measured from the
    # terrain patch the env owns, exactly like mjlab's own ``reset_root_state_uniform``
    # (which adds ``scene.env_origins``). On the flat plane every origin z is 0.0 and
    # this is the absolute write it used to be; on generated rough terrain it is what
    # keeps the spawn consistent with the terrain-relative height rewards below, which
    # subtract the same origin -- an absolute spawn would bury a prone duck inside a
    # tall patch column and read as a 2 cm trunk on a low one.
    new_z = new_z + env.scene.env_origins[env_ids, 2]

    env.sim.data.qpos[env_ids, 2]   = new_z
    env.sim.data.qpos[env_ids, 3:7] = new_quat
    env.sim.data.qvel[env_ids, :6]  = 0.0

    # Élan: a pitch rate at spawn, body-frame y (+ = nose down), for the down
    # buckets only. Sampling is uniform inside the range, so a curriculum that
    # widens the range towards zero keeps every momentum level represented
    # instead of annealing the gift away (a 0 rad/s draw is a passive - and
    # measured unsolvable - start; see the docstring).
    for mask, omega_range in ((is_fd, fallen_omega_range), (is_fu, face_up_omega_range)):
        lo_w, hi_w = float(omega_range[0]), float(omega_range[1])
        if hi_w > lo_w:
            sel = env_ids[mask]
            if len(sel) > 0:
                env.sim.data.qvel[sel, 4] = (
                    torch.rand(len(sel), device=env.device) * (hi_w - lo_w) + lo_w
                )

    # Sitting-bucket joint overrides (e.g. knee/ankle bent to keyframe).
    # Override keys are SERVO indices (14-joint layout); translate to entity
    # joint indices so models with interleaved passive_* joints (backlash)
    # write the intended joints. qpos column = 7 + entity joint index
    # (robot free joint first, all hinges 1-dof).
    asset: Entity = env.scene[asset_cfg.name]
    servo_ids = _servo_joint_ids(env, asset)
    if sitting_joint_overrides:
        sit_env_ids = env_ids[is_sit]
        if len(sit_env_ids) > 0:
            for jnt_idx, angle in sitting_joint_overrides.items():
                env.sim.data.qpos[sit_env_ids, 7 + servo_ids[jnt_idx]] = angle

    # Fallen-bucket joints (tuck), same servo->entity index translation. Lerped
    # HOME -> tuck by a per-env factor, matching the production roulade mid-roll
    # birth (tuck_factor_range 0.3-1.0). The former shallow cap was a workaround
    # for the old neck limits; with the expanded range, a full-depth tuck no
    # longer produces the measured 0.21-0.27 m reset launch.
    if fallen_joint_overrides:
        down_env_ids = env_ids[is_fd | is_fu]
        if len(down_env_ids) > 0:
            u = (
                torch.rand(len(down_env_ids), device=env.device)
                * (fallen_tuck_factor_range[1] - fallen_tuck_factor_range[0])
                + fallen_tuck_factor_range[0]
            )
            for jnt_idx, angle in fallen_joint_overrides.items():
                col = 7 + servo_ids[jnt_idx]
                home = env.sim.data.qpos[down_env_ids, col]
                env.sim.data.qpos[down_env_ids, col] = home + u * (angle - home)
            if fallen_joint_noise_std > 0.0:
                # Servo joints only: passive_* backlash hinges must stay at 0.
                cols = torch.tensor(
                    [7 + j for j in servo_ids], device=env.device, dtype=torch.long
                )
                noise = (
                    torch.randn(len(down_env_ids), len(cols), device=env.device)
                    * fallen_joint_noise_std
                )
                env.sim.data.qpos[
                    down_env_ids.unsqueeze(1).long(), cols.unsqueeze(0)
                ] += noise

    # Joint noise for sitting envs: Gaussian noise on every actuated joint
    # so the policy sees a distribution of plausible "sit" starts rather than
    # a single canonical pose. Captures real-world transfer where the robot's
    # joint angles won't match the SIT keyframe exactly when the standup
    # policy takes over from the sit policy.
    if sitting_joint_noise_std > 0.0:
        sit_env_ids = env_ids[is_sit]
        if len(sit_env_ids) > 0:
            # Servo joints only: passive_* joints (backlash hinges) have tiny
            # ranges and must stay at 0 on reset.
            n_sit = len(sit_env_ids)
            cols = torch.tensor([7 + j for j in servo_ids], device=env.device, dtype=torch.long)
            noise = torch.randn(n_sit, len(cols), device=env.device) * sitting_joint_noise_std
            env.sim.data.qpos[sit_env_ids.unsqueeze(1).long(), cols.unsqueeze(0)] += noise


def event_param_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    event_name: str,
    param_stages: list[dict],
) -> torch.Tensor:
    """Mutate an event term's params at scheduled steps.

    Mirror of termination_param_curriculum but for events. Uses the live
    EventManager term cfg via get_term_cfg, since env.cfg.events is a deepcopy.
    param_stages: list of {step: int, params: dict}. Shallow-merged into the
    live event term's params at the latest matching stage.
    """
    del env_ids
    event_cfg = env.event_manager.get_term_cfg(event_name)
    current = param_stages[0]["params"]
    for stage in param_stages:
        if env.common_step_counter >= stage["step"]:
            current = stage["params"]
    event_cfg.params.update(current)
    first_val = next(iter(current.values()))
    return torch.tensor(float(first_val) if isinstance(first_val, (int, float)) else 0.0)


def reward_param_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    reward_name: str,
    param_stages: list[dict],
) -> torch.Tensor:
    """Mutate a reward term's params at scheduled steps.

    Reward-param analogue of ``event_param_curriculum``. The reward manager
    spreads ``term_cfg.params`` into the term function on every step
    (``term_cfg.func(env, **term_cfg.params)``) and ``get_term_cfg`` hands back
    the live cfg object, so updating params here takes effect on the very next
    step -- no rebuild of the manager.

    ``env_ids`` is not optional in practice: CurriculumManager.compute calls
    every term as ``func(env, env_ids, **params)``, positionally.

    Note the firing schedule: the curriculum manager only runs inside
    ``_reset_idx``, so a stage becomes visible on the NEXT env reset. With
    thousands of envs and <= 8 s episodes that is within a fraction of an
    iteration, but it is not a same-step override -- which is also why the
    gate stages are spaced hundreds of iterations apart rather than tens.

    Use this to move a DECISION THRESHOLD, where reward_weight cannot: the
    recovery gates (how upright a stand must be to count) start where the policy
    can already reach and tighten towards the deployment target. Keeping the
    weight constant means only the bar moves, so the value of success never
    changes -- only how far away it is.

    param_stages: list of {step: int, params: dict}, shallow-merged into the
    live reward term's params at the latest matching stage.
    """
    del env_ids  # positional-only, see above
    reward_cfg = env.reward_manager.get_term_cfg(reward_name)
    current = param_stages[0]["params"]
    for stage in param_stages:
        if env.common_step_counter >= stage["step"]:
            current = stage["params"]
    reward_cfg.params.update(current)
    first_val = next(iter(current.values()))
    return torch.tensor(float(first_val) if isinstance(first_val, (int, float)) else 0.0)


class GroundPickPhaseCommand(UniformVelocityCommand):
    """Phase-encoding command for the ground pick / sit-stand tasks.

    Replaces the velocity command with a cyclic phase signal:
        command = [cos(2π*phase), sin(2π*phase), 0]

    Phase ∈ [0, 0.5]: approach (go down).
    Phase ∈ [0.5, 1.0]: return (come back up).

    Phase is randomized per environment on episode reset to decorrelate envs.
    Period defaults to 4s; override via the cfg.period field (sitstand uses 8s
    for a slower, gentler sit-down).
    """

    PERIOD: float = 4.0  # default; cfg.period overrides

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._gp_phase = torch.zeros(self.num_envs, device=self.device)
        self._period = float(getattr(cfg, "period", self.PERIOD))
        # When False, each episode starts at phase 0 (standing) instead of a
        # random phase. Matches the runtime, where the button starts the cycle
        # at phase 0 from standing. Default True keeps the historical ground_pick
        # behavior (random phase to decorrelate envs).
        self._randomize_phase = bool(getattr(cfg, "randomize_phase", True))

    @property
    def command(self) -> torch.Tensor:
        return self.vel_command_b

    def compute(self, dt: float) -> None:
        self._gp_phase = (self._gp_phase + dt / self._period) % 1.0
        self.vel_command_b[:, 0] = torch.cos(2 * torch.pi * self._gp_phase)
        self.vel_command_b[:, 1] = torch.sin(2 * torch.pi * self._gp_phase)
        self.vel_command_b[:, 2] = 0.0

    def reset(self, env_ids: torch.Tensor | None) -> dict:
        if env_ids is not None and len(env_ids) > 0:
            if self._randomize_phase:
                self._gp_phase[env_ids] = torch.rand(len(env_ids), device=self.device)
            else:
                self._gp_phase[env_ids] = 0.0
        return {}

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        pass  # Phase is continuous; no resampling needed

    def _update_command(self) -> None:
        pass  # Updated in compute()

    def _update_metrics(self) -> None:
        pass  # No velocity tracking metrics for ground pick


@dataclass(kw_only=True)
class GroundPickPhaseCommandCfg(UniformVelocityCommandCfg):
    class_type: type = GroundPickPhaseCommand
    period: float = 4.0  # cycle length in seconds; sitstand uses 8.0
    randomize_phase: bool = True  # False -> each episode starts at phase 0 (standing)

    def build(self, env: ManagerBasedRlEnv) -> "GroundPickPhaseCommand":
        return GroundPickPhaseCommand(self, env)


# --------------------------------------------------------------------------- #
# Unified pose command machinery                                               #
# --------------------------------------------------------------------------- #
#
# Background: we deprecated the old NeckOffsetJointPositionAction +
# disturbance-randomization approach (where head/body movement was an external
# perturbation the policy was supposed to be robust to). That trained a weak,
# indirect signal — see `project_neck_offset_decoupling.md` for the
# post-mortem.
#
# Replacement: head and body pose are now *commands* — direct, dense policy
# inputs with tracking rewards. At deployment, the runtime feeds those slots
# with whatever pose the user requests; at training, they're sampled uniformly
# from per-dim ranges (kept non-zero from step 0 so input neurons stay alive)
# and ramped via curriculum.
#
# Layout, unified across all microduck policies for runtime obs compatibility:
#   command vector (13D) = [vx, vy, vtheta,           ← "twist" (velocity)
#                           neck_pitch, head_pitch,   ← "head_pose" (deltas)
#                           head_yaw, head_roll,
#                           body_x, body_y, body_z,   ← "body_pose" (deltas)
#                           body_roll, body_pitch, body_yaw]
# Total policy obs becomes 61D (51 - 3 + 13).
# --------------------------------------------------------------------------- #


def zero_command_padding(
    env: ManagerBasedRlEnv,
    dim: int,
) -> torch.Tensor:
    """Constant-zero obs term of width `dim`.

    Used by envs that don't actively track head/body commands (e.g. sitstand,
    ground_pick) but still need the unified 61D obs shape so the runtime can
    feed all policies with the same buffer layout.
    """
    return torch.zeros(env.num_envs, dim, device=env.device)


class SitStandCommand(UniformVelocityCommand):
    """Posture command: cmd = [sit_flag, 0, 0] with dwell-time resampling and a
    SLEWED internal target blend.

    sit_flag ∈ {0.0, 1.0}. Resampled by the command manager on the cfg's
    resampling_time_range (the dwell time in each posture) and on episode
    reset. cfg.sit_prob is the probability a resample commands SIT; with the
    reset-state mix this trains all four (start-state × command) combinations,
    including "hold what you're already doing".

    ``alpha`` (0 = STAND target, 1 = SIT target) slews toward the flag at a
    constant rate — full transition in cfg.ramp_s seconds downward, cfg.ramp_up_s
    upward — and is what the posture_* rewards track. THE anti-crash mechanism:
    with a binary target, arriving early pays the full goal-state jackpot for
    every step saved, while the linear speed-cap penalties integrate to a
    bounded excess-distance cost — an instant drop beat a 1 s descent by ~7×.
    With the slewed target, being AHEAD of the ramp scores ~0 on the
    height/composite stack (z far from the commanded height), so tracking the
    slow setpoint IS the argmax; the caps remain as backstops for
    overshoot/bounce. The OBS stays the raw binary flag (deployment: runtime
    writes 0/1; the trained response to a flip is the ~ramp_s glide).

    WHY THE RAMP IS ASYMMETRIC (``ramp_up_s``): the anti-crash argument holds
    for the DESCENT, where gravity does the work and an instant drop is both
    profitable and unsafe. Nothing can "crash upward", and the measured rise is
    a ballistic stroke, not a crawl: the released policy peaks at z = 0.099 m
    0.44 s after a SIT→STAND flip (scripts/probe_closed_loop.py sit-trace), and
    the best schedules found by scripts/measure_sit_stand_reach.py finish the
    lift in 0.4–0.7 s. A 1.5 s upward ramp therefore left the setpoint BEHIND
    the only mechanism that works — at its apex the duck was ahead of a target
    that had reached only 0.073 m, so the whole height/composite stack scored
    ~0 exactly when the top of the stroke had to be paid for and held. The
    shorter rise ramp gets the moving setpoint out of the way.

    On episode reset, alpha is initialised from the robot's ACTUAL trunk
    height, not the flag — a seated spawn must not be dragged upward by a
    stand-initialised ramp (and vice versa).
    """

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._sit_prob = float(getattr(cfg, "sit_prob", 0.5))
        self._ramp_s = float(getattr(cfg, "ramp_s", 2.0))
        # Rise ramp: defaults to the descent one so existing cfgs are unchanged.
        self._ramp_up_s = float(getattr(cfg, "ramp_up_s", None) or cfg.ramp_s)
        self._sit_z = float(getattr(cfg, "sit_z", 0.060))
        self._stand_z = float(getattr(cfg, "stand_z", 0.115))
        self._env_ref = env
        self._alpha = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self.vel_command_b

    @property
    def alpha(self) -> torch.Tensor:
        """Slewed target blend: 0 = STAND target, 1 = SIT target."""
        return self._alpha

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        if n == 0:
            return
        sit = (torch.rand(n, device=self.device) < self._sit_prob).float()
        self.vel_command_b[env_ids] = 0.0
        self.vel_command_b[env_ids, 0] = sit

    def _alpha_from_height(self) -> torch.Tensor:
        z = torch.nan_to_num(
            self.robot.data.root_link_pos_w[:, 2]
            - self._env_ref.scene.terrain.env_origins[:, 2],
            nan=self._stand_z,
        )
        return torch.clamp(
            (self._stand_z - z) / max(self._stand_z - self._sit_z, 1e-6), 0.0, 1.0
        )

    def compute(self, dt: float) -> None:
        super().compute(dt)
        # Episode-start re-init of the blend from the ACTUAL trunk height.
        # Done here (not in reset()) because the command manager resets BEFORE
        # the set_ground_state event teleports the robot, so reset() would read
        # the pre-teleport height. On the first compute of an episode the spawn
        # state is in place.
        fresh = self._env_ref.episode_length_buf <= 1
        if fresh.any():
            self._alpha = torch.where(fresh, self._alpha_from_height(), self._alpha)
        delta = self.vel_command_b[:, 0] - self._alpha
        # Constant-rate slew of the target blend toward the commanded flag.
        # delta > 0 moves the blend toward SIT (a descent, the direction the
        # anti-crash ramp exists for); delta < 0 is the rise.
        ramp = self._ramp_up_s + (self._ramp_s - self._ramp_up_s) * (
            delta > 0).to(delta.dtype)
        room = (dt / ramp.clamp(min=1e-6))
        self._alpha += torch.sign(delta) * torch.minimum(delta.abs(), room)

    def _update_command(self) -> None:
        pass  # No heading controller / standing-env machinery.

    def _update_metrics(self) -> None:
        pass  # No velocity-tracking metrics for a posture flag.


@dataclass(kw_only=True)
class SitStandCommandCfg(UniformVelocityCommandCfg):
    class_type: type = SitStandCommand
    # Probability that a resample commands SIT (vs STAND).
    sit_prob: float = 0.5
    # Seconds for the internal target blend to traverse STAND<-SIT (a descent)
    # in full.
    ramp_s: float = 2.0
    # Seconds for the reverse direction (a rise). None = same as ``ramp_s``.
    ramp_up_s: float | None = None
    # Rest heights, used to initialise the blend from the spawn state.
    sit_z: float = 0.060
    stand_z: float = 0.115

    def build(self, env: ManagerBasedRlEnv) -> "SitStandCommand":
        return SitStandCommand(self, env)


def _posture_blend(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """Target blend ∈ [0, 1] (0 = STAND, 1 = SIT) for the posture rewards.

    Uses the SitStandCommand's slewed ``alpha`` (the moving setpoint) when the
    term exposes it; falls back to the raw binary flag otherwise.
    """
    term = env.command_manager.get_term(command_name)
    alpha = getattr(term, "alpha", None)
    if alpha is not None:
        return alpha
    return env.command_manager.get_command(command_name)[:, 0]


def _posture_targets(
    env: ManagerBasedRlEnv,
    asset: Entity,
    command_name: str,
    sit_overrides: dict,
    blend: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(target blend, per-env joint target) for the commanded posture.

    STAND target = default_joint_pos (HOME); SIT target = HOME with the
    keyframe overrides applied; the SLEWED blend interpolates between them,
    so mid-ramp the rewarded pose folds in sync with the descending height.

    ``blend`` overrides the slewed alpha with an explicit per-env mix (the
    raw binary flag, used by ``posture_motion_bootstrap`` — see its docstring
    for why the transition driver must NOT track the moving setpoint).
    """
    if blend is None:
        blend = _posture_blend(env, command_name)
    stand_target = _servo_default_joint_pos(env, asset)
    sit_target = stand_target.clone()
    for idx, val in sit_overrides.items():
        sit_target[:, idx] = val
    target = stand_target + blend.unsqueeze(-1) * (sit_target - stand_target)
    return blend, target


def _posture_height(
    env: ManagerBasedRlEnv,
    command_name: str,
    sit_z: float,
    stand_z: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(slewed target trunk z, actual trunk z) per env."""
    blend = _posture_blend(env, command_name)
    target_z = stand_z + blend * (sit_z - stand_z)
    asset = env.scene["robot"]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    return target_z, z


def posture_pose_match(
    env: ManagerBasedRlEnv,
    command_name: str,
    sit_overrides: dict,
    joint_indices: list,
    std: float = 0.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Gaussian pose-match against the commanded posture's target pose."""
    asset = env.scene[asset_cfg.name]
    _, target = _posture_targets(env, asset, command_name, sit_overrides)
    joint_pos = _servo_joint_pos(env, asset)[:, joint_indices]
    target = target[:, joint_indices]
    return torch.exp(-((joint_pos - target) / std) ** 2).mean(dim=-1)


def posture_pose_l1(
    env: ManagerBasedRlEnv,
    command_name: str,
    sit_overrides: dict,
    joint_indices: list,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """L1 companion to ``posture_pose_match`` (constant gradient to target)."""
    asset = env.scene[asset_cfg.name]
    _, target = _posture_targets(env, asset, command_name, sit_overrides)
    joint_pos = _servo_joint_pos(env, asset)[:, joint_indices]
    target = target[:, joint_indices]
    return -torch.abs(joint_pos - target).mean(dim=-1)


def posture_height_gaussian(
    env: ManagerBasedRlEnv,
    command_name: str,
    sit_z: float,
    stand_z: float,
    std: float = 0.02,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Gaussian on trunk z against the commanded posture's target height."""
    del asset_cfg  # trunk z read via _posture_height
    target_z, z = _posture_height(env, command_name, sit_z, stand_z)
    return torch.exp(-((z - target_z) / std) ** 2)


def posture_height_l1(
    env: ManagerBasedRlEnv,
    command_name: str,
    sit_z: float,
    stand_z: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """L1 companion to ``posture_height_gaussian`` — the transition driver.

    While the robot rests in the *wrong* posture this charges a constant
    per-step cost (~|Δz| = 55 mm), which is what makes "ignore the command"
    a net-negative strategy in both directions.
    """
    del asset_cfg
    target_z, z = _posture_height(env, command_name, sit_z, stand_z)
    return -torch.abs(z - target_z)


def posture_composite(
    env: ManagerBasedRlEnv,
    command_name: str,
    sit_overrides: dict,
    joint_indices: list,
    sit_z: float,
    stand_z: float,
    height_std: float = 0.03,
    upright_std: float = 0.40,
    pose_std: float = 0.40,
    head_std: float | None = None,
    head_command_name: str = "head_pose",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Multiplicative goal score vs the commanded posture (height·upright·pose
    [·head]).

    The posture-conditioned version of ``standing_composite_score``: a
    deficiency in any factor collapses the whole term, so partial-sum
    compromises (plank, flop, lean) never pay. Both rest states demand an
    upright trunk, so the upright factor is posture-independent.

    ``head_std`` (optional): adds a fourth factor on the neck/head joints vs
    the ``head_pose`` command (same error convention as head_pose_tracking).
    Without it the goal state is head-blind: the trained policy rested with
    the head dangling to the floor — trunk upright, legs in pose, z on target
    all held while the head hung, costing only the light tracking term. With
    the factor, "arrived" REQUIRES the head at its commanded pose, so head
    assist stays free mid-transition (composite is ≈0 there anyway) but must
    be retracted to collect the goal reward.
    """
    asset = env.scene[asset_cfg.name]
    _, target = _posture_targets(env, asset, command_name, sit_overrides)
    target_z, z = _posture_height(env, command_name, sit_z, stand_z)

    height_score = torch.exp(-((z - target_z) / height_std) ** 2)

    quat = asset.data.root_link_quat_w
    tilt_sq = 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    upright_score = torch.exp(-tilt_sq / (upright_std * upright_std))

    joint_pos = _servo_joint_pos(env, asset)[:, joint_indices]
    pose_err_sq = ((joint_pos - target[:, joint_indices]) ** 2).mean(dim=-1)
    pose_score = torch.exp(-pose_err_sq / (pose_std * pose_std))

    score = height_score * upright_score * pose_score

    if head_std is not None:
        if not hasattr(env, "_head_pose_neck_ids"):
            ids, _ = asset.find_joints_by_actuator_names(_NECK_JOINT_PATTERNS)
            env._head_pose_neck_ids = torch.tensor(ids, device=env.device, dtype=torch.long)
        neck_ids = env._head_pose_neck_ids
        head_cmd = env.command_manager.get_command(head_command_name)
        actual = asset.data.joint_pos[:, neck_ids] - asset.data.default_joint_pos[:, neck_ids]
        head_err_sq = ((actual - head_cmd) ** 2).mean(dim=-1)
        score = score * torch.exp(-head_err_sq / (head_std * head_std))

    return score


def posture_stillness(
    env: ManagerBasedRlEnv,
    command_name: str,
    sit_z: float,
    stand_z: float,
    band_full: float = 0.012,
    band_zero: float = 0.03,
    vel_std: float = 0.05,
    tilt_full_deg: float = 25.0,
    tilt_zero_deg: float = 60.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward trunk stillness while AT the commanded posture, upright.

    Generalizes ``seated_stillness`` to both rest states: exp(-(|v|/std)²)
    gated by a smoothstep on |z − commanded z| (full inside ``band_full``,
    zero beyond ``band_zero`` → inactive during transitions) and by trunk
    tilt (a tilted rest — back/face/side — earns nothing). Additionally gated
    on the target ramp being COMPLETE (|flag − alpha| small), so stillness
    never pays mid-transition. Makes "rest quietly, upright, at the commanded
    height" the peak of the stack.
    """
    asset = env.scene[asset_cfg.name]
    target_z, z = _posture_height(env, command_name, sit_z, stand_z)
    v = torch.nan_to_num(asset.data.root_link_lin_vel_w, nan=0.0).norm(dim=-1)

    flag = env.command_manager.get_command(command_name)[:, 0]
    blend = _posture_blend(env, command_name)
    ramp_done = ((flag - blend).abs() < 0.02).float()

    err = torch.abs(z - target_z)
    t = torch.clamp((band_zero - err) / max(band_zero - band_full, 1e-6), 0.0, 1.0)
    z_gate = t * t * (3.0 - 2.0 * t)

    quat = asset.data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    cos_full = math.cos(math.radians(tilt_full_deg))
    cos_zero = math.cos(math.radians(tilt_zero_deg))
    u = torch.clamp((cos_tilt - cos_zero) / max(cos_full - cos_zero, 1e-6), 0.0, 1.0)
    tilt_gate = u * u * (3.0 - 2.0 * u)

    return torch.exp(-((v / vel_std) ** 2)) * z_gate * tilt_gate * ramp_done


def posture_rise_bootstrap(
    env: ManagerBasedRlEnv,
    command_name: str,
    max_height: float,
    max_vz: float | None = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Upward-vz reward, active only when STAND is commanded and z < max_height.

    The standup-env lesson: destination-only rewards have zero gradient at
    zero motion, so "stay seated and eat the L1" is a local optimum — paying
    for the rise *motion* itself makes any attempt immediately positive.
    Gated off above ``max_height`` (set just ABOVE the stand target so the
    final cm still pays; gating at exactly STAND_Z parks the policy short).
    Zero whenever SIT is commanded, so it can never fight the descent.
    ``max_vz`` caps the rewarded speed (any rise ≥ the cap earns the same, so
    an explosive launch can't out-earn a gentle one).
    """
    asset = env.scene[asset_cfg.name]
    sit = env.command_manager.get_command(command_name)[:, 0]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    vz = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, 2], nan=0.0)
    return torch.clamp(vz, min=0.0, max=max_vz) * (z < max_height).float() * (1.0 - sit)


def posture_stand_attainment(
    env: ManagerBasedRlEnv,
    command_name: str,
    floor_z: float,
    full_z: float = 0.098,
    upright_std: float = 0.40,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Pay for being ABOVE ``floor_z``, upright, while STAND is commanded.

    A soft LADDER, not a gate: linear from ``floor_z`` (where a seated body at
    rest already is) to ``full_z`` (the highest pose the mechanism can hold),
    saturated above. Anything that lifts earns something proportional to the
    lift, and the top of the band earns the most.

    WHY A POSITION TERM IS NEEDED ON TOP OF THE HEIGHT STACK: the height
    rewards all measure the distance to STAND_Z, and from the SEATED spawn that
    pose is not attainable — with the feet planted forward, HOME legs leave the
    trunk at z = 0.053 m (a crouch that satisfies the entire POSE stack, which
    is why "legs straight, body on the floor" is what a trained policy settles
    into). What is attainable and holdable is a ball-of-foot stand a few
    centimetres short of STAND_Z, measured in this exact physics:

      * scripts/probe_closed_loop.py sit-trace on the released policy: apex
        0.094–0.099 m at t = 0.44 s, hip_pitch ≈ −0.2, knee ≈ 0.5, tilt ≈ 3°;
      * scripts/measure_sit_stand_reach.py over 2048 parameterised strokes:
        best apex 0.103–0.108 m, the top schedules holding the band ≥ 0.5 s
        with hip +0.2…+0.35 and ankle ±0.35 OUTSIDE the HOME target.

    Those crossings last a fraction of a second and pay almost nothing in a
    stack that is Gaussian around 0.111 and suppressed while the target ramp is
    still in flight, so the reward never amplified them. This term pays
    wherever the mechanism can actually keep the body, gated by the trunk
    upright factor so a plank or a flop cannot collect it, and zeroed under a
    SIT command so it can never fight the descent. Unlike
    ``posture_rise_bootstrap`` it pays at ZERO velocity — that is the whole
    point: it rewards having risen and STAYING.

    WHY THE LADDER STARTS SO LOW (the run this replaced used a hard gate at
    STAND_UPRIGHT_Z = 0.095 saturating 3 mm later, i.e. a step function): the
    rise happens in two phases and the gate sat above both of them.
    ``scripts/probe_closed_loop.py sit-trace`` on a checkpoint trained with the
    gated version (2026-11-14_18-31-18, iter 500) shows the policy executing
    phase 1 correctly — hip_pitch swinging out of HOME while the knees are still
    folded, trunk 0.0676 -> 0.0700 m, its lifetime best — and then giving up:
    it extends the knees to HOME and returns the hips, sinking to the 0.053 m
    crouch for the rest of the episode, and never retries. Phase 1 tops out at
    ~0.070 m, so with the gate at 0.095 EVERY intermediate configuration scored
    exactly zero: there was no gradient pointing upward anywhere the seated
    start could actually reach, and the term's logged value came entirely from
    envs that SPAWNED standing (same run: stand_attainment 1.42 at iter 753
    while closed-loop crossings from a seated start were still 0.0 %). A policy
    cannot discover a 30 mm climb as one step; it has to be paid per centimetre
    from the height it is already at, which is what ``floor_z`` encodes.
    """
    asset = env.scene[asset_cfg.name]
    sit = env.command_manager.get_command(command_name)[:, 0]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    quat = asset.data.root_link_quat_w
    tilt_sq = 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    height = torch.clamp(
        (z - floor_z) / max(full_z - floor_z, 1e-6), min=0.0, max=1.0
    )
    return height * torch.exp(-tilt_sq / (upright_std * upright_std)) * (1.0 - sit)


def posture_motion_bootstrap(
    env: ManagerBasedRlEnv,
    command_name: str,
    sit_overrides: dict,
    joint_indices: list,
    max_rate: float = 1.0,
    travel: float = 1.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Per-joint rate of CLOSURE on the commanded posture, in [0, 1].

    The rise-direction lesson from the 2026-11-12/13 checkpoint sweep: over
    14400 iterations ``posture_rise_bootstrap`` never left ~0.002, i.e. the
    policy never once moved the trunk upward, so NO checkpoint in the run could
    stand back up from a seated start. Destination-only rewards (height/pose
    Gaussians) have zero gradient at zero motion, and a trunk-vz bootstrap has
    zero gradient at the state that is stuck: from the seated keyframe the
    FIRST thing a rise needs is knee extension, which barely moves the trunk
    until the duck is over its heels. So pay for the joint motion itself.

    For every leg joint: sign the required direction from the pose error
    against the COMMANDED posture, project the actual dof velocity onto it and
    normalise by ``max_rate`` (a stroke faster than that earns no more, so an
    explosive launch can't out-earn a paced one), then weight by how much room
    is left (``|error| / travel``, saturating at 1). Both factors are what keep
    the term honest:

    * the projection is one-sided — a return stroke contributes 0, so wobble in
      place can only ever farm the forward half of the term, while the height
      L1, action_rate and torque_rate keep charging it;
    * the room factor fades the term to zero as the commanded pose is reached,
      so it can never fight ``posture_stillness`` / ``posture_composite`` at
      rest. Resting in either posture earns exactly 0 here.

    The error is measured against the RAW flag target, not the slewed ``alpha``
    the rest of the stack tracks: right after a SIT -> STAND flip the duck is at
    the alpha setpoint (alpha starts from its own height), so an alpha-based
    error — and therefore the whole bootstrap — would be ~0 exactly when the
    signal is needed. Racing ahead of the ramp costs the height stack a bounded
    ~weight x (ramp lag in metres) per step and is capped by the trunk speed
    penalties, which is the trade this term deliberately makes.

    Symmetric by construction: it drives the descent too (that direction already
    exists in some checkpoints, so this mostly buys it a firmer, earlier gradient).
    """
    asset = env.scene[asset_cfg.name]
    flag = env.command_manager.get_command(command_name)[:, 0]
    _, target = _posture_targets(env, asset, command_name, sit_overrides, blend=flag)
    joint_pos = _servo_joint_pos(env, asset)[:, joint_indices]
    joint_vel = _servo_joint_vel(env, asset)[:, joint_indices]
    error = target[:, joint_indices] - joint_pos
    closing = torch.clamp(joint_vel * torch.sign(error) / max_rate, min=0.0, max=1.0)
    room = torch.clamp(error.abs() / travel, max=1.0)
    return (closing * room).mean(dim=-1)


def trunk_upward_velocity_penalty(
    env: ManagerBasedRlEnv,
    max_up_vel: float = 0.08,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalty on upward trunk velocity beyond ``max_up_vel``.

    Mirror of ``trunk_downward_velocity_penalty`` for the rise: charges every
    step of a too-fast (violent) stand-up, so the explosive rise can't be
    amortised against arriving-standing reward. Zero at rest, for any rise
    slower than the cap, and for all downward motion. Introduce via
    curriculum AFTER the rise is discovered (attempt-tax lesson).
    """
    asset = env.scene[asset_cfg.name]
    vz = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, 2], nan=0.0)
    return -torch.clamp(vz - max_up_vel, min=0.0)


# ==============================================================================
# Roulade (forward roll) task — episodic dynamic maneuver
# ==============================================================================
#
# The reward stack follows the production complete-2π roulade now that the
# tutorial XML exposes the same neck/head workspace:
#   • support-gated, sagittal-only cumulative forward rotation;
#   • a max-so-far progress frontier with a paid-rate cap;
#   • a flat head-top contact latch;
#   • reverse-curriculum mid-roll births over 50–340 deg;
#   • completion-gated landing rewards from 260–330 deg;
#   • a 180–260 deg upward-velocity bootstrap for the rise.
#
# Per-env progress state (created lazily, reset by reset_roulade_state):
#   _roulade_accum / _max / _paid       supported forward-rotation progress
#   _roulade_head_latch                 flat head-top contact observed
#
# Forward-roll sign: face-down is +90° pitch = rotation about body +y.
_ROULADE_FWD_SIGN = 1.0

# Sensor names read by the accumulator update (must match the env cfg).
_ROULADE_SUPPORT_SENSOR = "robot_ground_contact"
_ROULADE_HEAD_SENSOR = "head_ground_contact"

# Head-latch window: head-ground contact while accum is inside this window
# marks the episode as a genuine over-the-head roll. In a real roulade the
# head plants at ~60–120° of body rotation; the window is generous around it.
_HEAD_LATCH_LO = math.radians(20.0)
_HEAD_LATCH_HI = math.radians(170.0)

# Head-top axis in jaw_soft's LOCAL frame (measured empirically on the trained
# model: world-up expressed in jaw_soft's frame with the robot settled at HOME).
# The latch requires this axis to point DOWN at contact — "the flat top of
# the head on the floor", not the face or the side of the shell (run-5 fix:
# the run-4 policy rolled over the shoulder, which still touched jaw_soft).
# The two repos share the same jaw_soft body frame in robot_allcollisions.xml /
# robot_groundcontact.xml, so the measured axis transfers unchanged.
_HEAD_TOP_AXIS = (0.882, 0.0, 0.471)
# dot(top_axis_world, -z) threshold. Measured landmarks (trunk pitched 110°):
# passive face-plant (neck at HOME) reads +0.6, full chin-tuck (neck_pitch −1,
# head_pitch +1) reads −0.99 — 0.3 accepts partial tucks while staying far
# from any face/side contact.
_HEAD_TOP_DOWN_MIN = 0.3

# Sagittal flatness gate on the accumulator (run-5): in a clean forward roll
# the body's LATERAL axis stays horizontal the whole way — its world-z
# component is 2(q_y·q_z + q_w·q_x) ≈ 0 for ANY amount of pure pitch, and
# grows toward ±1 as the roll goes over the shoulder instead. Full rotation
# credit while the lateral axis is within ~30° of horizontal, zero beyond
# ~60°: a side roll does not count as rotation, earns no progress, and never
# opens the landing gate.
_FLAT_FULL = 0.5    # |lateral_axis_z| = sin(30°): full credit below
_FLAT_ZERO = 0.866  # sin(60°): zero credit above

# Attitude alone cannot distinguish a clean pitch from a yaw/pitch twist: near
# 90° of pitch the forward-axis heading is ill-conditioned, and a diagonal
# rotation can keep the lateral axis nearly horizontal. Gate progress by the
# angular-velocity direction as well. Full credit needs >=90% of the body rate
# on the roll axis; <=50% earns none. The 2026-11-25 8250-iteration checkpoint
# crossed 115° with only ~55% on omega_y and visibly twisted onto one side.
_SAGITTAL_RATE_FULL = 0.90
_SAGITTAL_RATE_ZERO = 0.50


def _roulade_rate_plane_gate(omega_b: torch.Tensor) -> torch.Tensor:
    """Smooth gate for rotation aligned with the sagittal roll axis (body +y)."""
    omega_b = torch.nan_to_num(omega_b, nan=0.0)
    alignment = omega_b[:, 1].abs() / (omega_b.norm(dim=-1) + 1e-6)
    t = torch.clamp(
        (alignment - _SAGITTAL_RATE_ZERO)
        / (_SAGITTAL_RATE_FULL - _SAGITTAL_RATE_ZERO),
        0.0,
        1.0,
    )
    return t * t * (3.0 - 2.0 * t)


def _lateral_axis_z(quat: torch.Tensor) -> torch.Tensor:
    """World-z component of the body's lateral (y) axis. 0 = flat/sagittal."""
    return 2.0 * (quat[:, 2] * quat[:, 3] + quat[:, 0] * quat[:, 1])


def _head_top_down(env: ManagerBasedRlEnv, asset: Entity) -> torch.Tensor:
    """True where the head-top axis points at the floor (dot with -z > min)."""
    if not hasattr(env, "_roulade_head_body_id"):
        ids, _ = asset.find_bodies("jaw_soft")
        env._roulade_head_body_id = ids[0]
    q = asset.data.body_link_quat_w[:, env._roulade_head_body_id]
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    a, b, c = _HEAD_TOP_AXIS
    # z-component of R(q) @ axis_local
    axis_world_z = (
        2.0 * (x * z - w * y) * a + 2.0 * (y * z + w * x) * b + (1.0 - 2.0 * (x * x + y * y)) * c
    )
    return axis_world_z < -_HEAD_TOP_DOWN_MIN


def _sensor_any_contact(env: ManagerBasedRlEnv, name: str) -> torch.Tensor | None:
    if name not in env.scene.sensors:
        return None
    found = env.scene.sensors[name].data.found
    return (found.view(found.shape[0], -1) > 0).any(dim=-1)


def _roulade_state(env: ManagerBasedRlEnv) -> tuple:
    """Create or refresh the per-env roulade state.

    Attributes are initialised individually as well as on first creation. That
    keeps checkpoint/config reloads and small contract-test environments from
    retaining a half-old state layout.
    """
    if not hasattr(env, "_roulade_accum"):
        z = torch.zeros(env.num_envs, device=env.device)
        env._roulade_accum = z.clone()
        env._roulade_max = z.clone()
        env._roulade_paid = z.clone()
        env._roulade_head_latch = torch.zeros(
            env.num_envs, dtype=torch.bool, device=env.device
        )
        env._roulade_last_update_step = -1

    if not hasattr(env, "_roulade_pivot_latch"):
        env._roulade_pivot_latch = torch.zeros(
            env.num_envs, dtype=torch.bool, device=env.device
        )
    if not hasattr(env, "_roulade_rebound_latch"):
        env._roulade_rebound_latch = torch.zeros(
            env.num_envs, dtype=torch.bool, device=env.device
        )
    if not hasattr(env, "_roulade_recovery_frontier"):
        env._roulade_recovery_frontier = torch.zeros(env.num_envs, device=env.device)
    if not hasattr(env, "_roulade_recovery_paid"):
        env._roulade_recovery_paid = torch.zeros(env.num_envs, device=env.device)
    if not hasattr(env, "_roulade_last_recovery_score"):
        env._roulade_last_recovery_score = torch.zeros(env.num_envs, device=env.device)
    if not hasattr(env, "_roulade_recovery_baseline_pending"):
        env._roulade_recovery_baseline_pending = torch.zeros(
            env.num_envs, dtype=torch.bool, device=env.device
        )
    if not hasattr(env, "_roulade_complete_paid"):
        env._roulade_complete_paid = torch.zeros(
            env.num_envs, dtype=torch.bool, device=env.device
        )
    if not hasattr(env, "_roulade_stand_steps"):
        env._roulade_stand_steps = torch.zeros(env.num_envs, device=env.device)
    if not hasattr(env, "_roulade_pivot_steps"):
        env._roulade_pivot_steps = torch.zeros(env.num_envs, device=env.device)
    if not hasattr(env, "_roulade_pivot_angle"):
        env._roulade_pivot_angle = math.radians(105.0)
    if not hasattr(env, "_roulade_rebound_omega"):
        env._roulade_rebound_omega = -0.25
    if not hasattr(env, "_roulade_prev_target"):
        env._roulade_prev_target = torch.zeros(
            env.num_envs, 14, device=env.device
        )
    if not hasattr(env, "_roulade_target_initialized"):
        env._roulade_target_initialized = torch.zeros(
            env.num_envs, dtype=torch.bool, device=env.device
        )
    if not hasattr(env, "_roulade_last_stand_update_step"):
        env._roulade_last_stand_update_step = -1
    return env._roulade_accum, env._roulade_max, env._roulade_paid


def _roulade_recovery_score(
    env: ManagerBasedRlEnv,
    asset: Entity,
    floor_z: float = 0.065,
    full_z: float = 0.105,
    rotation_weight: float = 0.55,
    height_weight: float = 0.30,
    upright_weight: float = 0.15,
) -> torch.Tensor:
    """Bounded [0, 1] potential for returning from the pivot to a stand.

    Rotation recovery measures how much of the supported forward excursion has
    unwound. Height and uprightness are independent so a low crouch and a
    sideways heap both retain a gradient instead of collapsing one factor to
    zero. The score is a potential: only improvements are paid.
    """
    _, max_accum, _ = _roulade_state(env)
    denom = torch.clamp(max_accum, min=float(env._roulade_pivot_angle))
    rotation = torch.clamp((max_accum - env._roulade_accum) / denom, 0.0, 1.0)

    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    height = torch.clamp((z - floor_z) / max(full_z - floor_z, 1e-6), 0.0, 1.0)

    quat = asset.data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1].pow(2) + quat[:, 2].pow(2))
    upright = torch.clamp((cos_tilt + 1.0) * 0.5, 0.0, 1.0)
    return (
        rotation_weight * rotation
        + height_weight * height
        + upright_weight * upright
    )


def _update_roulade_accum(env: ManagerBasedRlEnv, asset: Entity) -> None:
    """Integrate supported sagittal rotation and advance the phase latches.

    The update is step-guarded because several reward terms read the same state
    in one control step. The progress frontier only moves forward; the raw
    accumulator is allowed to decrease during rebound. Pivot and rebound are
    irreversible episode latches, so passing through a phase quickly still
    opens the correct recovery objective.
    """
    _roulade_state(env)
    step = int(env.common_step_counter)
    if step == env._roulade_last_update_step:
        return

    omega_b = torch.nan_to_num(asset.data.root_link_ang_vel_b, nan=0.0)
    omega_fwd = _ROULADE_FWD_SIGN * omega_b[:, 1]
    delta = omega_fwd * env.step_dt
    supported = _sensor_any_contact(env, _ROULADE_SUPPORT_SENSOR)
    if supported is not None:
        delta = delta * supported.float()

    # Both attitude and rate direction must agree. A flat-looking yaw/pitch
    # twist must not be able to buy the reachable pivot frontier.
    y_z = torch.nan_to_num(
        _lateral_axis_z(asset.data.root_link_quat_w), nan=1.0
    ).abs()
    t = torch.clamp((_FLAT_ZERO - y_z) / (_FLAT_ZERO - _FLAT_FULL), 0.0, 1.0)
    delta = delta * (t * t * (3.0 - 2.0 * t))
    delta = delta * _roulade_rate_plane_gate(omega_b)

    env._roulade_accum = env._roulade_accum + delta
    env._roulade_max = torch.maximum(env._roulade_max, env._roulade_accum)

    head_contact = _sensor_any_contact(env, _ROULADE_HEAD_SENSOR)
    if head_contact is not None:
        in_window = (env._roulade_accum > _HEAD_LATCH_LO) & (
            env._roulade_accum < _HEAD_LATCH_HI
        )
        # The landing gate requires rotation over the flat head top, matching
        # the production task now that the tutorial XML exposes the same neck
        # workspace. Contact with the face or side shell does not latch.
        env._roulade_head_latch = env._roulade_head_latch | (
            head_contact & in_window & _head_top_down(env, asset)
        )

    env._roulade_last_update_step = step


def reset_roulade_state(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    standing_prob: float = 0.5,
    midroll_prob: float = 0.5,
    standing_z_min: float = 0.11,
    standing_z_max: float = 0.12,
    standing_tilt_max: float = 0.0,
    forward_vel_range: tuple = (0.0, 0.0),
    midroll_pitch_min: float = math.radians(50.0),
    midroll_pitch_max: float = math.radians(340.0),
    midroll_z_min: float = 0.05,
    midroll_z_max: float = 0.10,
    midroll_omega_range: tuple = (0.0, 3.0),
    tuck_overrides: Optional[dict] = None,
    tuck_factor_range: tuple = (0.3, 1.0),
    joint_noise_std: float = 0.0,
):
    """Reset to a standing start or a mid-roll state (reverse curriculum).

    Standing bucket: upright (±standing_tilt_max pitch/roll noise), random yaw,
    HOME joints (left from reset_robot_joints), z in [standing_z_min, _max].
    ``forward_vel_range`` optionally gives standing spawns an initial forward
    base velocity through the élan hook.

    Mid-roll bucket: pitched ``midroll_pitch_min..max`` into the roll, random yaw,
    legs lerped HOME→tuck, z in [midroll_z_min, _max], and optional forward
    angular momentum. The accumulator starts at the spawn pitch so a late-roll
    birth is paid only for the remaining rotation and opens the landing gates at
    the correct point.
    """
    if env_ids is None or len(env_ids) == 0:
        return
    env_ids = env_ids.to(env.device, dtype=torch.long)
    num = len(env_ids)
    asset: Entity = env.scene[asset_cfg.name]
    accum, max_accum, paid = _roulade_state(env)

    total = standing_prob + midroll_prob
    is_mid = torch.rand(num, device=env.device) < (midroll_prob / max(total, 1e-6))

    yaw = torch.rand(num, device=env.device) * 2 * np.pi - np.pi
    cy = torch.cos(yaw * 0.5)
    sy = torch.sin(yaw * 0.5)

    # Pitch per bucket: small noise for standing, mid-roll angle otherwise.
    pitch = (torch.rand(num, device=env.device) * 2 - 1) * standing_tilt_max
    mid_pitch = (
        torch.rand(num, device=env.device) * (midroll_pitch_max - midroll_pitch_min)
        + midroll_pitch_min
    )
    pitch = torch.where(is_mid, mid_pitch, pitch)
    roll = (torch.rand(num, device=env.device) * 2 - 1) * max(standing_tilt_max, math.radians(5.0))

    cp = torch.cos(pitch * 0.5); sp = torch.sin(pitch * 0.5)
    cr = torch.cos(roll * 0.5); sr = torch.sin(roll * 0.5)
    # ZYX intrinsic Euler → quaternion (yaw * pitch * roll), as in
    # set_random_ground_state.
    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    quat = torch.stack([qw, qx, qy, qz], dim=1)

    z_stand = torch.rand(num, device=env.device) * (standing_z_max - standing_z_min) + standing_z_min
    z_mid = torch.rand(num, device=env.device) * (midroll_z_max - midroll_z_min) + midroll_z_min
    new_z = torch.where(is_mid, z_mid, z_stand)

    # Height above the patch, not above the world datum — same rule as
    # set_random_ground_state and every gated height term in this module. The
    # roulade task trains on the flat plane, where every origin z is exactly
    # 0.0, so this changes nothing there; it keeps the spawn honest if the
    # env is ever pointed at the rough-terrain generator.
    new_z = new_z + env.scene.env_origins[env_ids, 2]

    env.sim.data.qpos[env_ids, 2] = new_z
    env.sim.data.qpos[env_ids, 3:7] = quat
    env.sim.data.qvel[env_ids, :6] = 0.0

    servo_ids = _servo_joint_ids(env, asset)

    # Mid-roll joints: lerp HOME → tuck on the overridden joints, noise on all
    # servo joints (passive_* backlash hinges must stay at 0).
    tuck_env_ids = env_ids[is_mid]
    if len(tuck_env_ids) > 0 and tuck_overrides:
        u = (
            torch.rand(len(tuck_env_ids), device=env.device)
            * (tuck_factor_range[1] - tuck_factor_range[0])
            + tuck_factor_range[0]
        )
        for jnt_idx, angle in tuck_overrides.items():
            col = 7 + servo_ids[jnt_idx]
            home = env.sim.data.qpos[tuck_env_ids, col]
            env.sim.data.qpos[tuck_env_ids, col] = home + u * (angle - home)
    if len(tuck_env_ids) > 0 and joint_noise_std > 0.0:
        cols = torch.tensor([7 + j for j in servo_ids], device=env.device, dtype=torch.long)
        noise = torch.randn(len(tuck_env_ids), len(cols), device=env.device) * joint_noise_std
        rows = tuck_env_ids.unsqueeze(1)
        env.sim.data.qpos[rows, cols.unsqueeze(0)] += noise
        # Clamp the servo columns back inside their own hard limits. A direct qpos
        # write is not re-clamped by the batched sim, so spawn noise near a limit
        # would otherwise create a frame-one limit violation.
        limits = asset.data.joint_pos_limits[tuck_env_ids][:, servo_ids, :]
        tucked = env.sim.data.qpos[rows, cols.unsqueeze(0)]
        env.sim.data.qpos[rows, cols.unsqueeze(0)] = torch.clamp(
            tucked, limits[..., 0], limits[..., 1]
        )

    # Mid-roll forward angular momentum: rotation about body +y. MuJoCo free
    # joint qvel[3:6] is the angular velocity in the BODY frame, so [0, ω, 0]
    # is the forward-roll axis regardless of spawn yaw (verified in the smoke
    # test — a yawed spawn still rolls straight ahead in its own frame).
    mid_env_ids = env_ids[is_mid]
    if len(mid_env_ids) > 0 and midroll_omega_range[1] > 0.0:
        omega = (
            torch.rand(len(mid_env_ids), device=env.device)
            * (midroll_omega_range[1] - midroll_omega_range[0])
            + midroll_omega_range[0]
        )
        env.sim.data.qvel[mid_env_ids, 4] = _ROULADE_FWD_SIGN * omega

    # Élan hook: forward base velocity for STANDING spawns, body x → world xy
    # through the spawn yaw. (0, 0) = standstill start, disabled.
    stand_env_ids = env_ids[~is_mid]
    if len(stand_env_ids) > 0 and forward_vel_range[1] > 0.0:
        vx = (
            torch.rand(len(stand_env_ids), device=env.device)
            * (forward_vel_range[1] - forward_vel_range[0])
            + forward_vel_range[0]
        )
        yaw_s = yaw[~is_mid]
        env.sim.data.qvel[stand_env_ids, 0] = vx * torch.cos(yaw_s)
        env.sim.data.qvel[stand_env_ids, 1] = vx * torch.sin(yaw_s)

    # Progress accounting: standing starts at 0, mid-roll at the spawn pitch.
    spawn_angle = torch.where(is_mid, mid_pitch, torch.zeros_like(mid_pitch))
    accum[env_ids] = spawn_angle
    max_accum[env_ids] = spawn_angle
    paid[env_ids] = spawn_angle

    # Mid-roll births have already passed over the tucked head; standing births
    # must earn the latch through actual flat-top contact.
    env._roulade_head_latch[env_ids] = is_mid
    env._roulade_pivot_latch[env_ids] = False
    env._roulade_rebound_latch[env_ids] = False
    env._roulade_recovery_baseline_pending[env_ids] = False
    env._roulade_recovery_frontier[env_ids] = 0.0
    env._roulade_recovery_paid[env_ids] = 0.0
    env._roulade_last_recovery_score[env_ids] = 0.0
    env._roulade_complete_paid[env_ids] = False
    env._roulade_stand_steps[env_ids] = 0.0
    env._roulade_pivot_steps[env_ids] = 0.0
    env._roulade_target_initialized[env_ids] = False
    env._roulade_last_stand_update_step = -1


def roulade_progress(
    env: ManagerBasedRlEnv,
    target_angle: float = 2 * math.pi,
    max_paid_rate: float = 5.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Pay increments of the supported progress frontier up to one full roll.

    reward = Δ(min(max_accum, target)) / (step_dt · target), capped at
    ``max_paid_rate`` rad/s of paid rotation. Camping, rocking below the
    frontier, airborne rotation and rotation past 2π earn nothing. Faster motion
    forfeits the excess instead of banking it for later.
    """
    asset: Entity = env.scene[asset_cfg.name]
    _update_roulade_accum(env, asset)
    _, max_accum, paid = _roulade_state(env)
    new_paid = torch.clamp(max_accum, max=target_angle)
    delta = torch.clamp(new_paid - torch.clamp(paid, max=target_angle), min=0.0)
    delta = torch.clamp(delta, max=max_paid_rate * env.step_dt)
    env._roulade_paid = torch.maximum(paid, new_paid)
    return delta / (env.step_dt * target_angle)


def roulade_head_pivot(
    env: ManagerBasedRlEnv,
    sensor_name: str = "head_ground_contact",
    angle_lo: float = math.radians(30.0),
    angle_hi: float = math.radians(240.0),
    rate_norm: float = 2.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward head-ground contact while rotating forward mid-roll.

    contact × window(accum ∈ [angle_lo, angle_hi]) × clamp(ω_fwd/rate_norm, 0, 1)
    × (0.3 + 0.7·top_down).
    The rate factor is the anti-camping guard: a face-planted robot resting its
    head on the floor has ω_fwd ≈ 0 and earns nothing — the term only pays for
    pivoting OVER the head. The top_down factor (run-5) aligns this dense
    shaping with the latch: any head contact mid-roll pays 30%, contact on the
    FLAT TOP (chin tucked) pays full — the gradient that teaches the tuck.
    """
    asset: Entity = env.scene[asset_cfg.name]
    _update_roulade_accum(env, asset)
    accum, _, _ = _roulade_state(env)

    if sensor_name not in env.scene.sensors:
        return torch.zeros(env.num_envs, device=env.device)
    found = env.scene.sensors[sensor_name].data.found
    contact = (found.view(found.shape[0], -1) > 0).any(dim=-1).float()

    in_window = ((accum > angle_lo) & (accum < angle_hi)).float()
    omega_fwd = _ROULADE_FWD_SIGN * asset.data.root_link_ang_vel_b[:, 1]
    rate = torch.clamp(torch.nan_to_num(omega_fwd, nan=0.0) / rate_norm, 0.0, 1.0)
    top = 0.3 + 0.7 * _head_top_down(env, asset).float()
    return contact * in_window * rate * top


def _roulade_completion_gate(
    env: ManagerBasedRlEnv,
    gate_lo: float,
    gate_hi: float,
    require_head: bool = False,
) -> torch.Tensor:
    """Smoothstep on the supported progress frontier, optionally head-gated.

    Equal endpoints mean a hard completion gate. The 0.01 deg tolerance only
    absorbs float32 representation error at 2π; it is not a partial-roll window.
    """
    _, max_accum, _ = _roulade_state(env)
    if gate_lo == gate_hi:
        gate = (max_accum >= gate_hi - math.radians(0.01)).float()
    else:
        t = torch.clamp((max_accum - gate_lo) / max(gate_hi - gate_lo, 1e-6), 0.0, 1.0)
        gate = t * t * (3.0 - 2.0 * t)
    if require_head:
        gate = gate * env._roulade_head_latch.float()
    return gate


def roulade_landing_composite(
    env: ManagerBasedRlEnv,
    target_height: float,
    height_std: float,
    upright_std: float,
    pose_std: float,
    joint_indices: list,
    gate_lo: float = math.radians(260.0),
    gate_hi: float = math.radians(330.0),
    target_overrides: Optional[dict] = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Standing composite score multiplied by the completion gate."""
    asset: Entity = env.scene[asset_cfg.name]
    _update_roulade_accum(env, asset)
    score = standing_composite_score(
        env,
        target_height=target_height,
        height_std=height_std,
        upright_std=upright_std,
        pose_std=pose_std,
        joint_indices=joint_indices,
        target_overrides=target_overrides,
        asset_cfg=asset_cfg,
    )
    return score * _roulade_completion_gate(
        env, gate_lo, gate_hi, require_head=True
    )


def roulade_upright_after_roll(
    env: ManagerBasedRlEnv,
    gate_lo: float = math.radians(260.0),
    gate_hi: float = math.radians(330.0),
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Linear uprightness times the completion gate."""
    asset: Entity = env.scene[asset_cfg.name]
    _update_roulade_accum(env, asset)
    quat = asset.data.root_link_quat_w
    upright = 1.0 - 2.0 * (quat[:, 1].pow(2) + quat[:, 2].pow(2))
    return torch.clamp(upright, min=0.0) * _roulade_completion_gate(
        env, gate_lo, gate_hi, require_head=True
    )


def roulade_height_after_roll(
    env: ManagerBasedRlEnv,
    target_height: float,
    std: float = 0.04,
    gate_lo: float = math.radians(260.0),
    gate_hi: float = math.radians(330.0),
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Broad height Gaussian times the completion gate."""
    asset: Entity = env.scene[asset_cfg.name]
    _update_roulade_accum(env, asset)
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    g = torch.exp(-((z - target_height) / std) ** 2)
    return g * _roulade_completion_gate(env, gate_lo, gate_hi, require_head=True)


def roulade_landing_sharp(
    env: ManagerBasedRlEnv,
    target_height: float,
    height_std: float = 0.015,
    upright_std: float = 0.3,
    gate_lo: float = math.radians(260.0),
    gate_hi: float = math.radians(330.0),
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Tight upright/height Gaussians times the completion gate."""
    asset: Entity = env.scene[asset_cfg.name]
    _update_roulade_accum(env, asset)
    quat = asset.data.root_link_quat_w
    tilt_sq = 2.0 * (quat[:, 1].pow(2) + quat[:, 2].pow(2))
    upright_g = torch.exp(-tilt_sq / (upright_std * upright_std))
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    height_g = torch.exp(-((z - target_height) / height_std) ** 2)
    gate = _roulade_completion_gate(env, gate_lo, gate_hi, require_head=True)
    return upright_g * height_g * gate


def roulade_stand_tax(
    env: ManagerBasedRlEnv,
    target_height: float,
    gate_lo: float = math.radians(260.0),
    gate_hi: float = math.radians(330.0),
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Self-negating height shortfall after roll completion (positive weight)."""
    asset: Entity = env.scene[asset_cfg.name]
    _update_roulade_accum(env, asset)
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    shortfall = torch.clamp(target_height - z, min=0.0)
    return -shortfall * _roulade_completion_gate(
        env, gate_lo, gate_hi, require_head=True
    )


def roulade_recovery_progress(
    env: ManagerBasedRlEnv,
    floor_z: float = 0.065,
    full_z: float = 0.105,
    rotation_weight: float = 0.55,
    height_weight: float = 0.30,
    upright_weight: float = 0.15,
    max_paid_rate: float = 2.0,
    regret_weight: float = 0.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Pay only new recovery potential after the rebound latch.

    ``score`` combines rotation unwind, height and uprightness. Its max-so-far
    frontier prevents rocking from being paid twice; a per-step rate cap makes
    faster recovery forfeit excess reward. A decrease from the previous score is
    charged as regret, while simply holding a stand pays zero. This removes the
    discounted-annuity incentive that produced the 6.94 rad/s whip.
    """
    asset: Entity = env.scene[asset_cfg.name]
    _update_roulade_accum(env, asset)
    score = _roulade_recovery_score(
        env,
        asset,
        floor_z=floor_z,
        full_z=full_z,
        rotation_weight=rotation_weight,
        height_weight=height_weight,
        upright_weight=upright_weight,
    )
    active = env._roulade_rebound_latch
    frontier = torch.maximum(
        env._roulade_recovery_frontier,
        torch.where(active, score, env._roulade_recovery_frontier),
    )
    new_paid = torch.clamp(frontier, 0.0, 1.0)
    improvement = torch.clamp(
        new_paid - env._roulade_recovery_paid, min=0.0
    )
    delta = torch.clamp(improvement, max=max_paid_rate * env.step_dt)
    regret = torch.clamp(
        env._roulade_last_recovery_score - score, min=0.0
    )

    env._roulade_recovery_frontier = frontier
    # Advance the accounting frontier even when the per-step payout is capped.
    # Otherwise a score -> regression -> same score cycle keeps collecting the
    # unpaid remainder of the old peak, which is exactly the farming the
    # max-so-far potential is meant to prevent.
    env._roulade_recovery_paid = torch.where(
        active, new_paid, env._roulade_recovery_paid
    )
    env._roulade_last_recovery_score = torch.where(
        active, score, env._roulade_last_recovery_score
    )
    return active.float() * (
        delta / env.step_dt - regret_weight * regret
    )


def roulade_recovery_cost(
    env: ManagerBasedRlEnv,
    full_z: float = 0.105,
    tilt_max_deg: float = 10.0,
    tilt_scale: float = 0.02,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Self-negating absolute cost for staying crumpled after rebound.

    The bounded recovery potential pays improvements and regrets regression, but
    a stationary heap can otherwise settle at its baseline and earn exactly zero.
    This term makes that basin net negative without reintroducing a standing
    annuity: height shortfall and tilt both vanish at the controlled stand, and
    the whole term is closed before the rebound latch.
    """
    asset: Entity = env.scene[asset_cfg.name]
    _update_roulade_accum(env, asset)
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    quat = asset.data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1].pow(2) + quat[:, 2].pow(2))
    tilt = torch.acos(torch.clamp(cos_tilt, -1.0, 1.0))
    shortfall = torch.clamp(full_z - z, min=0.0)
    tilt_excess = torch.clamp(tilt - math.radians(tilt_max_deg), min=0.0)
    cost = shortfall + tilt_scale * tilt_excess
    return -env._roulade_rebound_latch.float() * cost


def roulade_rise_velocity(
    env: ManagerBasedRlEnv,
    max_height: float = 0.125,
    gate_lo: float = math.radians(180.0),
    gate_hi: float = math.radians(260.0),
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Upward CoM velocity in the late-roll region; zero above ``max_height``."""
    asset: Entity = env.scene[asset_cfg.name]
    _update_roulade_accum(env, asset)
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    vz = torch.nan_to_num(asset.data.root_link_lin_vel_w[:, 2], nan=0.0)
    reward = torch.clamp(vz, min=0.0) * (z < max_height).float()
    return reward * _roulade_completion_gate(
        env, gate_lo, gate_hi, require_head=True
    )


def roulade_rebound_control(
    env: ManagerBasedRlEnv,
    min_speed: float = 0.25,
    target_speed: float = 0.80,
    max_speed: float = 2.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward a bounded reverse pitch rate and tax a violent rebound.

    The term is active only after the head pivot. A smooth window rewards
    ``-omega_y`` between ``min_speed`` and ``target_speed``; speed above
    ``max_speed`` receives an explicit quadratic cost (capped for PPO stability).
    It switches off once most of the rotation has unwound, so hovering at a
    constant reverse rate cannot farm it.
    """
    asset: Entity = env.scene[asset_cfg.name]
    _update_roulade_accum(env, asset)
    _roulade_state(env)
    omega_y = torch.nan_to_num(asset.data.root_link_ang_vel_b[:, 1], nan=0.0)
    speed = torch.clamp(-omega_y, min=0.0)

    rise = torch.clamp(
        (speed - min_speed) / max(target_speed - min_speed, 1e-6), 0.0, 1.0
    )
    rise = rise * rise * (3.0 - 2.0 * rise)
    fall = torch.clamp(
        (max_speed - speed) / max(max_speed - target_speed, 1e-6), 0.0, 1.0
    )
    fall = fall * fall * (3.0 - 2.0 * fall)
    excess = torch.clamp(speed - max_speed, min=0.0, max=2.0).pow(2)

    denom = torch.clamp(env._roulade_max, min=float(env._roulade_pivot_angle))
    rotation_recovery = torch.clamp(
        (env._roulade_max - env._roulade_accum) / denom, 0.0, 1.0
    )
    active = (
        env._roulade_pivot_latch
        & ~env._roulade_complete_paid
        & (rotation_recovery < 0.85)
    )
    return active.float() * (rise * fall - excess)


def roulade_completion_bonus(
    env: ManagerBasedRlEnv,
    stand_z: float = 0.105,
    tilt_max_deg: float = 10.0,
    omega_max: float = 1.0,
    min_rotation_recovery: float = 0.60,
    hold_steps: int = 5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """One-shot bonus for a controlled, held stand after a real rebound."""
    asset: Entity = env.scene[asset_cfg.name]
    _update_roulade_accum(env, asset)
    _roulade_state(env)

    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    quat = asset.data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1].pow(2) + quat[:, 2].pow(2))
    tilt = torch.rad2deg(torch.acos(torch.clamp(cos_tilt, -1.0, 1.0)))
    omega_y = torch.nan_to_num(asset.data.root_link_ang_vel_b[:, 1], nan=0.0)
    denom = torch.clamp(env._roulade_max, min=float(env._roulade_pivot_angle))
    rotation_recovery = torch.clamp(
        (env._roulade_max - env._roulade_accum) / denom, 0.0, 1.0
    )
    stable = (
        env._roulade_rebound_latch
        & (z >= stand_z)
        & (tilt <= tilt_max_deg)
        & (omega_y.abs() <= omega_max)
        & (rotation_recovery >= min_rotation_recovery)
    )

    step = int(getattr(env, "common_step_counter", 0))
    if step != env._roulade_last_stand_update_step:
        env._roulade_stand_steps = torch.where(
            stable, env._roulade_stand_steps + 1.0, torch.zeros_like(env._roulade_stand_steps)
        )
        env._roulade_last_stand_update_step = step
    complete = stable & (env._roulade_stand_steps >= hold_steps)
    newly_complete = complete & ~env._roulade_complete_paid
    env._roulade_complete_paid = env._roulade_complete_paid | newly_complete
    return newly_complete.float()


def roulade_pivot_dwell_penalty(
    env: ManagerBasedRlEnv,
    grace_steps: float = 5.0,
    ramp_steps: float = 20.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Positive cost for waiting at the pivot instead of initiating rebound."""
    asset: Entity = env.scene[asset_cfg.name]
    _update_roulade_accum(env, asset)
    _roulade_state(env)
    dwell = torch.clamp(
        (env._roulade_pivot_steps - grace_steps) / max(ramp_steps, 1e-6),
        0.0,
        1.0,
    )
    active = env._roulade_pivot_latch & ~env._roulade_rebound_latch
    return dwell * active.float()


def roulade_target_rate_penalty(
    env: ManagerBasedRlEnv,
    action_name: str = "joint_pos",
    max_target_step: float = 0.25,
) -> torch.Tensor:
    """Positive squared hinge cost on the largest joint-target jump.

    This measures the actual position target sent to the actuator, not just the
    policy's normalised action. The previous target is reset per environment so
    an episode boundary cannot create an artificial jump penalty.
    """
    _roulade_state(env)
    term = env.action_manager.get_term(action_name)
    target = torch.nan_to_num(
        term.raw_action * term.scale + term.offset, nan=0.0
    )
    known = env._roulade_target_initialized
    rate = torch.zeros(env.num_envs, device=env.device)
    if known.any():
        rate[known] = torch.amax(
            torch.abs(target[known] - env._roulade_prev_target[known]), dim=-1
        )
    excess = torch.clamp(rate - max_target_step, min=0.0).pow(2)
    env._roulade_prev_target = target.clone()
    env._roulade_target_initialized = torch.ones_like(known)
    return excess


def roulade_overspeed_penalty(
    env: ManagerBasedRlEnv,
    omega_max: float = 7.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Positive quadratic tax on whip-speed rotation in either direction."""
    asset: Entity = env.scene[asset_cfg.name]
    omega_y = torch.nan_to_num(asset.data.root_link_ang_vel_b[:, 1], nan=0.0)
    excess = torch.clamp(omega_y.abs() - omega_max, min=0.0)
    return excess.pow(2)


def roulade_flatness_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """(lateral-axis world-z)² — dense gradient toward a sagittal roll.

    Positive quantity; use a negative weight. Zero when standing, zero
    through an arbitrarily deep CLEAN forward roll (pure pitch keeps the
    lateral axis horizontal), up to 1 when tipped fully onto a shoulder.
    The accumulator's flatness gate makes side rolls unprofitable; this term
    adds the per-step gradient that steers back toward the plane.
    """
    asset: Entity = env.scene[asset_cfg.name]
    return torch.nan_to_num(_lateral_axis_z(asset.data.root_link_quat_w), nan=0.0).pow(2)


def roulade_sagittal_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Rotation out of the sagittal plane: body-frame ω_x² + ω_z² (positive;
    use a negative weight). ω_y is the roll axis and stays free."""
    asset: Entity = env.scene[asset_cfg.name]
    omega_b = asset.data.root_link_ang_vel_b
    return torch.nan_to_num(omega_b[:, 0].pow(2) + omega_b[:, 2].pow(2), nan=0.0)


def roulade_lateral_velocity_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Body-frame lateral (y) linear velocity² — keeps the roll straight."""
    asset: Entity = env.scene[asset_cfg.name]
    return torch.nan_to_num(asset.data.root_link_lin_vel_b[:, 1].pow(2), nan=0.0)


# ==============================================================================
# BallKick task — ball reset event, kick rewards, critic-only ball observations
# ==============================================================================
#
# Ported from the reference training repo. The two structural ideas worth
# restating here, because every function below follows from them:
#   • The ACTOR IS BLIND TO THE BALL. The printed duck has no ball sensing, so
#     an observation term for it would be un-deployable; placement error is
#     handled by the ±noise of the reset event instead. The critic does see the
#     ball (asymmetric actor-critic) so the value function can anticipate the
#     kick payoff.
#   • "Forward" is FROZEN AT RESET. The kick direction is stored per env when
#     the ball is placed, and the reward projects the ball velocity onto it.
#     Without that, a policy could turn after striking and keep collecting by
#     dribbling the ball in a circle.


def _ball_kick_dir(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Per-env world-frame kick direction (XY unit vector), lazily allocated.

    Set by ``reset_ball_in_front_of_foot`` to the robot's forward direction at
    episode reset. Frozen for the episode so the policy can't redefine "forward"
    by turning after the kick.
    """
    if not hasattr(env, "_ball_kick_dir_w"):
        env._ball_kick_dir_w = torch.zeros(env.num_envs, 2, device=env.device)
        env._ball_kick_dir_w[:, 0] = 1.0
    return env._ball_kick_dir_w


def episode_time_s(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Per-env seconds since the episode's reset (0 on the reset frame).

    ``episode_length_buf`` counts control steps, so this is the same clock the
    deployment slot window is measured against — the runtime hands the pipeline
    back ``KICK_WINDOW_S`` after the swap, and the env must score the kick over
    exactly that span or it optimises a gesture the robot never gets to finish.
    """
    return env.episode_length_buf.to(env.device).float() * env.step_dt


def reset_ball_in_front_of_foot(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    offset: tuple = (0.09, -0.042),
    noise_xy: float = 0.015,
    ball_radius: float = 0.035,
    asset_name: str = "ball",
):
    """Place the ball in front of the kicking foot; store the kick direction.

    ``offset`` is the nominal ball-center position in the robot's yaw frame.
    Measured on THIS print at HOME (robot_allcollisions.xml, STAND2 joints):
    the foot centers sit at y = ±0.041 and the toe tip at x ≈ 0.034, so
    (0.09, ∓0.042) puts a 35 mm-radius ball's rear surface at x = 0.055 — a
    21 mm clear gap, and still 6 mm clear at the worst noise draw. Spawning the
    ball ON the toe (the reference recipe's first attempt) let the solver eject
    it at reset: a free "kick" reward with no kick.

    ``noise_xy`` (uniform ± per axis) is the placement DR — the policy is BLIND
    to the ball, so this is what forces a swing that survives real-world aiming
    error.

    Reads the robot root from qpos directly (root_link_pos_w lags until the next
    forward()); must be registered AFTER reset_robot_joints / set_ground_state,
    because events run in dict insertion order and the ball position derives
    from the final robot pose.
    """
    if env_ids is None or len(env_ids) == 0:
        return
    env_ids = env_ids.to(env.device)
    robot: Entity = env.scene["robot"]
    ball: Entity = env.scene[asset_name]

    root = env.sim.data.qpos[env_ids][:, robot.indexing.free_joint_q_adr]
    qw, qx, qy, qz = root[:, 3], root[:, 4], root[:, 5], root[:, 6]
    yaw = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    cos_y, sin_y = torch.cos(yaw), torch.sin(yaw)

    n = len(env_ids)
    off = torch.tensor(offset, device=env.device, dtype=torch.float).repeat(n, 1)
    off += (torch.rand(n, 2, device=env.device) * 2.0 - 1.0) * noise_xy

    pose = torch.zeros(n, 7, device=env.device)
    pose[:, 0] = root[:, 0] + cos_y * off[:, 0] - sin_y * off[:, 1]
    pose[:, 1] = root[:, 1] + sin_y * off[:, 0] + cos_y * off[:, 1]
    pose[:, 2] = env.scene.terrain.env_origins[env_ids, 2] + ball_radius
    pose[:, 3] = 1.0  # identity quat
    ball.write_root_link_pose_to_sim(pose, env_ids)
    ball.write_root_link_velocity_to_sim(
        torch.zeros(n, 6, device=env.device), env_ids
    )

    kick_dir = _ball_kick_dir(env)
    kick_dir[env_ids, 0] = cos_y
    kick_dir[env_ids, 1] = sin_y


def _handover_anchor_table(env: ManagerBasedRlEnv, anchors) -> torch.Tensor:
    """(A, 14) float tensor of the anchor joint-offset rows, cached per env.

    ``anchors`` is the cfg's ``{name: per-servo offsets}`` table; only the values
    are used (the keys are there so the cfg can say where each row was measured).
    Cached on the env keyed by the table's CONTENT so a reset event does not
    rebuild a tensor from Python lists 50 times a second per env. Keyed by
    content and not by ``id(...)`` on purpose: the cfg hands out the same rows
    every call but builds the ``list``/``tuple`` wrapper afresh, and the id of a
    temporary is recyclable — a recycled id would silently serve another table.
    """
    rows = list(anchors.values()) if isinstance(anchors, dict) else list(anchors)
    key = tuple(tuple(row) for row in rows)
    cache = env.__dict__.setdefault("_handover_anchor_cache", {})
    table = cache.get(key)
    if table is None:
        table = torch.tensor(rows, device=env.device, dtype=torch.float)
        cache[key] = table
    return table


def _kick_state(env: ManagerBasedRlEnv) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-env (birth spread ‖Δq‖ vs HOME, kick-fired latch), lazily allocated.

    Written by ``set_kick_handover_state`` at reset (which is also the only place
    that clears the latch) and read by the ``kick_*`` metric terms.
    """
    dev = getattr(env, "_kick_birth_dev", None)
    if dev is None or dev.shape[0] != env.num_envs:
        dev = torch.zeros(env.num_envs, device=env.device)
        env._kick_birth_dev = dev
        env._kick_fired = torch.zeros(env.num_envs, device=env.device)
    return dev, env._kick_fired


def set_kick_handover_state(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    anchors: dict | list | None = None,
    scale_range: tuple[float, float] = (0.0, 0.0),
    noise_std: float = 0.0,
    velocity_range: tuple[float, float] = (0.0, 0.0),
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """Spawn the kick from a plausible HAND-OVER state instead of only from HOME.

    WHY this exists: the deployed kick checkpoint is an open-loop swing keyed to
    the observation its training reset produced (HOME ± the joint jitter). It
    was measured (2026-11-19, ``scripts/probe_ballkick_trigger.py --gate``) on
    the exported ONNX: the gate is a DIRECTION, not a radius — along its own row
    the swing still comes out of a stand (0.340 rad) or velstand (0.519 rad)
    hand-over, but out of the sitstand row it dies at 0.256 rad, a SMALLER
    displacement, dominated by a -0.25 rad neck_pitch. Those rows are the
    ``anchors`` table, and this event is what puts them into the training
    distribution.

    How (per reset env, on top of whatever ``reset_robot_joints`` left):
      * draw ``u`` UNIFORM in ``scale_range`` and add ``u * anchor`` for one
        anchor picked at random. Uniform, not annealed: the same argument the
        standup ``face_up_roll_max`` makes — keeping every difficulty represented
        in the batch is a built-in reverse curriculum, and it means a warm-start
        resume from the HOME-only checkpoint never loses the cold-start skill.
        ``u`` > 1 is allowed on purpose: the anchors are the MEASURED hand-over
        poses, and training only up to them leaves zero margin for a duck that
        stands differently on hardware.
      * ``noise_std``: Gaussian per servo joint on top of the lerp, so the batch
        never collapses onto a handful of discrete poses.
      * ``velocity_range``: uniform per-servo joint velocity. A hand-over arrives
        while the previous policy is still moving (and the runtime's blend ramp
        holds the old pose for a moment); a motionless birth hides that.
      * the result is clamped to the soft position limits, exactly like
        ``reset_joints_by_offset``, so a wide ``u`` cannot teleport a joint past
        its range of motion.

    Also books the kick metrics: ``‖q−HOME‖`` of the birth is stored per env and
    the fired latch is cleared, so ``kick_fired_rate`` / ``kick_birth_spread``
    can answer "from how far off HOME did this checkpoint still kick?" — the
    number that decides whether this curriculum worked, which the aggregate
    episode reward cannot (a mixed birth batch pays the cold-start bucket for
    free).

    Must run AFTER ``reset_robot_joints`` (it adds to those offsets) and BEFORE
    ``reset_ball`` (the ball is placed from the final pose).
    """
    if env_ids is None or len(env_ids) == 0:
        return
    env_ids = env_ids.to(env.device, dtype=torch.int)
    n = len(env_ids)
    asset: Entity = env.scene[asset_cfg.name]
    servo_ids = torch.tensor(_servo_joint_ids(env, asset), device=env.device, dtype=torch.long)

    pos = _servo_joint_pos(env, asset)[env_ids].clone()
    vel = _servo_joint_vel(env, asset)[env_ids].clone()

    lo, hi = float(scale_range[0]), float(scale_range[1])
    # The guard is "the spread reaches past zero", NOT "hi > lo": a degenerate
    # (a, a) range is a FIXED-spread draw and must still apply the anchors — the
    # trigger probe and any "stand exactly at the measured hand-over" session use
    # one, and silently skipping it there reads back as "the event does nothing".
    if anchors and max(lo, hi) > 0.0:
        table = _handover_anchor_table(env, anchors)
        rows = table[torch.randint(table.shape[0], (n,), device=env.device)]
        u = torch.rand(n, 1, device=env.device) * max(hi - lo, 0.0) + min(lo, hi)
        pos = pos + rows * u
    if noise_std > 0.0:
        pos = pos + torch.randn(n, pos.shape[1], device=env.device) * noise_std

    lo_v, hi_v = float(velocity_range[0]), float(velocity_range[1])
    if max(abs(lo_v), abs(hi_v)) > 0.0:  # same degenerate-range rule as the scale
        vel = vel + (
            torch.rand(n, vel.shape[1], device=env.device) * max(hi_v - lo_v, 0.0)
            + min(lo_v, hi_v)
        )

    limits = asset.data.soft_joint_pos_limits[env_ids][:, servo_ids]
    pos = pos.clamp(limits[..., 0], limits[..., 1])
    asset.write_joint_state_to_sim(pos, vel, joint_ids=servo_ids, env_ids=env_ids)

    dev, fired = _kick_state(env)
    dev[env_ids] = (pos - _servo_default_joint_pos(env, asset)[env_ids]).norm(dim=1)
    fired[env_ids] = 0.0


def _kick_latch(
    env: ManagerBasedRlEnv,
    asset_name: str,
    speed_threshold: float,
    window_s: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Update and return the (birth spread, fired) buffers of ``_kick_state``.

    "Fired" means the ball was moving forward along the frozen kick direction
    faster than ``speed_threshold`` at least once inside ``window_s`` — a touch
    that only nudges the ball is not a kick. Idempotent (the latch is a MAX), so
    several metric terms may call it in the same step.
    """
    ball: Entity = env.scene[asset_name]
    vel_xy = ball.data.root_link_lin_vel_w[:, :2]
    fwd = torch.nan_to_num((vel_xy * _ball_kick_dir(env)).sum(dim=1), nan=0.0)
    hit = fwd >= speed_threshold
    if window_s is not None:
        hit = hit & (episode_time_s(env) < window_s)
    dev, fired = _kick_state(env)
    fired = torch.maximum(fired, hit.float())
    env._kick_fired = fired
    return dev, fired


def kick_fired_rate(
    env: ManagerBasedRlEnv,
    asset_name: str = "ball",
    speed_threshold: float = 0.4,
    window_s: float | None = None,
    min_birth_dev: float = 0.0,
) -> torch.Tensor:
    """Episode success: fraction of envs that kicked, broadcast to all envs.

    ``min_birth_dev`` restricts the fraction to the WARM bucket (births at least
    that far from HOME, in rad over the 14 servos) — the number the fixed gate
    has to move. An empty bucket reports 0.0, which is the honest reading of
    "the curriculum has not opened this gate yet".
    """
    dev, fired = _kick_latch(env, asset_name, speed_threshold, window_s)
    mask = dev >= min_birth_dev
    num = mask.sum()
    rate = torch.where(
        num > 0, (fired * mask.float()).sum() / num.to(fired.dtype), torch.zeros_like(fired[0])
    )
    # Broadcast, do not .item(): the metrics run every control step and a sync
    # per step per term is pure loss. See the MetricsManager hot-loop notes.
    return rate.repeat(env.num_envs)


def kick_birth_spread(
    env: ManagerBasedRlEnv,
    asset_name: str = "ball",
    speed_threshold: float = 0.4,
    window_s: float | None = None,
    stat: str = "mean",
    only_fired: bool = False,
) -> torch.Tensor:
    """Birth spread ‖q−HOME‖ (rad, 14 servos) — of every birth, or of the ones
    that actually kicked.

    ``only_fired=False`` logs what the curriculum is currently spawning (a
    flat 0.05 says the hand-over stages never ran). ``only_fired=True`` logs the
    reach of the checkpoint: its ``stat="max"`` curve is the in-training cousin
    of the probe's per-anchor gate, and it is the number to read before
    re-deploying. Note the cut is by RADIUS while the real gate is directional
    (see ``set_kick_handover_state``): a rising curve here is necessary, not
    sufficient — the probe on the exported onnx is what closes the case.
    """
    dev, fired = _kick_latch(env, asset_name, speed_threshold, window_s)
    values = dev[fired > 0.5] if only_fired else dev
    if values.numel() == 0:
        return torch.zeros(env.num_envs, device=env.device)
    if stat == "max":
        out = values.max()
    elif stat == "mean":
        out = values.mean()
    else:
        raise ValueError(f"unknown kick_birth_spread stat '{stat}', expected mean or max")
    return out.repeat(env.num_envs)


def ball_forward_velocity(
    env: ManagerBasedRlEnv,
    asset_name: str = "ball",
    max_speed: float = 5.0,
    window_s: float | None = None,
) -> torch.Tensor:
    """Ball XY velocity along the per-env kick direction, clamped to [0, max].

    Dense and linear-in-speed up to ``max_speed``: every extra bit of forward
    ball speed pays more every step the ball keeps rolling, so exploration
    nudges bootstrap the kick with no peak-detection machinery. Backward /
    lateral ball motion earns 0 rather than a penalty — a mis-hit shouldn't
    scare the policy away from contacting the ball at all.

    With ``max_speed`` set to a TARGET speed (rather than a large cap), pair
    with ``ball_speed_overshoot_penalty``: the reward saturating at the target
    alone does NOT remove "harder is better" — a harder kick keeps the ball
    at/above the cap for more steps, so the rolling-time integral still grows
    with strike speed. The overshoot penalty is what makes the target the
    actual optimum.

    ``window_s`` cuts both ball terms off after this much episode time, which
    makes the deployment gesture window part of the MDP instead of a runtime
    detail: the payoff for a kick only exists while the slot still owns the
    pipeline, so kicking as early as the state allows is the argmax for EVERY
    birth state (including a warm hand-over that has to re-balance first).
    """
    ball: Entity = env.scene[asset_name]
    vel_xy = ball.data.root_link_lin_vel_w[:, :2]
    fwd = (vel_xy * _ball_kick_dir(env)).sum(dim=1)
    value = torch.nan_to_num(fwd, nan=0.0).clamp(0.0, max_speed)
    if window_s is not None:
        value = value * (episode_time_s(env) < window_s).float()
    return value


def ball_speed_overshoot_penalty(
    env: ManagerBasedRlEnv,
    asset_name: str = "ball",
    target_speed: float = 1.0,
    max_penalty: float = 5.0,
    window_s: float | None = None,
) -> torch.Tensor:
    """Ball forward speed in excess of ``target_speed`` (linear, ≥ 0).

    Companion to ``ball_forward_velocity`` for a target-speed kick: below the
    target this is 0 (the capped linear reward provides the upward gradient);
    above it, each m/s of overshoot costs linearly every step it persists.
    Keep this term's |weight| BELOW the capped reward's weight so the combined
    landscape peaks at the target with a gentler slope on the overshoot side —
    erring slightly hard must stay cheaper than not kicking at all.

    ``window_s`` must match the window given to ``ball_forward_velocity``:
    tax the overshoot exactly while the payoff is being collected, never after
    it (a late-only tax would push the optimum out of the gesture window).
    """
    ball: Entity = env.scene[asset_name]
    vel_xy = ball.data.root_link_lin_vel_w[:, :2]
    fwd = (vel_xy * _ball_kick_dir(env)).sum(dim=1)
    over = torch.nan_to_num(fwd, nan=0.0) - target_speed
    value = over.clamp(0.0, max_penalty)
    if window_s is not None:
        value = value * (episode_time_s(env) < window_s).float()
    return value


def single_foot_grounded_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str,
) -> torch.Tensor:
    """Binary reward: 1 while the sensed foot touches the terrain.

    Single-foot variant of ``feet_grounded_reward`` — used to pin the SUPPORT
    foot during the kick (anti-hop): swinging the kicking leg is free, lifting
    the other foot costs this reward every step. Returns the raw clamped contact
    count (not the /2 of the two-foot version), so the weight reads directly as
    reward-per-step while planted.
    """
    if sensor_name not in env.scene.sensors:
        return torch.zeros(env.num_envs, device=env.device)
    found = env.scene.sensors[sensor_name].data.found
    if found.dim() > 1:
        found = found.sum(dim=-1)
    return torch.clamp(found, 0.0, 1.0)


def ball_pos_in_base(
    env: ManagerBasedRlEnv,
    asset_name: str = "ball",
) -> torch.Tensor:
    """Ball position relative to the robot root, in the robot's base frame.

    CRITIC-ONLY observation (asymmetric actor-critic): the deployed policy has
    no ball sensing, so the actor must stay blind to the ball — the critic can
    still use it to predict the kick payoff.
    """
    robot: Entity = env.scene["robot"]
    ball: Entity = env.scene[asset_name]
    rel = ball.data.root_link_pos_w - robot.data.root_link_pos_w
    rot = matrix_from_quat(robot.data.root_link_quat_w)
    return torch.bmm(rot.transpose(1, 2), rel.unsqueeze(-1)).squeeze(-1)


def ball_vel_in_base(
    env: ManagerBasedRlEnv,
    asset_name: str = "ball",
) -> torch.Tensor:
    """Ball linear velocity in the robot's base frame. CRITIC-ONLY (see above)."""
    robot: Entity = env.scene["robot"]
    ball: Entity = env.scene[asset_name]
    rot = matrix_from_quat(robot.data.root_link_quat_w)
    vel = ball.data.root_link_lin_vel_w
    return torch.bmm(rot.transpose(1, 2), vel.unsqueeze(-1)).squeeze(-1)


# ==============================================================================
# VelStand task — walking and fall recovery in ONE policy
# ==============================================================================
#
# Ported from the reference training repo, where this env ran through seven
# training runs. The two ideas every function below follows from:
#   * A RECOVERY REWARD THAT IS ALSO PAID WHILE WALKING GETS FARMED. The
#     reference runs that gated positive recovery rewards on a LOW trunk paid
#     for sitting (z ~ 0.07, trunk upright), for lying down, and finally for a
#     head-tripod lean -- "gating a positive reward on a bad state rewards
#     entering the state". Recovery rewards therefore gate on TILT ONLY
#     (past 40 deg you are genuinely toppled, no comfortable pose reaches it),
#     and the two orientation/height terms are POTENTIAL-BASED (a per-step
#     delta), so holding any pose pays exactly zero.
#   * A FALL MUST NOT BE AN EPISODE END, BUT IT MUST NOT BE FREE EITHER. Once
#     the walk is trained the fall termination is switched off so a stumble
#     becomes recovery practice; `fallen_too_long` is the backstop that
#     recycles a failed attempt, and the crouch-reset below seeds the last mile
#     of a recovery directly, because a prone episode otherwise spends its
#     whole fallen budget getting TO the crouch and is recycled right there.
#
# Conventions kept from the rest of this module: trunk heights are measured
# against ``scene.env_origins`` (terrain-relative), joint writes go through the
# servo index view, and a NaN sim state is clamped to a benign value rather
# than allowed to reach the policy.


def feet_air_time_upright(
    env: ManagerBasedRlEnv,
    gate_tilt_above_deg: float = 40.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    **air_time_kwargs,
) -> torch.Tensor:
    """The velocity template's feet_air_time, zeroed while FALLEN (tilt > gate).

    Velstand lesson (reference run 1/2/4): a robot lying on its trunk can still
    tap its feet rhythmically through the air-time window -- the observed "lies
    there shaking a leg" exploit, which pays the walk's biggest gait bonus
    without a single step. Air time only means something while upright, so the
    term is multiplied by (1 - fallen) instead of re-tuned.
    """
    from mjlab.tasks.velocity.mdp import feet_air_time as _template_air_time

    reward = _template_air_time(env, **air_time_kwargs)
    asset: Entity = env.scene[asset_cfg.name]
    upright = 1.0 - _fallen_mask(env, asset, 0.0, gate_tilt_above_deg)
    return reward * upright


def fallen_too_long(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    gate_z_below: float = 0.10,
    gate_tilt_above_deg: float = 40.0,
    max_duration_s: float = 5.0,
) -> torch.Tensor:
    """Terminate envs that have been CONTINUOUSLY fallen for ``max_duration_s``.

    The recovery backstop. Once the fall termination is disabled by curriculum
    a failed recovery would otherwise farm the recovery rewards for the whole
    (20 s) episode and starve the walking data -- the reference audit measured
    only ~25 % clean walking. This gives every fall one fair attempt window,
    then recycles the env.

    Unlike the REWARDS, this gate may use trunk HEIGHT as well as tilt: nothing
    is being paid here, so a low-z condition can only cost an episode, never
    open a farming loophole. It does mean a sitter is recycled (z ~ 0.07).
    The timer is per-env and cleared on reset, so a fresh episode starts clean.
    """
    asset: Entity = env.scene[asset_cfg.name]
    fallen = _fallen_mask(env, asset, gate_z_below, gate_tilt_above_deg).bool()
    if not hasattr(env, "_fallen_timer_s"):
        env._fallen_timer_s = torch.zeros(env.num_envs, device=env.device)
    # Freshly reset envs start with a clean timer.
    env._fallen_timer_s[env.episode_length_buf <= 1] = 0.0
    env._fallen_timer_s = torch.where(
        fallen, env._fallen_timer_s + env.step_dt, torch.zeros_like(env._fallen_timer_s)
    )
    return env._fallen_timer_s >= max_duration_s


def set_random_prone_orientation(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    face_down_prob: float = 0.5,
    omega_range: tuple = (0.0, 0.0),
):
    """Drop the selected envs flat on the floor with random yaw, joints untouched.

    Face-down (belly): +90 deg pitch -> quat = [ s*cy, -s*sy,  s*cy, s*sy]
    Face-up   (back)  : -90 deg pitch -> quat = [ s*cy,  s*sy, -s*cy, s*sy]
    with cy/sy the half-angle cos/sin of the sampled yaw and s = sqrt(2)/2.

    ``face_down_prob`` is a curriculum knob: the reference recipe starts at 1.0
    (belly-down only, the easier recovery) and anneals towards 0.5, because the
    on-the-back flip is the harder half.

    Deliberately ORIENTATION-ONLY -- the joints stay wherever ``reset_robot_joints``
    left them (HOME) and the trunk height is written by the caller, which needs
    it for the terrain-origin fix. The tutorial standup env's fallen birth is
    different from this one: it tucks the legs and adds 1.5-3 rad/s of pitch
    rate, because an OPEN-LOOP search never crosses a recovery gate from the
    passive birth (see microduck_standup_env_cfg). That is a statement about
    exploration, not about the state: the shipped standup checkpoint gets up
    from exactly this birth closed loop 100 % of the time, and velstand's prone
    slice arrives at iteration 1500+ on top of a walk policy that can already
    stand.
    """
    if env_ids is None or len(env_ids) == 0:
        return
    env_ids = env_ids.to(env.device, dtype=torch.int)
    num = len(env_ids)

    yaw = torch.rand(num, device=env.device) * 2 * np.pi - np.pi
    cy = torch.cos(yaw * 0.5)
    sy = torch.sin(yaw * 0.5)
    s = 2.0 ** -0.5  # sqrt(2)/2

    face_down = torch.stack([s * cy, -s * sy, s * cy, s * sy], dim=1)
    face_up = torch.stack([s * cy, s * sy, -s * cy, s * sy], dim=1)

    mask = torch.rand(num, device=env.device) < face_down_prob  # True -> face-down
    new_quat = torch.where(mask.unsqueeze(1), face_down, face_up)

    # Freejoint qpos layout [x, y, z, qw, qx, qy, qz, ...]: columns 3:7 are the
    # orientation, and qvel 0:6 (linear + angular) must be wiped or the env
    # inherits the velocity of whatever it was doing before the teleport.
    env.sim.data.qpos[env_ids, 3:7] = new_quat
    env.sim.data.qvel[env_ids, :6] = 0.0

    # Fall-momentum birth (run-8 fix, 2026-11-18). The original docstring
    # argued that velstand's prone slice does NOT need the standup task's
    # fallen_omega_range because it "arrives on top of a walk policy that can
    # already stand". The run-7 closed-loop probe falsified that: from this
    # exact passive birth, 0 / 128 envs ever tipped under 90 deg in 20 s (apex
    # z pinned at the PRONE_Z ceiling 0.065 m) -- a PPO walker does not spend
    # its exploration on a state it only reaches 30 % of the time. A positive
    # pitch rate about the body +y axis (free-joint qvel column 4) makes the
    # prone slice arrive ROLLING, the same non-degenerate start that lets the
    # standup recovery bootstrap; zero keeps the passive placement untouched.
    lo_w, hi_w = float(omega_range[0]), float(omega_range[1])
    if hi_w > lo_w:
        env.sim.data.qvel[env_ids, 4] = (
            torch.rand(num, device=env.device) * (hi_w - lo_w) + lo_w
        )


# Deep-crouch anchor: the mid-recovery basin a real run gets STUCK in -- knees
# folded under the body, trunk pitched forward, feet flat. The values extend the
# HOME zig-zag (hip forward / knee back / ankle forward, per the SIT keyframe
# fold directions of this print) to deep flexion, inside the +-1.57 rad joint
# limits. hip_yaw / hip_roll / neck stay at HOME.
#
# These are the same six angles as the standup env's FALLEN_TUCK_OVERRIDES at
# servo indices 2/3/4 (left) and 11/12/13 (right); written by name here because
# the reset lerps from the model's own defaults and must not depend on the
# 14-slot layout.
_CROUCH_ANCHOR_BY_NAME = {
    "left_hip_pitch": -1.15,
    "left_knee": 1.25,
    "left_ankle": 1.05,
    "right_hip_pitch": 1.15,
    "right_knee": -1.25,
    "right_ankle": -1.05,
}


def set_random_crouch_state(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    depth_min: float = 0.35,
    depth_max: float = 1.0,
    pitch_max_deg: float = 55.0,
    joint_noise: float = 0.12,
    z_stand: float = 0.115,
    z_deep: float = 0.06,
):
    """Reset the selected envs into a random MID-recovery crouch.

    The reverse curriculum for the last mile (reference velstand run-5 lesson):
    a prone episode gets most of the way up and stops in a deep crouch just past
    the gates, because that mile is where the dense terms go flat -- and it is
    also where ``fallen_too_long`` recycles the env, so the crouch -> stand mile
    receives almost no on-policy data at all. Seeding resets ACROSS that mile
    (depth lambda uniform in [depth_min, depth_max] between standing and the
    deep-crouch anchor, trunk pitch and z scaled with lambda) makes the frontier
    dense from step 0 of the episode.
    """
    if env_ids is None or len(env_ids) == 0:
        return
    env_ids = env_ids.to(env.device, dtype=torch.long)
    num = len(env_ids)
    asset: Entity = env.scene[asset_cfg.name]

    lam = torch.rand(num, device=env.device) * (depth_max - depth_min) + depth_min

    # Joints: lerp HOME -> anchor on the leg pitch chain, uniform noise on the
    # SERVO joints only (passive_* backlash hinges have +-1 deg ranges, noise
    # there would spawn them pinned outside their limits).
    joints = asset.data.default_joint_pos[env_ids].clone()
    for name, anchor in _CROUCH_ANCHOR_BY_NAME.items():
        ids, _ = asset.find_joints(f"^{name}$")
        j = ids[0]
        joints[:, j] = joints[:, j] + lam * (anchor - joints[:, j])
    noise_mask = torch.zeros(joints.shape[1], device=joints.device)
    noise_mask[_servo_joint_ids(env, asset)] = 1.0
    joints += (torch.rand_like(joints) * 2 - 1) * joint_noise * noise_mask

    # Base orientation: forward pitch scaled with depth (the stuck basin is a
    # forward crouch from both fall directions), random yaw, small roll noise.
    pitch = lam * math.radians(pitch_max_deg) \
        + (torch.rand(num, device=env.device) * 2 - 1) * math.radians(10.0)
    pitch = torch.clamp(pitch, min=math.radians(5.0))
    roll = (torch.rand(num, device=env.device) * 2 - 1) * math.radians(8.0)
    yaw = torch.rand(num, device=env.device) * 2 * np.pi - np.pi
    cy = torch.cos(yaw * 0.5); sy = torch.sin(yaw * 0.5)
    cp = torch.cos(pitch * 0.5); sp = torch.sin(pitch * 0.5)
    cr = torch.cos(roll * 0.5); sr = torch.sin(roll * 0.5)
    # ZYX intrinsic Euler -> quaternion (yaw * pitch * roll), as in
    # set_random_ground_state's sitting branch.
    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    quat = torch.stack([qw, qx, qy, qz], dim=1)

    # Trunk height scaled with depth, small upward margin to settle cleanly.
    # Terrain-relative like every other height write in this module (see the
    # note in set_random_ground_state): on the plane the origin is exactly 0.0,
    # on rough ground an absolute z would bury the crouch in a tall patch.
    z = z_stand + lam * (z_deep - z_stand) \
        + torch.rand(num, device=env.device) * 0.01
    z = z + env.scene.env_origins[env_ids, 2]

    env.sim.data.qpos[env_ids, 2] = z
    env.sim.data.qpos[env_ids, 3:7] = quat
    env.sim.data.qpos[env_ids, 7:] = joints
    env.sim.data.qvel[env_ids, :] = 0.0


def maybe_set_random_prone_orientation(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    prone_prob: float = 0.0,
    face_down_prob: float = 0.5,
    prone_z_min: float = 0.20,
    prone_z_max: float = 0.25,
    crouch_prob: float = 0.0,
    omega_range: tuple = (0.0, 0.0),
):
    """Override the (upright) reset with a prone or crouched birth for a slice.

    Runs AFTER mjlab's ``reset_base``, so it only has to overwrite the trunk
    pose: with probability ``prone_prob`` an env becomes prone (and
    ``face_down_prob`` picks belly vs back among those), with probability
    ``crouch_prob`` it lands in a random mid-recovery crouch, and the rest of
    the batch keeps the clean upright walking start. The one draw partitions
    the envs into EXCLUSIVE slices, so the walking data share is bounded from
    below by construction -- the reference runs capped prone at 45 % after a
    2/3-prone mix starved the walk down to ~25 % of experience.

    The prone slice also gets a z override: the walker's spawn height (~0.125)
    would drive the head through the ground at 90 deg pitch, and the function
    defaults (0.20-0.25) are a 15-20 cm free fall that opens every prone episode
    with an uncontrolled impact (a real audit bug, fixed here by passing the
    measured resting band instead -- see PRONE_Z in the standup cfg).
    """
    if prone_prob <= 0.0 and crouch_prob <= 0.0:
        return
    # env_ids=None means "all envs": mjlab's initial global reset passes None,
    # and the early return the reference had here silently skipped prone init
    # for the whole very first batch.
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    if len(env_ids) == 0:
        return
    env_ids_t = (
        env_ids.to(env.device, dtype=torch.long)
        if isinstance(env_ids, torch.Tensor)
        else torch.tensor(env_ids, device=env.device, dtype=torch.long)
    )
    # One draw partitions envs into exclusive prone / crouch / untouched slices.
    u = torch.rand(len(env_ids_t), device=env.device)
    selected = env_ids_t[u < prone_prob]
    crouch_selected = env_ids_t[(u >= prone_prob) & (u < prone_prob + crouch_prob)]
    if len(selected) > 0:
        set_random_prone_orientation(
            env, selected, asset_cfg=asset_cfg, face_down_prob=face_down_prob,
            omega_range=omega_range,
        )
        # Terrain-relative, for the same reason as the crouch reset above.
        z = (
            torch.rand(len(selected), device=env.device) * (prone_z_max - prone_z_min)
            + prone_z_min
        )
        env.sim.data.qpos[selected, 2] = z + env.scene.env_origins[selected, 2]
    if len(crouch_selected) > 0:
        set_random_crouch_state(env, crouch_selected, asset_cfg=asset_cfg)


def termination_param_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    term_name: str,
    param_stages: list[dict],
) -> torch.Tensor:
    """Mutate a termination term's params at scheduled steps.

    Termination-param analogue of ``event_param_curriculum`` / ``reward_param_curriculum``,
    and needed for the same reason: velstand's Phase 1 -> 2 switch DISABLES a
    termination mid-run (a fall stops ending the episode and becomes recovery
    training), and that is a parameter change, not a term change.

    Why this helper has to exist at all: ``TerminationManager`` keeps its own
    deepcopy of the cfg dict, so editing ``env.cfg.terminations`` is a silent
    no-op -- the live ``_term_cfgs`` entry must be patched by index.

    ``param_stages``: list of ``{step: int, params: dict}``, shallow-merged into
    the live term params at the latest stage whose step has passed. Returns the
    first numeric value for logging. If the term is absent (play mode deletes
    it outright, since no curriculum runs there) this is a no-op returning 0.
    """
    del env_ids
    tm = env.termination_manager
    if term_name not in tm._term_names:
        # Term was removed (e.g. play mode disables the fall termination).
        return torch.tensor(0.0)
    idx = tm._term_names.index(term_name)
    term_cfg = tm._term_cfgs[idx]

    current = param_stages[0]["params"]
    for stage in param_stages:
        if env.common_step_counter >= stage["step"]:
            current = stage["params"]
    term_cfg.params.update(current)

    first_val = next(iter(current.values()))
    return torch.tensor(float(first_val) if isinstance(first_val, (int, float)) else 0.0)
