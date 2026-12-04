# Copyright 2026 Marc Duclusaud

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:

#     http://www.apache.org/licenses/LICENSE-2.0

"""Microduck velocity environment.

61D observation contract (shared with the full microduck_rl / robotd runtime):
  actor obs = base_ang_vel(3) + projected_gravity(3) + joint_pos(14)
            + joint_vel(14) + last_action(14) + command(13)
  command(13) = twist(3) + head_pose(4) + body_pose(6)

IMU terms are computed in the TRUNK body frame with a per-env constant
mounting-misalignment randomization (±6 deg), NOT in the baked BNO080 sensor
frame: the deployment rotates the raw sensor reading back to trunk frame before
building the observation. Head-pose commands (deltas from the STAND2 HOME, in
rad) are tracked as a primary objective; the body-pose slot is kept alive with
zero ranges/weight for obs-shape parity.
"""

import math

import mujoco as _mujoco
import numpy as np
from copy import deepcopy

import mjlab.terrains as terrain_gen
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from mjlab_microduck.robot.microduck_constants import MICRODUCK_ROBOT_CFG
from mjlab.rl import (
    RslRlModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.envs.mdp import dr

from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv

from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg

from mjlab.envs.mdp import dr
from mjlab.envs.mdp.terminations import root_height_below_minimum  # noqa: F401 (stock, absolute-z variant)

from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.scene import SceneCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.viewer import ViewerConfig
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import (
    RslRlModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, ObjRef, TerrainHeightSensorCfg, RingPatternCfg

from mjlab_microduck.tasks.mdp import (
    reward_based_staged_curriculum,
    reward_based_curriculum,
    step_based_staged_curriculum,
    set_command_velocity,
    set_stepping_parameters,
    set_push_parameters,
    no_stepping_penalty,
    feet_distance_penalty,
    penalize_stepping_while_standing,
    stepping_curriculum,
    UniformVelocityCommandWithRotation,
    action_target_limits_l2,
    base_ang_vel_imu_misaligned,
    projected_gravity_imu_misaligned,
    UniformPoseCommandCfg,
    head_pose_tracking,
    head_pose_bias_penalty,
    pose_command_range_curriculum,
    reward_weight,
    root_height_below_terrain_minimum,
    expand_bam_friction_fields,
    randomize_bam_friction,
    upright as local_upright,
)

NUM_STEPS_PER_ENV = 24

# Train in the trunk body frame with a per-env constant IMU mounting-error
# randomization (mirrors microduck_rl). The deployment converts the raw BNO080
# reading back to trunk frame with the inverse of constants.IMU_MOUNT_QUAT, so
# the systematic mount angle is NOT a training-time observation feature; the ±6°
# random axis only covers residual calibration error.
ENABLE_IMU_ORIENTATION_RANDOMIZATION = True
IMU_ORIENTATION_RANDOMIZATION_ANGLE = 6.0

# Head/body pose command tracking (rad deltas from the STAND2 HOME for head;
# the body slot is carried at ~0 range / zero weight for 61D shape parity).
HEAD_POSE_CMD_RESAMPLE_S = (2.0, 5.0)
BODY_POSE_CMD_RESAMPLE_S = (2.0, 5.0)

# Per-joint final head command caps. These are policy command deltas from HOME,
# not mechanical joint limits; the values match the production command envelope.
# Initial ranges are small so the neurons stay alive.
HEAD_POSE_RANGE_FINAL = ((-1.10, 1.10), (-1.10, 1.10), (-1.40, 1.40), (-0.31, 0.31))

# ---------------------------------------------------------------------------
# Rough terrain (``rough=True`` variants of every task).
#
# Much gentler than mjlab's default ROUGH_TERRAINS_CFG: this robot can only lift
# its feet ~1-2 cm, so steps are capped at 1.5 cm and slopes at ~5.7 deg. Nothing
# here needs new hardware or new sensors: the actor observation stays the 61D
# contract because the ``height_scan`` terms are deleted from BOTH groups below,
# and the terrain height only reaches the rewards through the ``foot_height_scan``
# ray sensor (mirrors microduck_rl, which deletes height_scan for flat AND rough
# alike).
# ---------------------------------------------------------------------------
MICRODUCK_ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    sub_terrains={
        # 25% of the patches stay flat, so a rough run never loses the gait it
        # already has and keeps a clean-baseline measurement in the batch.
        "flat": terrain_gen.BoxFlatTerrainCfg(proportion=0.25),
        "pyramid_stairs": terrain_gen.BoxPyramidStairsTerrainCfg(
            proportion=0.25,
            step_height_range=(0.0, 0.015),  # max 1.5 cm (vs 10 cm default)
            step_width=0.15,
            platform_width=2.0,
            border_width=1.0,
        ),
        # NOTE: BoxInvertedPyramidStairsTerrainCfg is deliberately NOT used here.
        # It sets env_origin_z to the pit bottom (negative), so resets land the
        # root at z = 0.12 + env_origin_z ~ -0.10 m -- i.e. below the pit floor --
        # and the robot falls through the ground. Same reason in microduck_rl.
        # Uneven cobblestone-like ground: random per-cell height offsets.
        # grid_width=0.12 on an 8 m patch = 66x66 = 4356 boxes/patch -> ~261 K
        # total -> OOM. 0.45 m gives 17x17 = 289 boxes/patch -> ~17 K total.
        # Must not divide evenly into the terrain size (8.0 m): 0.45 x 17 = 7.65 OK.
        "random_grid": terrain_gen.BoxRandomGridTerrainCfg(
            proportion=0.30,
            grid_width=0.45,
            grid_height_range=(0.0, 0.010),  # max 1 cm
            platform_width=1.5,
        ),
        # Gentle heightfield slopes with a flat platform on TOP: the robot spawns
        # on the platform and walks down/up/across the slope as commands
        # resample. slope_range is rise/run: 0.03 -> 0.10 ~ 1.7 deg -> 5.7 deg.
        # vertical_scale=0.001 keeps the heightfield quantisation at 1 mm so a
        # gentle slope stays smooth instead of becoming a staircase of 5 mm ledges.
        "pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.20,
            slope_range=(0.03, 0.10),
            platform_width=2.0,
            vertical_scale=0.001,
        ),
    },
    add_lights=False,
)


def _soften_terrain_contacts(spec: _mujoco.MjSpec) -> None:
    """Soften terrain box geom contacts to reduce edge-contact NaN instability.

    Box terrains place adjacent geoms at different heights. The hard edges where
    the height changes destabilise the contact solver when a foot lands on them,
    which can produce impulsive NaN forces.

    Doubling the solref time constant (0.02 -> 0.04 s) makes the contact springs
    2x softer -- enough to damp the instability without noticeably changing the
    macro-level walking physics. Applied to every geom of the "terrain" body,
    which holds all boxes generated by TerrainGenerator.
    """
    body = spec.body("terrain")
    count = 0
    for geom in body.geoms:
        geom.solref = [0.04, 1.0]  # 2x softer time constant (default: 0.02)
        geom.solimp = [0.85, 0.95, 0.001, 0.5, 2.0]  # slightly softer impedance
        count += 1
    print(f"[rough terrain] spec_fn: softened {count} terrain geoms (solref=0.04)")


# Legacy constants of the 51D mounted-frame contract — kept for reference only;
# the 61D cfgs below no longer use them.
BNO080_MOUNT_QUAT = (0.7071068, 0.0, 0.7071068, 0.0)
BNO080_IMU_DELAY_MAX_LAG = 1
MICRODUCK_TRUNK_BODY = "trunk_base"
MICRODUCK_IMU_BODY = MICRODUCK_TRUNK_BODY

SCENE_CFG = SceneCfg(
    terrain=TerrainEntityCfg(
        terrain_type="plane",
        terrain_generator=None,
        max_init_terrain_level=0,
    ),
    num_envs=1,
    extent=2.0,
    entities={"robot": MICRODUCK_ROBOT_CFG},
)

VIEWER_CONFIG = ViewerConfig(
    origin_type=ViewerConfig.OriginType.ASSET_BODY,
    entity_name="robot",
    body_name=MICRODUCK_TRUNK_BODY,
    distance=3.0,
    elevation=-15.0,
    azimuth=90.0,
)

SIM_CFG = SimulationCfg(
    mujoco=MujocoCfg(
        timestep=0.005,
        iterations=10,
        ls_iterations=20,
        ccd_iterations=100,
    ),
    # nconmax=256,
    # njmax=1024,
)

def make_microduck_velocity_env_cfg(play: bool = False, rough: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_velocity_env_cfg()

    cfg.viewer = deepcopy(VIEWER_CONFIG)
    cfg.sim = deepcopy(SIM_CFG)
    cfg.scene = deepcopy(SCENE_CFG)

    foot_site_names = ["left_foot", "right_foot"]

    #---------------------------- Sensors ---------------------------
    feet_ground_sensor_cfg = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(
            mode="geom",
            pattern=r"^(left_foot_collision|right_foot_collision)$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )

    foot_height_scan_cfg = TerrainHeightSensorCfg(
        name="foot_height_scan",
        frame=tuple(ObjRef(type="site", name=s, entity="robot") for s in foot_site_names),
        pattern=RingPatternCfg.single_ring(radius=0.04, num_samples=2),
        ray_alignment="yaw",
        max_distance=1.0,
        exclude_parent_body=True,
        include_geom_groups=(0,),
        debug_vis=False,
    )

    self_collision_sensor_cfg = ContactSensorCfg(
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern=MICRODUCK_TRUNK_BODY, entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern=MICRODUCK_TRUNK_BODY, entity="robot"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )
    
    cfg.scene.sensors = (
        feet_ground_sensor_cfg,
        foot_height_scan_cfg,
        self_collision_sensor_cfg,
    )

    #---------------------------- Terrain ---------------------------
    # ``rough=True`` swaps the infinite flat plane for the gentle Microduck
    # terrain grid. Nothing else about the recipe changes: the 61D actor
    # observation, the reward stack and the domain randomisation are reused
    # verbatim, which is what lets a rough checkpoint drop into exactly the same
    # ``walk.onnx`` slot as a flat one.
    if not rough:
        cfg.scene.terrain.terrain_type = "plane"
        cfg.scene.terrain.terrain_generator = None
    else:
        cfg.scene.terrain.terrain_type = "generator"
        # deepcopy, not the module constant: the play branch below edits
        # curriculum / num_rows / num_cols in place, and mjlab's task registry
        # builds the train cfg and the play cfg from this very object. Sharing it
        # would let `play_env_cfg=...(play=True)` silently flatten the difficulty
        # ladder out of the registered TRAINING config.
        cfg.scene.terrain.terrain_generator = deepcopy(MICRODUCK_ROUGH_TERRAINS_CFG)

        # ``SCENE_CFG`` pins the spawn row to 0 because on a plane the field is
        # meaningless. On generated terrain it is not: row 0 is the EASIEST rung
        # of every column (step_height 0, grid height 0, slope 0.03), so without
        # this the "rough" run would train on flat-topped patches. 5 matches the
        # mjlab velocity default -- envs spread over rows 0..5 and the
        # terrain_levels curriculum below walks them up or down from there.
        cfg.scene.terrain.max_init_terrain_level = 5

        # Soften terrain box contacts: adjacent boxes at different heights make
        # hard edges that destabilise the contact solver and produce NaN forces.
        cfg.scene.spec_fn = _soften_terrain_contacts

        # The flat recipe's solver budget is too tight once the robot lies across
        # several boxes at once: contacts overflow, get silently dropped, and the
        # sudden decompression NaNs the step. Same budget the posture tasks
        # already carry for the same reason.
        cfg.sim.nconmax = 200
        cfg.sim.njmax = 1024
        cfg.sim.mujoco.iterations = 30  # was 10
        cfg.sim.mujoco.ls_iterations = 50  # was 20

        if play:
            # A 5x5 grid of randomly sampled patches: play mode is for eyeballing
            # one policy across many terrain types, not for climbing a difficulty
            # ladder.
            cfg.scene.terrain.terrain_generator.curriculum = False
            cfg.scene.terrain.terrain_generator.num_cols = 5
            cfg.scene.terrain.terrain_generator.num_rows = 5

    # Everything that measures height here is terrain-relative -- the mjlab reset
    # event adds ``scene.env_origins``, ``set_random_ground_state`` adds it too (the
    # full-size repo writes an absolute z there, which parks a fallen duck inside a
    # tall patch), the height rewards subtract it and ``fell_over`` gates on it. A
    # flat run is unchanged by all of that (origin z is exactly 0.0 on a plane); it
    # is what lets one recipe cover both ground types.

    #---------------------------- Actions ---------------------------
    dofs_filter = r"^(?!passive_).*"

    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = 1.0
    cfg.actions["joint_pos"].actuator_names = (dofs_filter,)

    #---------------------------- Observations ----------------------
    del cfg.observations["actor"].terms["base_lin_vel"]
    del cfg.observations["actor"].terms["height_scan"]
    del cfg.observations["critic"].terms["height_scan"]

    cfg.observations["actor"].terms["joint_pos"] = ObservationTermCfg(
        func=mdp.joint_pos_rel,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=(dofs_filter,))},
        noise=Unoise(n_min=-0.001, n_max=0.001),    
        delay_min_lag=0,
        delay_max_lag=0,
    )

    cfg.observations["actor"].terms["joint_vel"] = ObservationTermCfg(
        func=mdp.joint_vel_rel,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=(dofs_filter,))},
        noise=Unoise(n_min=-0.25, n_max=0.25),
        delay_min_lag=0,
        delay_max_lag=1,
    )

    # IMU-derived actor observations, TRUNK body frame (61D contract).
    # Delays/noises reproduce the measured external GY-BNO080 path: final bench
    # check 49.9 Hz reports, quat/gyro age ~12 ms, so a 0..1 control-step delay
    # matches the hardware. The systematic mount rotation is undone at the
    # source in the runtime; a per-env constant ±6° mounting-misalignment
    # randomization (applied inside the *_imu_misaligned funcs, actor only) only
    # covers residual calibration error. The critic keeps the true values.
    cfg.observations["actor"].terms["projected_gravity"] = deepcopy(cfg.observations["actor"].terms["projected_gravity"])
    cfg.observations["actor"].terms["base_ang_vel"] = deepcopy(cfg.observations["actor"].terms["base_ang_vel"])

    if ENABLE_IMU_ORIENTATION_RANDOMIZATION:
        av = cfg.observations["actor"].terms["base_ang_vel"]
        av.func = base_ang_vel_imu_misaligned
        av.params = {"max_angle_deg": IMU_ORIENTATION_RANDOMIZATION_ANGLE}
        g = cfg.observations["actor"].terms["projected_gravity"]
        g.func = projected_gravity_imu_misaligned
        g.params = {"max_angle_deg": IMU_ORIENTATION_RANDOMIZATION_ANGLE}
    else:
        cfg.observations["actor"].terms["base_ang_vel"].params = {}
        cfg.observations["actor"].terms["projected_gravity"].params = {}

    cfg.observations["actor"].terms["projected_gravity"].noise = Unoise(n_min=-0.01, n_max=0.01)
    cfg.observations["actor"].terms["base_ang_vel"].noise = Unoise(n_min=-0.03, n_max=0.03)

    cfg.observations["actor"].terms["base_ang_vel"].delay_min_lag = 0
    cfg.observations["actor"].terms["base_ang_vel"].delay_max_lag = BNO080_IMU_DELAY_MAX_LAG
    cfg.observations["actor"].terms["base_ang_vel"].delay_update_period = 64
    cfg.observations["actor"].terms["projected_gravity"].delay_min_lag = 0
    cfg.observations["actor"].terms["projected_gravity"].delay_max_lag = BNO080_IMU_DELAY_MAX_LAG
    cfg.observations["actor"].terms["projected_gravity"].delay_update_period = 64

    # Command observations appended AFTER velocity_command so the flattened
    # actor obs is [...(48), twist(3), head_pose(4), body_pose(6)] = 61D —
    # the layout the runtime (and microduck_rl policies) expect.
    for group in ("actor", "critic"):
        cfg.observations[group].terms["head_command"] = ObservationTermCfg(
            func=mdp.generated_commands,
            params={"command_name": "head_pose"},
        )
        cfg.observations[group].terms["body_command"] = ObservationTermCfg(
            func=mdp.generated_commands,
            params={"command_name": "body_pose"},
        )

    #---------------------------- Rewards ---------------------------
    cfg.rewards["track_linear_velocity"].params["std"] = np.sqrt(0.1)
    cfg.rewards["track_linear_velocity"].weight = 2.0

    cfg.rewards["track_angular_velocity"].params["std"] = np.sqrt(0.5)
    cfg.rewards["track_angular_velocity"].weight = 2.0

    std_standing = {
        r".*hip_yaw.*": 0.1,
        r".*hip_roll.*": 0.05,
        r".*hip_pitch.*": 0.15,
        r".*knee.*": 0.15,
        r".*ankle.*": 0.1,
    }

    std_walking = {
        r".*hip_yaw.*": 0.3,
        r".*hip_roll.*": 0.05,
        r".*hip_pitch.*": 0.4,
        r".*knee.*": 0.4,
        r".*ankle.*": 0.25,
    }

    walking_threshold = 0.01

    # The base pose reward is a leg-posture regularizer. Neck/head are steered by
    # head_pose_tracking; including them here would pull them back to HOME while
    # the tracking term pulls them toward the command, especially once the wide
    # command curriculum makes the tracking Gaussian saturate.
    cfg.rewards["pose"].params["asset_cfg"] = SceneEntityCfg(
        "robot", joint_names=(r"^(?!passive_|.*neck.*|.*head.*).*",)
    )
    cfg.rewards["pose"].params["std_standing"] = std_standing
    cfg.rewards["pose"].params["std_walking"] = std_walking
    cfg.rewards["pose"].params["std_running"] = std_walking
    cfg.rewards["pose"].params["walking_threshold"] = walking_threshold
    cfg.rewards["pose"].weight = 1.0

    cfg.rewards["upright"].func = local_upright
    cfg.rewards["upright"].params["asset_cfg"].body_names = (MICRODUCK_TRUNK_BODY,)
    cfg.rewards["upright"].params["pitch"] = 0.0
    cfg.rewards["upright"].params["std"] = np.sqrt(0.05)
    cfg.rewards["upright"].weight = 2.0
    
    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = (MICRODUCK_TRUNK_BODY,)
    cfg.rewards["body_ang_vel"].weight = -0.05

    cfg.rewards["angular_momentum"].weight = -0.02

    for reward_name in ["foot_clearance", "foot_slip"]:
        cfg.rewards[reward_name].params["asset_cfg"].site_names = foot_site_names

    cfg.rewards["foot_clearance"].params["command_threshold"] = walking_threshold
    cfg.rewards["foot_clearance"].params["target_height"] = 0.02

    cfg.rewards["foot_swing_height"].params["command_threshold"] = walking_threshold
    cfg.rewards["foot_swing_height"].params["target_height"] = 0.02

    cfg.rewards["air_time"].params["command_threshold"] = walking_threshold
    cfg.rewards["air_time"].params["threshold_min"] = 0.125
    cfg.rewards["air_time"].params["threshold_max"] = 0.300
    cfg.rewards["air_time"].weight = 3.0

    cfg.rewards["no_stepping"] = RewardTermCfg(
        func=no_stepping_penalty,
        weight=0.0,
        params={
            "sensor_name": feet_ground_sensor_cfg.name,
            "command_name": "twist",
            "command_threshold": walking_threshold,
        },
    )

    del cfg.rewards["soft_landing"]

    cfg.rewards["foot_slip"].params["command_threshold"] = walking_threshold
    cfg.rewards["foot_slip"].weight = -1.0

    cfg.rewards["action_rate_l2"].weight = -0.1
    cfg.rewards["action_target_limits_l2"] = RewardTermCfg(
        func=action_target_limits_l2,
        weight=-1.0,
        params={"action_name": "joint_pos", "overshoot": 0.3},
    )

    cfg.rewards["self_collisions"] = RewardTermCfg(
        func=mdp.self_collision_cost,
        weight=-1.0,
        params={"sensor_name": self_collision_sensor_cfg.name},
    )

    # Microduck nominal foot-site separation is about 0.072 m when standing.
    cfg.rewards["feet_distance"] = RewardTermCfg(
        func=feet_distance_penalty,
        weight=-1000.0,
        params={
            "min_dist": 0.05,
            "asset_cfg": SceneEntityCfg("robot", site_names=foot_site_names),
        },
    )

    # === Pose tracking rewards (61D contract) ===
    # head_pose: primary objective — std=0.5 per-joint Gaussian keeps gradient
    # alive as the curriculum widens (mean over the 4 neck/head joints).
    cfg.rewards["head_pose_tracking"] = RewardTermCfg(
        func=head_pose_tracking,
        weight=2.0,
        params={"command_name": "head_pose", "std": 0.5},
    )
    # Head droop fix (mirrors microduck_rl): do NOT tighten head_pose_tracking's
    # std — the escapable DC bias is priced separately via an EMA-L1 term,
    # ramped on after the gait exists (see the head_pose_bias_weight curriculum).
    cfg.rewards["head_pose_bias"] = RewardTermCfg(
        func=head_pose_bias_penalty,
        weight=0.0,
        params={"command_name": "head_pose", "tau_s": 1.0},
    )

    #---------------------------- Commands --------------------------
    # deepcopy the template command cfg: make_velocity_env_cfg() returns shared
    # mutable references across calls, and derived envs (stand) mutate
    # commands["twist"] in place — without this they would zero the ranges of
    # the velocity task's own cfg (mirrors microduck_rl).
    command = deepcopy(cfg.commands["twist"])
    cfg.commands["twist"] = command
    command.build = lambda env, _cmd=command: UniformVelocityCommandWithRotation(_cmd, env)
    command.viz.z_offset = 0.5

    command.rel_standing_envs = 0.1
    command.rel_heading_envs = 0.0
    command.rel_rotation_envs = 0.1

    command.ranges.lin_vel_x = (-0.25, 0.25)
    command.ranges.lin_vel_y = (-0.15, 0.15)
    command.ranges.ang_vel_z = (-0.375, 0.375)

    command.rotation_env_ang_vel_range = (-0.75, 0.75)
    command.rotation_min_ang_vel = 0.5

    # Head pose command: 4D deltas from HOME in joint order
    # (neck_pitch, head_pitch, head_yaw, head_roll). Tracked as a primary
    # reward; initial ranges are small so the input neurons are alive from
    # step 0 — the head_pose_range curriculum widens them to HEAD_POSE_RANGE_FINAL.
    # The zero bucket trains the deployment idle case ("hold the nominal pose").
    cfg.commands["head_pose"] = UniformPoseCommandCfg(
        resampling_time_range=HEAD_POSE_CMD_RESAMPLE_S,
        ranges=((-0.05, 0.05), (-0.05, 0.05), (-0.07, 0.07), (-0.015, 0.015)),
        zero_command_prob=0.1,
    )
    # Body pose command (6D delta from nominal standing): slot carried for
    # runtime obs-shape parity; tiny ranges, no tracking reward in this env.
    cfg.commands["body_pose"] = UniformPoseCommandCfg(
        resampling_time_range=BODY_POSE_CMD_RESAMPLE_S,
        ranges=(
            (-0.005, 0.005),  # x (m)
            (-0.005, 0.005),  # y (m)
            (-0.005, 0.005),  # z (m)
            (-0.05, 0.05),    # roll (rad)
            (-0.05, 0.05),    # pitch (rad)
            (-0.05, 0.05),    # yaw (rad)
        ),
        zero_command_prob=0.5,
    )

    #---------------------------- Events ----------------------------
    cfg.events["reset_base"].params["pose_range"]["z"] = (0.12, 0.13)

    cfg.events["push_robot"].params["velocity_range"] = {
        "x": (-0.5, 0.5),
        "y": (-0.5, 0.5),
    }

    cfg.events["foot_friction"].params["asset_cfg"].geom_names = (
        "left_foot_collision",
        "right_foot_collision",
    )

    cfg.events["base_com"].params["ranges"] = {
        0: (-0.005, 0.005),
        1: (-0.005, 0.005),
        2: (-0.005, 0.005),
    }
    cfg.events["base_com"].params["asset_cfg"].body_names = (MICRODUCK_TRUNK_BODY,)

    cfg.events["dof_armature_randomization"] = EventTermCfg(
        mode="startup",
        func=dr.joint_armature,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*",)),
            "operation": "scale",
            "ranges": (0.9, 1.1),
        },
    )

    # BAM writes its own friction budget into dof_frictionloss/dof_damping
    # every step; those model fields must be expanded per world.
    cfg.events["expand_bam_friction_fields"] = EventTermCfg(
        mode="startup",
        func=expand_bam_friction_fields,
        params={},
    )

    # Joint-friction DR under BAM: the stock dr.joint_friction is a no-op
    # (dof_frictionloss is zeroed by BAM's edit_spec and overwritten each
    # step). Scale BAM's friction budget per-env through the
    # FrictionDRBamActuator hook instead. Non-accumulating: resampled each
    # episode from nominal. Range is wider than microduck_rl's (0.9, 1.1)
    # because the tutorial robot is 3D-printed with assembly-tolerance variance.
    cfg.events["dof_friction_randomization"] = EventTermCfg(
        mode="reset",
        func=randomize_bam_friction,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "scale_range": (0.7, 1.3),
        },
    )

    #---------------------------- Curriculum ------------------------
    cfg.curriculum = {}

    # Rough runs need the terrain-difficulty curriculum back: this block wipes
    # cfg.curriculum wholesale to install the recipe's own staged reward ramps,
    # and mjlab's base terrain_levels term (mdp.terrain_levels_vel) rides along
    # with that wipe. On flat ground that is right -- there are no levels to
    # climb, and the term asserts on a plane terrain anyway.
    if rough:
        cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
            func=mdp.terrain_levels_vel,
            params={"command_name": "twist"},
        )

    # Head pose command range curriculum — 5 stages (5% → 15% → 35% → 65% →
    # 100% of each joint's final cap, see HEAD_POSE_RANGE_FINAL).
    cfg.curriculum["head_pose_range"] = CurriculumTermCfg(
        func=pose_command_range_curriculum,
        params={
            "command_name": "head_pose",
            "range_stages": [
                # step,          ranges = ((neck_pitch),  (head_pitch),    (head_yaw),   (head_roll))
                {"step": 0,            "ranges": ((-0.05, 0.05), (-0.05, 0.05), (-0.07, 0.07), (-0.015, 0.015))},
                {"step": 500 * 24,     "ranges": ((-0.17, 0.17), (-0.17, 0.17), (-0.21, 0.21), (-0.047, 0.047))},
                {"step": 1000 * 24,    "ranges": ((-0.39, 0.39), (-0.39, 0.39), (-0.49, 0.49), (-0.11, 0.11))},
                {"step": 1500 * 24,    "ranges": ((-0.72, 0.72), (-0.72, 0.72), (-0.91, 0.91), (-0.20, 0.20))},
                {"step": 2000 * 24,    "ranges": HEAD_POSE_RANGE_FINAL},
            ],
        },
    )

    # head_pose_bias ramp: OFF until iter 600, then 1.0 → 3.0 by iter 1500.
    # Held at 0 early because a posture-precision term is a distraction before
    # a gait exists.
    cfg.curriculum["head_pose_bias_weight"] = CurriculumTermCfg(
        func=reward_weight,
        params={
            "reward_name": "head_pose_bias",
            "weight_stages": [
                {"step": 0, "weight": 0.0},
                {"step": 600 * NUM_STEPS_PER_ENV, "weight": 1.0},
                {"step": 1000 * NUM_STEPS_PER_ENV, "weight": 2.0},
                {"step": 1500 * NUM_STEPS_PER_ENV, "weight": 3.0},
            ],
        },
    )

    cfg.curriculum["staged_curriculum"] = CurriculumTermCfg(
        func=step_based_staged_curriculum,
        params={
            "stages": [
                {
                    "name": "penalize stepping + increase velocity",
                    "step": 3000 * 24,
                    "apply": lambda env: {
                        set_command_velocity(
                            env,
                            lin_vel_x=(-0.35, 0.35),
                            ang_vel_z=(-0.75, 0.75),
                            rotation_env_ang_vel_z=(-1.5, 1.5),
                        ),
                        set_stepping_parameters(
                            env,
                            air_time_weight=3.0,
                            no_stepping_penalty_weight=-1.0,
                            rel_standing_envs=0.1,
                            rel_rotation_envs=0.1,
                        ),
                    },
                },
            ],
        },
    )

    #---------------------------- Terminations ----------------------
    # Terrain-relative rather than the stock absolute-z gate: identical on the
    # plane, correct in every column once ``rough=True`` puts patches at ±1.5 cm.
    cfg.terminations["fell_over"] = TerminationTermCfg(
        func=root_height_below_terrain_minimum,
        params={"minimum_height": 0.10},
    )

    #---------------------------- Play mode -------------------------
    if play:
        cfg.curriculum = {}
        
        cfg.commands["twist"].rel_standing_envs = 0.0
        cfg.commands["twist"].rel_rotation_envs = 0.0

        # Full head-command envelope for manual look-around testing.
        cfg.commands["head_pose"].ranges = HEAD_POSE_RANGE_FINAL
        cfg.commands["head_pose"].zero_command_prob = 0.0
        cfg.rewards["head_pose_bias"].weight = 3.0

        cfg.events["push_robot"].params["velocity_range"] = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
        }

        # cfg.commands["twist"].ranges.lin_vel_x = (0.5, 0.5)
        # cfg.commands["twist"].ranges.lin_vel_y = (0.0, 0.0)
        # cfg.commands["twist"].ranges.ang_vel_z = (0.0, 0.0)
        # cfg.commands["twist"].rotation_env_ang_vel_range = (1.0, 1.0)

        # cfg.commands["twist"].ranges.lin_vel_x = (-0.7, 0.7)
        # cfg.commands["twist"].ranges.lin_vel_y = (-0.3, 0.3)
        # cfg.commands["twist"].ranges.ang_vel_z = (-1.5, 1.5)
        # cfg.commands["twist"].rotation_env_ang_vel_range = (-3.0, 3.0)

        # Can be used to edit neutral pose with a zero agent
        # cfg.events["reset_base"].params["pose_range"]["x"] = (0.0, 0.0)
        # cfg.events["reset_base"].params["pose_range"]["y"] = (0.0, 0.0)
        # cfg.events["reset_base"].params["pose_range"]["z"] = (0.3, 0.3)
        # cfg.events["reset_base"].params["pose_range"]["yaw"] = (0.0, 0.0)
        # cfg.events["reset_base"].interval_range_s = (0.0, 0.0)
        # cfg.events["reset_base"].mode = "interval"

        # del cfg.rewards["track_linear_velocity"]
        # del cfg.rewards["track_angular_velocity"]
        # del cfg.rewards["pose"]
        # del cfg.rewards["upright"]
        # cfg.terminations = {}

        cfg.observations["actor"].enable_corruption = False

        # Can be used to print something every step
        def debug(env: ManagerBasedRlEnv, _):
            env.observation_manager.compute_group("actor", update_history=True)

            terms = dict(env.observation_manager.get_active_iterable_terms(env_idx=0))

            base_ang_vel = terms["actor-base_ang_vel"]
            projected_gravity = terms["actor-projected_gravity"]

            print("\n")
            print(f"base_ang_vel: ")
            print(f"x: {base_ang_vel[0]:.3f}")
            print(f"y: {base_ang_vel[1]:.3f}")
            print(f"z: {base_ang_vel[2]:.3f}")
            print("\n")
            print(f"projected_gravity: ")
            print(f"x: {projected_gravity[0]:.3f}")
            print(f"y: {projected_gravity[1]:.3f}")
            print(f"z: {projected_gravity[2]:.3f}")

        # cfg.events["debug"] = EventTermCfg(
        #     func=debug, mode="interval", interval_range_s=(0.0, 0.0)
        # )

    return cfg


MicroduckVelocityRlCfg = RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": 1.0,
            "std_type": "scalar",
        },
    ),
    critic=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    ),
    wandb_project="mjlab_microduck_velocity",
    experiment_name="mjlab_microduck_velocity",
    save_interval=500,
    num_steps_per_env=24,
    max_iterations=15_000,
)


# Rough-terrain twin of the walking policy. Identical hyperparameters — the
# terrain only changes what the policy has to be good at, not how it is learned,
# and this mirrors microduck_rl, where the rough variant reuses the flat rl cfg.
# It is a separate experiment_name only so logs and checkpoints never mix with
# the flat run's; the exported ONNX still drops into the same walk.onnx slot.
MicroduckVelocityRoughRlCfg: RslRlOnPolicyRunnerCfg = deepcopy(MicroduckVelocityRlCfg)
MicroduckVelocityRoughRlCfg.experiment_name = "mjlab_microduck_velocity_rough"
MicroduckVelocityRoughRlCfg.wandb_project = "mjlab_microduck_velocity_rough"
