# Copyright 2026 Marc Duclusaud

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:

#     http://www.apache.org/licenses/LICENSE-2.0

"""Locks the 61D observation contract on the training side.

The deployment runtime (``microduck/src/moves/policy_move.py``) builds this
vector by hand, so both sides have to agree on term order, command semantics and
limits. The config-level part runs in ~30 s. The last few tests instantiate the
real simulation (~1-2 min on CPU): two check the flattened actor observation is 61
wide, three check what the posture tasks' twist slot actually carries at 50 Hz,
one re-measures the seated / standing rest heights the posture rewards aim at,
and one resets a batch of roulade mid-roll spawns to prove they land inside the
print's joint limits. Set ``MICRODUCK_SKIP_ENV_SHAPE=1`` to skip that part.

Run with: uv run --group dev pytest tests -q
"""

import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.envs.mdp import dr  # noqa: E402
from mjlab.managers.scene_entity_config import SceneEntityCfg  # noqa: E402
from mjlab.tasks import registry as task_registry  # noqa: E402
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner  # noqa: E402

from mjlab_microduck.actuator import FrictionDRBamActuatorCfg  # noqa: E402
from mjlab_microduck.robot.microduck_constants import (  # noqa: E402
    MICRODUCK_ALLCOLLISION_ROBOT_CFG,
    MICRODUCK_BALL_CFG,
    MICRODUCK_ROBOT_CFG,
)
import mjlab_microduck.tasks as tasks_package  # noqa: E402  (registration side effect)
from mjlab_microduck.tasks import mdp  # noqa: E402
from mjlab_microduck.tasks import symmetry as task_symmetry  # noqa: E402
from mjlab_microduck.tasks.microduck_stand_env_cfg import (  # noqa: E402
    make_microduck_stand_env_cfg,
)
from mjlab_microduck.tasks.microduck_ground_pick_env_cfg import (  # noqa: E402
    ACTION_RATE_STAGES,
    DESCENT_END,
    EPISODE_LENGTH_S as GROUND_PICK_EPISODE_LENGTH_S,
    GP_PERIOD,
    HOLD_END,
    MOUTH_REWARD_STD,
    MOUTH_TARGET_Z,
    PUSH_STAGES,
    RISE_END,
    MicroduckGroundPickRlCfg,
    MicroduckGroundPickRoughRlCfg,
    make_microduck_ground_pick_env_cfg,
)
from mjlab_microduck.tasks.microduck_sitstand_env_cfg import (  # noqa: E402
    EPISODE_LENGTH_S as SITSTAND_EPISODE_LENGTH_S,
    POSTURE_DWELL_S,
    POSTURE_RAMP_S,
    POSTURE_RAMP_UP_S,
    SITTING_TARGET_OVERRIDES,
    STAND_LIFT_FLOOR_Z,
    MicroduckSitStandRlCfg,
    MicroduckSitStandRoughRlCfg,
    SIT_PROB,
    SIT_Z,
    STAND_REACH_Z,
    STAND_UPRIGHT_Z,
    STAND_Z,
    make_microduck_sitstand_env_cfg,
)
from mjlab_microduck.tasks.microduck_standup_env_cfg import (  # noqa: E402
    EPISODE_LENGTH_S as STANDUP_EPISODE_LENGTH_S,
    FALLEN_JOINT_NOISE_STD,
    FALLEN_SPAWN_OMEGA,
    FALLEN_SPAWN_OMEGA_EASY,
    FALLEN_SPAWN_TILT_MAX_DEG,
    FALLEN_SPAWN_TILT_MIN_DEG,
    FALLEN_TILT_DEG,
    FALLEN_TUCK_FACTOR,
    FALLEN_TUCK_OVERRIDES,
    FACE_UP_PROB,
    MAX_RISE_HEIGHT,
    PRONE_Z,
    RECOVERED_HOLD_S,
    RECOVERED_UP_TILT_DEG,
    RECOVERED_UP_Z,
    RECOVERED_VZ_ABS_MAX,
    RECOVERY_MIN_FALLEN_S,
    SITTING_Z,
    STANDING_Z,
    START_RECOVERED_UP_TILT_DEG,
    START_RECOVERED_UP_Z,
    MicroduckStandUpRlCfg,
    MicroduckStandUpRoughRlCfg,
    make_microduck_standup_env_cfg,
)
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (  # noqa: E402
    ENABLE_IMU_ORIENTATION_RANDOMIZATION,
    HEAD_POSE_RANGE_FINAL,
    IMU_ORIENTATION_RANDOMIZATION_ANGLE,
    MICRODUCK_ROUGH_TERRAINS_CFG,
    MicroduckVelocityRlCfg,
    MicroduckVelocityRoughRlCfg,
    NUM_STEPS_PER_ENV,
    _soften_terrain_contacts,
    make_microduck_velocity_env_cfg,
)
from mjlab_microduck.tasks.microduck_roulade_env_cfg import (  # noqa: E402
    ENABLE_SYMMETRY,
    EPISODE_LENGTH_S as ROULADE_EPISODE_LENGTH_S,
    LANDING_GATE_HI,
    LANDING_GATE_LO,
    MIDROLL_OMEGA_RANGE,
    MIDROLL_PITCH_MAX,
    MIDROLL_PITCH_MIN,
    RISE_GATE_HI,
    RISE_GATE_LO,
    ROLL_TARGET_ANGLE,
    STAND_Z,
    TUCK_OVERRIDES,
    MicroduckRouladeRlCfg,
    make_microduck_roulade_env_cfg,
)
from mjlab_microduck.tasks.microduck_ball_kick_env_cfg import (  # noqa: E402
    BALL_KICK_TASK_IDS,
    BALL_OFFSET_ABS_Y,
    BALL_OFFSET_X,
    BALL_POS_NOISE_XY,
    BALL_RADIUS,
    BALL_TARGET_SPEED,
    ENABLE_SYMMETRY as KICK_ENABLE_SYMMETRY,
    EPISODE_LENGTH_S as BALL_KICK_EPISODE_LENGTH_S,
    HANDOVER_ANCHORS,
    HANDOVER_GATE_TARGET_RAD,
    HANDOVER_SPREAD_STAGES,
    HANDOVER_START_ITER,
    KICK_FIRED_SPEED,
    KICK_FOOT,
    KICK_WINDOW_S,
    MicroduckBallKickLeftRlCfg,
    MicroduckBallKickRightRlCfg,
    MicroduckBallKickRlCfg,
    RESET_JOINT_RANGE,
    WARM_BIRTH_MIN_DEV,
    _handover_param_stages,
    make_microduck_ball_kick_env_cfg,
)
from mjlab_microduck.tasks.microduck_velstand_env_cfg import (  # noqa: E402
    COM_UPWARD_WEIGHT,
    FALLEN_TAX_WEIGHT,
    FALLEN_TIMEOUT_S,
    FELL_OVER_DISABLE_ITER,
    HEIGHT_PROGRESS_CEILING,
    HEIGHT_PROGRESS_WEIGHT,
    MIN_FALLEN_S,
    PRONE_RAMP_STAGES,
    RECOVERY_BOUNTY_WEIGHT,
    RECOVERY_ECON_KICKIN_ITER,
    REWARD_GATE_TILT_DEG,
    TERM_GATE_TILT_DEG,
    TERM_GATE_Z,
    TORQUE_RATE_WEIGHT,
    UPRIGHT_PROGRESS_WEIGHT,
    MicroduckVelStandRlCfg,
    MicroduckVelStandRoughRlCfg,
    make_microduck_velstand_env_cfg,
)

# ---------------------------------------------------------------------------
# Contract literals, written out on purpose: changing them here is an explicit
# statement that the contract moved, not a side effect of editing the cfg.

NUM_ACTOR_OBS = 61
# 3 + 3 + 3 * 14 active joints + 3 + 4 + 6
NUM_JOINTS = 14
# Control period [s]: the deployment Scheduler runs at 50 Hz, so every policy
# was trained on exactly this dt (timestep * decimation) and any gesture clock
# expressed in steps depends on it.
POLICY_DT_S = 0.02

ACTOR_TERMS = [
    "base_ang_vel",
    "projected_gravity",
    "joint_pos",
    "joint_vel",
    "actions",
    "command",
    "head_command",
    "body_command",
]

HEAD_JOINT_ORDER = ["neck_pitch", "head_pitch", "head_yaw", "head_roll"]
PRODUCTION_HEAD_JOINT_RANGES = {
    "neck_pitch": (-1.5707963267948974, 1.0471975511965967),
    "head_pitch": (-1.5707963267948966, 1.5707963267948966),
    "head_yaw": (-2.9670597283903613, 2.9670597283903595),
    "head_roll": (-0.43633231299858327, 0.4363323129985815),
}
# The canonical 14-servo layout every index-keyed parameter in this package is
# written against (``TUCK_OVERRIDES``, ``SITTING_TARGET_OVERRIDES``,
# ``joint_indices``, ``_JOINT_PERM``). Both the entity joint array and the model
# file are asserted against it below, because an index that silently addresses a
# different joint is a wrong spawn pose or a wrong reward, not an error.
SERVO_JOINT_ORDER = [
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
]
# rad deltas from the STAND2 HOME, per joint in HEAD_JOINT_ORDER.
FINAL_HEAD_RANGES = (
    (-1.10, 1.10),
    (-1.10, 1.10),
    (-1.40, 1.40),
    (-0.31, 0.31),
)

# Contact-heavy tasks (seated, bowing, lying) need this solver budget, and it
# lives on SimulationCfg (nconmax / njmax) + MujocoCfg (iterations): an overflow
# silently NaNs the posture out of the run instead of failing.
SOLVER_NCONMAX = 200
SOLVER_NJMAX = 1024
SOLVER_ITERATIONS = 30
SOLVER_LS_ITERATIONS = 50

# The three tasks built on top of walk / stand: same buffer, different twist.
# Episode lengths are literals, so widening one is a deliberate act; the module
# constant is re-checked against the literal to catch a cfg-only edit.
POSTURE_CASES = [
    ("sitstand", make_microduck_sitstand_env_cfg, 12.0, SITSTAND_EPISODE_LENGTH_S),
    ("groundpick", make_microduck_ground_pick_env_cfg, 15.0, GROUND_PICK_EPISODE_LENGTH_S),
    # 8.0 s, not 6.0: a rare successful flip has to arrive with episode left to
    # practise the tail of (production velstand run-6 lesson), and it matches
    # the 8 s the deployment harness gives a standup attempt.
    ("standup", make_microduck_standup_env_cfg, 8.0, STANDUP_EPISODE_LENGTH_S),
]
POSTURE_IDS = [case[0] for case in POSTURE_CASES]

# Rest heights (m), measured with scripts/measure_posture_heights.py on
# robot_allcollisions.xml + the BAM M6 actuator. A few millimetres of error in
# either number makes the goal unreachable and the policy settles for a
# compromise lean, so they are pinned here and re-checked against the sim at the
# bottom of this file.
POSTURE_STAND_Z = 0.111
POSTURE_SIT_Z = 0.058

# Ground-pick cycle and production task-space target. The expanded neck range
# allows the bill to approach the floor; contact is forbidden by its own penalty.
GP_BOUNDARIES = (0.375, 0.425, 0.80)
GP_MOUTH_TARGET_Z = MOUTH_TARGET_Z

# Sit keyframe as (servo joint index -> absolute angle), the measured seated
# equilibrium. Mirrored right leg, neutral ankles, neck/head absent.
SIT_JOINT_TARGETS = {
    1: 0.0,
    2: -0.4079,
    3: 1.35,
    4: 0.0,
    10: 0.0,
    11: 0.4079,
    12: -1.35,
    13: 0.0,
}

# Leg joints the sitstand transition bootstrap times: both legs' hip yaw / roll /
# pitch, knee and ankle -- closing exactly these IS the posture change.
MOTION_BOOTSTRAP_JOINTS = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]


@pytest.fixture(scope="module")
def velocity_cfg():
    return make_microduck_velocity_env_cfg()


@pytest.fixture(scope="module")
def stand_cfg():
    return make_microduck_stand_env_cfg()


@pytest.fixture(scope="module")
def sitstand_cfg():
    return make_microduck_sitstand_env_cfg()


@pytest.fixture(scope="module")
def ground_pick_cfg():
    return make_microduck_ground_pick_env_cfg()


@pytest.fixture(scope="module")
def standup_cfg():
    return make_microduck_standup_env_cfg()


@pytest.fixture(scope="module")
def roulade_cfg():
    return make_microduck_roulade_env_cfg()


@pytest.fixture(scope="module")
def ball_cfg():
    return make_microduck_ball_kick_env_cfg()


@pytest.fixture(scope="module")
def velstand_cfg():
    return make_microduck_velstand_env_cfg()


def _term_func(term):
    return getattr(term.func, "__name__", repr(term.func))


def _freeze_tilt_deg(gravity_z: float) -> float:
    """Trunk tilt [deg] a projected-gravity-z freeze threshold stands for.

    The trunk-frame projected gravity is -cos(tilt) from vertical, so a
    threshold is best read as "how far the duck may lean before the network is
    frozen".
    """
    return math.degrees(math.acos(max(-1.0, min(1.0, -gravity_z))))


# The task ids that own a deployment slot: one per POLICY_SLOT_SPECS entry on
# the other side, in the same order, no Rough variant (those reuse the same
# policy file).
POLICY_TASK_IDS = (
    "Mjlab-Velocity-Microduck",
    # The walk task plus a recovery layer, so it deploys as the walk slot's
    # replacement rather than as a gesture (see SELF_RECOVERING_SLOTS).
    "Mjlab-VelStand-Microduck",
    "Mjlab-Stand-Microduck",
    "Mjlab-SitStand-Microduck",
    "Mjlab-GroundPick-Microduck",
    # Episodic like sitstand/standup, and the only slot that needs no command at
    # all: switching to it starts the roll.
    "Mjlab-Roulade-Microduck",
    # Also commandless: the kick is a blind open-loop swing, aimed by the placement
    # DR rather than by an observation of the ball. Two ids because two networks:
    # the foot is baked into the weights, so the deployment gets one slot per foot.
    "Mjlab-BallKick-Right-Microduck",
    "Mjlab-BallKick-Left-Microduck",
    "Mjlab-StandUp-Microduck",
)

DEPLOYMENT_SRC = Path(__file__).resolve().parents[2] / "microduck" / "src"
INFER_VIEWER = Path(__file__).resolve().parents[1] / "scripts" / "infer_onnx_viser.py"


def _load_deployment_constants():
    """microduck/src/constants.py, when the deployment tree sits next to this one."""
    if not DEPLOYMENT_SRC.is_dir():  # pragma: no cover - training-only checkout
        pytest.skip(f"deployment tree not found at {DEPLOYMENT_SRC}")
    sys.path.insert(0, str(DEPLOYMENT_SRC))
    try:
        import constants as deployment
    finally:
        sys.path.remove(str(DEPLOYMENT_SRC))
    return deployment


@pytest.fixture(scope="module")
def infer_viewer():
    """scripts/infer_onnx_viser.py as a module.

    That script re-implements the deployment router for ONNX verification, so
    its per-slot literals are a second copy of the contract and need the same
    cross-check as the runtime. Importing it is the only way to read them.
    """
    import importlib.util

    if not INFER_VIEWER.is_file():  # pragma: no cover - viewer removed
        pytest.skip(f"viewer script not found at {INFER_VIEWER}")
    spec = importlib.util.spec_from_file_location("infer_onnx_viser", INFER_VIEWER)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except ImportError as exc:  # pragma: no cover - mujoco/onnxruntime missing
        pytest.skip(f"viewer not importable here: {exc}")
    return module


# Deployment slot name -> the profile constant that mirrors it.
DEPLOYMENT_PROFILE_ATTRS = {
    "walk": "WALK_COMMAND_PROFILE",
    "velstand": "VELSTAND_COMMAND_PROFILE",
    "stand": "STAND_COMMAND_PROFILE",
    "sitstand": "SITSTAND_COMMAND_PROFILE",
    "groundpick": "GROUND_PICK_COMMAND_PROFILE",
    "roulade": "ROULADE_COMMAND_PROFILE",
    "ballkick": "BALLKICK_COMMAND_PROFILE",
    # The other foot: a slot of its own, sharing the right foot's profile object.
    "ballkick_left": "BALLKICK_LEFT_COMMAND_PROFILE",
    "standup": "STANDUP_COMMAND_PROFILE",
}


# ---------------------------------------------------------------------------
# Actor observation layout


def test_actor_terms_are_exactly_the_61d_layout(velocity_cfg):
    assert list(velocity_cfg.observations["actor"].terms.keys()) == ACTOR_TERMS


def test_actor_group_concatenates_without_history(velocity_cfg):
    group = velocity_cfg.observations["actor"]
    assert group.concatenate_terms is True
    # Any history stacking would silently change the ONNX input width.
    assert group.history_length in (None, 1)


def test_command_observations_keep_the_twist_head_body_order(velocity_cfg):
    terms = velocity_cfg.observations["actor"].terms
    # "command" is mjlab's template name for the twist velocity command and must
    # stay before the two pose slots: the runtime writes twist at [48:51].
    assert _term_func(terms["command"]) == "generated_commands"
    assert terms["command"].params["command_name"] == "twist"
    assert terms["head_command"].params["command_name"] == "head_pose"
    assert terms["body_command"].params["command_name"] == "body_pose"
    assert list(terms).index("command") < list(terms).index("head_command") < list(
        terms
    ).index("body_command")


def test_joint_terms_use_the_actuated_joints_only(velocity_cfg):
    terms = velocity_cfg.observations["actor"].terms
    for name in ("joint_pos", "joint_vel"):
        pattern = terms[name].params["asset_cfg"].joint_names
        # passive_* joints exist on the real model but are not observable.
        assert pattern == (r"^(?!passive_).*",), name


def test_imu_terms_are_trunk_frame_with_misalignment_dr(velocity_cfg):
    assert ENABLE_IMU_ORIENTATION_RANDOMIZATION is True
    assert IMU_ORIENTATION_RANDOMIZATION_ANGLE == 6.0

    terms = velocity_cfg.observations["actor"].terms
    assert _term_func(terms["base_ang_vel"]) == "base_ang_vel_imu_misaligned"
    assert _term_func(terms["projected_gravity"]) == "projected_gravity_imu_misaligned"
    for name in ("base_ang_vel", "projected_gravity"):
        assert terms[name].params == {"max_angle_deg": 6.0}, name
        # No baked mount quaternion: the runtime removes the systematic BNO080
        # rotation itself, so rotating here too would be a double rotation.
        assert "mount_quat" not in terms[name].params

    # The critic keeps the clean values.
    critic = velocity_cfg.observations["critic"].terms
    assert _term_func(critic["base_ang_vel"]) != "base_ang_vel_imu_misaligned"
    assert _term_func(critic["projected_gravity"]) != "projected_gravity_imu_misaligned"


def test_misalignment_rotation_is_a_bounded_bias_not_a_mount_offset():
    """±6° per-env constant, identity at 0°, no systematic axis baked in."""

    class _FakeEnv:
        num_envs = 256
        device = "cpu"

    env = _FakeEnv()
    quat = mdp._imu_misalignment_quat(env, math.radians(6.0))
    assert quat.shape == (256, 4)
    assert torch.allclose(quat.norm(dim=-1), torch.ones(256), atol=1e-5)

    # Half-angle of the worst case is 3°, so w >= cos(3°).
    assert quat[:, 0].min() >= math.cos(math.radians(3.0)) - 1e-5

    # Cached: the bias is constant per env for the whole run.
    assert mdp._imu_misalignment_quat(env, math.radians(6.0)) is quat

    fresh = _FakeEnv()
    assert torch.allclose(
        mdp._imu_misalignment_quat(fresh, 0.0),
        torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(256, 4),
        atol=1e-6,
    )


def test_head_joint_pattern_order_matches_the_command_layout():
    assert len(mdp._NECK_JOINT_PATTERNS) == 4
    for joint, pattern in zip(HEAD_JOINT_ORDER, mdp._NECK_JOINT_PATTERNS):
        assert joint in pattern


# ---------------------------------------------------------------------------
# Commands


def test_head_pose_command_is_a_four_dim_delta(velocity_cfg):
    command = velocity_cfg.commands["head_pose"]
    assert isinstance(command, mdp.UniformPoseCommandCfg)
    assert len(command.ranges) == 4
    assert tuple(command.resampling_time_range) == (2.0, 5.0)
    # The deployment idle case must exist in training: an explicit zero bucket.
    assert command.zero_command_prob == pytest.approx(0.1)
    # Initial ranges are small (curriculum widens them), and stay inside the
    # final caps.
    for (lo, hi), (flo, fhi) in zip(command.ranges, FINAL_HEAD_RANGES):
        assert flo <= lo < hi <= fhi


def test_body_pose_command_is_a_zero_weight_placeholder(velocity_cfg):
    command = velocity_cfg.commands["body_pose"]
    assert len(command.ranges) == 6
    # Kept alive for obs-shape parity only: tiny ranges, no tracking reward.
    assert max(abs(lo) + abs(hi) for lo, hi in command.ranges) < 0.25
    assert "body_pose_tracking" not in velocity_cfg.rewards


def test_head_pose_curriculum_ends_at_the_deployment_limits(velocity_cfg):
    curriculum = velocity_cfg.curriculum["head_pose_range"]
    assert curriculum.params["command_name"] == "head_pose"
    stages = curriculum.params["range_stages"]

    assert tuple(stages[-1]["ranges"]) == FINAL_HEAD_RANGES
    assert HEAD_POSE_RANGE_FINAL == FINAL_HEAD_RANGES

    steps = [stage["step"] for stage in stages]
    assert steps == sorted(steps) and steps[0] == 0
    for stage in stages:
        for (lo, hi), (flo, fhi) in zip(stage["ranges"], FINAL_HEAD_RANGES):
            assert flo <= lo < hi <= fhi, stage


def test_head_tracking_reward_and_bias_ramp(velocity_cfg):
    tracking = velocity_cfg.rewards["head_pose_tracking"]
    assert tracking.weight == pytest.approx(2.0)
    assert tracking.params == {"command_name": "head_pose", "std": 0.5}

    bias = velocity_cfg.rewards["head_pose_bias"]
    # Off at the start: a posture-precision term distracts before a gait exists.
    assert bias.weight == pytest.approx(0.0)
    assert bias.params["command_name"] == "head_pose"

    stages = velocity_cfg.curriculum["head_pose_bias_weight"].params["weight_stages"]
    assert stages[0] == {"step": 0, "weight": 0.0}
    weights = [stage["weight"] for stage in stages]
    assert weights == sorted(weights) and weights[-1] > 0.0
    steps = [stage["step"] for stage in stages]
    assert all(step % NUM_STEPS_PER_ENV == 0 for step in steps)


def test_base_pose_reward_does_not_fight_head_commands(
    velocity_cfg, stand_cfg, velstand_cfg
):
    """The HOME-pulling pose regularizer must cover legs, never neck/head."""
    for cfg in (velocity_cfg, stand_cfg, velstand_cfg):
        pose = cfg.rewards["pose"]
        assert pose.params["asset_cfg"].joint_names == (
            r"^(?!passive_|.*neck.*|.*head.*).*",
        )
        for std_name in ("std_standing", "std_walking", "std_running"):
            patterns = pose.params[std_name]
            assert all("neck" not in pattern and "head" not in pattern for pattern in patterns)


def test_twist_command_ranges_stay_in_the_fr_reachable_band(velocity_cfg):
    ranges = velocity_cfg.commands["twist"].ranges
    assert ranges.lin_vel_x == (-0.25, 0.25)
    assert ranges.lin_vel_y == (-0.15, 0.15)
    assert ranges.ang_vel_z == (-0.375, 0.375)


# ---------------------------------------------------------------------------
# Actuator / friction domain randomization


def test_bam_friction_dr_replaces_the_no_op_term(velocity_cfg):
    events = velocity_cfg.events

    startup = events["expand_bam_friction_fields"]
    assert startup.mode == "startup"
    assert startup.func is mdp.expand_bam_friction_fields

    friction = events["dof_friction_randomization"]
    assert friction.mode == "reset"
    assert friction.func is mdp.randomize_bam_friction
    # Stock dr.joint_friction is a no-op under BAM (dof_frictionloss is
    # overwritten every step), so it must not come back.
    assert friction.func is not dr.joint_friction
    assert friction.params["scale_range"] == (0.7, 1.3)


def test_robot_actuator_is_the_friction_dr_bam_m6():
    (actuator,) = MICRODUCK_ROBOT_CFG.articulation.actuators
    assert isinstance(actuator, FrictionDRBamActuatorCfg)
    assert actuator.model == "m6"
    # kp_fw mirrors the deployment KP_RL: changing it invalidates the policies.
    assert actuator.kp_fw == 125


# ---------------------------------------------------------------------------
# Stand task


def test_stand_keeps_the_same_contract_as_walk(velocity_cfg, stand_cfg):
    assert list(stand_cfg.observations["actor"].terms) == list(
        velocity_cfg.observations["actor"].terms
    ) == ACTOR_TERMS
    assert "head_pose" in stand_cfg.commands
    assert "head_pose_tracking" in stand_cfg.rewards
    assert stand_cfg.rewards["head_pose_tracking"].weight == pytest.approx(2.0)


def test_stand_zeroes_the_twist_command(stand_cfg):
    ranges = stand_cfg.commands["twist"].ranges
    assert ranges.lin_vel_x == (0.0, 0.0)
    assert ranges.lin_vel_y == (0.0, 0.0)
    assert ranges.ang_vel_z == (0.0, 0.0)
    assert stand_cfg.commands["twist"].rel_standing_envs == 0.0
    assert stand_cfg.commands["twist"].rotation_env_ang_vel_range == (0.0, 0.0)


def test_stand_zeroing_does_not_leak_into_walk(velocity_cfg, stand_cfg):
    # make_velocity_env_cfg() hands out shared mutable command templates; the
    # derived stand cfg must deepcopy before mutating.
    assert velocity_cfg.commands["twist"].ranges.lin_vel_x == (-0.25, 0.25)
    assert stand_cfg.commands["twist"] is not velocity_cfg.commands["twist"]


def test_stand_disables_gait_rewards_and_forces_no_stepping(stand_cfg):
    assert stand_cfg.rewards["air_time"].weight == 0.0
    assert stand_cfg.rewards["no_stepping"].weight < 0.0


def test_stand_drops_the_velocity_staged_curriculum(stand_cfg, velocity_cfg):
    # That curriculum widens the twist ranges and re-arms air_time at iter 3000,
    # which would undo everything the stand task is about.
    assert "staged_curriculum" in velocity_cfg.curriculum
    assert "staged_curriculum" not in stand_cfg.curriculum
    # The head-pose curriculum is still inherited.
    assert "head_pose_range" in stand_cfg.curriculum
    assert "head_pose_bias_weight" in stand_cfg.curriculum


# ---------------------------------------------------------------------------
# Posture tasks: one 61D buffer, three twist-slot meanings
#
# sitstand   [sit_flag, 0, 0]   binary posture flag, ramped inside the command
# groundpick [cos, sin, 0]      phase clock, head/body slots become zero padding
# standup    ~zero              not commandable, the slot is kept for parity
#
# None of them may touch the term ORDER or the widths: the runtime writes one
# shared observation buffer for all five policies.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,factory,episode_length,module_length",
    POSTURE_CASES,
    ids=POSTURE_IDS,
)
def test_posture_tasks_keep_the_61d_layout(name, factory, episode_length, module_length):
    cfg = factory()

    group = cfg.observations["actor"]
    assert list(group.terms) == ACTOR_TERMS, name
    assert group.concatenate_terms is True, name
    assert group.history_length in (None, 1), name
    assert group.terms["command"].params["command_name"] == "twist", name

    # Every posture rests a body on the ground: the collision meshes must be
    # the all-collision variant or the robot sinks through the floor.
    assert cfg.scene.entities["robot"] is MICRODUCK_ALLCOLLISION_ROBOT_CFG, name
    # ... and the solver budget that goes with it (on SimulationCfg, not on
    # MujocoCfg -- an overflow NaNs the attempt instead of failing).
    assert cfg.sim.nconmax == SOLVER_NCONMAX, name
    assert cfg.sim.njmax == SOLVER_NJMAX, name
    assert cfg.sim.mujoco.iterations == SOLVER_ITERATIONS, name
    assert cfg.sim.mujoco.ls_iterations == SOLVER_LS_ITERATIONS, name

    assert cfg.episode_length_s == episode_length, name
    assert module_length == episode_length, name
    # Same control rate as the runtime, or the phase clocks and ramps drift.
    assert cfg.sim.mujoco.timestep * cfg.decimation == pytest.approx(POLICY_DT_S), name


@pytest.mark.parametrize(
    "name,factory",
    [(case[0], case[1]) for case in POSTURE_CASES],
    ids=POSTURE_IDS,
)
def test_posture_tasks_terminate_only_on_nan(name, factory):
    cfg = factory()

    # "fell_over" here is a height test (root below 0.10 m). Every one of these
    # tasks has legitimate low poses below that, so it would kill the episode on
    # step 1; falling is priced by rewards instead.
    assert "fell_over" not in cfg.terminations, name
    assert cfg.terminations["nan_state"].func is mdp.robot_state_is_nan, name
    assert cfg.terminations["nan_state"].time_out is False, name

    # The velocity staged curriculum rewrites the twist ranges and re-arms the
    # gait bonuses, which would undo the task.
    assert "staged_curriculum" not in cfg.curriculum, name
    # Both tasks must experience their own start state.
    assert cfg.events["reset_action_history"].func is mdp.reset_action_history, name
    # The twist slot is not a velocity anywhere: no env may be told to walk.
    ranges = cfg.commands["twist"].ranges
    assert max(abs(lo) + abs(hi) for lo, hi in (ranges.lin_vel_x, ranges.lin_vel_y)) <= 0.02
    assert max(abs(lo) + abs(hi) for lo, hi in [ranges.ang_vel_z]) <= 0.1


def test_posture_tasks_do_not_leak_into_walk(velocity_cfg, sitstand_cfg, standup_cfg):
    # The derived cfgs mutate rewards and events in place; mjlab's velocity
    # recipe must hand out fresh objects per call or walk.onnx would be trained
    # on a sitstand reward stack.
    assert velocity_cfg.episode_length_s != sitstand_cfg.episode_length_s
    assert velocity_cfg.commands["twist"].ranges.lin_vel_x == (-0.25, 0.25)
    assert velocity_cfg.rewards["air_time"].weight == pytest.approx(3.0)
    assert "track_linear_velocity" in velocity_cfg.rewards
    assert "upright" in velocity_cfg.rewards
    assert "descent_speed" not in velocity_cfg.rewards
    assert "staged_curriculum" in velocity_cfg.curriculum
    assert "fell_over" in velocity_cfg.terminations
    assert velocity_cfg.scene.entities["robot"] is not MICRODUCK_ALLCOLLISION_ROBOT_CFG


# ── sitstand ────────────────────────────────────────────────────────────────


def test_sitstand_replaces_the_twist_slot_with_a_posture_flag(sitstand_cfg):
    command = sitstand_cfg.commands["twist"]
    assert isinstance(command, mdp.SitStandCommandCfg)
    assert command.class_type is mdp.SitStandCommand
    # Stand is the all-zero command, i.e. the same idle every other slot uses:
    # the runtime only has to write 0 or 1 into the vx input.
    assert command.ranges.lin_vel_x == (0.0, 0.0)
    assert command.ranges.lin_vel_y == (0.0, 0.0)
    assert command.ranges.ang_vel_z == (0.0, 0.0)

    assert tuple(command.resampling_time_range) == POSTURE_DWELL_S
    assert command.sit_prob == SIT_PROB
    assert command.ramp_s == POSTURE_RAMP_S
    # The rise gets its own, much shorter ramp. 1.5 s is the DESCENT anti-crash
    # pace (gravity supplies that speed and an instant drop is unsafe); the
    # measured stroke is a 0.4-0.7 s ballistic lift -- the released policy
    # apexes 0.44 s after the flip (scripts/probe_closed_loop.py sit-trace) and
    # scripts/measure_sit_stand_reach.py finds its best lifts in the same
    # window. Nothing can crash upward, so that direction must not be slewed.
    assert command.ramp_up_s == POSTURE_RAMP_UP_S
    assert 0.0 < POSTURE_RAMP_UP_S < POSTURE_RAMP_S
    assert command.sit_z == SIT_Z == POSTURE_SIT_Z
    assert command.stand_z == STAND_Z == POSTURE_STAND_Z

    # The obs still reads the flag, un-slewed: the internal ramp is a reward
    # detail, the deployment writes the raw 0/1.
    terms = sitstand_cfg.observations["actor"].terms
    assert _term_func(terms["command"]) == "generated_commands"
    assert terms["command"].params["command_name"] == "twist"


def test_sitstand_rewards_track_the_commanded_posture(sitstand_cfg, velocity_cfg):
    rewards = sitstand_cfg.rewards
    for name in ("track_linear_velocity", "track_angular_velocity", "air_time", "pose"):
        assert name not in rewards, name
    # Gait-width terms read the twist slot to decide "should it be walking";
    # with a posture flag there the test is meaningless.
    assert rewards["no_stepping"].weight == 0.0
    assert rewards["feet_distance"].weight == 0.0
    # The head stays commandable, only lighter than during walking -- but it has
    # to be loud enough to survive the head factor the composite shares with it.
    # 0.75 was measured insufficient: the finished 2500-iteration run lost
    # head_pose_tracking (0.68 -> 0.47) and paid head_pose_bias 4x harder
    # (-0.19 -> -0.81) exactly where the inherited head_pose_range curriculum
    # reached its final, wide range at iter 2000, and posture_composite slid
    # 1.15 -> 0.61 with it while every PHYSICAL posture term kept improving. The
    # tracking term is the command-authority signal, so it carries 1.5 now.
    assert rewards["head_pose_tracking"].weight == pytest.approx(1.5)
    assert rewards["head_pose_tracking"].weight > velocity_cfg.rewards[
        "head_pose_tracking"
    ].weight / 2
    # ... and the composite's head factor must not be so tight that a legal head
    # command zeroes the posture score: at head_std 0.40 the final +-1.10 rad
    # envelope costs the whole term. This is the other half of that fix.
    assert rewards["posture_composite"].params["head_std"] >= 0.60

    # Everything that keys off the posture must name the same command term and
    # the same two rest heights.
    for name in ("posture_pose_legs", "posture_pose_l1", "posture_composite"):
        assert rewards[name].params["command_name"] == "twist", name
        assert rewards[name].params["sit_overrides"] == SITTING_TARGET_OVERRIDES, name
    for name in ("posture_height", "posture_height_sharp", "posture_height_l1"):
        assert rewards[name].params["sit_z"] == POSTURE_SIT_Z, name
        assert rewards[name].params["stand_z"] == POSTURE_STAND_Z, name

    # A positive-weighted gentleness helper returns a negative value already; a
    # negative weight would pay the duck for slamming into the floor.
    assert rewards["descent_speed"].weight > 0.0
    assert rewards["gentle_motion"].weight > 0.0


def test_sitstand_resets_half_standing_half_seated(sitstand_cfg):
    params = sitstand_cfg.events["set_ground_state"].params
    assert sitstand_cfg.events["set_ground_state"].func is mdp.set_random_ground_state
    assert params["standing_prob"] == params["sitting_prob"] == 0.5
    assert params["face_down_prob"] == params["face_up_prob"] == 0.0
    assert params["sitting_joint_overrides"] == SITTING_TARGET_OVERRIDES
    assert (params["sitting_z_min"], params["sitting_z_max"]) == (0.05, 0.07)
    assert (params["standing_z_min"], params["standing_z_max"]) == (0.11, 0.12)
    # Head joints are absent from the keyframe so the head stays under
    # head_pose command control during a transition.
    assert set(SITTING_TARGET_OVERRIDES) == set(SIT_JOINT_TARGETS)
    assert not set(SITTING_TARGET_OVERRIDES) & {5, 6, 7, 8}


def test_sitstand_rise_cap_is_only_introduced_late(sitstand_cfg):
    # Any motion tax active while the rise is undiscovered makes the attempt
    # net-negative and the skill is never found: timing, not magnitude. The
    # 2026-11 run proved the other half of that sentence too -- a cap set BELOW
    # the speed the rise actually needs deletes a rise that has already been
    # discovered (posture_composite 1.49 @ iter 1068 -> 0.60 @ 2706, exactly
    # where the old 0.08 m/s limit armed at 2000/3000, and no later checkpoint
    # could stand up again). So this term is now (a) a backstop ABOVE the
    # working speed and (b) a single late stage.
    assert sitstand_cfg.rewards["rise_speed"].weight == 0.0
    stages = sitstand_cfg.curriculum["rise_speed_weight"].params["weight_stages"]
    assert stages[0] == {"step": 0, "weight": 0.0}
    assert stages[-1]["weight"] > 0.0
    # Late relative to the 2500-iteration budget: the backstop may only land
    # after the transition bootstrap has had the better part of a run to
    # produce the motion.
    assert stages[1]["step"] >= 1400 * NUM_STEPS_PER_ENV
    # Above the burst a real stand-up needs. The RISE ramp asks for
    # 53 mm / 0.5 s = 0.106 m/s and crossing the heels goes past that, so the
    # backstop has to sit above the pace it exists to leave alone (the old
    # 0.08 m/s limit was below it and deleted a discovered rise).
    max_up_vel = sitstand_cfg.rewards["rise_speed"].params["max_up_vel"]
    assert max_up_vel >= 0.15
    assert max_up_vel > (STAND_Z - SIT_Z) / POSTURE_RAMP_UP_S
    # Cheap enough that the fastest credible rise stays a net gain: the charge
    # at a violent 0.3 m/s must not outweigh what posture_motion pays for the
    # same stroke, or the rational policy stops rising.
    worst_excess = 0.3 - max_up_vel
    assert stages[-1]["weight"] * worst_excess <= sitstand_cfg.rewards["posture_motion"].weight
    assert sitstand_cfg.events["push_robot"].params["velocity_range"] == {
        "x": (0.0, 0.0),
        "y": (0.0, 0.0),
    }


def test_sitstand_transition_bootstrap_pays_for_the_first_step(sitstand_cfg):
    # The 2026-11-12/13 checkpoint sweep: over 0 -> 14400 iterations
    # ``rise_bootstrap`` never left ~0.002 and no exported checkpoint could
    # stand back up from a seated start. Everything that could pay for the rise
    # needed the trunk to already be moving, so the driver went onto the joint
    # closure rate instead, which is nonzero the moment the knees start out.
    motion = sitstand_cfg.rewards["posture_motion"]
    assert motion.func is mdp.posture_motion_bootstrap
    assert motion.weight > 0.0  # the function returns a non-negative score
    assert motion.params["command_name"] == "twist"
    assert motion.params["sit_overrides"] == SITTING_TARGET_OVERRIDES
    assert motion.params["joint_indices"] == MOTION_BOOTSTRAP_JOINTS
    # DIRECTION-ASYMMETRIC CAVEAT (2026-11-14): the cap only has to stay above
    # the pace of the direction it exists to discipline. A stroke paced to the
    # 1.5 s DESCENT ramp must not already sit at the cap, or the term saturates
    # and stops teaching the glide it is there for. The RISE is deliberately
    # faster than the cap (1.35 rad of knee in POSTURE_RAMP_UP_S): saturating
    # means a full-rate stroke is paid full for the whole 0.5 s, which is the
    # point -- the descent already exists and needs pacing, the rise does not
    # exist and needs attempts.
    knee_travel = abs(SIT_JOINT_TARGETS[3])
    assert motion.params["max_rate"] > knee_travel / POSTURE_RAMP_S
    assert motion.params["max_rate"] < knee_travel / POSTURE_RAMP_UP_S
    # Discovery driver: on from step 0 and deliberately outside the step-keyed
    # curricula, which --agent.resume would report as already elapsed.
    assert "posture_motion_weight" not in sitstand_cfg.curriculum
    # And it must stay louder than the terms that pay for RESTING, which is the
    # pull that held the last run in the seated basin: the driver has to beat
    # the compromise it is trying to break out of.
    assert motion.weight >= max(
        sitstand_cfg.rewards["posture_composite"].weight,
        sitstand_cfg.rewards["posture_stillness"].weight,
    )


def test_sitstand_leaves_the_head_counterweight_untaxed(sitstand_cfg, velocity_cfg):
    """The rise is a head/trunk counterweight swing, so no tax may price it away.

    Measured 2026-11 by running both models closed-loop in THIS env from a
    seated spawn under a constant STAND command (256 envs, 12 s):
      official sitstand.onnx  apex max 0.1206 m, 73.8 % of envs above 0.095 m
      our previous recipe     apex max 0.0719 m,  0.0 % above 0.095 m
    The reward tables are otherwise the same weights, and the production
    sitstand task carries no head_pose_bias at all (it documents the head as an
    allowed third support point). Keeping the inherited term is what made the
    rise unfindable: with the knees already folded, leg extension does not lift
    the trunk, so the counterweight is the only first step that exists.
    """
    assert "head_pose_bias" in velocity_cfg.rewards  # inherited, then zeroed
    assert sitstand_cfg.rewards["head_pose_bias"].weight == pytest.approx(0.0)
    assert "head_pose_bias_weight" not in sitstand_cfg.curriculum
    # Command authority still has to exist, just without the deviation tax: the
    # tracking term is the loud signal and the composite factor keeps the head
    # off the floor at rest.
    assert sitstand_cfg.rewards["head_pose_tracking"].weight > 0.0
    assert (
        sitstand_cfg.rewards["posture_composite"].params["head_std"] >= 0.60
    ), "a legal head sweep must not zero the posture goal"


def test_sitstand_rise_pays_through_the_last_centimetres(sitstand_cfg):
    """The endgame above the heels needs a gradient of its own.

    The official model gets the trunk up but does not hold it: only ~5 % of the
    envs that cross 0.095 m are still standing at the end of the episode. At
    weight 0.75 a genuine 0.1 m/s rise earned 0.5/s against a rest stack worth
    ~9/s, so the half of the stroke that actually moves could not compete. The
    floor below keeps it at least as loud as the destination it exists to reach;
    max_height / max_vz cap it, so a launch off the ground earns no more than a
    brisk controlled rise.
    """
    rise = sitstand_cfg.rewards["rise_bootstrap"]
    assert rise.func is mdp.posture_rise_bootstrap
    assert rise.params["command_name"] == "twist"
    # Still paying once the trunk is at the standing height, then stops.
    assert rise.params["max_height"] > STAND_Z
    # Above the speed the 0.5 s RISE ramp asks for, so the cap is a backstop
    # and not a limit on the only stroke that works.
    assert rise.params["max_vz"] > (STAND_Z - SIT_Z) / POSTURE_RAMP_UP_S
    assert rise.weight >= max(
        sitstand_cfg.rewards["posture_composite"].weight,
        sitstand_cfg.rewards["posture_stillness"].weight,
    )
    # Pumping the bob must not be free: every upward burst has a downward half,
    # and that half has to be charged from step 0 (the discovery window).
    assert sitstand_cfg.rewards["descent_speed"].weight > 0.0


def test_sitstand_rise_setpoint_is_out_of_the_way_of_the_measured_stroke(
    sitstand_cfg,
):
    """The moving setpoint must not be AHEAD of the only mechanism that works.

    MEASURED, and it is what the symmetric ramp got wrong: with a 1.5 s upward
    slew, at the apex of a 0.44 s stroke (z = 0.099 m) the setpoint had travelled
    only to 0.073 m. So exactly when the top of the lift had to be paid for,
    ``posture_height``/``posture_height_sharp``/``posture_composite`` scored ~0
    on being too HIGH and ``posture_stillness``'s ramp-done gate
    (|flag - alpha| < 0.02) was still shut. The rise ramp has to be essentially
    done by the time the stroke peaks, not a second later.
    """
    command = sitstand_cfg.commands["twist"]
    # At the measured apex (t = 0.44 s) the setpoint must already be ~90 % of
    # the way to the stand target; the symmetric 1.5 s ramp had covered 29 %.
    assert 0.44 / POSTURE_RAMP_UP_S >= 0.85
    assert 0.44 / POSTURE_RAMP_S < 0.35
    # And it must finish inside the window the top of the stroke is actually
    # held (apex 0.44 s, back at the 0.053 m crouch by ~0.65 s).
    assert POSTURE_RAMP_UP_S <= 0.65
    # The descent keeps the anti-crash pace: gravity supplies that speed, and an
    # instant drop is both profitable and unsafe. Only that direction is slewed.
    assert command.ramp_s >= 1.5
    # And the harness latency number the demo is built around stays unchanged.
    assert POSTURE_RAMP_S == 1.5


def test_sitstand_pays_for_the_band_the_seated_start_can_hold(sitstand_cfg):
    """Destination terms must aim at a height the seated spawn can REACH.

    STAND_Z = 0.111 m is the height of a robot that SPAWNED standing. Measured
    from the seated keyframe in this physics (sit-trace on the released policy:
    apex 0.094-0.099 m; 2048 parameterised open-loop strokes: best apex
    0.103-0.108 m), and the crossings sink back to the 0.053 m crouch within
    0.2 s -- HOME legs with the feet where the sit put them satisfy the whole
    POSE stack (a stalled run logs posture_pose_legs 3.35 of 4.0) while the
    height stack, Gaussian on 0.111, pays ~0.03 there. Nothing used to pay for
    being up, so nothing stayed up.
    """
    term = sitstand_cfg.rewards["stand_attainment"]
    assert term.func is mdp.posture_stand_attainment
    params = term.params
    assert params["command_name"] == "twist"
    # The ladder tops out at the measured holdable height -- deliberately NOT
    # at STAND_Z -- and starts just above the seat.
    assert params["full_z"] == STAND_REACH_Z == params["floor_z"] + 0.032
    assert params["floor_z"] == STAND_LIFT_FLOOR_Z
    assert SIT_Z < STAND_LIFT_FLOOR_Z < STAND_REACH_Z < STAND_Z
    # Unfarmable by hopping: it saturates at the reachable band, so the only
    # way to collect more of it is to collect it for longer.
    assert params["full_z"] - params["floor_z"] >= 0.02


def test_sitstand_attainment_ladder_reaches_down_to_phase_one(sitstand_cfg):
    """The ladder must start BELOW the first thing the seated rise can do.

    This is the bug that killed run 2026-11-14_18-31-18. stand_attainment there
    was a step: zero under 0.095 m, full 3 mm later. Re-tracing the checkpoint
    (scripts/probe_closed_loop.py sit-trace, iter 500) showed a policy that had
    learned phase 1 of the rise and no more -- hip_pitch -0.50 -> -0.61 rad with
    the knees still folded, trunk 0.0676 -> 0.0700 m, the best moment it ever
    reached -- and then extended the knees to HOME, sank to the 0.053 m crouch
    and stayed there. Nothing between the seat and 0.095 m paid, so there was
    no gradient anywhere the seated start could actually move: the logged term
    climbed to 1.42 at iter 753 while closed-loop crossings stayed at 0.0 %, all
    of it collected by envs that SPAWNED standing. A 30 mm climb cannot be
    discovered as one step, so the bottom rung has to sit under phase 1.
    """
    params = sitstand_cfg.rewards["stand_attainment"].params
    phase1_apex_z = 0.070  # measured, sit-trace iter 500
    assert params["floor_z"] < phase1_apex_z
    # ... and phase 1 must therefore earn a real, non-trivial fraction.
    assert (phase1_apex_z - params["floor_z"]) / (
        params["full_z"] - params["floor_z"]
    ) >= 0.1
    # The old gate must not come back as the floor: it is ABOVE phase 1.
    assert params["floor_z"] < STAND_UPRIGHT_Z
    # Aggressive on purpose: 8.0/s at the top has to out-pay the ~6.2/s the
    # stalled crouch earns from the pose terms, which is the basin that keeps
    # winning. It still stays under the height-tracking + bootstrap pair that
    # keeps the ascent honest, so no single term outweighs the task mass the
    # sim2real regularisers are tuned against.
    term = sitstand_cfg.rewards["stand_attainment"]
    assert term.weight >= 8.0
    assert term.weight < (
        sitstand_cfg.rewards["posture_height_l1"].weight
        + sitstand_cfg.rewards["rise_bootstrap"].weight
    )
    assert term.weight >= max(
        sitstand_cfg.rewards["posture_composite"].weight,
        sitstand_cfg.rewards["posture_stillness"].weight,
        sitstand_cfg.rewards["posture_motion"].weight,
    )


def test_posture_stand_attainment_is_a_ladder_on_height_and_uprightness():
    """Zero under SIT / at the floor, linear, saturating, plank-excluded."""
    z = torch.tensor(
        [0.053, 0.066, 0.070, 0.082, 0.098, 0.120, 0.098, 0.130],
        dtype=torch.float32,
    )
    tilt = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, math.radians(80.0)])
    sit = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0])

    class _Data:
        root_link_pos_w = torch.stack(
            [torch.zeros_like(z), torch.zeros_like(z), z], dim=-1
        )
        # Rotation about the y axis: tilt(theta) -> [cos, 0, sin, 0].
        root_link_quat_w = torch.stack(
            [
                torch.cos(tilt / 2),
                torch.zeros_like(tilt),
                torch.sin(tilt / 2),
                torch.zeros_like(tilt),
            ],
            dim=-1,
        )

    class _Asset:
        data = _Data()

    class _Terrain:
        env_origins = torch.zeros(z.numel(), 3)

    class _Scene:
        terrain = _Terrain()

        def __getitem__(self, name):
            assert name == "robot"
            return _Asset()

    class _Commands:
        @staticmethod
        def get_command(name):
            assert name == "twist"
            return sit.unsqueeze(-1)

    class _Env:
        scene = _Scene()
        command_manager = _Commands()

    score = mdp.posture_stand_attainment(
        _Env(),
        "twist",
        floor_z=STAND_LIFT_FLOOR_Z,
        full_z=STAND_REACH_Z,
    )

    # The measured stalled crouch, and the floor itself: nothing.
    assert score[0] == pytest.approx(0.0)
    assert score[1] == pytest.approx(0.0)
    # THE RANK THAT THE GATE USED TO MISS: the phase-1 apex a trained policy
    # actually reached (0.070 m) now earns a real 12.5 % instead of zero.
    assert score[2] == pytest.approx(0.125, abs=1e-3)
    # Mid-ladder is linear at full uprightness, and saturates at STAND_REACH_Z.
    assert score[3] == pytest.approx(0.5, abs=1e-3)
    assert score[4] == pytest.approx(1.0)
    # 22 mm above the band still pays exactly 1.0: a hop earns no more than a
    # hold, so the extra centimetres cannot be farmed.
    assert score[5] == pytest.approx(1.0)
    # A SIT command zeroes it at stand height, so it can never fight a descent.
    assert score[6] == pytest.approx(0.0)
    # And the same height reached by an 80 deg flop/plank collects nothing.
    assert score[7] < 0.02, score[7].item()
    # Every step up the ladder pays more: the gradient is never zero between
    # the seat and the stand, which is precisely what a gate cannot offer.
    assert torch.all(score[2:5] > score[1:4])


def test_sitstand_opens_the_head_envelope_early_enough(sitstand_cfg):
    """The head curriculum must finish while the run still has budget to adapt.

    Inherited from the velocity task, this ramp only reached
    HEAD_POSE_RANGE_FINAL at iter 2000 of a 2500-iteration run: the policy spent
    its last 500 iterations discovering that big head commands exist, and lost
    both the tracking term and the shared composite factor on the way. Same
    reason the standup task spaces its stages against max_iterations.
    """
    stages = sitstand_cfg.curriculum["head_pose_range"].params["range_stages"]
    steps = [stage["step"] for stage in stages]
    assert steps == sorted(steps) and steps[0] == 0
    assert steps[-1] // NUM_STEPS_PER_ENV <= 1200
    assert tuple(stages[-1]["ranges"]) == HEAD_POSE_RANGE_FINAL
    # Half the budget must still be left after the envelope is fully open.
    assert (
        steps[-1] < MicroduckSitStandRlCfg.max_iterations * NUM_STEPS_PER_ENV / 2
    ), steps[-1]


def _curriculum_steps(cfg) -> dict:
    """{curriculum term name: largest step it is keyed to} for a task cfg."""
    out = {}
    for name, term in cfg.curriculum.items():
        steps = [
            stage["step"]
            for value in term.params.values()
            if isinstance(value, list)
            for stage in value
            if isinstance(stage, dict) and "step" in stage
        ]
        if steps:
            out[name] = max(steps)
    return out


def test_posture_curricula_finish_inside_the_training_budget(sitstand_cfg, standup_cfg):
    """A stage keyed past max_iterations is a stage that never fires.

    The recipe used to assume a 12k / 18k run (rise cap at 3000, standup polish
    at 4000) while the released production policies all train in ~2000
    iterations. Both budgets and every stage are now written against the same
    short run, so this checks the schedule and the budget against each other
    instead of letting either drift.

    The budgets are per-task literals, and both are the ~2000-iteration order
    the released production policies actually train at. The standup number used
    to be an honest exception (8_000) because its four squeeze stages needed
    4_500 iterations to arrive at a flat prone spawn -- the one state measured to
    have NO solution. With the fallen birth restated as tucked + momentum-carrying
    there is nothing left to pay iterations for, so standup now fits the same
    budget as sitstand: 1_200 to finish the squeeze, 1_300 to train against the
    real bar.
    """
    budgets = {"sitstand": 2_500, "standup": 2_500}
    for cfg, rl_cfg, name in (
        (sitstand_cfg, MicroduckSitStandRlCfg, "sitstand"),
        (standup_cfg, MicroduckStandUpRlCfg, "standup"),
    ):
        limit = rl_cfg.max_iterations * NUM_STEPS_PER_ENV
        assert rl_cfg.max_iterations <= budgets[name], name
        for term, step in _curriculum_steps(cfg).items():
            assert step < limit, f"{name}/{term} ends after the run does"
        # ... and dense enough that the best checkpoint can be swept for.
        assert rl_cfg.save_interval <= 500, name


# ── ground pick ─────────────────────────────────────────────────────────────


def test_groundpick_twist_slot_is_a_phase_clock(ground_pick_cfg):
    command = ground_pick_cfg.commands["twist"]
    assert isinstance(command, mdp.GroundPickPhaseCommandCfg)
    assert command.class_type is mdp.GroundPickPhaseCommand
    assert command.period == GP_PERIOD
    assert tuple(command.resampling_time_range) == (GP_PERIOD, GP_PERIOD)
    assert command.ranges.lin_vel_x == (0.0, 0.0)
    # Decorrelated start phase while training, standing start in play (that is
    # what the deployment replay of one button press looks like).
    assert command.randomize_phase is True
    assert make_microduck_ground_pick_env_cfg(play=True).commands["twist"].randomize_phase is False

    assert (DESCENT_END, HOLD_END, RISE_END) == GP_BOUNDARIES
    assert 0.0 < DESCENT_END < HOLD_END < RISE_END < 1.0


def test_groundpick_zeroes_the_head_and_body_command_slots(ground_pick_cfg):
    # The bill IS the gesture: a head-pose command would fight the descent, so
    # those two slots become constant zeros -- same width, same dict position.
    terms = ground_pick_cfg.observations["actor"].terms
    assert list(terms) == ACTOR_TERMS
    for group in ("actor", "critic"):
        group_terms = ground_pick_cfg.observations[group].terms
        assert _term_func(group_terms["head_command"]) == "zero_command_padding", group
        assert group_terms["head_command"].params == {"dim": 4}, group
        assert _term_func(group_terms["body_command"]) == "zero_command_padding", group
        assert group_terms["body_command"].params == {"dim": 6}, group

    assert "head_pose_tracking" not in ground_pick_cfg.rewards
    assert "head_pose_bias" not in ground_pick_cfg.rewards
    # ... and nothing is left to curriculum.
    assert "head_pose_range" not in ground_pick_cfg.curriculum
    assert "head_pose_bias_weight" not in ground_pick_cfg.curriculum


def test_groundpick_reward_phases_match_the_command_boundaries(ground_pick_cfg):
    rewards = ground_pick_cfg.rewards
    proximity = rewards["mouth_ground_proximity"].params
    assert proximity["command_name"] == "twist"
    assert proximity["target_height"] == MOUTH_TARGET_Z == GP_MOUTH_TARGET_Z == 0.0
    assert proximity["std"] == MOUTH_REWARD_STD == pytest.approx(0.10)
    assert (proximity["descent_end"], proximity["hold_end"], proximity["rise_end"]) == GP_BOUNDARIES

    # Primary task objectives and return aids match the production recipe.
    expected_weights = {
        "mouth_ground_proximity": 3.0,
        "mouth_perpendicular_to_ground": 2.0,
        "ground_pick_return_pose_legs": 6.0,
        "ground_pick_return_pose_neck": 6.0,
        "return_upright": 4.0,
        "neck_vel_descent": -0.1,
        "feet_grounded": 3.0,
        "feet_flat": -2.0,
        "head_impact_penalty": -2.0,
    }
    for name, weight in expected_weights.items():
        assert rewards[name].weight == pytest.approx(weight), name
    assert rewards["ground_pick_return_pose_legs"].params["joint_indices"] == [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]
    assert rewards["ground_pick_return_pose_neck"].params["joint_indices"] == [5, 6, 7, 8]
    assert rewards["ground_pick_return_pose_legs"].params["std"] == pytest.approx(0.3)
    assert rewards["ground_pick_return_pose_neck"].params["std"] == pytest.approx(0.15)
    assert rewards["return_upright"].params["std"] == pytest.approx(0.4)
    for name in ("ground_pick_return_pose_legs", "ground_pick_return_pose_neck", "return_upright"):
        assert rewards[name].params["hold_end"] == HOLD_END
        assert rewards[name].params["rise_end"] == RISE_END

    # The former hand-picked low pose is no longer part of the task.
    for name in ("ground_pick_phase_pose", "ground_pick_trunk_pitch", "ground_pick_overlean", "ground_pick_rest_stillness"):
        assert name not in rewards

    impact = rewards["head_impact_penalty"]
    assert impact.func is mdp.body_impact_cost
    assert impact.params["sensor_name"] == "head_impact_contact"
    sensor_names = {sensor.name for sensor in ground_pick_cfg.scene.sensors}
    assert "head_impact_contact" in sensor_names
    assert "head_impact_contact" in ground_pick_cfg.terminations["nan_state"].params["sensor_names"]
    assert rewards["no_stepping"].weight == 0.0
    assert rewards["feet_distance"].weight == 0.0


def _ground_pick_reward_env(phase, mouth_z, joint_pos=None, joint_vel=None):
    """Small deterministic env for the phase-shaped ground-pick rewards."""
    phase = torch.as_tensor(phase, dtype=torch.float32).reshape(-1)
    n = phase.numel()
    default = torch.zeros(n, 14)
    default[:, 5:7] = 0.3491
    if joint_pos is None:
        joint_pos = default.clone()
    if joint_vel is None:
        joint_vel = torch.zeros(n, 14)

    class _Asset:
        def find_joints(self, pattern):
            return list(range(14)), []

        class data:
            pass

        data.joint_pos = torch.as_tensor(joint_pos, dtype=torch.float32).clone()
        data.joint_vel = torch.as_tensor(joint_vel, dtype=torch.float32).clone()
        data.default_joint_pos = default
        data.site_pos_w = torch.zeros(n, 1, 3)
        data.site_pos_w[:, 0, 2] = torch.as_tensor(mouth_z, dtype=torch.float32).reshape(-1)
        data.site_quat_w = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1, 1)
        data.root_link_quat_w = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1)

    class _Scene(dict):
        terrain = SimpleNamespace(env_origins=torch.zeros(n, 3))

        def __init__(self):
            super().__init__(robot=_Asset())

    class _Commands:
        @staticmethod
        def get_command(name):
            assert name == "twist"
            return torch.stack(
                [torch.cos(2 * torch.pi * phase), torch.sin(2 * torch.pi * phase), torch.zeros_like(phase)],
                dim=-1,
            )

    return SimpleNamespace(scene=_Scene(), command_manager=_Commands(), device="cpu", num_envs=n)


def test_groundpick_mouth_reward_uses_the_production_floor_target(ground_pick_cfg):
    term = ground_pick_cfg.rewards["mouth_ground_proximity"]
    heights = torch.tensor([0.140, 0.120, 0.100, 0.050, 0.020, 0.0, -0.020])
    env = _ground_pick_reward_env([0.40] * heights.numel(), heights)
    params = dict(term.params)
    params["asset_cfg"] = SceneEntityCfg("robot", site_names=["mouth_tip"])
    params["asset_cfg"].site_ids = [0]
    score = mdp.mouth_ground_proximity_phased(env, **params)
    values = score.tolist()
    assert values[5] == pytest.approx(1.0)
    assert all(a < b for a, b in zip(values[:4], values[1:5]))
    assert values[4] < values[5]
    assert 0.0 < values[0] < 1.0
    assert 0.0 < values[6] < values[5]

    # Production's gate peaks in the low hold, tapers through the rise and is
    # zero during upright rest; the independent return rewards take over there.
    env = _ground_pick_reward_env([0.0, 0.40, (HOLD_END + RISE_END) / 2, 0.90], [0.02] * 4)
    score = mdp.mouth_ground_proximity_phased(env, **params).tolist()
    proximity = math.exp(-((0.02 / MOUTH_REWARD_STD) ** 2))
    assert score[0] == pytest.approx(0.0)
    assert score[1] == pytest.approx(proximity)
    assert score[2] == pytest.approx(0.5 * proximity)
    assert score[3] == pytest.approx(0.0)


def test_groundpick_return_rewards_begin_after_the_low_hold(ground_pick_cfg):
    phases = torch.tensor([0.40, HOLD_END, (HOLD_END + RISE_END) / 2, 0.90])
    env = _ground_pick_reward_env(phases, [0.02] * 4)
    for name in ("ground_pick_return_pose_legs", "ground_pick_return_pose_neck"):
        score = mdp.ground_pick_return_pose_phased(env, **ground_pick_cfg.rewards[name].params)
        assert torch.allclose(score, torch.tensor([0.0, 0.0, 0.5, 1.0]), atol=1e-5)
    upright = mdp.ground_pick_return_upright_phased(env, **ground_pick_cfg.rewards["return_upright"].params)
    assert torch.allclose(upright, torch.tensor([0.0, 0.0, 0.5, 1.0]), atol=1e-5)


def test_groundpick_brakes_neck_speed_during_descent_and_low_hold(ground_pick_cfg):
    term = ground_pick_cfg.rewards["neck_vel_descent"]
    assert term.func is mdp.neck_vel_descent_penalty
    assert term.weight == pytest.approx(-0.1)
    assert term.params["command_name"] == "twist"
    assert term.params["joint_indices"] == [5, 6, 7, 8]
    assert term.params["hold_end"] == HOLD_END

    phases = [0.10, DESCENT_END - 0.001, 0.40, HOLD_END, 0.60, 0.90]
    joint_vel = torch.zeros(len(phases), 14)
    joint_vel[0, 0] = 100.0  # leg speed is not part of the head-dive cost
    joint_vel[:, 5:9] = torch.tensor([1.0, 2.0, 3.0, 4.0])
    env = _ground_pick_reward_env(phases, [0.10] * len(phases), joint_vel=joint_vel)
    cost = mdp.neck_vel_descent_penalty(env, **term.params)

    expected = (1.0**2 + 2.0**2 + 3.0**2 + 4.0**2) / 4.0
    assert torch.allclose(cost[:3], torch.full((3,), expected))
    assert torch.all(cost[3:] == torch.zeros_like(cost[3:]))


def test_groundpick_curriculum_matches_production_smoothness_and_delayed_pushes(ground_pick_cfg):
    assert "ground_pick_depth" not in ground_pick_cfg.curriculum
    action = ground_pick_cfg.curriculum["action_rate_weight"].params["weight_stages"]
    assert action == ACTION_RATE_STAGES
    assert [s["weight"] for s in action] == [-0.8, -1.5, -2.0]
    assert [s["step"] // NUM_STEPS_PER_ENV for s in action] == [0, 250, 500]
    assert ground_pick_cfg.rewards["neck_action_rate_l2"].weight == pytest.approx(-1.0)
    assert ground_pick_cfg.rewards["joint_torques_l2"].weight == pytest.approx(-5e-3)

    push = ground_pick_cfg.curriculum["push_magnitude"].params["push_stages"]
    assert push == PUSH_STAGES
    assert push[0]["velocity_range"] == {"x": (0.0, 0.0), "y": (0.0, 0.0)}
    assert [s["step"] // NUM_STEPS_PER_ENV for s in push] == [0, 3000, 6000, 9000, 11000]
    assert MicroduckGroundPickRlCfg.max_iterations == 20_000
    for term, step in _curriculum_steps(ground_pick_cfg).items():
        assert step < MicroduckGroundPickRlCfg.max_iterations * NUM_STEPS_PER_ENV, term

    # The production live-manager weight patch still reaches its final stage.
    term_cfg = SimpleNamespace(weight=-0.8)
    manager = SimpleNamespace(get_term_cfg=lambda name: term_cfg)
    env = SimpleNamespace(common_step_counter=501 * NUM_STEPS_PER_ENV, reward_manager=manager)
    value = mdp.reward_weight(env, torch.empty(0), **ground_pick_cfg.curriculum["action_rate_weight"].params)
    assert value.item() == pytest.approx(-2.0)
    assert term_cfg.weight == pytest.approx(-2.0)


# ── standup ─────────────────────────────────────────────────────────────────


def test_standup_keeps_the_twist_slot_alive_but_near_zero(standup_cfg):
    command = standup_cfg.commands["twist"]
    ranges = command.ranges
    assert ranges.lin_vel_x == (-0.01, 0.01)
    assert ranges.lin_vel_y == (-0.01, 0.01)
    assert ranges.ang_vel_z == (-0.05, 0.05)
    # Resampled once per episode so the value cannot flicker mid-recovery.
    assert command.resampling_time_range[0] >= STANDUP_EPISODE_LENGTH_S

    # The tiny ranges are necessary but NOT sufficient. mjlab's
    # UniformVelocityCommand._resample_command post-processes the sample for
    # special-case fractions, and `rel_forward_envs` (default 0.2, inherited
    # from the velocity task) OVERWRITES the drawn vx with |vx|.clamp(min=0.3)
    # and zeroes vy/wz -- so 20 % of recovery envs were born with a 0.3 m/s
    # walk request in the slot this task declares inert, invisible in the
    # reward logs (the terms that could read it are zeroed in the cfg) and only
    # showing up as a nondeterministic failure of the real-env version of this
    # contract. Every one of these switches has to be turned off explicitly.
    for name in ("rel_standing_envs", "rel_heading_envs", "rel_forward_envs"):
        assert getattr(command, name) == 0.0, name
    assert getattr(command, "rel_rotation_envs", 0.0) == 0.0
    assert getattr(command, "init_velocity_prob", 0.0) == 0.0

    # The recovery does not need the neck, so the head stays commandable here
    # (unlike ground pick) and the runtime can still look around once up.
    assert _term_func(standup_cfg.observations["actor"].terms["head_command"]) == "generated_commands"
    assert standup_cfg.rewards["head_pose_tracking"].weight == pytest.approx(0.75)


def test_standup_starts_from_every_ground_pose(standup_cfg):
    event = standup_cfg.events["set_ground_state"]
    assert event.func is mdp.set_random_ground_state
    params = event.params
    assert (params["prone_z_min"], params["prone_z_max"]) == PRONE_Z
    assert (params["sitting_z_min"], params["sitting_z_max"]) == SITTING_Z
    assert (params["standing_z_min"], params["standing_z_max"]) == STANDING_Z
    assert params["sitting_joint_overrides"] == SITTING_TARGET_OVERRIDES
    # The on-the-back bucket is empty at every stage, by measurement rather than
    # by taste: no open-loop search got the trunk under 60 deg from a supine
    # spawn, with or without momentum, so a batch fraction spent there is a
    # reward-free fallen_tax drain that teaches "stop moving".
    assert params["face_up_prob"] == FACE_UP_PROB == 0.0
    assert event.params["face_down_prob"] == 0.45

    stages = standup_cfg.curriculum["ground_state_mix"].params["param_stages"]
    assert [stage["step"] for stage in stages] == sorted(stage["step"] for stage in stages)
    for stage in stages:
        assert sum(stage["params"].values()) == pytest.approx(1.0), stage
        assert stage["params"]["face_up_prob"] == 0.0, stage
    # The fallen bucket stays the LARGEST one at every stage, but it is no longer
    # a 60 %-belly-down batch: that mix is what a whole run spent reaching
    # standing_composite 1.38 by iter 300 with recovery_success still exactly 0.0
    # while the sit->stand terms went BACKWARDS (1.38 -> 0.19). The recovery is
    # the rise executed from a worse start pose, not a separate skill, so the
    # rise has to stay funded for the policy to have anything to escalate.
    for stage in stages:
        pos = stage["params"]
        fallen = pos["face_down_prob"] + pos["face_up_prob"]
        assert fallen > pos["sitting_prob"] and fallen > pos["standing_prob"], stage
        # ... and the rise is only ever a minority of the batch, so 20 % of it
        # still practises the sit hand-off it escalates from.
        assert pos["sitting_prob"] >= 0.20, stage

    # The belly-down spawn gets a SMALL off-spine roll only. A +-90 deg roll puts
    # a third of the fallen bucket on its side, and the on-side spawn is its own
    # trap: /tmp/elan_probe.py crossed the gate ZERO times from it in either
    # joint configuration, with a NEGATIVE best score. Rolling also cannot change
    # cos(tilt), so the old +-90 deg noise bought nothing and cost batch.
    assert 0.0 < math.degrees(params["face_down_roll_max"]) <= 30.0

    # And the two things that DO decide whether a fallen spawn is solvable at
    # all: the tucked joint configuration and the pitch rate it arrives with. At
    # 0 rad/s the search crossed the START gate in 0 of 57 600 states; at 2 rad/s
    # in 1003 of them, and the deployment bar in 137.
    assert params["fallen_joint_overrides"] == FALLEN_TUCK_OVERRIDES
    assert params["fallen_omega_range"] == FALLEN_SPAWN_OMEGA_EASY
    assert FALLEN_SPAWN_OMEGA_EASY[1] == FALLEN_SPAWN_OMEGA[1] == pytest.approx(3.0)
    assert params["face_up_omega_range"] == (0.0, 0.0)

    # The TILT band is pinned at the flat, genuinely-fallen pose everything
    # collapses to (measured: spawns from 15 to 75 deg all settle at 80-91 deg
    # inside 2 s), and it must stay above the "genuinely fallen" gate or the
    # bucket stops being an armed recovery at all.
    for key in ("face_up_tilt_min", "face_down_tilt_min"):
        tilt_min = math.degrees(params[key])
        assert FALLEN_TILT_DEG + 5.0 <= tilt_min < 90.0, key
        assert tilt_min == FALLEN_SPAWN_TILT_MIN_DEG, key
    for key in ("face_up_tilt_max", "face_down_tilt_max"):
        assert math.degrees(params[key]) == pytest.approx(FALLEN_SPAWN_TILT_MAX_DEG), key
        assert FALLEN_SPAWN_TILT_MAX_DEG > FALLEN_SPAWN_TILT_MIN_DEG
    assert params["face_up_tilt_min"] == params["face_down_tilt_min"]
    assert params["face_up_tilt_max"] == params["face_down_tilt_max"]

    # The goal height is the same measured standing height the sitstand task
    # rewards, so the two policies agree about what "up" is.
    assert standup_cfg.rewards["height_stand"].params["target_height"] == POSTURE_STAND_Z
    assert standup_cfg.rewards["standing_composite"].params["target_height"] == POSTURE_STAND_Z


def test_standup_recovery_economics_pay_for_the_attempt(standup_cfg):
    """The 7000-iteration run did not stand up because trying was not worth it.

    ``upright_progress`` sat at +0.0019/step for 5600 iterations with the
    destination stack reading ~0 the whole time: no gradient anywhere off the
    goal, and an episode-long rest that cost nothing. Four things have to be
    true at once for the flip to be worth discovering, and each is checked here
    so a future retune cannot silently give one of them back.
    """
    rewards = standup_cfg.rewards
    dt = POLICY_DT_S

    # (1) The path has to speak at least as loudly as the goal spike. Both
    # progress terms are Δ-potentials, so what one COMPLETED prone->stand rise
    # collects is weight * Δphi: cos(tilt) goes ~0 -> 1, z goes the top of the
    # prone band -> the ceiling.
    ceiling = rewards["height_progress"].params["ceiling"]
    rise_shaping = (
        rewards["upright_progress"].weight
        + rewards["height_progress"].weight * (ceiling - PRONE_Z[1])
    )
    assert rewards["upright_progress"].func is mdp.upright_progress
    assert rewards["height_progress"].func is mdp.height_progress
    assert rise_shaping >= rewards["recovery_success"].weight

    # (2) Resting down must cost more than resting up pays nothing: a flat tax
    # while fallen, so a failed attempt still beats waiting out the clock.
    tax = rewards["fallen_tax"]
    assert tax.func is mdp.fallen_state_penalty
    assert tax.weight < 0.0
    # ... gated on TILT ONLY. A height gate is farmable from the sit
    # (z = 0.058, trunk upright) and that is how three production velstand runs
    # ended up sitting instead of recovering.
    assert tax.params["gate_tilt_above_deg"] == FALLEN_TILT_DEG
    assert "gate_z_below" not in tax.params

    # (3) The tax release and the bounty must describe the SAME state, or a
    # policy can stop in the gap: still charged, never rewarded, no reason up.
    bounty = rewards["recovery_success"]
    assert bounty.func is mdp.recovery_success
    assert bounty.params["fallen_tilt_deg"] == tax.params["gate_tilt_above_deg"]
    assert bounty.params["up_tilt_deg"] == tax.params["release_tilt_below_deg"]
    assert bounty.params["up_z"] == tax.params["release_z_above"]
    # ... and "the same state" now includes persistence and support: one pair of
    # constants feeds both terms, so a launch can never release the tax while it
    # is still failing to pay (or, worse, pay while it is still being charged).
    assert bounty.params["up_hold_s"] == tax.params["release_hold_s"] == RECOVERED_HOLD_S
    assert (
        bounty.params["up_vz_abs_max"] == tax.params["release_vz_abs_max"]
        == RECOVERED_VZ_ABS_MAX
    )
    # The hold is deliberately EASIER than what the runtime router demands
    # (0.5 s in infer_onnx_viser.RECOVERY_UPRIGHT_HOLD_S): the sim must never
    # call a recovery complete later than the board does, or the exported policy
    # is trained against a bar its own deployment never checks.
    assert 0.0 < RECOVERED_HOLD_S <= 0.5
    assert RECOVERED_VZ_ABS_MAX > 0.0, "0 would disable the support test"
    # ... and that state has to be inside the real standing envelope: below the
    # measured stand (a wobbling stand dips well under it) but above anything a
    # crouch or a sit can hold.
    assert max(POSTURE_SIT_Z, PRONE_Z[1]) < bounty.params["up_z"] < POSTURE_STAND_Z
    # Units: the reward manager scales EVERY term by dt, so a fire pays
    # weight * dt and a second of tax costs weight * dt * steps/s = weight. The
    # mandatory arming window must not be net-negative against the fire it
    # buys, or the anti-bounce floor would be a tax on succeeding.
    arm_tax = -tax.weight * bounty.params["min_fallen_s"]
    assert bounty.weight * dt >= arm_tax, "arming the bounty cannot cost more than it pays"

    # (4) No attempt tax before the hard start states are even in the batch.
    # The regularisers all key off action swing, and a flip is the largest
    # swing in the task family -- early stages are what taught "do nothing".
    mix_end = standup_cfg.curriculum["ground_state_mix"].params["param_stages"][-1]["step"]
    for name in ("action_rate_weight", "arrival_damping_weight", "head_pose_bias_weight"):
        stages = standup_cfg.curriculum[name].params["weight_stages"]
        changes = [stage for stage in stages[1:] if stage["weight"] != stages[0]["weight"]]
        for stage in changes:
            assert stage["step"] >= mix_end, name
        # ... and the resting value stays the mild one through discovery.
        assert stages[0]["weight"] == pytest.approx(-0.1 if name == "action_rate_weight" else 0.0)
    # The one polish term allowed inside the discovery window is the torque-rate
    # one, which prices the CHANGE of torque rather than the motion itself.
    assert standup_cfg.rewards["joint_torque_rate_l2"].weight == 0.0

    # Horizon: the destination mass and the bounty both land 3-4 s after the
    # drop, so a 2 s discount horizon hides them completely (see the RlCfg note).
    assert MicroduckStandUpRlCfg.algorithm.gamma >= 0.995
    # ... but the entropy bonus stays at the shared value. Boosting it pays the
    # policy for noise exactly where the task has no gradient, which is the
    # fallen state this task is full of: the 0.02 experiment ended with an action
    # std above its own 1.0 initialisation and a falling mean reward.
    assert (
        MicroduckStandUpRlCfg.algorithm.entropy_coef
        == MicroduckVelocityRlCfg.algorithm.entropy_coef
    )
    # The fallen spawn has to be able to arm the bounty inside its own episode,
    # and the floor is a MEASUREMENT: at the shipped hold/velocity settings a
    # policy-less batch crosses the gate 50 times per 192 full episodes at
    # min_fallen_s 0.5 and ZERO times at 1.0, because the e'lan keeps rocking
    # the trunk past the arming tilt between launches (/tmp/gate_holdscan.py).
    # The rise itself takes 2-4 s, so 1.0 s of being down costs no attempt.
    assert bounty.params["min_fallen_s"] == RECOVERY_MIN_FALLEN_S
    assert (
        bounty.params["min_fallen_s"] + RECOVERED_HOLD_S < STANDUP_EPISODE_LENGTH_S
    ), "an arming + hold has to fit in one episode"
    # The fallen spawn uses the same full-depth tuck range as the production
    # roulade task. Re-measured after the neck-range update: deep tucks no longer
    # produce the old 0.21-0.27 m catapult (factor 1.0 mean apex 0.125-0.128 m,
    # max 0.155 m, no NaNs), so the old shallow cap is unnecessary.
    events = standup_cfg.events["set_ground_state"].params
    assert events["fallen_tuck_factor_range"] == FALLEN_TUCK_FACTOR == (0.3, 1.0)
    assert events["fallen_joint_noise_std"] == FALLEN_JOINT_NOISE_STD


def test_standup_recovery_gate_and_elan_band_squeeze_together(standup_cfg):
    """The gate and the élan band are one decision, written twice, and must agree.

    Three runs ended with ``recovery_success`` at exactly 0.0 (300, 2500 and 8000
    iterations) while every stand-from-sit term kept improving. The reason is not
    exploration and not budget: the only positive endpoint sat outside the
    reachable set of the birth state the spawn distribution produced. Two
    ``reward_param_curriculum`` terms move the gate (because ``reward_weight``
    cannot express it without also changing what a stand is worth) and one
    ``event_param_curriculum`` moves the momentum the fallen spawn arrives with,
    because that -- not the lie angle -- is the axis the measurements say
    difficulty actually lives on. Four things have to hold at every stage and
    each one is a real failure mode:

      * the bounty gate and the tax release move as ONE value -- a gap between
        them is a free rest state (production velstand run-5's deep crouch, which
        stopped the tax and never paid the bounty),
      * the gate tilt stays strictly BELOW the spawn band floor, or a fallen
        spawn is "recovered" on the frame it is created,
      * the gate z stays strictly ABOVE the prone spawn band -- the tilt gate
        alone cannot provide that protection, since spawns differ in height only,
      * the last stage is exactly the deployment bar the runtime checks, and the
        élan floor never anneals into the passive start that has no solution.
    """
    bounty_stages = standup_cfg.curriculum["recovery_gate_bounty"].params["param_stages"]
    tax_stages = standup_cfg.curriculum["recovery_gate_tax_release"].params["param_stages"]
    band_stages = standup_cfg.curriculum["spawn_elan_band"].params["param_stages"]

    for term in ("recovery_gate_bounty", "recovery_gate_tax_release"):
        assert standup_cfg.curriculum[term].func is mdp.reward_param_curriculum, term
    assert standup_cfg.curriculum["spawn_elan_band"].func is mdp.event_param_curriculum

    steps = [stage["step"] for stage in bounty_stages]
    assert [stage["step"] for stage in tax_stages] == steps, "the two gates must share a schedule"
    assert [stage["step"] for stage in band_stages] == steps, "the band must share it too"
    assert steps[0] == 0 and steps == sorted(steps)
    # Squeeze finished with most of the run still left to train against the real
    # bar -- the whole point of a 2500-iteration budget.
    assert steps[-1] // NUM_STEPS_PER_ENV <= 0.6 * MicroduckStandUpRlCfg.max_iterations

    # What the cfg pins statically IS stage 0: a resumed run, a play-mode env and
    # the curriculum may never disagree about the starting bar.
    assert bounty_stages[0]["params"] == {
        "up_tilt_deg": START_RECOVERED_UP_TILT_DEG,
        "up_z": START_RECOVERED_UP_Z,
    }
    assert tax_stages[0]["params"] == {
        "release_tilt_below_deg": START_RECOVERED_UP_TILT_DEG,
        "release_z_above": START_RECOVERED_UP_Z,
    }
    assert standup_cfg.rewards["recovery_success"].params["up_tilt_deg"] == START_RECOVERED_UP_TILT_DEG
    # The deployment bar is claimed by the last stage and by nothing else.
    assert bounty_stages[-1]["params"] == {
        "up_tilt_deg": RECOVERED_UP_TILT_DEG,
        "up_z": RECOVERED_UP_Z,
    }

    # The curriculum starts at the easy, measured-solvable momentum and widens
    # the floor towards zero -- never past the point where the birth becomes the
    # passive placement that 57 600 searched states could not get out of. The
    # ceiling is fixed at the top of the measured band, and the sampler is
    # uniform, so every stage keeps the easy draws represented.
    elan_floors = [stage["params"]["fallen_omega_range"][0] for stage in band_stages]
    elan_ceils = [stage["params"]["fallen_omega_range"][1] for stage in band_stages]
    assert band_stages[0]["params"]["fallen_omega_range"] == FALLEN_SPAWN_OMEGA_EASY
    assert standup_cfg.events["set_ground_state"].params[
        "fallen_omega_range"
    ] == FALLEN_SPAWN_OMEGA_EASY
    assert elan_floors == sorted(elan_floors, reverse=True), "the band only ever widens"
    assert all(ceil == pytest.approx(3.0) for ceil in elan_ceils)
    assert elan_floors[-1] >= 1.0, "a passive spawn is unsolvable, not merely hard"

    prev: tuple[float, float] | None = None
    for bounty, tax in zip(bounty_stages, tax_stages):
        params, release = bounty["params"], tax["params"]
        # one decision, two copies
        assert params["up_tilt_deg"] == release["release_tilt_below_deg"], bounty
        assert params["up_z"] == release["release_z_above"], bounty
        # tightening only
        if prev is not None:
            assert params["up_tilt_deg"] <= prev[0] and params["up_z"] >= prev[1], bounty
        prev = (params["up_tilt_deg"], params["up_z"])
        # no spawn satisfies its own gate: the band floor is the tilt half of the
        # argument, the prone height band is the z half
        assert params["up_tilt_deg"] < FALLEN_SPAWN_TILT_MIN_DEG, bounty
        assert PRONE_Z[1] < params["up_z"] < POSTURE_STAND_Z, bounty
        # and the gate stays inside the range the policy's own rise can span: the
        # measured sitstand finish is 15 deg / 0.105 m, its failure 25 deg.
        assert params["up_tilt_deg"] >= RECOVERED_UP_TILT_DEG, bounty

    # The lie angle is NOT a curriculum term any more. Assert the old one stays
    # dead so a future retune cannot re-introduce a schedule that provably only
    # edits the 0.8 s transient before every spawn collapses flat.
    assert "spawn_tilt_band" not in standup_cfg.curriculum


# ---------------------------------------------------------------------------
# Registration


def test_all_eight_policy_tasks_are_registered():
    import mjlab_microduck.tasks  # noqa: F401  (registration side effect)

    tasks = task_registry.list_tasks()
    for task_id in POLICY_TASK_IDS:
        assert task_id in tasks, task_id


def test_onnx_viewer_mirrors_the_deployment_profiles(infer_viewer):
    """Every router literal of the verification viewer vs the runtime profiles."""
    deployment = _load_deployment_constants()

    assert {d.name for d in infer_viewer.SLOT_DEFS} == set(DEPLOYMENT_PROFILE_ATTRS)
    assert tuple(d.task_id for d in infer_viewer.SLOT_DEFS) == POLICY_TASK_IDS
    # Router layers, derived the same way the deployment derives its slot lists.
    episodic = tuple(deployment.EPISODIC_POLICY_SLOTS)
    recovery = tuple(deployment.RECOVERY_POLICY_SLOTS)
    assert infer_viewer.EPISODIC_SLOTS == tuple(
        d.name for d in infer_viewer.SLOT_DEFS if d.name in episodic
    )
    assert infer_viewer.RECOVERY_SLOTS == recovery
    # The self-recovering override is its own list on both sides: the walk slot
    # velstand replaces is NOT in it, so a duck without the file routes as before.
    assert infer_viewer.SELF_RECOVERING_SLOTS == deployment.SELF_RECOVERING_POLICY_SLOTS

    for slot, attr in DEPLOYMENT_PROFILE_ATTRS.items():
        defn = infer_viewer.SLOT_BY_NAME[slot]
        profile = getattr(deployment, attr)
        expected_layer = (
            infer_viewer.LAYER_RECOVERY
            if slot in recovery
            else infer_viewer.LAYER_EPISODIC
            if slot in episodic
            else infer_viewer.LAYER_LOCOMOTION
        )
        assert (defn.name, defn.layer) == (slot, expected_layer), slot
        # MODE_* and COMMAND_* are the same wire strings, not a translation.
        assert defn.mode == profile.mode, slot
        assert defn.head_slot is profile.head_slot, slot
        assert defn.fall_gravity_z == profile.fall_gravity_z, slot
        assert defn.phase_period_s == profile.phase_period_s, slot
        assert defn.gestures == profile.gestures, slot
        assert defn.inverted_gravity_z == profile.inverted_gravity_z, slot
        assert defn.upright_gravity_z == profile.upright_gravity_z, slot
        assert defn.timeout_s == profile.timeout_s, slot


def test_onnx_roulade_has_no_upright_early_exit(infer_viewer):
    deployment = _load_deployment_constants()
    assert infer_viewer.SLOT_BY_NAME["roulade"].upright_gravity_z is None
    assert deployment.ROULADE_COMMAND_PROFILE.upright_gravity_z is None
    # The inversion gate still protects the roll from fall recovery; only the
    # completion exit changed, from tilt-based to timeout-only.
    assert infer_viewer.SLOT_BY_NAME["roulade"].inverted_gravity_z is not None


def test_onnx_roulade_runs_until_timeout_after_partial_roll(infer_viewer):
    slot = object.__new__(infer_viewer.PolicySlot)
    slot.defn = infer_viewer.SLOT_BY_NAME["roulade"]
    slot.episode_t = 0.0
    slot.finished = False
    slot._upright_since = None
    slot._inversion_seen = False
    for gravity_z in (0.0, 0.0, -1.0):  # inversion, rebound, then upright
        slot.update_episode(1.0, gravity_z)
    assert not slot.finished
    slot.update_episode(infer_viewer.ROULADE_ATTEMPT_S - slot.episode_t, -1.0)
    assert slot.finished


@pytest.mark.parametrize(
    "incoming,outgoing,expected",
    [
        ("sitstand", "walk", 1.5),
        ("standup", "sitstand", 1.5),
        ("groundpick", "sitstand", 0.0),
        ("sitstand", "groundpick", 0.0),
        ("roulade", "sitstand", 0.0),
        ("sitstand", "roulade", 0.0),
        ("ballkick_left", "ballkick", 0.0),
    ],
)
def test_onnx_viewer_auto_handover_ramp_by_slot_layer(infer_viewer, incoming, outgoing, expected):
    """Gestures enter and leave cold; continuous policies keep the blend."""
    runner = object.__new__(infer_viewer.PolicyRunner)
    runner.switch_ramp_s = infer_viewer.SWITCH_RAMP_S
    runner.switch_ramp_explicit = False
    runner.slots = {
        name: SimpleNamespace(defn=defn)
        for name, defn in infer_viewer.SLOT_BY_NAME.items()
    }

    assert runner._handover_ramp_s(incoming, outgoing) == expected


@pytest.mark.parametrize("ramp_s", [0.0, 1.5, 2.25])
def test_onnx_viewer_explicit_handover_ramp_overrides_gesture_default(infer_viewer, ramp_s):
    """--switch-ramp remains a global A/B override, including for gestures."""
    runner = object.__new__(infer_viewer.PolicyRunner)
    runner.switch_ramp_s = ramp_s
    runner.switch_ramp_explicit = True
    runner.slots = {
        name: SimpleNamespace(defn=defn)
        for name, defn in infer_viewer.SLOT_BY_NAME.items()
    }

    assert runner._handover_ramp_s("groundpick", "sitstand") == ramp_s
    assert runner._handover_ramp_s("sitstand", "groundpick") == ramp_s
    assert runner._handover_ramp_s("sitstand", "walk") == ramp_s


def test_onnx_viewer_gesture_select_uses_cold_handover(infer_viewer):
    """The selector must apply the automatic ramp, not only report it."""
    calls = []
    target = SimpleNamespace(
        defn=infer_viewer.SLOT_BY_NAME["groundpick"],
        reset_state=lambda: calls.append("reset"),
        sync_last_action=lambda pos: calls.append(("sync", list(pos))),
    )
    runner = object.__new__(infer_viewer.PolicyRunner)
    runner.switch_ramp_s = infer_viewer.SWITCH_RAMP_S
    runner.switch_ramp_explicit = False
    runner.active_name = "sitstand"
    runner._ramp_left_s = 0.0
    runner._ramp_from = [0.0]
    runner._ramp_bias = None
    runner.slots = {
        "sitstand": SimpleNamespace(defn=infer_viewer.SLOT_BY_NAME["sitstand"]),
        "groundpick": target,
    }
    runner.joint_positions = lambda: [0.1, 0.2]

    runner._select("groundpick")

    assert runner.active_name == "groundpick"
    assert runner._ramp_left_s == 0.0
    assert calls == ["reset", ("sync", [0.1, 0.2])]


def test_onnx_viewer_needs_the_allcollision_asset_for_the_roll(infer_viewer):
    """A roll rests the trunk, the head and the knees ON the ground.

    robot_walk.xml has no body-vs-ground contacts, so the viewer would be
    measuring the policy against physics it was never trained on.
    """
    deployment = _load_deployment_constants()

    defn = infer_viewer.SLOT_BY_NAME["roulade"]
    assert defn.needs_allcollisions is True
    assert infer_viewer.slot_asset("roulade") == "posture"
    assert defn.timeout_s == deployment.ROULADE_ATTEMPT_S
    assert defn.timeout_s >= ROULADE_EPISODE_LENGTH_S


@pytest.mark.parametrize(
    "mouth,max_tilt,final_tilt,expected",
    [
        (0.030, 38.0, 4.0, True),
        (0.040, 68.0, 4.0, True),  # deep reach is legal with the expanded neck
        (0.126, 38.0, 4.0, False),  # the failed 12000-iteration shallow bow
        (0.050, 38.0, 4.0, False),
        (-0.050, 38.0, 4.0, False),  # ground penetration is not a successful pick
        (0.030, 80.0, 4.0, False),  # forward topple, even with a low bill
        (0.030, 38.0, 26.0, False),  # never returns upright
    ],
)
def test_onnx_viewer_groundpick_requires_near_floor_reach_and_upright_finish(
    infer_viewer, mouth, max_tilt, final_tilt, expected
):
    assert infer_viewer.GROUND_PICK_MOUTH_TARGET_Z == MOUTH_TARGET_Z
    scenario = infer_viewer.build_scenarios({"groundpick": object()})[0]
    step = scenario["steps"][0]
    assert step["pin"] == "groundpick"
    metrics = {"max_tilt": max_tilt, "tilt": final_tilt}
    assert step["verdict"](metrics, 0.0, 0.0, mouth) is expected


@pytest.mark.parametrize(
    "metrics,expected",
    [
        ({"max_tilt": 116.0, "tilt": 19.0, "z": 0.111,
          "max_rotation_deg": 360.0,
          "min_forward_z": -1.0, "max_offplane_omega": 0.4,
          "max_forward_omega": 3.0, "max_rebound_omega": 0.8,
          "max_action_rate": 0.4, "max_target_rate": 0.2,
          "max_lateral_axis_tilt": 5.0, "final_heading_drift": 2.0}, True),
        # Measured 2026-11-25: the roll completes, but the network parks in a
        # low crouch. Tilt-only acceptance called this a successful landing.
        ({"max_tilt": 116.0, "tilt": 19.0, "z": 0.072,
          "max_rotation_deg": 360.0,
          "min_forward_z": -1.0, "max_offplane_omega": 0.4,
          "max_forward_omega": 3.0, "max_rebound_omega": 0.8,
          "max_action_rate": 0.4, "max_target_rate": 0.2,
          "max_lateral_axis_tilt": 5.0, "final_heading_drift": 2.0}, False),
        ({"max_tilt": 80.0, "tilt": 1.0, "z": 0.111,
          "max_rotation_deg": 360.0,
          "min_forward_z": -0.8, "max_offplane_omega": 0.4,
          "max_forward_omega": 3.0, "max_rebound_omega": 0.8,
          "max_action_rate": 0.4, "max_target_rate": 0.2,
          "max_lateral_axis_tilt": 5.0, "final_heading_drift": 2.0}, False),
        ({"max_tilt": 116.0, "tilt": 30.0, "z": 0.111,
          "max_rotation_deg": 360.0,
          "min_forward_z": -1.0, "max_offplane_omega": 0.4,
          "max_forward_omega": 3.0, "max_rebound_omega": 0.8,
          "max_action_rate": 0.4, "max_target_rate": 0.2,
          "max_lateral_axis_tilt": 5.0, "final_heading_drift": 2.0}, False),
        # The 2026-11-27 local optimum: 310 deg, then a clean stand. Tilt and
        # final pose alone used to accept this as a completed roll.
        ({"max_tilt": 135.0, "tilt": 3.5, "z": 0.119,
          "max_rotation_deg": 310.0,
          "min_forward_z": -1.0, "max_offplane_omega": 2.0,
          "max_forward_omega": 5.0, "max_rebound_omega": 2.0,
          "max_action_rate": 1.0, "max_target_rate": 0.4,
          "max_lateral_axis_tilt": 10.0, "final_heading_drift": 2.0}, False),
        # A side roll can exceed 90 deg without ever pointing the bill down.
        ({"max_tilt": 116.0, "tilt": 1.0, "z": 0.111,
          "max_rotation_deg": 360.0,
          "min_forward_z": 0.0, "max_offplane_omega": 4.0,
          "max_forward_omega": 3.0, "max_rebound_omega": 0.8,
          "max_action_rate": 0.4, "max_target_rate": 0.2,
          "max_lateral_axis_tilt": 70.0, "final_heading_drift": 0.0}, False),
        # The 8250-iteration checkpoint's false positive: forward inversion plus
        # a fast yaw/shoulder twist, then a visually poor rebound.
        ({"max_tilt": 115.0, "tilt": 1.5, "z": 0.112,
          "max_rotation_deg": 360.0,
          "min_forward_z": -1.0, "max_offplane_omega": 3.4,
          "max_forward_omega": 3.0, "max_rebound_omega": 0.8,
          "max_action_rate": 0.4, "max_target_rate": 0.2,
          "max_lateral_axis_tilt": 11.0, "final_heading_drift": -54.0}, False),
        # Measured 7000-iteration whip: it crosses the pivot and stands up, but
        # result-only acceptance called the motion successful. Motion quality vetoes it.
        ({"max_tilt": 117.6, "tilt": 0.3, "z": 0.105,
          "max_rotation_deg": 360.0,
          "min_forward_z": -1.0, "max_offplane_omega": 2.38,
          "max_forward_omega": 6.94, "max_rebound_omega": 6.94,
          "max_action_rate": 1.979, "max_target_rate": 1.490,
          "max_lateral_axis_tilt": 2.5, "final_heading_drift": -9.3}, False),
    ],
)
def test_onnx_viewer_roulade_requires_a_complete_roll_and_standing_landing(infer_viewer, metrics, expected):
    scenario = infer_viewer.build_scenarios({"roulade": object()})[0]
    step = scenario["steps"][0]
    assert step["pin"] == "roulade"
    assert step["verdict"](metrics, 0.0, 0.0, float("nan")) is expected


def test_onnx_viewer_kicks_on_the_ball_asset(infer_viewer):
    """The one slot whose verification needs a second entity in the scene.

    A blind kick cannot be scored from the duck's own state -- a swing that misses
    and one that connects produce the same joint trajectories -- so the viewer has
    to load scene_ball.xml (scene.xml plus the free ball) and place the ball where
    the training reset event places it.
    """
    deployment = _load_deployment_constants()

    defn = infer_viewer.SLOT_BY_NAME["ballkick"]
    assert defn.scene_asset == "ball"
    assert infer_viewer.slot_asset("ballkick") == "ball"
    assert infer_viewer.ASSET_XML["ball"] == "scene_ball.xml"
    assert Path(infer_viewer.MICRODUCK_XML_BALL).is_file()
    # The window is the deployment's tuning knob, mirrored rather than derived. The
    # roll above gets a window of AT LEAST its training episode because that
    # episode has an observable end; the kick has none, so its window is
    # deliberately shorter than the training episode and the contract becomes "the
    # strike must land inside the window" (see KICK_WINDOW_S in constants.py).
    assert defn.timeout_s == infer_viewer.KICK_WINDOW_S
    assert defn.timeout_s == deployment.KICK_WINDOW_S
    assert infer_viewer.KICK_WINDOW_S < BALL_KICK_EPISODE_LENGTH_S
    # scene_satisfies is one-way: the ball scene is the posture scene plus a body,
    # so one --scene auto run still covers every loaded slot, while a kick on a
    # scene with no ball has nothing to score and is skipped instead of graded.
    assert infer_viewer.scene_satisfies("ball", "ballkick")
    assert infer_viewer.scene_satisfies("ball", "sitstand")
    assert not infer_viewer.scene_satisfies("posture", "ballkick")
    assert not infer_viewer.scene_satisfies("ball", "walk")
    # The kick's ball spawn geometry also has to be the trained one, or a made
    # kick in the viewer means nothing about the checkpoint.
    assert infer_viewer.TASK["BALL_OFFSET"] == (
        BALL_OFFSET_X, -BALL_OFFSET_ABS_Y if KICK_FOOT == "right" else BALL_OFFSET_ABS_Y
    )
    # ── two feet, two slots, one prop side each ──
    # The viewer's k / l buttons have to pick BOTH the network and the side the
    # ball is spawned on: a left-foot kick measured against a ball at the right
    # foot is a guaranteed miss, and the checkpoint cannot correct for it because
    # it never sees the prop.
    left = infer_viewer.SLOT_BY_NAME["ballkick_left"]
    assert left.scene_asset == "ball"
    assert infer_viewer.slot_asset("ballkick_left") == "ball"
    assert infer_viewer.scene_satisfies("ball", "ballkick_left")
    # Same command contract as the right foot: only the weights differ.
    assert (left.mode, left.layer, left.head_slot) == (defn.mode, defn.layer, defn.head_slot)
    assert left.timeout_s == defn.timeout_s == deployment.KICK_WINDOW_S
    assert left.fall_gravity_z == defn.fall_gravity_z
    assert infer_viewer.KICK_FOOT_BY_SLOT == {"ballkick": "right", "ballkick_left": "left"}
    assert infer_viewer.KICK_SLOTS_BY_FOOT == {"right": "ballkick", "left": "ballkick_left"}
    # k keeps the right foot -- the binding the first kick shipped under -- and l
    # joins it for the left. Note this is NOT the upstream viewer's letter choice
    # (microduck_rl uses K for the left foot and L for the right one).
    assert (infer_viewer.GESTURE_KEYS["k"], infer_viewer.GESTURE_KEYS["l"]) == (
        "ballkick", "ballkick_left")
    offsets = infer_viewer.KICK_BALL_OFFSETS
    assert offsets["right"][0] == offsets["left"][0] == BALL_OFFSET_X
    # One lateral distance, mirrored sign: the sign of the offset IS the foot, so
    # neither side can drift from the trained geometry on its own.
    assert offsets["right"][1] == -offsets["left"][1] == -BALL_OFFSET_ABS_Y
    # The deployment registers the second file as its own episodic slot, last of
    # the gestures together with its sibling: neither kick may win a tie against a
    # gesture that can say when it is done.
    assert deployment.EPISODIC_POLICY_SLOTS[-2:] == ("ballkick", "ballkick_left")
    # Every gesture key names a slot the router treats as a one-shot: the keyboard
    # mirror must not become a way to pin an arbitrary policy.
    for slot in {**infer_viewer.GESTURE_KEYS, **infer_viewer.SIM_GESTURE_KEYS}.values():
        assert infer_viewer.SLOT_BY_NAME[slot].layer in (
            infer_viewer.LAYER_EPISODIC,
            infer_viewer.LAYER_RECOVERY,
        ), slot


def test_onnx_viewer_warns_when_nothing_can_idle(infer_viewer):
    """A gesture-only load has no idle policy, and the fallback eats the key press.

    Measured with the v2 kicks (2026-11-19): loading nothing but ``--ballkick`` /
    ``--ballkick-left`` makes the FIRST REGISTERED gesture the idle policy, so the
    swing runs at startup (ball 2.85-3.10 m before any key) and a later `k` then
    enters that network from its own post-swing pose -- leg moves 0.20 rad, ball
    0.000 m, which is exactly what "pressing the key does nothing" looked like.
    The runtime cannot hit this (a real duck always ships walk or velstand, and
    its _route_locomotion uses the same positional fallback), so the mirror keeps
    the routing faithful and warns about the load instead.
    """
    warn = infer_viewer.no_idle_policy_warning(["ballkick", "ballkick_left"])
    assert warn is not None and "ballkick" in warn
    # Any locomotion slot in the load answers the warning, whatever its order.
    assert infer_viewer.no_idle_policy_warning(["sitstand", "ballkick"]) is None
    assert infer_viewer.no_idle_policy_warning(["ballkick", "velstand"]) is None
    assert infer_viewer.no_idle_policy_warning(["walk", "stand"]) is None
    # standup sits on the recovery layer: like a gesture, it cannot hold a duck.
    assert infer_viewer.no_idle_policy_warning(["standup"]) is not None


# ---------------------------------------------------------------------------
# End-to-end shape check (slow: builds the simulation)


@pytest.mark.skipif(
    os.environ.get("MICRODUCK_SKIP_ENV_SHAPE"),
    reason="MICRODUCK_SKIP_ENV_SHAPE=1 skips the env instantiation",
)
@pytest.mark.parametrize(
    "cfg_factory",
    [make_microduck_velocity_env_cfg, make_microduck_stand_env_cfg],
    ids=["walk", "stand"],
)
def test_actor_observation_is_61_wide(cfg_factory):
    cfg = cfg_factory()
    cfg.scene.num_envs = 2
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        assert env.action_space.shape[-1] == NUM_JOINTS
        obs, _ = env.reset()
        assert obs["actor"].shape == (2, NUM_ACTOR_OBS)
        assert obs["actor"].dtype == torch.float32
        assert torch.isfinite(obs["actor"]).all()

        action = torch.zeros(2, env.action_space.shape[-1])
        for _ in range(3):
            obs, *_ = env.step(action)
        assert obs["actor"].shape == (2, NUM_ACTOR_OBS)
        assert torch.isfinite(obs["actor"]).all()

        # Head command arrives through the contract: twist(3) + head(4) + body(6).
        head = env.command_manager.get_term("head_pose").command
        assert head.shape == (2, 4)
        assert obs["actor"][:, 48:51].shape == (2, 3)
        assert torch.allclose(obs["actor"][:, 51:55], head)
        assert obs["actor"][:, 55:61].shape == (2, 6)
    finally:
        env.close()


def test_deployment_constants_agree_with_the_training_contract():
    """Cross-repo check against microduck/src/constants.py when both are present."""
    deployment = _load_deployment_constants()

    assert deployment.NUM_POLICY_OBS == NUM_ACTOR_OBS
    assert deployment.HEAD_JOINT_ORDER == HEAD_JOINT_ORDER
    assert tuple(deployment.HEAD_CMD_LIMITS) == FINAL_HEAD_RANGES
    assert len(deployment.OBSERVATION_DOF_ORDER) == NUM_JOINTS
    # Training randomizes residual misalignment only; the mount rotation itself
    # is undone by the runtime, so the two sides must agree on this quaternion.
    assert tuple(round(value, 6) for value in deployment.IMU_MOUNT_QUAT) == (
        0.707107,
        0.0,
        0.707107,
        0.0,
    )

    # ── twist-slot semantics, per policy ───────────────────────────────
    # posture = the raw SitStandCommand flag, phase = the GroundPickPhaseCommand
    # clock, zero = a command the policy was never trained to follow.
    assert deployment.WALK_COMMAND_PROFILE.mode == deployment.COMMAND_VELOCITY
    assert deployment.STAND_COMMAND_PROFILE.mode == deployment.COMMAND_ZERO
    assert deployment.SITSTAND_COMMAND_PROFILE.mode == deployment.COMMAND_POSTURE
    assert deployment.GROUND_PICK_COMMAND_PROFILE.mode == deployment.COMMAND_PHASE
    assert deployment.STANDUP_COMMAND_PROFILE.mode == deployment.COMMAND_ZERO
    # The roll declares its twist slot inert as well (ranges +-0.01 with
    # rel_forward_envs forced to 0), so the runtime must not forward requests.
    assert deployment.ROULADE_COMMAND_PROFILE.mode == deployment.COMMAND_ZERO

    # The runtime gesture clock is training's GP_PERIOD: replaying one cycle at
    # any other speed puts the policy outside the phase it was trained on.
    assert deployment.GROUND_PICK_PERIOD_S == GP_PERIOD
    assert deployment.GROUND_PICK_COMMAND_PROFILE.phase_period_s == GP_PERIOD
    # One button press is one cycle, and the play-mode cfg starts it standing
    # (randomize_phase=False), which is what phase 0 is.
    assert deployment.GROUND_PICK_COMMAND_PROFILE.gestures == 1
    assert deployment.GROUND_PICK_TIMEOUT_S > GP_PERIOD

    # A standup attempt must not be cut short before a training episode can end.
    assert deployment.STANDUP_ATTEMPT_S >= STANDUP_EPISODE_LENGTH_S
    # Same rule for the roll: one attempt window covers a full training episode.
    assert deployment.ROULADE_ATTEMPT_S >= ROULADE_EPISODE_LENGTH_S
    assert deployment.ROULADE_POLICY_NAME == "roulade.onnx"
    # ... and DELIBERATELY NOT for the kick: a roll ends when it is back on its
    # feet, a kick has no observable end at all (the actor never sees the ball), so
    # its window is a plain timeout and the shorter of the two decides whether the
    # trick is ever shown. Training gives the episode 5 s; the board keeps the
    # network for KICK_WINDOW_S and a strike that needs longer never happens.
    assert deployment.BALLKICK_POLICY_NAME == "ballkick.onnx"
    assert deployment.BALLKICK_LEFT_POLICY_NAME == "ballkick_left.onnx"
    assert deployment.KICK_WINDOW_S < BALL_KICK_EPISODE_LENGTH_S
    assert deployment.BALLKICK_COMMAND_PROFILE.timeout_s == deployment.KICK_WINDOW_S
    # The two feet are two networks and two files, but ONE profile object: nothing
    # a CommandProfile declares is foot-specific, so the window can never be tuned
    # for one leg and forgotten for the other.
    assert deployment.BALLKICK_LEFT_COMMAND_PROFILE is deployment.BALLKICK_COMMAND_PROFILE
    # The kick never leaves the ground, so it keeps the walking freeze gate: the
    # one gesture gate every non-recovery slot shares.
    assert deployment.BALLKICK_COMMAND_PROFILE.fall_gravity_z == deployment.POLICY_FALL_GRAVITY_Z
    # ... and no exit test but the clock.
    assert deployment.BALLKICK_COMMAND_PROFILE.upright_gravity_z is None

    # ── freeze thresholds are angles, and the tasks disagree on purpose ──
    # projected_gravity_z = -cos(tilt), so a threshold is a maximum tolerated
    # tilt: the network is frozen once the trunk leans further than that.
    assert _freeze_tilt_deg(deployment.POLICY_FALL_GRAVITY_Z) == pytest.approx(60.0)
    assert deployment.POLICY_FALL_GRAVITY_Z == -0.5
    # The ground-pick bow is a deliberate ~50 deg lean, so its freeze gate has
    # to tolerate at least that or the policy would be cut off at the bottom of
    # the gesture it exists to perform.
    assert _freeze_tilt_deg(deployment.GROUND_PICK_FALL_GRAVITY_Z) >= 60.0
    assert (
        deployment.GROUND_PICK_FALL_GRAVITY_Z
        > deployment.POLICY_FALL_GRAVITY_Z
    )
    # The recovery policy is the one that runs while the duck is down.
    assert deployment.STANDUP_FALL_GRAVITY_Z > 1.0
    assert deployment.STANDUP_COMMAND_PROFILE.fall_gravity_z > 1.0
    # The roll is the other slot that must never be frozen: its own task spends
    # most of an episode past every tilt gate, and a freeze shortcut would also
    # end the gesture with the duck stuck on its back.
    assert deployment.ROULADE_FALL_GRAVITY_Z > 1.0
    assert deployment.ROULADE_COMMAND_PROFILE.fall_gravity_z > 1.0
    # The router's "needs help" gate is looser than any policy freeze gate, so
    # a bow can never be mistaken for a fall.
    assert deployment.RECOVERY_FALL_GRAVITY_Z > deployment.GROUND_PICK_FALL_GRAVITY_Z
    assert _freeze_tilt_deg(deployment.RECOVERY_FALL_GRAVITY_Z) > _freeze_tilt_deg(
        deployment.GROUND_PICK_FALL_GRAVITY_Z
    )
    # "Recovered" means back inside ~25 deg of vertical, i.e. well uprighter
    # than any fall gate.
    assert deployment.RECOVERY_UPRIGHT_GRAVITY_Z < deployment.POLICY_FALL_GRAVITY_Z

    # ── head slot ownership ────────────────────────────────────────────
    # ground_pick trained head_pose(4) as zero padding: a runtime glance would
    # fight the descent, so the profile must refuse to write that slot. Same for
    # the roll and the kick, whose whole motion is the legs and the trunk.
    assert deployment.GROUND_PICK_COMMAND_PROFILE.head_slot is False
    assert deployment.ROULADE_COMMAND_PROFILE.head_slot is False
    assert deployment.BALLKICK_COMMAND_PROFILE.head_slot is False
    for name in ("WALK", "STAND", "SITSTAND", "STANDUP"):
        profile = getattr(deployment, f"{name}_COMMAND_PROFILE")
        assert profile.head_slot is True, name

    # The sitstand idle branch subsumes stand.onnx: flag 0 IS the zero-twist
    # command stand was trained on, so the router may prefer sitstand.
    assert deployment.IDLE_POLICY_SLOTS[0] == "sitstand"
    assert deployment.IDLE_POLICY_SLOTS[-1] == "stand"
    # Gesture priority, i.e. who wins when two requests land in one tick. The kicks
    # are last: they are the only ones whose end condition is their own clock, so a
    # stolen pipeline costs them nothing while the others lose the part of the trick
    # the operator asked for. Right before left only breaks a tie between two
    # presses of two different feet.
    assert tuple(deployment.EPISODIC_POLICY_SLOTS) == (
        "groundpick", "roulade", "ballkick", "ballkick_left")
    assert tuple(deployment.RECOVERY_POLICY_SLOTS) == ("standup",)

    # ── the inverted gate, the one contract the roll adds ───────────────
    # Only the roll declares it. It exists twice over: to arm the upright exit
    # (a roulade spawns STANDING, so the recovery's exit test would pass on the
    # first tick) and to tell the router that this episode passing the fall gate
    # is the trick, not a fall.
    assert deployment.ROULADE_COMMAND_PROFILE.inverted_gravity_z is not None
    for name in ("WALK", "STAND", "SITSTAND", "GROUND_PICK", "BALLKICK", "STANDUP"):
        profile = getattr(deployment, f"{name}_COMMAND_PROFILE")
        assert profile.inverted_gravity_z is None, name
    # Halfway point of the roll: 90 deg of tilt, strictly past the router's
    # "needs help" gate -- which is exactly why the roll needs the protection.
    inverted = deployment.ROULADE_INVERTED_GRAVITY_Z
    assert deployment.ROULADE_COMMAND_PROFILE.inverted_gravity_z == inverted
    assert _freeze_tilt_deg(inverted) == pytest.approx(90.0)
    assert inverted > deployment.RECOVERY_FALL_GRAVITY_Z
    # ... and strictly on the far side of the upright exit, so an armed episode
    # cannot be completed by the very inversion that armed it.
    assert inverted > deployment.RECOVERY_UPRIGHT_GRAVITY_Z


# ---------------------------------------------------------------------------
# What the command terms actually emit (slow: builds one env per task)
#
# Config-level assertions above prove the intent; these prove the flattened
# 61D buffer carries it, which is what the ONNX graph is sensitive to.
# ---------------------------------------------------------------------------


def _build_env(cfg_factory, *, play: bool = False, num_envs: int = 4) -> ManagerBasedRlEnv:
    cfg = cfg_factory(play=play)
    cfg.scene.num_envs = num_envs
    return ManagerBasedRlEnv(cfg, device="cpu")


def _twist_slice(obs) -> torch.Tensor:
    return obs[..., 48:51]


@pytest.mark.skipif(
    os.environ.get("MICRODUCK_SKIP_ENV_SHAPE"),
    reason="MICRODUCK_SKIP_ENV_SHAPE=1 skips the env instantiation",
)
def test_sitstand_emits_a_binary_posture_flag():
    cfg = make_microduck_sitstand_env_cfg()
    cfg.scene.num_envs = 8
    # Splice the dwell down before the env is built so one short run is
    # guaranteed to cross several resamples: the flag semantics (binary, in the
    # vx slot) are under test, not the 3.5-6.5 s window the cfg pins elsewhere.
    cfg.commands["twist"].resampling_time_range = (1.0, 1.0)
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        obs, _ = env.reset()
        flags: set[float] = set()
        for _ in range(150):
            obs, *_ = env.step(torch.zeros(8, NUM_JOINTS))
            twist = _twist_slice(obs["actor"])
            assert torch.isfinite(twist).all()
            assert torch.equal(twist[:, 1:], torch.zeros(8, 2)), twist
            flags.update(twist[:, 0].tolist())
        assert flags <= {0.0, 1.0}, flags
        # The obs carries the raw flag, never the slewed internal blend.
        assert flags == {0.0, 1.0}, flags
        assert obs["actor"].shape == (8, NUM_ACTOR_OBS)
    finally:
        env.close()


@pytest.mark.skipif(
    os.environ.get("MICRODUCK_SKIP_ENV_SHAPE"),
    reason="MICRODUCK_SKIP_ENV_SHAPE=1 skips the env instantiation",
)
def test_sitstand_slews_the_setpoint_faster_up_than_down():
    """The built command term must slew per direction, not per flag flip.

    Config assertions can pin the numbers; only the running term shows that the
    rise direction really reads ``ramp_up_s``. One policy step of 0.02 s moves
    the blend by dt / ramp in the commanded direction, so the measured ratio is
    exactly POSTURE_RAMP_S / POSTURE_RAMP_UP_S (3x). If this ever regresses to
    symmetry, the height stack is again chasing a setpoint that finishes after
    the measured 0.44 s stroke apex and the rise stops being paid for.
    """
    cfg = make_microduck_sitstand_env_cfg()
    cfg.scene.num_envs = 2
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        term = env.command_manager.get_term("twist")
        step_dt = cfg.sim.mujoco.timestep * cfg.decimation
        assert step_dt == pytest.approx(POLICY_DT_S)
        obs, _ = env.reset()
        assert obs["actor"].shape == (2, NUM_ACTOR_OBS)
        # One throwaway step so the height-based alpha re-init of a fresh
        # episode (episode_length_buf <= 1) is behind us.
        env.step(torch.zeros(2, NUM_JOINTS))

        def _move(target: float) -> float:
            term._alpha.fill_(0.5)
            term.vel_command_b[:, 0] = target
            obs, *_ = env.step(torch.zeros(2, NUM_JOINTS))
            assert torch.equal(_twist_slice(obs["actor"])[:, 0],
                               torch.full((2,), target))
            return float(term.alpha[0].item()) - 0.5

        down = _move(1.0)
        up = _move(0.0)
        assert down == pytest.approx(step_dt / POSTURE_RAMP_S, abs=1e-6)
        assert up == pytest.approx(-step_dt / POSTURE_RAMP_UP_S, abs=1e-6)
        assert abs(up) / down == pytest.approx(POSTURE_RAMP_S / POSTURE_RAMP_UP_S)
    finally:
        env.close()


@pytest.mark.skipif(
    os.environ.get("MICRODUCK_SKIP_ENV_SHAPE"),
    reason="MICRODUCK_SKIP_ENV_SHAPE=1 skips the env instantiation",
)
def test_groundpick_emits_a_unit_phase_clock_and_zero_pose_slots():
    cfg = make_microduck_ground_pick_env_cfg(play=True)
    cfg.scene.num_envs = 2
    step_dt = cfg.sim.mujoco.timestep * cfg.decimation
    assert step_dt == pytest.approx(POLICY_DT_S)

    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        obs, _ = env.reset()
        # Play mode starts the cycle upright: phase 0 -> [cos, sin] = [1, 0].
        assert torch.allclose(_twist_slice(obs["actor"])[0], torch.tensor([1.0, 0.0, 0.0]),
                              atol=1e-5)
        angles = [_phase(_twist_slice(obs["actor"])[0])]
        for _ in range(int(GP_PERIOD / step_dt)):
            obs, *_ = env.step(torch.zeros(2, NUM_JOINTS))
            twist = _twist_slice(obs["actor"])
            # |command| == 1 always: a velocity interpretation of this slot is
            # meaningless, which is why the gait rewards had to be switched off.
            assert torch.allclose(twist.norm(dim=-1), torch.ones(2), atol=1e-5), twist
            assert torch.equal(twist[:, 2], torch.zeros(2))
            angles.append(_phase(twist[0]))

        # Exactly one revolution per period, advancing at the wall-clock rate.
        travelled = sum(
            (later - earlier) % (2 * math.pi)
            for earlier, later in zip(angles, angles[1:])
        )
        assert travelled == pytest.approx(2 * math.pi, rel=0.02), travelled

        # The two pose slots are constant-zero padding, in place.
        assert torch.equal(obs["actor"][:, 51:55], torch.zeros(2, 4))
        assert torch.equal(obs["actor"][:, 55:61], torch.zeros(2, 6))
    finally:
        env.close()


def _phase(twist) -> float:
    return math.atan2(float(twist[1]), float(twist[0])) % (2 * math.pi)


@pytest.mark.skipif(
    os.environ.get("MICRODUCK_SKIP_ENV_SHAPE"),
    reason="MICRODUCK_SKIP_ENV_SHAPE=1 skips the env instantiation",
)
def test_standup_keeps_the_head_slot_live_and_the_twist_near_zero():
    env = _build_env(make_microduck_standup_env_cfg, num_envs=2)
    try:
        obs, _ = env.reset()
        for _ in range(20):
            obs, *_ = env.step(torch.zeros(2, NUM_JOINTS))
        twist = _twist_slice(obs["actor"])
        # Tiny but non-zero: contract parity, and the input neurons stay alive.
        assert (twist.abs() <= torch.tensor([0.01, 0.01, 0.05])).all(), twist
        assert obs["actor"].shape == (2, NUM_ACTOR_OBS)
        assert torch.isfinite(obs["actor"]).all()
        # Unlike ground pick, the head stays commandable during a recovery.
        head = env.command_manager.get_term("head_pose").command
        assert torch.allclose(obs["actor"][:, 51:55], head)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# The measured rest heights behind the posture rewards (slow)
#
# STAND_Z / SIT_Z are reward targets, not tunables: a few millimetres off and
# the nearest reachable pose becomes the compromise the policy converges to.
# This re-runs the same pinned-attitude probe the cfg docstrings cite
# (scripts/measure_posture_heights.py), so editing a height without re-measuring
# it fails here instead of showing up as an unexplainable training plateau.
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    os.environ.get("MICRODUCK_SKIP_ENV_SHAPE"),
    reason="MICRODUCK_SKIP_ENV_SHAPE=1 skips the env instantiation",
)
def test_the_posture_reward_heights_are_the_settled_heights():
    import importlib.util

    script = Path(__file__).resolve().parents[1] / "scripts" / "measure_posture_heights.py"
    spec = importlib.util.spec_from_file_location("measure_posture_heights", script)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)

    env = probe.build_env("cpu")
    try:
        home = env.scene["robot"].data.default_joint_pos[0, :NUM_JOINTS].cpu().clone()
        sit = home.clone()
        for index, value in SITTING_TARGET_OVERRIDES.items():
            sit[index] = value
        stand = probe.measure(env, home, POSTURE_STAND_Z + 0.005,
                              hold_steps=250, tail_steps=100)
        seated = probe.measure(env, sit, POSTURE_SIT_Z + 0.005,
                               hold_steps=250, tail_steps=100)
    finally:
        env.close()

    assert stand["finite"] and seated["finite"], (stand, seated)
    # Settled, not oscillating: the probe pins the attitude and lets the
    # contacts decide the height, so a large std means the pose is unstable.
    assert stand["z_std"] < 0.01 and seated["z_std"] < 0.01, (stand, seated)
    assert abs(stand["z_mean"] - POSTURE_STAND_Z) < 0.010, stand
    assert abs(seated["z_mean"] - POSTURE_SIT_Z) < 0.015, seated
    # The two postures must stay distinguishable, or the height rewards cannot
    # tell the policy which command it is answering.
    assert stand["z_mean"] - seated["z_mean"] > 0.03, (stand, seated)
    # Ground pick's target has to be reachable only by pitching the trunk: the
    # seated bill alone stays well above it (see the cfg docstring sweep).
    assert seated["mouth_z"] > GP_MOUTH_TARGET_Z + 0.03, seated


# ---------------------------------------------------------------------------
# Rough-terrain variants
#
# Four extra task ids, one per trainable slot, that differ from their flat twin
# ONLY in the ground. Everything the deployment consumes -- the 61D actor buffer,
# the command layout, the ONNX slot a checkpoint exports to -- has to stay
# identical, and the tests below are that claim written down. The robot never
# sees the terrain: the height grid reaches the rewards through the
# ``foot_height_scan`` sensor only, so a rough policy is the same network asked to
# be robust instead of a network with new inputs.
# ---------------------------------------------------------------------------

# Terrain envelope (m of step, m of cobble, rise-over-run), literal for the same
# reason as every other number here: the binding limit is the ~1-2 cm the printed
# ankles can lift, so widening a rung is a hardware statement, not a tuning knob.
ROUGH_MAX_STEP_HEIGHT = 0.015
ROUGH_MAX_GRID_HEIGHT = 0.010
ROUGH_MAX_SLOPE = 0.10
ROUGH_FLAT_PROPORTION = 0.25
ROUGH_COLUMNS = ("flat", "pyramid_stairs", "random_grid", "pyramid_slope")
# Row the difficulty curriculum starts on (mjlab's velocity default), and the
# 5x5 patch grid a play session samples from.
ROUGH_START_ROW = 5
ROUGH_PLAY_GRID = 5

# (name, task id, make_cfg, flat rl cfg, rough rl cfg).
ROUGH_CASES = (
    ("velocity", "Mjlab-Velocity-Rough-Microduck", make_microduck_velocity_env_cfg,
     MicroduckVelocityRlCfg, MicroduckVelocityRoughRlCfg),
    ("sitstand", "Mjlab-SitStand-Rough-Microduck", make_microduck_sitstand_env_cfg,
     MicroduckSitStandRlCfg, MicroduckSitStandRoughRlCfg),
    ("groundpick", "Mjlab-GroundPick-Rough-Microduck", make_microduck_ground_pick_env_cfg,
     MicroduckGroundPickRlCfg, MicroduckGroundPickRoughRlCfg),
    ("standup", "Mjlab-StandUp-Rough-Microduck", make_microduck_standup_env_cfg,
     MicroduckStandUpRlCfg, MicroduckStandUpRoughRlCfg),
    # The only recovery task that really travels, so it is the only one besides
    # velocity that keeps mjlab's terrain-difficulty curriculum.
    ("velstand", "Mjlab-VelStand-Rough-Microduck", make_microduck_velstand_env_cfg,
     MicroduckVelStandRlCfg, MicroduckVelStandRoughRlCfg),
)


@pytest.fixture(scope="module", params=ROUGH_CASES, ids=[c[0] for c in ROUGH_CASES])
def rough_pair(request):
    """(case tuple, flat cfg, rough cfg) for one task family."""
    _, _, make_cfg, _, _ = request.param
    return request.param, make_cfg(), make_cfg(rough=True)


def test_rough_variant_keeps_the_61d_actor_contract(rough_pair):
    case, flat, rough = rough_pair
    assert list(rough.observations["actor"].terms.keys()) == ACTOR_TERMS, case[0]
    # Neither group may see the ground, in either variant: this is the whole reason
    # a rough checkpoint can drop into the flat one's onnx slot.
    for name, cfg in (("flat", flat), ("rough", rough)):
        assert "height_scan" not in cfg.observations["actor"].terms, (case[0], name)
        assert "height_scan" not in cfg.observations["critic"].terms, (case[0], name)


def test_rough_variant_only_changes_the_ground(rough_pair):
    case, flat, rough = rough_pair
    name = case[0]
    for group in ("actor", "critic"):
        assert list(rough.observations[group].terms) == list(flat.observations[group].terms), (name, group)
    assert set(rough.rewards) == set(flat.rewards), name
    assert {k: t.weight for k, t in rough.rewards.items()} == \
           {k: t.weight for k, t in flat.rewards.items()}, name
    assert set(rough.commands) == set(flat.commands), name
    assert set(rough.events) == set(flat.events), name
    assert set(rough.terminations) == set(flat.terminations), name
    assert [s.name for s in rough.scene.sensors] == [s.name for s in flat.scene.sensors], name
    assert rough.episode_length_s == flat.episode_length_s, name
    # The terrain ladder is the only curriculum term rough may add (the stationary
    # families take it back out, see below); nothing may disappear.
    assert set(rough.curriculum) - set(flat.curriculum) <= {"terrain_levels"}, name
    assert set(flat.curriculum) - set(rough.curriculum) == set(), name
    # And the ground itself is the part that does move.
    assert flat.scene.terrain.terrain_type == "plane", name
    assert flat.scene.terrain.terrain_generator is None, name
    assert rough.scene.terrain.terrain_type == "generator", name
    assert rough.scene.spec_fn is _soften_terrain_contacts, name


def test_rough_variant_carries_the_contact_heavy_solver_budget(rough_pair):
    # Rough terrain puts the lying, seated and bowing postures across several boxes
    # at once. An overflow of the contact budget is not an error, it drops contacts
    # silently and the decompression NaNs the step -- so the budget rough runs need
    # is asserted, not just documented.
    _, _, rough = rough_pair
    assert rough.sim.nconmax >= SOLVER_NCONMAX, rough.sim.nconmax
    assert rough.sim.njmax >= SOLVER_NJMAX, rough.sim.njmax
    assert rough.sim.mujoco.iterations >= SOLVER_ITERATIONS
    assert rough.sim.mujoco.ls_iterations >= SOLVER_LS_ITERATIONS


def test_rough_terrain_stays_inside_the_ducks_ankle_travel():
    subs = MICRODUCK_ROUGH_TERRAINS_CFG.sub_terrains
    assert tuple(subs) == ROUGH_COLUMNS
    assert sum(term.proportion for term in subs.values()) == pytest.approx(1.0)
    # A quarter of the patches stay flat: a rough run must never lose the gait it
    # already has, and it keeps one clean-baseline measurement in every batch.
    assert subs["flat"].proportion >= ROUGH_FLAT_PROPORTION
    assert subs["pyramid_stairs"].step_height_range[1] == ROUGH_MAX_STEP_HEIGHT
    assert subs["random_grid"].grid_height_range[1] == ROUGH_MAX_GRID_HEIGHT
    assert subs["pyramid_slope"].slope_range[1] == ROUGH_MAX_SLOPE
    # No inverted (pit) column, ever: those set the patch origin BELOW the world
    # floor, so a spawn at origin + stance height lands inside the pit.
    assert not any("inverted" in key.lower() for key in subs), tuple(subs)


def test_stationary_rough_variants_keep_a_static_terrain_mix(rough_pair):
    case, _, rough = rough_pair
    if case[0] in ("velocity", "velstand"):
        # The two families that travel are the two the distance-graded curriculum
        # means something for -- and they start mid-ladder, not on the easiest row
        # SCENE_CFG pins for plane runs. VelStand is the walking recipe plus a
        # recovery layer, so it inherits the terrain ladder along with the gait.
        assert "terrain_levels" in rough.curriculum
        assert rough.scene.terrain.max_init_terrain_level == ROUGH_START_ROW
        return
    # The other three never leave their patch. mjlab's term would grade every env as
    # "walked too little", demote it to row 0 and quietly turn a rough run back into
    # a flat one, so it is dropped and the envs are seeded across ALL rows instead.
    assert "terrain_levels" not in rough.curriculum, case[0]
    assert rough.scene.terrain.max_init_terrain_level is None, case[0]


def test_play_variant_does_not_flatten_the_registered_training_grid():
    # Both cfgs are built from the same module-level terrain generator. If the play
    # branch edited it in place, importing the tasks would leave the TRAINING entry
    # with a 5x5, curriculum-less grid -- and nothing would fail until a rough run
    # plateaued on the easy patches.
    train = task_registry.load_env_cfg("Mjlab-Velocity-Rough-Microduck")
    play = task_registry.load_env_cfg("Mjlab-Velocity-Rough-Microduck", play=True)
    assert play.scene.terrain.terrain_generator.num_rows == ROUGH_PLAY_GRID
    assert play.scene.terrain.terrain_generator.curriculum is False
    assert train.scene.terrain.terrain_generator.num_rows == MICRODUCK_ROUGH_TERRAINS_CFG.num_rows
    assert (train.scene.terrain.terrain_generator.num_rows
            != play.scene.terrain.terrain_generator.num_rows)


def test_all_rough_variants_are_registered_in_their_own_experiment():
    import mjlab_microduck.tasks  # noqa: F401  (registration side effect)

    tasks = task_registry.list_tasks()
    for name, task_id, _, flat_rl, rough_rl in ROUGH_CASES:
        assert task_id in tasks, task_id
        # Separate log directory: rough and flat runs of one family must never
        # share a checkpoint folder, they are different policies.
        assert rough_rl.experiment_name != flat_rl.experiment_name, name
        assert rough_rl.experiment_name == f"{flat_rl.experiment_name}_rough", name
        # Same recipe otherwise -- terrain changes what the policy must be good at,
        # not how it is learned.
        assert rough_rl.max_iterations == flat_rl.max_iterations, name
        assert task_registry.load_rl_cfg(task_id).experiment_name == rough_rl.experiment_name
        assert task_registry.load_env_cfg(task_id).scene.terrain.terrain_type == "generator"


# ---------------------------------------------------------------------------
# Roulade
#
# The fifth trainable slot is episodic (switching to it starts the gesture) and
# carries NO command: the twist slot stays inert and the head/body pose slots
# become constant-zero padding, because the head is the roll's pivot rather than
# something the operator steers. What the deployment consumes therefore has to
# stay byte-identical to walking's -- asserted first -- and what makes the roll
# a ROLL rather than a tumble is a set of state gates and spawn anchors whose
# reachability is a property of the PRINT, not of the cfg. Those are asserted
# against the model file, in the same spirit as the ground_pick reach sweep.
# ---------------------------------------------------------------------------


def test_roulade_keeps_the_61d_actor_contract(roulade_cfg):
    assert list(roulade_cfg.observations["actor"].terms) == ACTOR_TERMS
    for group in ("actor", "critic"):
        terms = roulade_cfg.observations[group].terms
        # The policy owns the head here: a runtime that keeps feeding the head
        # sequencer into these slots sends a trained-as-zero input a nonzero
        # value, which is out-of-distribution rather than ignored.
        assert terms["head_command"].func is mdp.zero_command_padding, group
        assert terms["head_command"].params["dim"] == 4, group
        assert terms["body_command"].func is mdp.zero_command_padding, group
        assert terms["body_command"].params["dim"] == 6, group
        # ... and nothing new reaches the actor, so the onnx slot is unchanged.
        assert "height_scan" not in terms, group


def test_roulade_twist_slot_is_inert_without_being_exactly_zero(roulade_cfg):
    command = roulade_cfg.commands["twist"]
    # The trap mjlab's UniformVelocityCommand sets: rel_forward_envs (default
    # 0.2) overwrites 20 % of the sampled vx values with |vx|.clamp(min=0.3)
    # AFTER resampling, so a "zero command" slot quietly carries a 0.3 m/s
    # forward request in one fifth of the episodes. Same fix as standup.
    assert command.rel_forward_envs == 0.0
    assert command.rel_standing_envs == 0.0
    assert command.rel_heading_envs == 0.0
    assert command.heading_command is False
    lo, hi = command.ranges.lin_vel_x
    assert 0.0 < hi <= 0.05 and lo == -hi, (lo, hi)
    # Resampled at most once per episode, so the value function does not see a
    # flickering slot it cannot act on.
    assert command.resampling_time_range[0] >= roulade_cfg.episode_length_s


def test_roulade_drops_the_gait_stack(roulade_cfg):
    for name in (
        "track_linear_velocity",
        "track_angular_velocity",
        "air_time",
        "foot_clearance",
        "foot_swing_height",
        "foot_slip",
        "pose",
        "head_pose_tracking",
        "head_pose_bias",
        # An always-on upright term opposes the initial pivot outright:
        # uprightness belongs only to the post-rebound recovery potential.
        "upright",
    ):
        assert name not in roulade_cfg.rewards, name
    # feet_distance is weighted -1000 in the walking recipe and a tucked roll
    # folds the knees exactly into that penalty; no_stepping keys off a velocity
    # command that never fires. Zeroed rather than deleted, so the reward dict
    # stays comparable to walking's.
    assert roulade_cfg.rewards["feet_distance"].weight == 0.0
    assert roulade_cfg.rewards["no_stepping"].weight == 0.0


def test_roulade_landing_layers_share_the_production_gate(roulade_cfg):
    """Landing is a completion-gated stack, not the former bounded recovery."""
    rewards = roulade_cfg.rewards
    for name in (
        "roulade_recovery_progress",
        "roulade_recovery_cost",
        "roulade_rebound_control",
        "roulade_completion_bonus",
        "roulade_pivot_dwell",
        "roulade_target_rate",
    ):
        assert name not in rewards, name

    expected = {
        "roulade_landing_composite": (mdp.roulade_landing_composite, 4.0),
        "roulade_upright_after_roll": (mdp.roulade_upright_after_roll, 1.5),
        "roulade_height_after_roll": (mdp.roulade_height_after_roll, 1.0),
        "roulade_landing_sharp": (mdp.roulade_landing_sharp, 2.0),
        "roulade_stand_tax": (mdp.roulade_stand_tax, 5.0),
    }
    for name, (func, weight) in expected.items():
        assert rewards[name].func is func, name
        assert rewards[name].weight == pytest.approx(weight), name
        assert rewards[name].params["gate_lo"] == LANDING_GATE_LO, name
        assert rewards[name].params["gate_hi"] == LANDING_GATE_HI, name
    assert LANDING_GATE_LO == LANDING_GATE_HI == ROLL_TARGET_ANGLE
    assert RISE_GATE_HI == math.radians(350.0)
    assert rewards["roulade_landing_composite"].params["target_height"] == STAND_Z
    assert rewards["roulade_stand_tax"].func is mdp.roulade_stand_tax


def test_roulade_progress_targets_one_complete_roll(roulade_cfg):
    progress = roulade_cfg.rewards["roulade_progress"].params
    spawn = roulade_cfg.events["set_roulade_state"].params
    assert progress["target_angle"] == ROLL_TARGET_ANGLE == 2 * math.pi
    assert progress["max_paid_rate"] == 5.0
    assert "pivot_angle" not in spawn
    assert "recovery_prob" not in spawn
    assert roulade_cfg.rewards["roulade_overspeed"].params["omega_max"] == 7.0
    assert roulade_cfg.rewards["roulade_overspeed"].weight == -0.1


def test_roulade_progress_rate_gate_rejects_diagonal_rotation(monkeypatch):
    """A flat-looking yaw/pitch twist must not earn the forward-roll frontier."""
    omega = torch.tensor([
        [0.0, 4.0, 0.0],   # clean roll: full credit
        [3.0, 1.8, 0.0],   # measured diagonal path: almost no credit
        [0.0, 0.0, 4.0],   # pure yaw: none
        [0.0, 0.0, 0.0],   # stationary: none
    ])
    gate = mdp._roulade_rate_plane_gate(omega)
    assert gate[0] == pytest.approx(1.0)
    assert 0.0 < gate[1] < 0.05
    assert gate[2] == pytest.approx(0.0)
    assert gate[3] == pytest.approx(0.0)

    robot = SimpleNamespace(data=SimpleNamespace(
        root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(2, 1),
        root_link_ang_vel_b=torch.tensor([[0.0, 4.0, 0.0], [3.0, 1.8, 0.0]]),
    ))
    env = SimpleNamespace(
        num_envs=2, device=torch.device("cpu"), step_dt=0.02, common_step_counter=1,
        scene={"robot": robot}, _roulade_last_update_step=-1,
    )
    mdp._roulade_state(env)
    monkeypatch.setattr(
        mdp, "_sensor_any_contact",
        lambda _env, name: (
            torch.ones(2, dtype=torch.bool)
            if name == mdp._ROULADE_SUPPORT_SENSOR
            else torch.zeros(2, dtype=torch.bool)
        ),
    )
    monkeypatch.setattr(mdp, "_head_top_down", lambda *_: torch.zeros(2, dtype=torch.bool))
    mdp._update_roulade_accum(env, robot)
    assert env._roulade_accum[0] == pytest.approx(0.08)
    assert env._roulade_accum[1] < 0.001
    assert env._roulade_max[1] < 0.001


def test_roulade_offplane_motion_is_not_cheap_progress(roulade_cfg):
    term = roulade_cfg.rewards["roulade_sagittal"]
    assert term.func is mdp.roulade_sagittal_penalty
    assert term.weight == -0.1


def test_roulade_midroll_spawns_cover_the_complete_roll(roulade_cfg):
    spawn = roulade_cfg.events["set_roulade_state"].params
    assert MIDROLL_OMEGA_RANGE == (0.0, 3.0)
    assert MIDROLL_PITCH_MIN == math.radians(50.0)
    assert MIDROLL_PITCH_MAX == math.radians(340.0)
    assert spawn["midroll_omega_range"] == MIDROLL_OMEGA_RANGE
    assert spawn["midroll_pitch_min"] == MIDROLL_PITCH_MIN
    assert spawn["midroll_pitch_max"] == MIDROLL_PITCH_MAX


def _make_roulade_recovery_env(
    accum_deg, max_deg, heights, tilts_deg, omega_y,
    *, head_latch=False, pivot=False, rebound=False,
):
    """Small deterministic env for the roulade state/reward unit tests."""
    accum = torch.deg2rad(torch.tensor(accum_deg, dtype=torch.float32).reshape(-1))
    frontier = torch.deg2rad(torch.tensor(max_deg, dtype=torch.float32).reshape(-1))
    heights = torch.tensor(heights, dtype=torch.float32).reshape(-1)
    tilts = torch.deg2rad(torch.tensor(tilts_deg, dtype=torch.float32).reshape(-1))
    omega_y = torch.tensor(omega_y, dtype=torch.float32).reshape(-1)
    n = accum.numel()
    zeros = torch.zeros(n)
    quat = torch.stack(
        [
            torch.cos(tilts / 2.0),
            zeros,
            torch.sin(tilts / 2.0),
            zeros,
        ],
        dim=-1,
    )
    robot = SimpleNamespace(data=SimpleNamespace(
        root_link_pos_w=torch.stack([zeros, zeros, heights], dim=-1),
        root_link_quat_w=quat,
        root_link_ang_vel_b=torch.stack([zeros, omega_y, zeros], dim=-1),
    ))

    class _Scene(dict):
        pass

    scene = _Scene(robot=robot)
    scene.terrain = SimpleNamespace(env_origins=torch.zeros(n, 3))
    env = SimpleNamespace(
        num_envs=n,
        device=torch.device("cpu"),
        step_dt=POLICY_DT_S,
        common_step_counter=1,
        scene=scene,
    )
    mdp._roulade_state(env)
    env._roulade_accum.copy_(accum)
    env._roulade_max.copy_(frontier)
    env._roulade_paid.copy_(frontier)
    env._roulade_head_latch.fill_(head_latch)
    env._roulade_pivot_latch.fill_(pivot)
    env._roulade_rebound_latch.fill_(rebound)
    return env, robot


def test_roulade_completion_gate_requires_progress_and_flat_head_contact(monkeypatch):
    env, _ = _make_roulade_recovery_env(
        accum_deg=[180.0, 310.0, 359.9, 360.0], max_deg=[180.0, 310.0, 359.9, 360.0],
        heights=[0.08] * 4, tilts_deg=[180.0] * 4, omega_y=[0.0] * 4,
        head_latch=True,
    )
    monkeypatch.setattr(mdp, "_update_roulade_accum", lambda *_: None)
    gate = mdp._roulade_completion_gate(env, LANDING_GATE_LO, LANDING_GATE_HI, True)
    assert gate[:3] == pytest.approx(torch.zeros(3))
    assert gate[3] == pytest.approx(1.0)

    env._roulade_head_latch.zero_()
    assert torch.equal(
        mdp._roulade_completion_gate(env, LANDING_GATE_LO, LANDING_GATE_HI, True),
        torch.zeros(4),
    )


def test_roulade_landing_sharp_rewards_only_after_a_complete_roll(roulade_cfg, monkeypatch):
    env, _ = _make_roulade_recovery_env(
        accum_deg=[310.0, 310.0, 360.0], max_deg=[310.0, 310.0, 360.0],
        heights=[0.115, 0.115, 0.115], tilts_deg=[0.0, 0.0, 0.0],
        omega_y=[0.0] * 3, head_latch=True,
    )
    monkeypatch.setattr(mdp, "_update_roulade_accum", lambda *_: None)
    params = roulade_cfg.rewards["roulade_landing_sharp"].params
    reward = mdp.roulade_landing_sharp(env, **params)
    assert reward[:2] == pytest.approx(torch.zeros(2))
    assert reward[2] == pytest.approx(1.0)


def test_roulade_rise_velocity_uses_the_late_roll_gate(monkeypatch):
    env, robot = _make_roulade_recovery_env(
        accum_deg=[170.0, 220.0, 340.0, 220.0, 220.0],
        max_deg=[170.0, 220.0, 340.0, 220.0, 220.0],
        heights=[0.08, 0.08, 0.08, 0.125, 0.08],
        tilts_deg=[170.0, 180.0, 270.0, 180.0, 180.0],
        omega_y=[0.0] * 5, head_latch=True,
    )
    vz = torch.tensor([1.0, 0.4, 1.0, 0.4, -0.4])
    zeros = torch.zeros(5)
    robot.data.root_link_lin_vel_w = torch.stack([zeros, zeros, vz], dim=-1)
    monkeypatch.setattr(mdp, "_update_roulade_accum", lambda *_: None)
    reward = mdp.roulade_rise_velocity(
        env, max_height=0.125, gate_lo=RISE_GATE_LO, gate_hi=RISE_GATE_HI
    )
    assert reward[0] == pytest.approx(0.0)
    assert 0.0 < reward[1] < 0.4
    assert reward[2] == pytest.approx(1.0, abs=0.02)
    assert reward[3] == pytest.approx(0.0)
    assert reward[4] == pytest.approx(0.0)


def test_roulade_head_latch_requires_the_flat_top(monkeypatch):
    env, robot = _make_roulade_recovery_env(
        accum_deg=[104.0, 104.0], max_deg=[104.0, 104.0],
        heights=[0.080, 0.080], tilts_deg=[0.0, 0.0], omega_y=[1.0, 1.0],
    )
    monkeypatch.setattr(
        mdp, "_sensor_any_contact",
        lambda _env, name: (
            torch.ones(2, dtype=torch.bool)
            if name == mdp._ROULADE_SUPPORT_SENSOR
            else torch.tensor([True, True])
        ),
    )
    monkeypatch.setattr(
        mdp, "_head_top_down", lambda *_: torch.tensor([True, False])
    )
    mdp._update_roulade_accum(env, robot)
    assert env._roulade_head_latch.tolist() == [True, False]


def test_roulade_curriculum_matches_production(roulade_cfg):
    mix = roulade_cfg.curriculum["roulade_spawn_mix"].params["param_stages"]
    assert [stage["step"] // NUM_STEPS_PER_ENV for stage in mix] == [0, 3000, 6000]
    assert [
        (stage["params"]["standing_prob"], stage["params"]["midroll_prob"])
        for stage in mix
    ] == [(0.50, 0.50), (0.65, 0.35), (0.80, 0.20)]
    assert all(sum(stage["params"].values()) == 1.0 for stage in mix)
    spawn = roulade_cfg.events["set_roulade_state"].params
    assert (spawn["standing_prob"], spawn["midroll_prob"]) == (0.50, 0.50)

    expected = {
        "action_rate_weight": ([0, 1500, 3000], [-0.1, -0.2, -0.4]),
        "arrival_damping_weight": ([0, 2500, 3500], [0.0, -0.025, -0.05]),
        "torque_rate_weight": ([0, 2500, 3500], [0.0, -5e-4, -1e-3]),
        "gentle_landing_weight": ([0, 2500], [0.002, 0.005]),
    }
    for name, (steps, weights) in expected.items():
        stages = roulade_cfg.curriculum[name].params["weight_stages"]
        assert [stage["step"] // NUM_STEPS_PER_ENV for stage in stages] == steps
        assert [stage["weight"] for stage in stages] == pytest.approx(weights)

    assert "roulade_overspeed_weight" not in roulade_cfg.curriculum
    assert "roulade_target_rate_weight" not in roulade_cfg.curriculum
    assert MicroduckRouladeRlCfg.max_iterations == 10_000
    budget = MicroduckRouladeRlCfg.max_iterations * NUM_STEPS_PER_ENV
    assert all(step < budget for step in _curriculum_steps(roulade_cfg).values())
    assert budget - mix[-1]["step"] >= 1000 * NUM_STEPS_PER_ENV


def test_roulade_names_the_two_sensors_its_gate_reads(roulade_cfg):
    sensors = {s.name: s for s in roulade_cfg.scene.sensors}
    # mdp._update_roulade_accum looks both up BY NAME, through a helper that
    # returns None when the name is absent -- and None means "no gate", not "no
    # contact": a rename silently switches the support gate off (airborne
    # tumbling then accumulates, so a ballistic flip completes) and the head
    # latch off (the recovery objective stays locked forever). Neither raises.
    assert {mdp._ROULADE_HEAD_SENSOR, mdp._ROULADE_SUPPORT_SENSOR} <= set(sensors)
    assert {"head_ground_contact", "robot_ground_contact"} <= set(sensors), tuple(sensors)
    assert {"feet_ground_contact", "self_collision"} <= set(sensors), tuple(sensors)
    head, support = sensors["head_ground_contact"], sensors["robot_ground_contact"]
    # The pivot is the flat head TOP, which lives on jaw_soft; the support gate
    # is the whole trunk subtree, because during a roll the back and the knees
    # carry the robot as much as the feet do.
    assert head.primary.pattern == "jaw_soft", head.primary
    assert support.primary.pattern == "trunk_base", support.primary
    assert head.primary.mode == "body", head.primary.mode
    assert support.primary.mode == "subtree", support.primary.mode
    # "terrain" is the ground body name in BOTH the flat plane and the
    # generated grid, so the gate keeps working if this task is ever roughed.
    assert head.secondary.pattern == "terrain", head.secondary
    assert support.secondary.pattern == "terrain", support.secondary
    # The head latch also needs the head's collision geoms to exist: the flat
    # walking robot drops them, which is why the task switches robot variant.
    assert roulade_cfg.scene.entities["robot"] is MICRODUCK_ALLCOLLISION_ROBOT_CFG


def test_roulade_servo_indices_address_the_joints_they_name():
    """Index-keyed params are only honest if the model's joint order is pinned."""
    import mujoco

    from mjlab_microduck.robot.microduck_constants import MICRODUCK_ALLCOLLISIONS_XML

    model = mujoco.MjModel.from_xml_path(str(MICRODUCK_ALLCOLLISIONS_XML))
    # The free joint is the base, not a servo; passive_* linkages (the reference
    # robot's jaw and backlash hinges) are excluded the way
    # mdp._servo_joint_ids excludes them.
    servo_names = [
        model.joint(i).name
        for i in range(1, model.njnt)
        if not model.joint(i).name.startswith("passive_")
    ]
    assert servo_names == SERVO_JOINT_ORDER, servo_names
    assert len(task_symmetry._JOINT_PERM) == len(SERVO_JOINT_ORDER)


def test_head_joint_ranges_match_production_in_both_robot_variants():
    """Walk and posture training must expose the same reference head workspace."""
    import mujoco

    from mjlab_microduck.robot.microduck_constants import (
        MICRODUCK_ALLCOLLISIONS_XML,
        MICRODUCK_WALK_XML,
    )

    for xml in (MICRODUCK_WALK_XML, MICRODUCK_ALLCOLLISIONS_XML):
        model = mujoco.MjModel.from_xml_path(str(xml))
        for name, expected in PRODUCTION_HEAD_JOINT_RANGES.items():
            actual = model.jnt_range[model.joint(name).id]
            assert tuple(actual) == pytest.approx(expected), (xml.name, name, actual)


def test_roulade_tuck_is_inside_the_reference_joint_limits():
    """The reference chin-tuck anchor must fit the model used by the task."""
    import mujoco

    from mjlab_microduck.robot.microduck_constants import MICRODUCK_ALLCOLLISIONS_XML

    model = mujoco.MjModel.from_xml_path(str(MICRODUCK_ALLCOLLISIONS_XML))
    for index, angle in TUCK_OVERRIDES.items():
        name = SERVO_JOINT_ORDER[index]
        lo, hi = model.jnt_range[model.joint(name).id]
        assert lo - 1e-9 <= angle <= hi + 1e-9, (name, angle, (lo, hi))
    neck, head = TUCK_OVERRIDES[5], TUCK_OVERRIDES[6]
    assert (neck, head) == (-1.0, 1.0), (neck, head)


def test_roulade_tuck_is_its_own_mirror():
    """An asymmetric tuck writes a shoulder roll into the spawn distribution.

    The mirror loss is the term that fights collapsing onto one side; having the
    reverse curriculum hand the policy a one-sided start would undo it every
    reset, and no reward weight would notice.
    """
    perm = task_symmetry._JOINT_PERM
    sign = task_symmetry._JOINT_SIGN
    for index, angle in TUCK_OVERRIDES.items():
        mirrored = perm[index]
        assert mirrored in TUCK_OVERRIDES, SERVO_JOINT_ORDER[index]
        assert TUCK_OVERRIDES[mirrored] == pytest.approx(sign[index] * angle), (
            SERVO_JOINT_ORDER[index],
            angle,
            TUCK_OVERRIDES[mirrored],
        )


def test_symmetry_mirror_is_an_involution_on_the_61d_layout():
    """The mirror of the mirror must be the observation again.

    _OBS_PERM/_OBS_SIGN encode the whole contract: joint order, the three 14-
    blocks, and the sign of every command slot. If the layout changes on either
    side, the mirror loss starts training the network to be consistent with a
    state that does not exist -- which no other test in this file would catch.
    """
    perm = task_symmetry._OBS_PERM
    sign = task_symmetry._OBS_SIGN
    assert len(perm) == len(sign) == NUM_ACTOR_OBS
    assert sorted(perm) == list(range(NUM_ACTOR_OBS)), "not a permutation"
    assert set(sign) == {1.0, -1.0}
    for i in range(NUM_ACTOR_OBS):
        assert perm[perm[i]] == i, (i, perm[i])
        assert sign[perm[i]] * sign[i] == 1.0, i
    # The joint blocks inherit the 14-joint permutation three times over, and
    # the command slices sit where the runtime puts them.
    for block in (6, 20, 34):
        assert perm[block:block + NUM_JOINTS] == [
            block + j for j in task_symmetry._JOINT_PERM
        ], block
    assert perm[48:51] == [48, 49, 50] and perm[51:55] == [51, 52, 53, 54]
    assert perm[55:61] == list(range(55, 61))
    # A head yaw or body yaw command that flipped sign would mean the mirrored
    # policy is trained to turn the opposite way from the one it is asked to.
    assert sign[53] == -1.0 and sign[54] == -1.0, "head_yaw/head_roll must negate"
    assert sign[48] == 1.0, "forward velocity does not negate under a left-right mirror"


def test_roulade_adds_the_mirror_loss_to_the_walking_recipe_and_nothing_else():
    import dataclasses

    alg = MicroduckRouladeRlCfg.algorithm
    walk = MicroduckVelocityRlCfg.algorithm
    if ENABLE_SYMMETRY:
        assert type(alg).__name__ == "PpoWithSymmetryCfg", type(alg).__name__
        sym = alg.symmetry_cfg
        assert sym is not None and sym["use_mirror_loss"] is True
        assert sym["mirror_loss_coeff"] > 0.0
        # Data augmentation is the expensive half (it doubles the rollout memory
        # and the critic mirroring is not implemented); the loss term alone is
        # what the reference recipe trains with.
        assert sym["use_data_augmentation"] is False
        assert sym["data_augmentation_func"].endswith("microduck_vel_symmetry")
    else:
        assert alg.symmetry_cfg is None
    # Every other hyperparameter is inherited from the walking recipe verbatim:
    # the exported policy is the same MLP shape, observation normalisation stays ON,
    # and entropy remains 0.01. The previous 0.02 experiment left entropy high and
    # the adaptive learning rate rising; the reachable progress target plus early
    # standing births now supply the exploration signal structurally instead.
    for field in dataclasses.fields(walk):
        if field.name == "symmetry_cfg":
            continue
        assert getattr(alg, field.name) == getattr(walk, field.name), field.name
    assert alg.entropy_coef == walk.entropy_coef


def test_roulade_curriculum_finishes_inside_its_budget(roulade_cfg):
    # The spawn-mix schedule is a reverse curriculum: its last stage is the one
    # that asks for a full roll from a standing birth, so a stage past the run's
    # end is a training objective that silently never happens.
    limit = MicroduckRouladeRlCfg.max_iterations * NUM_STEPS_PER_ENV
    steps = _curriculum_steps(roulade_cfg)
    assert "roulade_spawn_mix" in steps, tuple(steps)
    for name, step in steps.items():
        assert step < limit, name
    assert MicroduckRouladeRlCfg.save_interval <= 500
    assert MicroduckRouladeRlCfg.experiment_name != MicroduckVelocityRlCfg.experiment_name


def test_roulade_registered_with_the_runner_that_survives_the_symmetry_dict():
    runner = task_registry.load_runner_cls("Mjlab-Roulade-Microduck")
    assert runner is tasks_package.MicroduckOnPolicyRunner
    # The plain runner dies at the first checkpoint once symmetry_cfg is in the
    # train dict: rsl_rl's resolve_symmetry_config injects the env (and with it
    # an unpicklable MjSpec) into that very dict. Only the tasks that set a
    # symmetry config need the stripping runner.
    assert issubclass(runner, VelocityOnPolicyRunner)
    assert task_registry.load_runner_cls("Mjlab-Velocity-Microduck") is VelocityOnPolicyRunner


def test_roulade_play_session_spawns_standing():
    """Play must inspect the maneuver, not re-run the reverse curriculum.

    Editing the event params is not enough on its own: the spawn-mix curriculum
    patches the same params off the live term cfg, and its first stage is
    already active at step 0, so a play session that keeps the term starts half
    its ducks upside down regardless of what the play branch asked for.
    """
    play = make_microduck_roulade_env_cfg(play=True)
    assert "roulade_spawn_mix" not in play.curriculum, tuple(play.curriculum)
    params = play.events["set_roulade_state"].params
    assert params["standing_prob"] == 1.0 and params["midroll_prob"] == 0.0
    assert "recovery_prob" not in params
    assert params["joint_noise_std"] == 0.0
    assert params["forward_vel_range"] == (0.0, 0.0)
    # The training mix is untouched by the play branch (both cfgs are built from
    # scratch, but the module-level TUCK / band constants are shared).
    train = make_microduck_roulade_env_cfg()
    assert "roulade_spawn_mix" in train.curriculum


class _StubScene:
    """Minimal ``env.scene`` for the pure height helpers."""

    def __init__(self, env_origins, root_pos):
        self.terrain = SimpleNamespace(env_origins=env_origins)
        self._robot = SimpleNamespace(data=SimpleNamespace(root_link_pos_w=root_pos))

    def __getitem__(self, _name):
        return self._robot


def test_the_fall_gate_measures_height_above_the_patch():
    from mjlab.envs.mdp.terminations import root_height_below_minimum

    # Two envs, both 4 cm ABOVE THEIR OWN GROUND, one on a 5 cm patch and one on a
    # 16 cm one. The stock absolute gate reads the second as standing tall.
    root_pos = torch.tensor([[0.0, 0.0, 0.09], [0.0, 0.0, 0.20]])
    origins = torch.tensor([[0.0, 0.0, 0.05], [0.0, 0.0, 0.16]])
    env = SimpleNamespace(scene=_StubScene(origins, root_pos))
    assert mdp.root_height_below_terrain_minimum(env, minimum_height=0.10).tolist() == [True, True]
    assert root_height_below_minimum(env, minimum_height=0.10).tolist() == [True, False]
    # On a plane every origin z is 0, so the terrain term is exactly the stock gate:
    # the flat runs this contract was measured on are unchanged.
    flat_env = SimpleNamespace(scene=_StubScene(torch.zeros(2, 3), root_pos))
    assert torch.equal(
        mdp.root_height_below_terrain_minimum(flat_env, minimum_height=0.10),
        root_height_below_minimum(flat_env, minimum_height=0.10),
    )


def test_the_terrain_softening_touches_only_the_terrain_body():
    import mujoco

    spec = mujoco.MjSpec()
    # One "terrain" body holding three boxes, the shape TerrainGenerator produces.
    terrain_body = spec.worldbody.add_body(name="terrain")
    boxes = [
        terrain_body.add_geom(
            name=f"patch_{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.5, 0.5, 0.01]
        )
        for i in range(3)
    ]
    foot = (
        spec.worldbody.add_body(name="trunk_base").add_geom(
            name="foot", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.02, 0.02, 0.01]
        )
    )
    _soften_terrain_contacts(spec)
    for box in boxes:
        assert box.solref[0] == 0.04, box.solref
        assert box.solimp[0] == 0.85, box.solimp
    # The robot's own contacts keep the stock spring: softening them would change
    # the foot grip every flat policy was trained on.
    assert foot.solref[0] != 0.04, foot.solref
    assert foot.solimp[0] != 0.85, foot.solimp


@pytest.mark.skipif(
    os.environ.get("MICRODUCK_SKIP_ENV_SHAPE"),
    reason="MICRODUCK_SKIP_ENV_SHAPE=1 skips the env instantiation",
)
def test_fallen_spawns_lie_on_their_ground_not_inside_it():
    """The fallen/sitting/standing spawn heights are heights ABOVE THE GROUND.

    ``set_random_ground_state`` writes qpos z directly, so it has to add the terrain
    patch height like mjlab's own reset event does. The flat env is used on purpose:
    the arithmetic under test reads ``scene.env_origins``, and lifting every origin
    by 15 cm reproduces the worst rough column exactly, without paying for the
    10x20 patch grid (instantiating a ROUGH env on CPU takes minutes -- a startup
    cost, so rough training is a GPU job like the flat ones).

    Before the origin-relative write, half this batch came out BELOW the ground it
    stands on and the contact solver's escape response is what used to fling the
    duck across the patch on frame one.
    """
    cfg = make_microduck_standup_env_cfg()
    cfg.scene.num_envs = 4
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        params = dict(cfg.events["set_ground_state"].params)
        params.pop("asset_cfg", None)
        env.scene.env_origins[:, 2] += 0.15
        mdp.set_random_ground_state(env, torch.arange(4, device=env.device), **params)
        above = (
            env.sim.data.qpos[:4, 2] - env.scene.env_origins[:, 2]
        ).detach().cpu()
        # Spawn bands from the cfg, measured from each env's own ground.
        assert above.min() >= PRONE_Z[0] - 1e-4, above
        assert above.max() <= STANDING_Z[1] + 1e-4, above
    finally:
        env.close()


@pytest.mark.skipif(
    os.environ.get("MICRODUCK_SKIP_ENV_SHAPE"),
    reason="MICRODUCK_SKIP_ENV_SHAPE=1 skips the env instantiation",
)
def test_roulade_midroll_spawns_land_inside_the_joint_limits():
    """The tuck spawn is only valid if the model can actually hold it.

    ``reset_roulade_state`` writes qpos directly and the batched sim does not
    re-clamp a direct write, so spawn noise near any joint limit must be clamped
    back into range. Frame one otherwise resolves a limit violation the robot was
    never in.

    The rest of the assertions are the reverse curriculum's premise: a mid-roll
    birth is born WITH the rotation it is born into, already credited to the
    accumulator and already past the head phase. An accumulator left at zero
    would keep the pivot/recovery state machine shut for the whole episode, and
    these envs would train nothing but the first degrees of a roll.
    """
    cfg = make_microduck_roulade_env_cfg()
    cfg.scene.num_envs = 8
    # Every env into the mid-roll bucket: the standing bucket never touches the
    # tuck anchors. Spawn probabilities are read when the event term is BUILT,
    # so the mutation has to precede the construction -- and the spawn-mix
    # curriculum has to come out, because its stage 0 rewrites these very params
    # onto the live event cfg at step 0 (the play branch of the cfg does the
    # same for its own reasons).
    cfg.events["set_roulade_state"].params["standing_prob"] = 0.0
    cfg.events["set_roulade_state"].params["midroll_prob"] = 1.0
    cfg.curriculum.pop("roulade_spawn_mix", None)
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        obs, _ = env.reset()
        assert obs["actor"].shape == (8, NUM_ACTOR_OBS)
        assert torch.isfinite(obs["actor"]).all()

        robot = env.scene["robot"]
        joint_pos, limits = robot.data.joint_pos, robot.data.joint_pos_limits
        outside = (joint_pos < limits[..., 0] - 1e-6) | (joint_pos > limits[..., 1] + 1e-6)
        assert not bool(outside.any()), joint_pos[outside]

        accum = env._roulade_accum.clone()
        assert accum.min() >= MIDROLL_PITCH_MIN - 1e-4, accum
        assert accum.max() <= MIDROLL_PITCH_MAX + 1e-4, accum
        assert bool((env._roulade_max >= accum).all()), env._roulade_max - accum
        assert torch.equal(env._roulade_max, env._roulade_paid)
        assert bool(env._roulade_head_latch.all()), env._roulade_head_latch
        assert not bool(env._roulade_rebound_latch.any())
        assert torch.count_nonzero(env._roulade_recovery_paid) == 0
        assert not bool(env._roulade_complete_paid.any())

        # Both gates resolve at runtime -- present-but-unreadable is the failure
        # the cfg-level name test cannot see.
        assert mdp._sensor_any_contact(env, mdp._ROULADE_SUPPORT_SENSOR) is not None
        assert mdp._sensor_any_contact(env, mdp._ROULADE_HEAD_SENSOR) is not None
        assert mdp._head_top_down(env, robot).shape == (8,)

        action = torch.zeros(env.num_envs, env.action_space.shape[-1])
        for _ in range(10):
            obs, *_ = env.step(action)
        assert obs["actor"].shape == (8, NUM_ACTOR_OBS)
        assert torch.isfinite(obs["actor"]).all()
        # The frontier only ever moves forward: backward rocking neither pays
        # nor un-pays, which is what stops a rocking standstill from farming.
        assert bool((env._roulade_max >= accum).all()), env._roulade_max - accum
        assert bool((env._roulade_paid <= env._roulade_max).all())
    finally:
        env.close()


# ---------------------------------------------------------------------------
# BallKick — the one slot with a second scene entity, and the one the policy
# cannot see
#
# The kick is the package's only task where the world contains something the
# actor is deliberately NOT told about. Everything below either guards that
# blindness (it is what makes the onnx deployable) or guards the spawn geometry
# that keeps the reward honest (a ball born inside the toe is a free kick).
# ---------------------------------------------------------------------------

# Trunk-frame toe tip x [m] of the printed duck, measured off
# robot_allcollisions.xml at the STAND2 HOME joints (the foot collision meshes
# span x in [-0.020, 0.034]). The reference robot measures the same 0.034, which
# is why the reference ball offsets carry over unchanged to this print.
KICK_TOE_X = 0.034


def test_kick_keeps_the_61d_layout_and_blinds_the_actor_to_the_ball(ball_cfg):
    group = ball_cfg.observations["actor"]
    assert list(group.terms) == ACTOR_TERMS
    assert group.concatenate_terms is True
    # The ball never enters the actor: the printed duck has no ball sensing, so a
    # ball term would make the exported policy undeployable. Only the critic may
    # see it (asymmetric actor-critic).
    assert not [t for t in group.terms if "ball" in t], list(group.terms)
    critic = ball_cfg.observations["critic"]
    assert "ball_position" in critic.terms and "ball_velocity" in critic.terms
    assert _term_func(critic.terms["ball_position"]) == "ball_pos_in_base"
    assert _term_func(critic.terms["ball_velocity"]) == "ball_vel_in_base"
    # head(4) / body(6) are constant zeros: the kick is not commandable, and the
    # runtime must therefore pad those slots (same rule as ground_pick/roulade).
    for term, dim in (("head_command", 4), ("body_command", 6)):
        for grp in ("actor", "critic"):
            assert ball_cfg.observations[grp].terms[term].func is mdp.zero_command_padding
            assert ball_cfg.observations[grp].terms[term].params == {"dim": dim}
    assert ball_cfg.episode_length_s == BALL_KICK_EPISODE_LENGTH_S


def test_kick_is_the_only_task_with_a_second_scene_entity(ball_cfg, velocity_cfg, roulade_cfg):
    # Robot FIRST is load-bearing, not cosmetic: reset_root_state_uniform,
    # set_random_ground_state and reset_ball_in_front_of_foot all write the robot
    # root at the head of the qpos row (qpos[env_ids, 0:7]).
    assert list(ball_cfg.scene.entities) == ["robot", "ball"]
    assert ball_cfg.scene.entities["robot"] is MICRODUCK_ALLCOLLISION_ROBOT_CFG
    assert ball_cfg.scene.entities["ball"] is MICRODUCK_BALL_CFG
    for other in (velocity_cfg, roulade_cfg):
        assert list(other.scene.entities) == ["robot"], other.scene.entities


def test_kick_target_speed_sets_both_reward_slopes(ball_cfg):
    # Capped-linear payoff at 12.0, the reference run's number. The reference
    # comment derives it as "3.0 / target", which only held while the target was
    # a 0.25 m/s tap; BALL_TARGET_SPEED is 1.0 now, so the at-target payoff is
    # 12/step -- more than the ~7/step standing stack, which is what pays for the
    # swing's transient pose/upright cost. Pinned as a literal so retuning it is
    # an explicit act, and so a target change cannot silently re-weight the task.
    capped = ball_cfg.rewards["ball_forward_velocity"]
    over = ball_cfg.rewards["ball_speed_overshoot"]
    assert capped.params["max_speed"] == pytest.approx(BALL_TARGET_SPEED)
    assert over.params["target_speed"] == pytest.approx(BALL_TARGET_SPEED)
    assert capped.weight == pytest.approx(12.0)
    # Asymmetric slopes: above the target the tax is gentler than the payoff, so
    # erring hard stays cheaper than not kicking at all.
    assert 0.0 < abs(over.weight) < capped.weight
    # Both read the same entity, and it is the one in the scene.
    assert capped.params["asset_name"] == over.params["asset_name"] == "ball"


def test_the_ball_spawns_at_the_kicking_foot_and_the_support_leg_flips():
    for foot in ("right", "left"):
        cfg = make_microduck_ball_kick_env_cfg(kick_foot=foot)
        support = "left" if foot == "right" else "right"
        offset = cfg.events["reset_ball"].params["offset"]
        assert offset[0] == pytest.approx(BALL_OFFSET_X)
        # right foot is -y on this robot, so the sign carries the foot choice.
        assert offset[1] == pytest.approx(-BALL_OFFSET_ABS_Y if foot == "right"
                                         else BALL_OFFSET_ABS_Y)
        sensor = next(s for s in cfg.scene.sensors
                      if s.name == "support_foot_ground_contact")
        assert sensor.primary.pattern == rf"^{support}_foot_collision$"
        # The anti-hop reward must read THAT sensor, or the kicking leg becomes
        # the planted one and the swing is taxed instead of the hop.
        reward = cfg.rewards["support_foot_grounded"]
        assert reward.params["sensor_name"] == sensor.name
        assert reward.func is mdp.single_foot_grounded_reward

    # The default follows the module flag: the run name and the geometry must
    # describe the same foot, or the exported onnx kicks with the other leg.
    assert KICK_FOOT in ("right", "left")
    default_support = "left" if KICK_FOOT == "right" else "right"
    default_sensor = next(
        s for s in make_microduck_ball_kick_env_cfg().scene.sensors
        if s.name == "support_foot_ground_contact"
    )
    assert default_sensor.primary.pattern == rf"^{default_support}_foot_collision$"
    assert f"{KICK_FOOT}" in MicroduckBallKickRlCfg.experiment_name


def test_the_ball_offset_clears_the_toe_without_penetrating_it():
    # Nominal: rear surface of the ball at BALL_OFFSET_X - BALL_RADIUS, clear of
    # the toe by construction. Worst noise draw: 6 mm still clear.
    nominal_rear = BALL_OFFSET_X - BALL_RADIUS
    worst_rear = BALL_OFFSET_X - BALL_POS_NOISE_XY - BALL_RADIUS
    assert worst_rear > KICK_TOE_X, (worst_rear, KICK_TOE_X)
    # And not so far that the swing has to reach for it: one ball-diameter of
    # gap is the reference recipe's own margin after it measured the eject bug.
    assert nominal_rear - KICK_TOE_X < BALL_RADIUS


def test_the_ball_reset_event_runs_after_the_spawn_event(ball_cfg):
    # Events run in dict INSERTION order, and the ball position is derived from
    # the robot's final root pose. Before the spawn, the ball would be placed
    # against a qpos the next event then overwrites.
    order = list(ball_cfg.events)
    assert order.index("set_ground_state") < order.index("reset_ball"), order
    assert order.index("reset_robot_joints") < order.index("reset_ball"), order
    assert ball_cfg.events["reset_ball"].func is mdp.reset_ball_in_front_of_foot
    assert ball_cfg.events["reset_ball"].mode == "reset"
    assert ball_cfg.events["set_ground_state"].params["standing_prob"] == 1.0
    for bucket in ("face_down_prob", "face_up_prob", "sitting_prob"):
        assert ball_cfg.events["set_ground_state"].params[bucket] == 0.0, bucket


def test_kick_starts_standing_so_it_can_keep_the_fall_termination(ball_cfg, roulade_cfg):
    # The episodic slots that begin on the floor must pop fell_over (a height
    # test here); the kick begins upright and must stay upright, so it is the
    # one that keeps it. Getting this backwards either kills every episode on
    # step 1 or lets a toppled duck keep collecting.
    assert "fell_over" in ball_cfg.terminations
    assert "fell_over" not in roulade_cfg.terminations
    assert ball_cfg.terminations["fell_over"].func is mdp.root_height_below_terrain_minimum
    fall_floor = ball_cfg.terminations["fell_over"].params["minimum_height"]
    z_lo, z_hi = ball_cfg.events["set_ground_state"].params["standing_z_min"], \
                 ball_cfg.events["set_ground_state"].params["standing_z_max"]
    assert z_lo > fall_floor, (z_lo, fall_floor)
    # The height target is the print's own measured equilibrium, not the
    # reference robot's, and the spawn band brackets it.
    assert ball_cfg.rewards["height_stand"].params["target_height"] == pytest.approx(STAND_Z)
    assert z_lo <= STAND_Z + 0.01 and z_hi >= STAND_Z
    assert ball_cfg.events["reset_robot_joints"].params["position_range"] == (-0.05, 0.05)


def test_kick_drops_the_gait_stack_and_pads_the_twist_slot(ball_cfg):
    for name in (
        "track_linear_velocity", "track_angular_velocity", "air_time",
        "foot_clearance", "foot_swing_height", "foot_slip", "pose",
        "head_pose_tracking", "head_pose_bias",
    ):
        assert name not in ball_cfg.rewards, name
    # Kept alive at zero weight rather than deleted: they key off "is a velocity
    # command active", which is never true here, and feet_distance would tax the
    # one-legged stance the strike needs.
    assert ball_cfg.rewards["no_stepping"].weight == 0.0
    assert ball_cfg.rewards["feet_distance"].weight == 0.0
    # Same inert-slot discipline as roulade / standup, including the trap.
    command = ball_cfg.commands["twist"]
    assert command.rel_forward_envs == 0.0
    assert command.rel_standing_envs == 0.0 and command.rel_heading_envs == 0.0
    assert command.heading_command is False and command.ranges.heading is None
    ranges = command.ranges
    assert max(abs(lo) + abs(hi) for lo, hi in (ranges.lin_vel_x, ranges.lin_vel_y)) <= 0.02
    assert max(abs(lo) + abs(hi) for lo, hi in [ranges.ang_vel_z]) <= 0.1
    # Resampled once per episode at most, so the inert slot does not flicker.
    assert min(command.resampling_time_range) >= ball_cfg.episode_length_s


def test_kick_is_flat_only_and_has_no_rough_sibling(ball_cfg):
    # A deliberate gap in the *-Rough family: a ball on 1.5 cm cobbles changes
    # the task (both the kick direction and the roll path go stochastic), so
    # there is no rough variant to register and none may appear.
    assert ball_cfg.scene.terrain.terrain_type == "plane"
    assert ball_cfg.scene.terrain.terrain_generator is None
    import mjlab_microduck.tasks  # noqa: F401  (registration side effect)

    tasks = task_registry.list_tasks()
    assert "Mjlab-BallKick-Microduck" in tasks
    assert not [t for t in tasks if "BallKick" in t and "Rough" in t], tasks
    # The kick is a plain MLP task: no symmetry dict to strip an _env out of, so
    # it runs on the walking runner like the other non-mirrored slots.
    assert task_registry.load_runner_cls("Mjlab-BallKick-Microduck") is VelocityOnPolicyRunner


def test_kick_symmetry_is_off_because_the_skill_is_one_footed(ball_cfg):
    import dataclasses

    # The mirror loss is the roulade's fix for collapsing onto a shoulder. Here
    # it would average a right-foot kick and a left-foot kick into a policy that
    # does neither, so the flag must stay down.
    assert KICK_ENABLE_SYMMETRY is False
    alg = MicroduckBallKickRlCfg.algorithm
    assert type(alg).__name__ == "PpoWithSymmetryCfg", type(alg).__name__
    assert alg.symmetry_cfg is None
    for field in dataclasses.fields(MicroduckVelocityRlCfg.algorithm):
        if field.name == "symmetry_cfg":
            continue
        assert getattr(alg, field.name) == getattr(
            MicroduckVelocityRlCfg.algorithm, field.name), field.name
    assert MicroduckBallKickRlCfg.max_iterations == 10_000
    assert MicroduckBallKickRlCfg.save_interval <= 500
    steps = _curriculum_steps(ball_cfg)
    limit = MicroduckBallKickRlCfg.max_iterations * NUM_STEPS_PER_ENV
    for name, step in steps.items():
        assert step < limit, name
    assert set(steps) == {"action_rate_weight", "push_magnitude",
                          "handover_spawn"}, set(steps)


def test_kick_play_session_drops_the_perturbations():
    play = make_microduck_ball_kick_env_cfg(play=True)
    # Same discipline as the roulade play branch: a curriculum stage-0 that is
    # already active at step 0 would re-arm what the play branch just turned off,
    # because these terms patch the LIVE event cfg.
    assert "push_magnitude" not in play.curriculum, tuple(play.curriculum)
    assert play.events["reset_robot_joints"].params["position_range"] == (0.0, 0.0)
    assert play.events["set_ground_state"].params["sitting_tilt_max"] == 0.0
    # The ball spawn itself is identical: play must show the real geometry.
    assert (play.events["reset_ball"].params["offset"]
            == make_microduck_ball_kick_env_cfg().events["reset_ball"].params["offset"])
    # ... and the hand-over birth is deliberately NOT turned off: play exists to
    # watch "does it kick when it is handed a standing duck", and the curriculum
    # would have patched it back to stage 0 (scale 0). Fixed spread, no schedule.
    assert "handover_spawn" not in play.curriculum, tuple(play.curriculum)
    assert play.events["handover_state"].params["scale_range"] == (0.0, 1.0)
    assert play.events["handover_state"].params["noise_std"] > 0.0


# -- The v2 hand-over recipe: spawn the kick where the deployment leaves it -----


def _anchor_norms() -> list[float]:
    return [math.hypot(*row) for row in HANDOVER_ANCHORS.values()]


def test_kick_ball_rewards_only_pay_inside_the_deployment_window(ball_cfg, infer_viewer):
    """The gesture window is part of the MDP, not just of the runtime.

    Without it "kick whenever you feel like it" is optimal in training and dead
    on deployment, where the slot only owns the pipeline for KICK_WINDOW_S. Three
    copies of that clock exist (training cfg, verification viewer, runtime
    constants) and they may not drift: a longer window in the MDP than on the
    robot trains a kick the robot never gets to finish.
    """
    deployment = _load_deployment_constants()
    for name in ("ball_forward_velocity", "ball_speed_overshoot"):
        params = ball_cfg.rewards[name].params
        assert params["window_s"] == pytest.approx(KICK_WINDOW_S), name
    # Same window for payoff and tax: a tax that outlives the payoff would move
    # the optimum OUT of the window instead of inside it.
    assert (ball_cfg.rewards["ball_forward_velocity"].params["window_s"]
            == ball_cfg.rewards["ball_speed_overshoot"].params["window_s"])
    assert KICK_WINDOW_S == pytest.approx(infer_viewer.KICK_WINDOW_S)
    assert KICK_WINDOW_S == pytest.approx(deployment.KICK_WINDOW_S)
    assert KICK_WINDOW_S < ball_cfg.episode_length_s
    # Opt-in on the mdp side: every other caller of these terms keeps the old,
    # windowless behaviour (the rollout recording scripts read them directly).
    assert _signature(mdp.ball_forward_velocity)["window_s"].default is None
    assert _signature(mdp.ball_speed_overshoot_penalty)["window_s"].default is None


def test_handover_anchors_are_poses_this_print_can_hold(ball_cfg):
    """A hand-over anchor the hardware cannot stand at is a spawn the sim fights.

    The event writes qpos and the batched sim does not re-clamp a direct write
    after the last stage's noise, so HOME + anchor + noise must fit the travel
    (same rule the velstand crouch anchors are held to). The norms are the
    evidence numbers from scripts/probe_ballkick_trigger.py, and so is the gate:
    the v1 checkpoint kicks from the stand and velstand rows and is dead from the
    sitstand one, which is a DIRECTION, not a distance.
    """
    import re

    import mujoco

    from mjlab_microduck.robot.microduck_constants import MICRODUCK_ALLCOLLISIONS_XML

    model = mujoco.MjModel.from_xml_path(str(MICRODUCK_ALLCOLLISIONS_XML))
    home = {}
    for pattern, value in ball_cfg.scene.entities["robot"].init_state.joint_pos.items():
        for name in SERVO_JOINT_ORDER:
            if re.match(pattern, name):
                home.setdefault(name, value)
    assert len(home) == len(SERVO_JOINT_ORDER), home

    # Every row is a full 14-servo offset in the documented servo order.
    for label, row in HANDOVER_ANCHORS.items():
        assert len(row) == len(SERVO_JOINT_ORDER), label

    noise_hi = max(stage[3] for stage in HANDOVER_SPREAD_STAGES)
    scale_hi = max(stage[1] for stage in HANDOVER_SPREAD_STAGES)
    assert noise_hi == pytest.approx(0.05) and scale_hi == pytest.approx(1.40)
    for label, row in HANDOVER_ANCHORS.items():
        for index, delta in enumerate(row):
            name = SERVO_JOINT_ORDER[index]
            lo, hi = model.jnt_range[model.joint(name).id]
            # The pose the idle policy actually stands at must be a pose this
            # print can hold -- otherwise the anchor row is a measurement of the
            # joint limit, not of the hand-over, and the curriculum teaches a
            # birth the solver immediately pushes back.
            assert lo - 1e-9 <= home[name] + delta <= hi + 1e-9, (label, name, delta, (lo, hi))
    # Scale > 1 deliberately overshoots the measured pose, and noise is Gaussian
    # and unbounded, so the wide draws do NOT fit the travel: the event clamps to
    # the soft limits after adding both (asserted in the env-level test below).
    # What must survive the clamp is the hand-over itself, so the joints carrying
    # the biggest offsets stay clear of their limits by a noise width at u = 1.
    for label, row in HANDOVER_ANCHORS.items():
        for index, delta in enumerate(row):
            if abs(delta) < 0.15:
                continue
            name = SERVO_JOINT_ORDER[index]
            lo, hi = model.jnt_range[model.joint(name).id]
            margin = noise_hi if delta < 0 else -noise_hi
            assert lo <= home[name] + delta + margin, (label, name, delta, (lo, hi))
            assert home[name] + delta + margin <= hi, (label, name, delta, (lo, hi))

    norms = sorted(_anchor_norms())
    # MEASURED, 2026-11-19: stand 0.272 / sitstand 0.342 / velstand 0.416 rad.
    # Retuning a weight is fine; moving these numbers means re-measuring, because
    # they come off the deployed ONNX and not off this file.
    assert norms == pytest.approx([0.272, 0.342, 0.416], abs=0.02), norms
    # The whole point of the recipe: at least one hand-over is FARther from HOME
    # than the spread the v1 birth ever produced, and the dead one (sitstand)
    # still has to be represented even though it is not the farthest.
    assert norms[-1] > 3.0 * abs(RESET_JOINT_RANGE[1])
    # No row may be a mirror duplicate: the hand-over does not depend on which
    # foot kicks, so a mirrored copy would just double that pose's weight.
    for i, row_i in enumerate(HANDOVER_ANCHORS.values()):
        for row_j in list(HANDOVER_ANCHORS.values())[i + 1:]:
            assert math.hypot(*[a - b for a, b in zip(row_i, row_j)]) > 0.05


def test_handover_birth_is_an_event_between_the_spawn_and_the_ball(ball_cfg):
    """Order and stage-0 inertness, the two things that make the add-on safe.

    handover_state ADDS to whatever reset_robot_joints wrote, so running it
    earlier would be overwritten and the v1 cold-start floor would disappear;
    running it after reset_ball would place the ball against a pose the foot has
    since moved away from, i.e. a warm birth with no reachable ball -- exactly
    the unsolvable bucket a curriculum is not allowed to spawn.
    """
    order = list(ball_cfg.events)
    assert order.index("reset_robot_joints") < order.index("handover_state"), order
    assert order.index("set_ground_state") < order.index("handover_state"), order
    assert order.index("handover_state") < order.index("reset_ball"), order

    event = ball_cfg.events["handover_state"]
    assert event.func is mdp.set_kick_handover_state
    assert event.mode == "reset"
    assert event.params["anchors"] is HANDOVER_ANCHORS
    # Stage 0 == the v1 birth, so resuming the existing checkpoint changes
    # nothing until HANDOVER_START_ITER and cannot lose the skill it has.
    assert event.params["scale_range"] == (0.0, 0.0)
    assert event.params["velocity_range"] == (0.0, 0.0)
    assert event.params["noise_std"] == 0.0
    # A patched key the live event does not have is a silent no-op merge.
    for stage in _handover_param_stages():
        assert set(stage["params"]) <= set(event.params), stage["params"].keys()
    # The HOME floor survives: this event never replaces the jitter, only adds.
    assert ball_cfg.events["reset_robot_joints"].params["position_range"] == tuple(
        RESET_JOINT_RANGE
    )


def test_handover_curriculum_reaches_the_measured_hand_over_spread(ball_cfg):
    """The schedule must actually cover the deployment pose inside its own budget.

    Two ways this curriculum silently does nothing: stages keyed past
    max_iterations never fire, and a scale_hi that stops at the measured pose
    leaves no margin for a duck that stands differently on hardware. The number
    that decides whether the hand-over is fixed is 1.30 x 0.416 >= 0.55 rad of
    birth spread, not any reward curve.
    """
    term = ball_cfg.curriculum["handover_spawn"]
    assert term.func is mdp.event_param_curriculum
    assert term.params["event_name"] == "handover_state"

    stages = _handover_param_stages()
    assert stages[0]["step"] == 0 and stages[0]["params"]["scale_range"] == (0.0, 0.0)
    # The first real stage is the discovery grace period, not step 0.
    assert stages[1]["step"] == HANDOVER_START_ITER * NUM_STEPS_PER_ENV
    steps = [stage["step"] for stage in stages]
    assert steps == sorted(steps) and len(set(steps)) == len(steps), steps
    limit = MicroduckBallKickRightRlCfg.max_iterations * NUM_STEPS_PER_ENV
    assert max(steps) < limit, (max(steps) // NUM_STEPS_PER_ENV, limit // NUM_STEPS_PER_ENV)
    assert all(step % NUM_STEPS_PER_ENV == 0 for step in steps)

    scales = [stage["params"]["scale_range"] for stage in stages[1:]]
    # Low end pinned at 0 for every stage: the cold birth never leaves the batch,
    # which is the built-in reverse curriculum (and the resume safety net).
    assert all(lo == 0.0 for lo, _ in scales), scales
    highs = [hi for _, hi in scales]
    assert highs == sorted(highs) and highs[0] > 0.0, highs
    assert highs == [stage[1] for stage in HANDOVER_SPREAD_STAGES]
    # Velocity only ever grows, and starts only after the pose spread exists.
    velocities = [stage["params"]["velocity_range"] for stage in stages[1:]]
    assert velocities[0][0] == -velocities[0][1]
    assert [abs(v[0]) for v in velocities] == sorted(abs(v[0]) for v in velocities)
    noises = [stage["params"]["noise_std"] for stage in stages[1:]]
    assert noises == sorted(noises) and noises[0] > 0.0

    # THE target: the worst measured hand-over times the final scale must clear
    # the gate target, and the second stage must already reach into the WARM
    # bucket (u is uniform, so stage 1 only brushes it: its job is to grow the
    # swing from HOME, not to open the hand-over gate yet).
    worst = max(_anchor_norms())
    lightest = min(_anchor_norms())
    assert highs[-1] * worst >= HANDOVER_GATE_TARGET_RAD, highs[-1] * worst
    assert highs[1] * worst >= WARM_BIRTH_MIN_DEV, highs[1] * worst
    assert highs[-1] > 1.0, "scale 1.0 is the measured pose: no margin"
    assert highs[-1] * lightest >= lightest, "the lightest hand-over must be covered"
    assert highs[0] > 0.0 and lightest > 0.0


def test_kick_metrics_report_the_birth_buckets(ball_cfg):
    """Behaviour, split by where the episode was born.

    The aggregate reward cannot see the hand-over bug at all: a mixed batch pays
    for the cold bucket and climbs while the warm bucket stays at zero. These
    four curves are what makes "did the curriculum work" readable, so they are
    part of the contract, not debug output.
    """
    metrics = ball_cfg.metrics
    names = {"kick_rate", "kick_rate_warm", "kick_birth_gate_max", "birth_spread_mean"}
    assert names <= set(metrics), set(metrics) - names
    common = {
        "asset_name": "ball",
        "speed_threshold": KICK_FIRED_SPEED,
        "window_s": KICK_WINDOW_S,
    }
    for name in names:
        assert metrics[name].reduce == "last", name
        for key, value in common.items():
            assert metrics[name].params[key] == value, (name, key)
    assert metrics["kick_rate"].func is mdp.kick_fired_rate
    assert metrics["kick_rate_warm"].func is mdp.kick_fired_rate
    # The only difference between the two rates is the bucket cut.
    assert "min_birth_dev" not in metrics["kick_rate"].params
    assert metrics["kick_rate_warm"].params["min_birth_dev"] == WARM_BIRTH_MIN_DEV
    assert metrics["kick_birth_gate_max"].func is mdp.kick_birth_spread
    assert metrics["kick_birth_gate_max"].params == {
        **common, "stat": "max", "only_fired": True,
    }
    assert metrics["birth_spread_mean"].params == {
        **common, "stat": "mean", "only_fired": False,
    }
    # "Gate" only reads as a gate if the bucket split is honest: the warm cut has
    # to sit ABOVE the cold birth floor (the RESET_JOINT_RANGE jitter, ~0.11 rad
    # measured) and BELOW the lightest hand-over, or every birth is warm.
    assert 0.10 < WARM_BIRTH_MIN_DEV < min(_anchor_norms()), WARM_BIRTH_MIN_DEV
    # A kick is contact, not force: well under the speed the reward caps at.
    assert KICK_FIRED_SPEED < BALL_TARGET_SPEED


def test_both_kicking_feet_are_registered_as_separate_runs():
    """Two feet, two tasks, two log dirs (the reference repo ships two onnx).

    Not one policy asked to do both: the 61D actor has no spare slot to say which
    foot to kick and the mirror loss is off for this task, so the foot choice has
    to live in the cfg. The v1 id stays as an alias of the RIGHT foot -- the
    deployed runtime references it and the existing right-foot run lives in the
    right foot's experiment dir, so `--agent.resume` on the legacy id is the
    warm-start path for the hand-over curriculum.
    """
    import mjlab_microduck.tasks  # noqa: F401  (registration side effect)

    tasks = task_registry.list_tasks()
    for key in ("right", "left", "legacy"):
        assert BALL_KICK_TASK_IDS[key] in tasks, key

    right = task_registry.load_env_cfg(BALL_KICK_TASK_IDS["right"])
    left = task_registry.load_env_cfg(BALL_KICK_TASK_IDS["left"])
    assert right.rewards["support_foot_grounded"].params["sensor_name"] == \
        left.rewards["support_foot_grounded"].params["sensor_name"]
    right_sensor = next(s for s in right.scene.sensors
                        if s.name == "support_foot_ground_contact")
    left_sensor = next(s for s in left.scene.sensors
                       if s.name == "support_foot_ground_contact")
    assert right_sensor.primary.pattern == r"^left_foot_collision$"
    assert left_sensor.primary.pattern == r"^right_foot_collision$"
    assert right.events["reset_ball"].params["offset"][1] < 0.0
    assert (right.events["reset_ball"].params["offset"][1]
            == -left.events["reset_ball"].params["offset"][1])
    # Everything else about the two tasks is identical, including the hand-over.
    # (== and not `is`: the registry deepcopies each cfg at registration.)
    for cfg in (right, left):
        assert cfg.events["handover_state"].params["anchors"] == HANDOVER_ANCHORS
        assert "handover_spawn" in cfg.curriculum

    rl = {key: task_registry.load_rl_cfg(BALL_KICK_TASK_IDS[key]) for key in
          ("right", "left", "legacy")}
    assert rl["right"].experiment_name == "mjlab_microduck_ball_kick_right"
    assert rl["left"].experiment_name == "mjlab_microduck_ball_kick_left"
    assert rl["left"].experiment_name != rl["right"].experiment_name
    # legacy == right, log dir included (that is where the v1 checkpoint lives).
    assert rl["legacy"].experiment_name == rl["right"].experiment_name
    assert rl["left"].run_name == "ball_kick_left"
    for cfg in rl.values():
        assert cfg.max_iterations == 10_000 and cfg.save_interval <= 500
    assert MicroduckBallKickLeftRlCfg.experiment_name == rl["left"].experiment_name
    assert MicroduckBallKickRightRlCfg.experiment_name == rl["right"].experiment_name
    assert task_registry.load_runner_cls(BALL_KICK_TASK_IDS["left"]) is \
        VelocityOnPolicyRunner


@pytest.mark.skipif(
    os.environ.get("MICRODUCK_SKIP_ENV_SHAPE"),
    reason="MICRODUCK_SKIP_ENV_SHAPE=1 skips the env instantiation",
)
def test_handover_event_reproduces_the_measured_hand_over_pose():
    """The anchors are only evidence if the event really writes them.

    scale 1.0 draws must land on one of the HANDOVER_ANCHORS rows ADDED to the
    reset jitter (up to the soft-limit clamp), the birth spread has to be BOOKED
    for the metrics, and the observation must stay the same 61 finite vector --
    the hand-over is a spawn distribution change, not a contract change.
    """
    cfg = make_microduck_ball_kick_env_cfg()
    cfg.scene.num_envs = 8
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        obs, _ = env.reset()
        assert obs["actor"].shape == (8, NUM_ACTOR_OBS)
        asset = env.scene["robot"]
        rows = torch.tensor(list(HANDOVER_ANCHORS.values()), device=env.device)

        env_ids = torch.arange(8, device=env.device)
        # What reset_robot_joints left: the v1 birth floor the event must ADD to.
        home = mdp._servo_default_joint_pos(env, asset)
        floor = mdp._servo_joint_pos(env, asset) - home
        assert 0.05 < floor.norm(dim=1).mean().item() < 0.20, floor.norm(dim=1)

        mdp.set_kick_handover_state(
            env, env_ids, anchors=HANDOVER_ANCHORS, scale_range=(1.0, 1.0),
            noise_std=0.0, velocity_range=(0.0, 0.0),
        )
        delta = mdp._servo_joint_pos(env, asset) - home
        dev = delta.norm(dim=1)
        # Every env now stands at one of the measured hand-over poses.
        assert dev.min() > 0.20, dev
        # The OFFSET the event wrote is an anchor row, not a fresh pose: the
        # tolerance covers the soft-limit clamp when a wide draw pushes a joint
        # past its travel, and the floor above is deliberately excluded here.
        written = delta - floor
        nearest = (written[:, None, :] - rows[None, :, :]).norm(dim=2).min(dim=1).values
        assert nearest.max() < 0.06, (nearest, dev)
        # ... and the metric bookkeeping saw it: that is what `kick_rate_warm`
        # buckets on, so a wrong booking makes the success curve meaningless.
        assert torch.allclose(env._kick_birth_dev[env_ids], dev, atol=1e-5)
        assert (env._kick_fired[env_ids] == 0.0).all()
        spread = mdp.kick_birth_spread(
            env, asset_name="ball", speed_threshold=KICK_FIRED_SPEED,
            window_s=KICK_WINDOW_S, stat="max",
        )
        assert spread.shape == (8,) and spread.max().item() == pytest.approx(dev.max().item(), abs=1e-4)

        obs, *_ = env.step(torch.zeros(8, env.action_space.shape[-1]))
        assert obs["actor"].shape == (8, NUM_ACTOR_OBS)
        assert torch.isfinite(obs["actor"]).all()
    finally:
        env.close()


@pytest.mark.skipif(
    os.environ.get("MICRODUCK_SKIP_ENV_SHAPE"),
    reason="MICRODUCK_SKIP_ENV_SHAPE=1 skips the env instantiation",
)
def test_kick_env_holds_61d_and_the_ball_stays_put_until_kicked():
    """The free-kick guard, measured on the running scene.

    Two failures are invisible to any cfg-level assertion, and both silently
    train the same exploit: a ball that spawns inside the toe gets ejected by
    the solver and pays the kick reward for nothing (the reference recipe hit
    exactly this at 0.08 +- 0.02), and a ball term that leaks into the actor
    would export an onnx the runtime cannot feed. Both are checked here against
    the real compiled model, at zero actions.
    """
    cfg = make_microduck_ball_kick_env_cfg()
    cfg.scene.num_envs = 8
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        obs, _ = env.reset()
        assert obs["actor"].shape == (8, NUM_ACTOR_OBS)
        assert torch.isfinite(obs["actor"]).all()
        # The pad slots are really zeros at runtime, not just in the term cfg.
        assert torch.equal(obs["actor"][..., 51:61], torch.zeros(8, 10))
        # ... and the twist slot really is inert.
        assert obs["actor"][..., 48:51].abs().max() < 0.05

        rel = mdp.ball_pos_in_base(env)
        kick_dir = mdp._ball_kick_dir(env)
        assert rel.shape == (8, 3) and kick_dir.shape == (8, 2)
        assert torch.allclose(kick_dir.norm(dim=1), torch.ones(8), atol=1e-5)
        # No spawn penetration: the ball rear surface never starts behind the
        # toe tip (measured worst case ~2 mm clear on this print).
        assert (rel[:, 0] - BALL_RADIUS >= KICK_TOE_X - 1e-3).all(), rel[:, 0]
        # Lateral: the ball sits on the kicking side, within the placement noise.
        assert (rel[:, 1] < 0.0).all(), rel[:, 1]
        # The bound is widened by the spawn tilt: the ball is placed on the HEADING
        # at reset, while ``ball_pos_in_base`` projects into the tilted body frame,
        # so a 5 deg roll/pitch mixes BALL_OFFSET_X of forward offset into the
        # lateral coordinate (+-8 mm here -- measured 58.5 mm against a nominal
        # 57 mm). Without that term this assertion looks like a placement bug.
        tilt_slack = BALL_OFFSET_X * math.sin(math.radians(5.0))
        assert rel[:, 1].min() >= -(BALL_OFFSET_ABS_Y + BALL_POS_NOISE_XY + tilt_slack) - 1e-3
        # Resting on the floor at exactly its radius.
        assert torch.allclose(env.scene["ball"].data.root_link_pos_w[:, 2],
                              torch.full((8,), BALL_RADIUS), atol=1e-3)

        # Nothing may move the ball without a kick: 1.2 s of zero actions keeps
        # the forward-speed reward at exactly 0. Any non-zero value here means
        # the spawn pays for a kick that never happened.
        action = torch.zeros(8, env.action_space.shape[-1])
        for _ in range(60):
            obs, *_ = env.step(action)
        assert obs["actor"].shape == (8, NUM_ACTOR_OBS)
        assert torch.isfinite(obs["actor"]).all()
        assert mdp.ball_forward_velocity(env, max_speed=99.0).max() == 0.0
        assert mdp.ball_speed_overshoot_penalty(env, target_speed=BALL_TARGET_SPEED).max() == 0.0
        # The support-foot sensor resolves (a pattern matching nothing would
        # silently make the anti-hop reward a constant 0 and free the hop).
        grounded = mdp.single_foot_grounded_reward(env, "support_foot_ground_contact")
        assert grounded.shape == (8,)
        assert set(grounded.tolist()) <= {0.0, 1.0}, grounded
    finally:
        env.close()


# ---------------------------------------------------------------------------
# VelStand -- walking and fall recovery in ONE policy
#
# The sixth trainable slot is not a new gesture: it is the shipping walker asked
# to survive its own failures, so its base cfg IS the velocity cfg and every
# assertion below is about what the recovery layer may and may not touch. Two
# rules from the reference repo's seven runs do all of the work:
#
#   * a POSITIVE reward may be armed by TRUNK TILT only, never by a low trunk --
#     a low-z gate is a bell for sitting, lying and head-tripod leaning, and the
#     runs that used one learned to ring it;
#   * anything that pays for a STATE the duck can hold is farmed eventually, so
#     the two recovery shapings are potential DIFFERENCES (a rise pays, the same
#     fall charges it back, holding pays exactly zero), and the only terms
#     allowed to read a bad state are a PENALTY and a TERMINATION, which can cost
#     an episode but cannot gift one.
#
# The gates are state machines (arm / release / recycle), so they are walked
# through on a pose stub; the spawn geometry is checked on one real env.
# ---------------------------------------------------------------------------

# The recovery layer's own vocabulary, spelled out: the walk stack underneath is
# asserted IDENTICAL below, so this six-term list is the whole diff.
VELSTAND_ADDED_REWARDS = (
    "upright_progress",
    "height_progress",
    "com_upward_velocity",
    "fallen_tax",
    "recovery_success",
    "joint_torque_rate_l2",
)

# Prone and supine at yaw 0: +-90 deg about the body y axis, the two births the
# ramp anneals between (belly first, because the back flip is the harder half).
# Their cos(tilt) is exactly 0, which is what makes them checkable in algebra.
PITCH_90 = torch.tensor([[2.0 ** -0.5, 0.0, 2.0 ** -0.5, 0.0]])
PITCH_M90 = torch.tensor([[2.0 ** -0.5, 0.0, -(2.0 ** -0.5), 0.0]])
QUAT_UPRIGHT = torch.tensor([[1.0, 0.0, 0.0, 0.0]])


def _pitch_quat(deg: float) -> torch.Tensor:
    """wxyz quaternion of a pure body pitch of ``deg`` (positive = nose down)."""
    half = math.radians(deg) * 0.5
    return torch.tensor([[math.cos(half), 0.0, math.sin(half), 0.0]])


def _tilt_deg(quat: torch.Tensor) -> torch.Tensor:
    """Trunk tilt [deg] from wxyz, through the cos(tilt) = R22 the gates read."""
    cos_tilt = 1.0 - 2.0 * (quat[..., 1] ** 2 + quat[..., 2] ** 2)
    return torch.rad2deg(torch.arccos(cos_tilt.clamp(-1.0, 1.0)))


class _StubPoseScene:
    """``env.scene`` for the recovery gates: one robot, one ground per env."""

    def __init__(self, robot, origins):
        self._robot = robot
        self.env_origins = origins
        self.terrain = SimpleNamespace(env_origins=origins)

    def __getitem__(self, _name):
        return self._robot


class _StubPoseEnv:
    """A pose the gates can be walked through, without a sim and without a policy.

    The recovery terms read exactly three things -- trunk quaternion, trunk z
    ABOVE ITS OWN PATCH, and the latches they keep on the env -- so the whole
    arm / crouch / recycle choreography costs three calls instead of a minute of
    simulation, and every step of it is checkable on its own. Nothing here is a
    substitute for the physics: the reachability of these poses is the env smoke
    test's job, this is the bookkeeping.
    """

    def __init__(self, quat: torch.Tensor, z: torch.Tensor, origin_z: float = 0.0):
        n = quat.shape[0]
        self.quat = quat.clone()
        self.pos = torch.zeros(n, 3)
        self.pos[:, 2] = z + origin_z
        origins = torch.zeros(n, 3)
        origins[:, 2] = origin_z
        self.scene = _StubPoseScene(
            SimpleNamespace(data=SimpleNamespace(
                root_link_quat_w=self.quat,
                root_link_pos_w=self.pos,
                root_link_lin_vel_w=torch.zeros(n, 3),
            )),
            origins,
        )
        # Mid-episode by default: ``episode_length_buf <= 1`` is the fresh-reset
        # signal every latch here uses to clear itself.
        self.episode_length_buf = torch.full((n,), 5, dtype=torch.long)
        self.num_envs, self.device, self.step_dt = n, "cpu", POLICY_DT_S

    def set_pose(self, deg: float | None = None, z: float | None = None):
        """Pitch the batch (positive = nose down) and/or raise its trunk z."""
        if deg is not None:
            self.quat.copy_(_pitch_quat(deg))
        if z is not None:
            self.pos[:, 2] = z + self.scene.env_origins[:, 2]


def _stub_qpos_env(num: int, num_joints: int = NUM_JOINTS) -> SimpleNamespace:
    """A qpos/qvel buffer and nothing else, for writes that go straight to the sim.

    The prone birth is a pure state teleport: it reads no model at all, so its
    quaternion algebra is checkable without an env, while whether the pose is
    REACHABLE is the real-env test's job.
    """
    return SimpleNamespace(
        num_envs=num, device="cpu",
        sim=SimpleNamespace(data=SimpleNamespace(
            qpos=torch.zeros(num, 7 + num_joints),
            qvel=torch.ones(num, 6 + num_joints),
        )),
        scene=SimpleNamespace(env_origins=torch.zeros(num, 3)),
    )


def _signature(func) -> dict:
    """Parameter defaults of a ported mdp function, as the contract they carry.

    Several of VelStand's spawn numbers are FUNCTION defaults rather than cfg
    arguments -- the event calls the crouch reset without kwargs -- so the
    defaults are the recipe, and a change to one is a change to the task.
    """
    import inspect

    return dict(inspect.signature(func).parameters)


def _final_reward_weight(cfg, name: str) -> float:
    """The weight a reward term ends the run with (its curriculum stage wins).

    VelStand arms three terms at weight 0 and pays them out of
    ``RECOVERY_ECON_KICKIN_ITER``, so the cfg weight says nothing about whether a
    gate is safe -- the farming rules have to be checked against the FINAL weight.
    """
    for term in cfg.curriculum.values():
        # Match on the weight stages, not just the name: `reward_param_curriculum`
        # also carries `reward_name` (it arms a reward PARAMETER, `param_stages`),
        # and in VelStand it is registered BEFORE the `reward_weight` terms, so a
        # name-only match returns first and dies on KeyError['weight_stages'].
        if term.params.get("reward_name") == name and "weight_stages" in term.params:
            return term.params["weight_stages"][-1]["weight"]
    return cfg.rewards[name].weight


def test_velstand_keeps_the_walk_observation_contract(velstand_cfg, velocity_cfg):
    # This slot exports the onnx the walker uses today, so the network shape, the
    # command layout and the critic terms have to be the walking task's, unchanged:
    # a velstand checkpoint must stay comparable with the flat walker it replaces.
    assert list(velstand_cfg.observations["actor"].terms) == ACTOR_TERMS
    assert list(velstand_cfg.observations["critic"].terms) == \
           list(velocity_cfg.observations["critic"].terms)
    for group in ("actor", "critic"):
        assert "height_scan" not in velstand_cfg.observations[group].terms, group
    # The get-up starts with the body ON the floor, so the walking asset's
    # non-colliding trunk and head are not an option: with robot_walk.xml both
    # fall straight through the ground and the policy trains a recovery that
    # never touches a surface.
    assert velstand_cfg.scene.entities["robot"].spec_fn is \
        MICRODUCK_ALLCOLLISION_ROBOT_CFG.spec_fn
    assert velocity_cfg.scene.entities["robot"].spec_fn is MICRODUCK_ROBOT_CFG.spec_fn
    # Lying across several geoms at once is this package's known contact-overflow
    # regime, and an overflow drops contacts silently instead of failing.
    assert velstand_cfg.sim.nconmax >= SOLVER_NCONMAX
    assert velstand_cfg.sim.njmax >= SOLVER_NJMAX
    assert velstand_cfg.sim.mujoco.iterations >= SOLVER_ITERATIONS
    assert velstand_cfg.sim.mujoco.ls_iterations >= SOLVER_LS_ITERATIONS


def test_velstand_adds_a_recovery_layer_and_touches_nothing_else(
    velstand_cfg, velocity_cfg
):
    walk, vel = velocity_cfg, velstand_cfg
    assert set(vel.rewards) - set(walk.rewards) == set(VELSTAND_ADDED_REWARDS)
    assert set(walk.rewards) - set(vel.rewards) == set()
    # Not one tracking weight moved: the reason this task works at all is that
    # the gait it inherits is already trained, and a re-tuned walk stack would
    # have to re-learn it inside the same run.
    for name in walk.rewards:
        assert vel.rewards[name].weight == walk.rewards[name].weight, name
    changed = {n for n in walk.rewards if vel.rewards[n].func is not walk.rewards[n].func}
    assert changed == {"air_time"}, changed
    # The gait bonus is the one inherited term that gains a gate, because a duck
    # lying on its trunk can still tap its feet through the air-time window (the
    # reference's "lies there shaking a leg" exploit). Same sensor, same window,
    # same weight: while walking, the two functions score identically -- proved
    # on the real scene below.
    air = vel.rewards["air_time"]
    assert air.weight == walk.rewards["air_time"].weight
    assert {k: v for k, v in air.params.items() if k != "gate_tilt_above_deg"} == \
           walk.rewards["air_time"].params
    assert air.params["gate_tilt_above_deg"] == REWARD_GATE_TILT_DEG == FALLEN_TILT_DEG
    # The head-droop bias flows in UNGATED from the walk, where a fallen episode
    # simply ends. Here episodes SURVIVE falls, so it pays a flat tax on being
    # prone on a head position the duck cannot control while lying on it.
    bias = vel.rewards["head_pose_bias"].params
    assert set(bias) - set(walk.rewards["head_pose_bias"].params) == {
        "gate_height_low", "gate_height_high", "gate_tilt_full_deg", "gate_tilt_zero_deg",
    }
    assert bias["gate_tilt_zero_deg"] == REWARD_GATE_TILT_DEG
    assert 0.0 < bias["gate_height_low"] < bias["gate_height_high"]
    # The weight itself is the walking task's, unchanged: velstand only gates it.
    assert _final_reward_weight(vel, "head_pose_bias") == \
        _final_reward_weight(walk, "head_pose_bias")

    assert set(vel.commands) == set(walk.commands)
    assert set(vel.events) - set(walk.events) == {"random_prone_init"}
    # mjlab runs same-mode event terms in cfg order, so being LAST is what puts
    # the prone birth AFTER reset_base / reset_robot_joints: it then only has to
    # overwrite what those two wrote instead of fighting them.
    assert list(vel.events)[-1] == "random_prone_init"
    assert set(vel.terminations) - set(walk.terminations) == {"fallen_too_long", "nan_state"}
    # 20 s, the walking horizon, NOT standup's 8 s: the recovery does not need it
    # (``fallen_too_long`` recycles a stuck env) but the gait does.
    assert vel.episode_length_s == walk.episode_length_s


def test_velstand_never_prices_a_low_trunk(velstand_cfg):
    """The farming rule, on the terms that can pay -- read off the FINAL weights.

    A height gate is not forbidden, it is forbidden WHERE MONEY FLOWS OUT: the one
    inherited term that gained one is ``head_pose_bias``, whose function returns
    ``-mean(|EMA(err)|)`` (see mdp.head_pose_bias_penalty), so a positive weight on
    it is a cost and the gate can only ever narrow a charge. Everything on the
    paying list below is money in, and may only be armed by the tilt bar.
    """
    paying = ("upright_progress", "height_progress", "com_upward_velocity", "air_time",
              "recovery_success")
    for name in paying:
        term = velstand_cfg.rewards[name]
        assert _final_reward_weight(velstand_cfg, name) > 0.0, name
        # Armed by tilt, or by nothing -- never by a low trunk, which is the bell
        # the reference runs rang until they were paid to sit (z ~ 0.058), lie
        # flat, and tripod on the head at ~55 deg.
        assert term.params.get("gate_z_below", 0.0) == 0.0, (name, term.params)
        assert term.params.get("gate_height_low") is None, (name, term.params)
        tilt = term.params.get("gate_tilt_above_deg")
        if tilt is not None:
            assert tilt == REWARD_GATE_TILT_DEG, name
    # The two shapings need no gate because they are differences, and giving them
    # one would delete the only gradient along the recovery path.
    assert set(velstand_cfg.rewards["upright_progress"].params) == {"asset_cfg"}
    assert set(velstand_cfg.rewards["height_progress"].params) == {"asset_cfg", "ceiling"}
    # The gate that DOES exist on the bounty is the tilt bar; the tax it pays for
    # is allowed to read height, because it can only take money away.
    assert velstand_cfg.rewards["recovery_success"].params["fallen_tilt_deg"] == REWARD_GATE_TILT_DEG
    assert "gate_z_below" not in velstand_cfg.rewards["recovery_success"].params
    assert velstand_cfg.rewards["fallen_tax"].params.get("gate_z_below", 0.0) == 0.0
    assert _final_reward_weight(velstand_cfg, "fallen_tax") < 0.0
    # The one cost term that got a height gate is narrowed to upright poses, and
    # its gate fully closes at the fallen bar.
    bias = velstand_cfg.rewards["head_pose_bias"]
    assert bias.func is mdp.head_pose_bias_penalty
    assert bias.params["gate_tilt_zero_deg"] == REWARD_GATE_TILT_DEG
    # com_upward_velocity is the term that used to be a bounce incentive: its
    # height half is switched off explicitly, not by omission.
    assert velstand_cfg.rewards["com_upward_velocity"].params["max_height"] == MAX_RISE_HEIGHT
    assert MAX_RISE_HEIGHT > HEIGHT_PROGRESS_CEILING


def test_velstand_progress_terms_are_differences_not_destinations():
    """Rising pays, falling charges, holding pays zero -- and a reset pays nothing.

    Potential-based shaping is policy-invariant (Ng et al. 1999), which is the
    formal version of "you cannot farm a slope": a round trip must net zero.
    The fresh-episode branch is the other half of the claim, because a prone
    birth is a teleport: without it, every reset would gift the policy the
    upright half of the potential it is about to lose.
    """
    env = _StubPoseEnv(PITCH_90, torch.tensor([PRONE_Z[0]]))
    assert mdp.upright_progress(env).item() == pytest.approx(0.0)  # initialises
    env.set_pose(deg=0.0, z=STAND_Z)
    assert mdp.upright_progress(env).item() == pytest.approx(1.0)  # prone -> up
    assert mdp.upright_progress(env).item() == pytest.approx(0.0)  # holding
    assert mdp.upright_progress(env).item() == pytest.approx(0.0)  # still holding
    env.set_pose(deg=90.0, z=PRONE_Z[0])
    assert mdp.upright_progress(env).item() == pytest.approx(-1.0)  # paid for, charged
    # A held intermediate pose (the head-tripod the state reward bought) is worth
    # exactly as much as standing still: nothing. It costs on the way in and pays
    # nothing while held, which is the difference between a slope and a place.
    env.set_pose(deg=0.0, z=STAND_Z)
    mdp.upright_progress(env)
    env.set_pose(deg=55.0)
    assert mdp.upright_progress(env).item() == pytest.approx(math.cos(math.radians(55.0)) - 1.0)
    assert mdp.upright_progress(env).item() == pytest.approx(0.0)
    # ... and the same pose reached by a RESET is not progress at all.
    env.episode_length_buf.fill_(0)
    env.set_pose(deg=90.0)
    mdp.upright_progress(env)
    env.episode_length_buf.fill_(0)
    env.set_pose(deg=0.0)
    assert mdp.upright_progress(env).item() == pytest.approx(0.0)

    # Height: capped a hair above this print's measured stand, so the last mile
    # keeps paying while hopping above stance height does not.
    env = _StubPoseEnv(PITCH_90, torch.tensor([PRONE_Z[0]]))
    kw = {"ceiling": HEIGHT_PROGRESS_CEILING}
    deltas = [mdp.height_progress(env, **kw).item()]
    assert deltas[0] == pytest.approx(0.0)  # initialises, buys nothing
    env.set_pose(z=STAND_Z)
    deltas.append(mdp.height_progress(env, **kw).item())
    assert deltas[-1] == pytest.approx(STAND_Z - PRONE_Z[0])
    env.set_pose(z=0.30)
    deltas.append(mdp.height_progress(env, **kw).item())
    assert deltas[-1] == pytest.approx(HEIGHT_PROGRESS_CEILING - STAND_Z)
    deltas.append(mdp.height_progress(env, **kw).item())
    assert deltas[-1] == pytest.approx(0.0)  # holding the hop pays nothing more
    env.set_pose(z=STAND_Z)
    deltas.append(mdp.height_progress(env, **kw).item())
    # Coming back down off a hop charges exactly what the hop paid: the ceiling is
    # a plateau, never a bonus, and 4 mm is the whole size of the loophole.
    assert deltas[-1] == pytest.approx(STAND_Z - HEIGHT_PROGRESS_CEILING)
    env.set_pose(z=PRONE_Z[0])
    deltas.append(mdp.height_progress(env, **kw).item())
    assert deltas[-1] == pytest.approx(PRONE_Z[0] - STAND_Z)
    assert sum(deltas) == pytest.approx(0.0)  # the round trip is free, by construction


def test_velstand_fallen_tax_has_hysteresis():
    """A fall ARMS the tax; only a finished stand releases it (reference run-5).

    Without the release half the sub-40 deg crouch -- the exact basin every real
    recovery stalls in -- is a zero-cost rest state, and recoveries learn to park
    there instead of completing the stand. The release is one definition shared
    with the bounty, so the two can never disagree about the same pose.
    """
    kw = {
        "gate_tilt_above_deg": REWARD_GATE_TILT_DEG,
        "release_tilt_below_deg": RECOVERED_UP_TILT_DEG,
        "release_z_above": RECOVERED_UP_Z,
    }
    env = _StubPoseEnv(QUAT_UPRIGHT, torch.tensor([STAND_Z]))
    assert mdp.fallen_state_penalty(env, **kw).item() == 0.0
    env.set_pose(deg=90.0, z=PRONE_Z[0])
    assert mdp.fallen_state_penalty(env, **kw).item() == 1.0  # the fall arms it
    # Back under the 40 deg arming bar and still not up: the crouch is not free.
    env.set_pose(deg=30.0, z=0.08)
    assert mdp.fallen_state_penalty(env, **kw).item() == 1.0
    # Neither half of "up" is enough on its own -- tall but leaning ...
    env.set_pose(deg=30.0, z=RECOVERED_UP_Z + 0.01)
    assert mdp.fallen_state_penalty(env, **kw).item() == 1.0
    # ... and upright but sunk in a deep crouch.
    env.set_pose(deg=10.0, z=RECOVERED_UP_Z - 0.02)
    assert mdp.fallen_state_penalty(env, **kw).item() == 1.0
    env.set_pose(deg=10.0, z=RECOVERED_UP_Z + 0.01)
    assert mdp.fallen_state_penalty(env, **kw).item() == 0.0  # released
    # A released latch stays off through ordinary gait tilt: the tax is armed by
    # a genuine fall only, so a walking policy is never quietly taxed for wobbling
    # (and never pays twice for the same stumble).
    env.set_pose(deg=30.0, z=0.08)
    assert mdp.fallen_state_penalty(env, **kw).item() == 0.0


def test_velstand_bounty_and_tax_agree_on_what_up_means(velstand_cfg):
    tax = velstand_cfg.rewards["fallen_tax"].params
    bounty = velstand_cfg.rewards["recovery_success"].params
    assert bounty["up_tilt_deg"] == tax["release_tilt_below_deg"] == RECOVERED_UP_TILT_DEG
    assert bounty["up_z"] == tax["release_z_above"] == RECOVERED_UP_Z
    assert bounty["fallen_tilt_deg"] == tax["gate_tilt_above_deg"] == REWARD_GATE_TILT_DEG
    assert bounty["min_fallen_s"] == MIN_FALLEN_S
    # The bar sits INSIDE this print's real standing envelope -- a wobbling stand
    # measures 0.084-0.096 m -- which is exactly how the reference's 0.105 bounty
    # starved its own recoveries.
    assert TERM_GATE_Z < RECOVERED_UP_Z < HEIGHT_PROGRESS_CEILING < MAX_RISE_HEIGHT
    # Velstand's births are passive teleports at zero velocity, so 0.5 s rejects
    # them; the standup task needs 1.0 s because its spawn is BORN MOVING and one
    # launch was otherwise sold as several recoveries.
    assert MIN_FALLEN_S < RECOVERY_MIN_FALLEN_S
    assert velstand_cfg.rewards["recovery_success"].params.get("up_hold_s", 0.0) == 0.0
    assert velstand_cfg.rewards["fallen_tax"].params.get("release_hold_s", 0.0) == 0.0


def test_velstand_bounty_requires_a_real_fall_first():
    """One bounty per fall, and none for a birth that never went down.

    The dense gated terms price the recovery PATH; this prices its END, whose
    discounted value a gamma = 0.99 critic cannot see across a 3-4 s recovery.
    The fallen-history requirement is what keeps it from being paid for the
    shallowest crouch spawn, which already satisfies the "up" test.
    """
    kw = {
        "fallen_tilt_deg": REWARD_GATE_TILT_DEG,
        "min_fallen_s": MIN_FALLEN_S,
        "up_tilt_deg": RECOVERED_UP_TILT_DEG,
        "up_z": RECOVERED_UP_Z,
    }
    env = _StubPoseEnv(PITCH_90, torch.tensor([PRONE_Z[0]]))
    for _ in range(int(MIN_FALLEN_S / POLICY_DT_S) + 5):
        assert mdp.recovery_success(env, **kw).item() == 0.0  # down: nothing to pay
    env.set_pose(deg=10.0, z=RECOVERED_UP_Z + 0.01)
    assert mdp.recovery_success(env, **kw).item() == 1.0
    assert mdp.recovery_success(env, **kw).item() == 0.0  # standing does not re-arm
    assert mdp.recovery_success(env, **kw).item() == 0.0
    # Falling again and getting up pays once more -- the whole loop, not a
    # one-episode windfall.
    env.set_pose(deg=90.0, z=PRONE_Z[0])
    for _ in range(int(MIN_FALLEN_S / POLICY_DT_S) + 5):
        assert mdp.recovery_success(env, **kw).item() == 0.0
    env.set_pose(deg=10.0, z=RECOVERED_UP_Z + 0.01)
    assert mdp.recovery_success(env, **kw).item() == 1.0
    # A crouch birth that satisfies "up" from frame one has no fallen history, so
    # the reverse curriculum cannot be cashed in as a recovery.
    birth = _StubPoseEnv(_pitch_quat(30.0), torch.tensor([0.106]))
    for _ in range(10):
        assert mdp.recovery_success(birth, **kw).item() == 0.0


def test_velstand_recycles_a_failed_recovery_after_one_attempt(velstand_cfg):
    """``fallen_too_long`` is the backstop that keeps the batch mostly walking.

    Once the fall termination is switched off, a stuck env would otherwise farm
    the recovery terms for the whole 20 s episode: the reference audit of its own
    abandoned design measured only ~25 % clean walking experience, and this term
    is the fix. Being fallen is a CONTINUOUS condition -- standing cancels the
    clock rather than pausing it.
    """
    kw = {
        "gate_z_below": TERM_GATE_Z,
        "gate_tilt_above_deg": TERM_GATE_TILT_DEG,
        "max_duration_s": FALLEN_TIMEOUT_S,
    }
    steps = int(FALLEN_TIMEOUT_S / POLICY_DT_S)
    env = _StubPoseEnv(PITCH_90, torch.tensor([PRONE_Z[0]]))
    for _ in range(steps - 20):
        assert not mdp.fallen_too_long(env, **kw).item()
    for _ in range(40):
        if mdp.fallen_too_long(env, **kw).item():
            break
    else:
        pytest.fail("the recycle window never closed a continuously fallen env")
    env.set_pose(deg=0.0, z=STAND_Z)
    for _ in range(3):
        assert not mdp.fallen_too_long(env, **kw).item()
    assert env._fallen_timer_s.item() == pytest.approx(0.0, abs=1e-6)
    # The window is the one the deployment harness and the standup task give a
    # get-up attempt, so a velstand policy is never asked to be braver at runtime
    # than it was trained to be.
    assert FALLEN_TIMEOUT_S == STANDUP_EPISODE_LENGTH_S
    assert FALLEN_TIMEOUT_S < velstand_cfg.episode_length_s


def test_velstand_phases_happen_in_the_order_seven_runs_paid_for(velstand_cfg, velocity_cfg):
    vel = velstand_cfg
    limit = MicroduckVelStandRlCfg.max_iterations * NUM_STEPS_PER_ENV
    for name, step in _curriculum_steps(vel).items():
        assert step < limit, (name, step)

    fell_off = vel.curriculum["fell_over_disable"].params["param_stages"][1]["step"]
    crouch_on, econ, prone_on = (
        PRONE_RAMP_STAGES[1]["step"],
        vel.curriculum["fallen_tax_weight"].params["weight_stages"][1]["step"],
        PRONE_RAMP_STAGES[2]["step"],
    )
    CROUCH_ON_ITER, PRONE_ON_ITER = 800, 1500  # the reference run-7 schedule
    assert fell_off == FELL_OVER_DISABLE_ITER * NUM_STEPS_PER_ENV
    assert crouch_on == CROUCH_ON_ITER * NUM_STEPS_PER_ENV
    assert prone_on == PRONE_ON_ITER * NUM_STEPS_PER_ENV
    assert econ == RECOVERY_ECON_KICKIN_ITER * NUM_STEPS_PER_ENV
    # Getting up stops ending the episode (500) < the crouch slice appears (800) <
    # the economics switch on (1200) < prone opens (1500). The economics sit
    # between the two on purpose: run-6 turned everything on 400 iterations early,
    # spent the PPO capacity on the easy crouch slice and lost prone recovery.
    assert fell_off < crouch_on < econ < prone_on
    # 0-800 is the tax-FREE exploration window, where only the dense progress
    # terms speak and getting up costs nothing.
    assert vel.curriculum["fallen_tax_weight"].params["weight_stages"][0]["weight"] == 0.0
    for name in ("fallen_tax_weight", "recovery_success_weight", "com_upward_weight"):
        assert vel.curriculum[name].func is mdp.reward_weight, name
        assert vel.curriculum[name].params["weight_stages"][1]["step"] == econ, name
        assert vel.curriculum[name].params["weight_stages"][0]["weight"] == 0.0, name
    # The tax, the bounty it pays for and the upward-motion term switch on
    # TOGETHER: a tax without its bounty teaches "avoid tilt at all costs" (run-3
    # froze the batch in a crouch), a bounty without the tax pays for toppling.
    assert _final_reward_weight(vel, "fallen_tax") == FALLEN_TAX_WEIGHT < 0.0
    assert _final_reward_weight(vel, "recovery_success") == RECOVERY_BOUNTY_WEIGHT > 0.0
    assert _final_reward_weight(vel, "com_upward_velocity") == COM_UPWARD_WEIGHT > 0.0
    # The bounty is the reference's +10, NOT this package's standup +30: here it
    # is one voice inside a live walking stack, and a loud payout for toppling is
    # an invitation to fall on purpose.
    assert RECOVERY_BOUNTY_WEIGHT < 30.0
    # The torque-rate term is the one polish term safe to run from step 0 -- it
    # penalises torque CHANGE, so it smooths sim2real without blocking the flip.
    assert vel.rewards["joint_torque_rate_l2"].weight == TORQUE_RATE_WEIGHT < 0.0
    assert UPRIGHT_PROGRESS_WEIGHT < HEIGHT_PROGRESS_WEIGHT  # the slope, not the bid
    # The walking recipe's own ramps survive untouched: this task must keep
    # learning to walk while it learns to get up.
    added = set(vel.curriculum) - set(velocity_cfg.curriculum)
    assert added == {
        "fell_over_disable", "prone_init_prob",
        "fallen_tax_weight", "recovery_success_weight", "com_upward_weight",
    }, added
    assert set(velocity_cfg.curriculum) - set(vel.curriculum) == set()
    for name in velocity_cfg.curriculum:
        assert vel.curriculum[name].func is velocity_cfg.curriculum[name].func, name
        ours, theirs = vel.curriculum[name].params, velocity_cfg.curriculum[name].params
        assert set(ours) == set(theirs), name
        for key, value in ours.items():
            if key == "stages":
                # The stage payloads are locally-defined lambdas, unique per cfg
                # build, so only their schedule is comparable here -- and the
                # schedule is the part a derived task could silently move.
                assert [s["step"] for s in value] == [s["step"] for s in theirs[key]], name
            elif not callable(value):
                assert value == theirs[key], (name, key)


def test_velstand_prone_ramp_keeps_the_walk_majority(velstand_cfg):
    prone = [s["params"]["prone_prob"] for s in PRONE_RAMP_STAGES]
    face_down = [s["params"]["face_down_prob"] for s in PRONE_RAMP_STAGES]
    crouch = [s["params"]["crouch_prob"] for s in PRONE_RAMP_STAGES]
    assert PRONE_RAMP_STAGES[0]["params"] == {
        "prone_prob": 0.0, "face_down_prob": 1.0, "crouch_prob": 0.0,
    }
    assert prone == sorted(prone) and crouch == sorted(crouch)
    # Belly-first, annealed towards a 50/50 split: the on-the-back flip is the
    # harder half, and the reference needed the easy birth to bootstrap at all.
    assert face_down == sorted(face_down, reverse=True)
    assert (face_down[0], face_down[-1]) == (1.0, 0.5)
    # 45 % prone + 15 % crouch is the ceiling. The abandoned reference design ran
    # 2/3 prone and starved the gait down to ~25 % of its experience; the walk is
    # still this policy's primary objective, so its share is bounded from below.
    assert max(p + c for p, c in zip(prone, crouch)) == pytest.approx(0.60)
    assert (prone[-1], crouch[-1]) == pytest.approx((0.45, 0.15))

    ev = velstand_cfg.events["random_prone_init"]
    assert ev.func is mdp.maybe_set_random_prone_orientation
    # Appended LAST, so it runs after reset_base / reset_robot_joints and only
    # has to overwrite what those two wrote (mjlab runs a mode in cfg order).
    assert ev.mode == "reset" and list(velstand_cfg.events)[-1] == "random_prone_init"
    assert ev.params["prone_prob"] == 0.0 and ev.params["crouch_prob"] == 0.0
    assert (ev.params["prone_z_min"], ev.params["prone_z_max"]) == PRONE_Z
    # The band is passed, not inherited: this print's prone trunk rests at 5-6.5
    # cm, while the ported function's defaults are a 20-25 cm free fall that
    # opened every prone episode with an uncontrolled impact.
    birth = {k: v.default for k, v in _signature(mdp.maybe_set_random_prone_orientation).items()
             if k in ("prone_z_min", "prone_z_max")}
    assert tuple(sorted(birth.values())) == (0.20, 0.25), birth
    # A prone birth is fallen on BOTH halves of the backstop's gate, not only on
    # tilt: the band sits below the termination's own height bar.
    assert PRONE_Z[1] < TERM_GATE_Z

    cur = velstand_cfg.curriculum["prone_init_prob"]
    assert cur.func is mdp.event_param_curriculum
    assert cur.params["event_name"] == "random_prone_init"
    assert cur.params["param_stages"] == PRONE_RAMP_STAGES


def test_velstand_prone_quats_are_the_two_toppled_halves():
    """The prone birth, as algebra: exactly 90 deg, wiped velocity, joints kept.

    Yaw is re-randomised on every birth, so the nose direction cannot tell the
    belly fall from the back fall. The discriminator is instead q_w * q_y, which
    is +a^2 for face-down and -a^2 for face-up with a = sqrt(2)/2 * cos(yaw/2):
    random yaw only changes a, never its sign.
    """
    num, ids = 64, torch.arange(64)
    env = _stub_qpos_env(num)
    env.sim.data.qpos[:, 7:] = torch.linspace(-1.0, 1.0, num).unsqueeze(1).expand(-1, NUM_JOINTS)
    homes = env.sim.data.qpos[:, 7:].clone()

    mdp.set_random_prone_orientation(env, ids, face_down_prob=1.0)
    quat = env.sim.data.qpos[:, 3:7]
    assert torch.allclose(quat.norm(dim=1), torch.ones(num), atol=1e-6)
    assert torch.allclose(_tilt_deg(quat), torch.full((num,), 90.0), atol=1e-3)
    assert (quat[:, 0] * quat[:, 2] >= 0.0).all()  # face-down branch
    assert (env.sim.data.qpos[:, 7:] == homes).all()  # ORIENTATION-ONLY by design
    assert (env.sim.data.qvel[:, :6] == 0.0).all()  # a teleport inherits no motion

    mdp.set_random_prone_orientation(env, ids, face_down_prob=0.0)
    quat = env.sim.data.qpos[:, 3:7]
    assert torch.allclose(_tilt_deg(quat), torch.full((num,), 90.0), atol=1e-3)
    assert (quat[:, 0] * quat[:, 2] <= 0.0).all()  # face-up branch
    # Both are the same 90 deg pitch seen from the other side, which is why the
    # two share one gate value: cos(tilt) = R22 = 1 - 2(qx^2 + qy^2) is 0 either
    # way, and the fallen bar the rewards arm on is tilt, not "which side down".
    mdp.set_random_prone_orientation(env, ids, face_down_prob=0.5)
    assert torch.allclose(_tilt_deg(env.sim.data.qpos[:, 3:7]),
                          torch.full((num,), 90.0), atol=1e-3)
    # An empty selection must not touch the batch (mjlab hands per-mode env_ids
    # that can be empty, and the reference's version crashed on exactly this).
    before = env.sim.data.qpos.clone()
    mdp.set_random_prone_orientation(env, torch.zeros(0, dtype=torch.long), face_down_prob=1.0)
    assert torch.equal(env.sim.data.qpos, before)


def test_velstand_disables_the_fall_termination_by_arithmetic(velstand_cfg, velocity_cfg):
    """Phase 1 -> 2 is a PARAMETER change, and it is done by making the test never-true.

    The reference switches ``bad_orientation``'s ``limit_angle``; this package's
    walk recipe terminates on the terrain-relative height test instead, so the
    same switch stages ``minimum_height``. Semantics differ by a hair -- a Phase-1
    episode ends on a low trunk rather than on 70 deg of tilt -- which is the
    behaviour the shipped walker already trains against, so the Phase-1 data
    stays comparable with the walking task's.
    """
    term = velstand_cfg.terminations["fell_over"]
    assert _term_func(term) == "root_height_below_terrain_minimum"
    assert term.params == velocity_cfg.terminations["fell_over"].params  # Phase 1 unchanged
    stages = velstand_cfg.curriculum["fell_over_disable"].params["param_stages"]
    assert stages[0]["params"]["minimum_height"] == pytest.approx(term.params["minimum_height"])
    assert stages[1]["params"]["minimum_height"] == pytest.approx(-1.0)
    # -1 m is arithmetically never true (the trunk never gets a metre below its
    # own patch). Keeping the term rather than deleting it keeps the logged
    # fell_over curve, which is how a run is judged on fallen experience.
    assert velstand_cfg.curriculum["fell_over_disable"].func is mdp.termination_param_curriculum
    assert velstand_cfg.curriculum["fell_over_disable"].params["term_name"] == "fell_over"

    # The helper exists because TerminationManager deep-copies the cfg dict:
    # editing env.cfg.terminations is a SILENT no-op, so the live term must be
    # patched by index. Checked on a stand-in manager with the real helper.
    live = SimpleNamespace(params={"minimum_height": term.params["minimum_height"]})
    manager = SimpleNamespace(_term_names=["time_out", "fell_over"], _term_cfgs=[live, live])
    env = SimpleNamespace(termination_manager=manager, common_step_counter=0)
    assert mdp.termination_param_curriculum(env, None, "fell_over", stages).item() == \
        pytest.approx(term.params["minimum_height"])
    assert live.params["minimum_height"] == pytest.approx(term.params["minimum_height"])
    env.common_step_counter = stages[1]["step"]
    assert mdp.termination_param_curriculum(env, None, "fell_over", stages).item() == -1.0
    assert live.params["minimum_height"] == -1.0
    # A deleted term (play mode) is a no-op rather than a crash.
    assert mdp.termination_param_curriculum(env, None, "no_such_term", stages).item() == 0.0


def test_velstand_backstop_and_nan_guard(velstand_cfg, standup_cfg):
    back = velstand_cfg.terminations["fallen_too_long"]
    assert back.func is mdp.fallen_too_long and back.time_out is False
    params = back.params
    assert params["asset_cfg"].name == "robot"
    assert params["asset_cfg"].body_names == ("trunk_base",)
    assert params["gate_z_below"] == TERM_GATE_Z
    assert params["gate_tilt_above_deg"] == TERM_GATE_TILT_DEG == FALLEN_TILT_DEG
    assert params["max_duration_s"] == FALLEN_TIMEOUT_S
    # Only a TERMINATION may read trunk height as well as tilt: it can cost an
    # episode but never gift one. 0.08 and NOT the walk recipe's 0.10, because a
    # normally wobbling stand dips to 0.084-0.096 -- a 0.10 floor inside the
    # fallen definition would read every crouch-walking explorer as "always
    # fallen" and recycle the batch. It stays above this print's sitting height:
    # a sitter IS recycled, because nothing pays it (see the tilt-only rule).
    assert SITTING_Z[1] < TERM_GATE_Z < 0.084
    # Lying across several geoms at once with the all-collision asset is this
    # package's known NaN regime; the guard is the floor tasks' own, verbatim.
    nan = velstand_cfg.terminations["nan_state"]
    assert nan.func is mdp.robot_state_is_nan
    assert nan.params == standup_cfg.terminations["nan_state"].params


def test_velstand_crouch_anchors_are_inside_the_printed_travel(velstand_cfg):
    """The reverse-curriculum birth has to be a pose this print can hold.

    The spawn writes qpos directly and the batched sim does not re-clamp a direct
    write, so an anchor outside the travel resolves a limit violation on frame
    one -- and a birth the solver has to escape from is not a mid-recovery
    crouch, it is a random impulse.
    """
    import re

    import mujoco

    from mjlab_microduck.robot.microduck_constants import MICRODUCK_ALLCOLLISIONS_XML

    defaults = {k: v.default for k, v in _signature(mdp.set_random_crouch_state).items()}
    assert (defaults["depth_min"], defaults["depth_max"]) == (0.35, 1.0)
    assert defaults["pitch_max_deg"] == 55.0
    noise = defaults["joint_noise"]
    assert noise == pytest.approx(0.12)
    # The shallowest seeded crouch starts exactly at the height-shaping ceiling,
    # so the reverse curriculum cannot hand the policy a pose it is then paid to
    # rise INTO, and the deepest sits a hair above a lying trunk but below a
    # proper sit -- the basin real recoveries actually stall in.
    assert defaults["z_stand"] == pytest.approx(HEIGHT_PROGRESS_CEILING)
    assert PRONE_Z[0] < defaults["z_deep"] < SITTING_Z[1]

    # HOME angles, resolved out of the entity's own init_state patterns.
    home = {}
    for pattern, value in velstand_cfg.scene.entities["robot"].init_state.joint_pos.items():
        for name in SERVO_JOINT_ORDER:
            if re.match(pattern, name):
                home.setdefault(name, value)
    model = mujoco.MjModel.from_xml_path(str(MICRODUCK_ALLCOLLISIONS_XML))
    for name, anchor in mdp._CROUCH_ANCHOR_BY_NAME.items():
        lo, hi = model.jnt_range[model.joint(name).id]
        assert lo - 1e-9 <= anchor <= hi + 1e-9, (name, anchor)
        for value in (anchor, home[name]):
            # The spawn lerps HOME -> anchor and THEN adds +-noise on the servo
            # joints, so both ends plus the full noise must fit inside the travel.
            assert lo <= value - noise and value + noise <= hi, (name, value)
    # One-sided anchors would write a shoulder roll into every crouch birth, the
    # same failure the roulade tuck test guards against.
    for name, anchor in mdp._CROUCH_ANCHOR_BY_NAME.items():
        if name.startswith("left_"):
            assert mdp._CROUCH_ANCHOR_BY_NAME["right_" + name[5:]] == pytest.approx(-anchor), name
    # The anchor table is the standup task's fallen tuck by another name: one
    # basin, two tasks, and the two must not drift apart.
    assert len(mdp._CROUCH_ANCHOR_BY_NAME) == 6
    assert max(abs(a) for a in mdp._CROUCH_ANCHOR_BY_NAME.values()) + noise < 1.5708


def test_velstand_registered_next_to_the_walk_it_replaces():
    import mjlab_microduck.tasks  # noqa: F401  (registration side effect)

    tasks = task_registry.list_tasks()
    for task_id in ("Mjlab-VelStand-Microduck", "Mjlab-VelStand-Rough-Microduck"):
        assert task_id in tasks, task_id
    # The walking runner: no symmetry dict to strip an _env out of, so nothing
    # specialises the checkpoint format and the exported onnx drops straight into
    # the slot the flat walker uses today.
    assert task_registry.load_runner_cls("Mjlab-VelStand-Microduck") is VelocityOnPolicyRunner
    assert task_registry.load_env_cfg(
        "Mjlab-VelStand-Microduck").scene.terrain.terrain_type == "plane"
    assert task_registry.load_env_cfg(
        "Mjlab-VelStand-Rough-Microduck").scene.terrain.terrain_type == "generator"

    rl = task_registry.load_rl_cfg("Mjlab-VelStand-Microduck")
    assert rl.experiment_name == MicroduckVelStandRlCfg.experiment_name == "mjlab_microduck_velstand"
    assert rl.run_name == "velstand"
    assert rl.save_interval == MicroduckVelocityRlCfg.save_interval
    # A velocity run, not a standup run: the same 15 000 iterations and the same
    # gamma 0.99 over the walking task's 20 s horizon, because the primary
    # objective is still the walk and a recovery-only budget would never finish
    # the prone ramp.
    assert rl.max_iterations == MicroduckVelocityRlCfg.max_iterations
    assert rl.algorithm.gamma == MicroduckVelocityRlCfg.algorithm.gamma == 0.99
    assert rl.max_iterations != MicroduckStandUpRlCfg.max_iterations
    assert rl.algorithm.gamma != MicroduckStandUpRlCfg.algorithm.gamma
    assert MicroduckVelStandRoughRlCfg.experiment_name == "mjlab_microduck_velstand_rough"
    # Its own log directory, so a rough run can never overwrite the flat one's
    # checkpoints -- and neither can collide with the walker's.
    assert len({MicroduckVelStandRlCfg.experiment_name, MicroduckVelStandRoughRlCfg.experiment_name,
                MicroduckVelocityRlCfg.experiment_name}) == 3


def test_velstand_play_session_has_no_recovery_lottery():
    """Play inspects the policy as deployed: it may fall, nothing may farm it.

    The fell_over term is DELETED rather than left with its Phase-1 parameter:
    no curriculum runs in play mode, so a stage-2 value would never be applied
    and every stumble would still end the episode being inspected.
    """
    play = make_microduck_velstand_env_cfg(play=True)
    assert "fell_over" not in play.terminations, tuple(play.terminations)
    assert "fallen_too_long" not in play.terminations, tuple(play.terminations)
    assert play.curriculum == {}
    birth = play.events["random_prone_init"].params
    assert birth["prone_prob"] == 0.0 and birth["crouch_prob"] == 0.0
    # The economics stay switched on, at the run's FINAL weights: a hand-placed
    # duck must be able to earn its get-up and must not be recycled for wobbling.
    assert play.rewards["recovery_success"].weight == RECOVERY_BOUNTY_WEIGHT
    assert play.rewards["fallen_tax"].weight == FALLEN_TAX_WEIGHT
    assert play.rewards["com_upward_velocity"].weight == COM_UPWARD_WEIGHT
    assert list(play.observations["actor"].terms) == ACTOR_TERMS
    # ... and the training entry keeps its lottery. Both cfgs are built from
    # scratch, so a play branch that mutated a module-level table would leave the
    # registered training task without its prone ramp -- silently.
    train = task_registry.load_env_cfg("Mjlab-VelStand-Microduck")
    assert "prone_init_prob" in train.curriculum and "fell_over" in train.terminations
    assert "fallen_too_long" in train.terminations
    assert train.curriculum["prone_init_prob"].params["param_stages"] == PRONE_RAMP_STAGES
    # Rough play samples the small fixed grid instead of the training ladder, so
    # an operator can drive onto the hard patches on purpose.
    play_rough = make_microduck_velstand_env_cfg(play=True, rough=True)
    assert play_rough.scene.terrain.terrain_generator.num_rows == ROUGH_PLAY_GRID
    assert play_rough.scene.terrain.terrain_generator.curriculum is False


@pytest.mark.skipif(
    os.environ.get("MICRODUCK_SKIP_ENV_SHAPE"),
    reason="MICRODUCK_SKIP_ENV_SHAPE=1 skips the env instantiation",
)
def test_velstand_spawns_and_gates_on_the_running_scene():
    """The recovery layer checked against physics, not against cfgs.

    Three things no config assertion can prove: the 61D buffer still comes out of
    an env whose robot is LYING ON ITS TRUNK; the gait bonus really is
    bit-identical to the walking task's while upright and really silent once
    fallen; and both births land above THEIR OWN GROUND inside the print's joint
    travel, which is what makes the rough variant more than a flat policy on a
    bumpy plane.
    """
    from mjlab.tasks.velocity.mdp import feet_air_time as template_air_time

    cfg = make_microduck_velstand_env_cfg()
    cfg.scene.num_envs = 8
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        obs, _ = env.reset()
        assert obs["actor"].shape == (8, NUM_ACTOR_OBS)
        assert torch.isfinite(obs["actor"]).all()
        robot = env.scene["robot"]
        ids = torch.arange(8, device=env.device)

        # The ramp and the birth both act on the LIVE managers: the event is the
        # last "reset" term (so it overwrites reset_base / reset_robot_joints
        # rather than fighting them), and its stage 0 is what a training reset
        # actually sees.
        assert env.event_manager.active_terms["reset"][-1] == "random_prone_init"
        assert env.event_manager.get_term_cfg("random_prone_init").params["prone_prob"] == 0.0

        # -- the gait bonus: transparent while upright, silent once fallen -----
        air = cfg.rewards["air_time"]
        ungated = template_air_time(
            env, **{k: v for k, v in air.params.items() if k != "gate_tilt_above_deg"})
        gated = mdp.feet_air_time_upright(env, **air.params)
        fallen = mdp._fallen_mask(env, robot, 0.0, REWARD_GATE_TILT_DEG).bool()
        assert torch.equal(gated[~fallen], ungated[~fallen])
        assert bool((gated[fallen] == 0.0).all())

        # -- prone birth: exactly 90 deg, on its own patch, joints kept -------
        joints_before = env.sim.data.qpos[:, 7:].clone()
        mdp.maybe_set_random_prone_orientation(
            env, ids, prone_prob=1.0, face_down_prob=1.0,
            prone_z_min=PRONE_Z[0], prone_z_max=PRONE_Z[1])
        env.sim.forward()
        quat = robot.data.root_link_quat_w
        tilt = _tilt_deg(quat)
        assert torch.allclose(tilt, torch.full((8,), 90.0), atol=0.5), tilt
        rel = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
        assert rel.min() >= PRONE_Z[0] - 1e-3 and rel.max() <= PRONE_Z[1] + 1e-3, rel
        assert (quat[:, 0] * quat[:, 2] >= 0.0).all()  # the belly branch
        assert env.sim.data.qvel[:, :6].abs().max() < 1e-6  # a teleport, not a launch
        # ORIENTATION-ONLY by design: the walker already knows these legs, so the
        # birth must not hand it a tuck it was never trained with.
        assert torch.equal(env.sim.data.qpos[:, 7:], joints_before)
        # ... and the exploit the gate exists for is really gone: lying on the
        # floor, the feet may still wave through the air-time window, but the
        # term must pay nothing.
        assert bool((template_air_time(
            env, **{k: v for k, v in air.params.items() if k != "gate_tilt_above_deg"})
            >= 0).all())
        assert (mdp.feet_air_time_upright(env, **air.params) == 0.0).all()

        # -- crouch birth: mid-recovery, inside the print's travel -------------
        mdp.maybe_set_random_prone_orientation(env, ids, prone_prob=0.0, crouch_prob=1.0)
        env.sim.forward()
        limits = robot.data.joint_pos_limits
        outside = (robot.data.joint_pos < limits[..., 0] - 1e-6) \
            | (robot.data.joint_pos > limits[..., 1] + 1e-6)
        assert not bool(outside.any()), robot.data.joint_pos[outside]
        assert (_tilt_deg(robot.data.root_link_quat_w) < 80.0).all()  # not a topple
        rel = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
        assert rel.min() >= 0.06 - 1e-6 and rel.max() <= 0.115 + 0.01 + 1e-6, rel
        knee = SERVO_JOINT_ORDER.index("left_knee")
        assert robot.data.joint_pos[:, knee].abs().min() > 0.3, robot.data.joint_pos[:, knee]

        # -- one draw partitions the batch: prone 0.5 + crouch 0.5 leaves no env
        # in two slices and none in neither, which is what bounds the walking
        # share from below (the reference's 2/3-prone mix starved the gait).
        # A fresh reset first: the prone branch is ORIENTATION-ONLY, so an env it
        # picks keeps whatever joints the previous draw left behind -- the
        # partition is only readable from a batch that starts at HOME.
        env.reset()
        env.sim.forward()
        assert (robot.data.joint_pos - robot.data.default_joint_pos).abs().max() == 0.0
        mdp.maybe_set_random_prone_orientation(
            env, ids, prone_prob=0.5, crouch_prob=0.5, face_down_prob=1.0,
            prone_z_min=PRONE_Z[0], prone_z_max=PRONE_Z[1])
        env.sim.forward()
        prone_mask = (_tilt_deg(robot.data.root_link_quat_w) - 90.0).abs() < 1.0
        folded = robot.data.joint_pos[:, knee].abs() > 0.3
        at_home = (robot.data.joint_pos[:, knee]
                   - robot.data.default_joint_pos[:, knee]).abs() < 1e-3
        assert bool((folded | at_home).all())
        assert not bool((folded & at_home).any())
        assert bool((folded == ~prone_mask).all())
        rel = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
        assert bool((rel[prone_mask] <= PRONE_Z[1] + 1e-3).all())

        # -- both writes ride with the patch: lift every origin by 15 cm, which
        # is the worst rough column, and no birth may be buried in the ground it
        # is supposed to push off (an absolute-z write is what used to fling the
        # duck across the patch on frame one).
        env.scene.env_origins[:, 2] += 0.15
        if env.scene.terrain.env_origins is not env.scene.env_origins:
            env.scene.terrain.env_origins[:, 2] += 0.15
        mdp.maybe_set_random_prone_orientation(
            env, ids, prone_prob=0.5, crouch_prob=0.5, face_down_prob=1.0,
            prone_z_min=PRONE_Z[0], prone_z_max=PRONE_Z[1])
        rel = env.sim.data.qpos[:, 2] - env.scene.env_origins[:, 2]
        # Every birth still clears its own ground: the prone band bottoms out at
        # PRONE_Z[0] (0.05), the crouch never goes below z_deep, and neither may
        # be dragged down by the 15 cm the patch now sits on.
        assert rel.min() >= PRONE_Z[0] - 1e-3, rel
        assert bool((env.sim.data.qpos[:, 2] > 0.15).all())
        env.scene.env_origins[:, 2] -= 0.15
        if env.scene.terrain.env_origins is not env.scene.env_origins:
            env.scene.terrain.env_origins[:, 2] -= 0.15

        # -- Phase 2 on the LIVE manager, then the recycle clock ----------------
        # A fall must stop ending the episode for the timer to mean anything, and
        # the switch only has an effect if it patches the manager's own copy.
        stages = cfg.curriculum["fell_over_disable"].params["param_stages"]
        env.common_step_counter = stages[1]["step"]
        assert mdp.termination_param_curriculum(env, None, "fell_over", stages).item() == -1.0
        live_idx = env.termination_manager._term_names.index("fell_over")
        assert env.termination_manager._term_cfgs[live_idx].params["minimum_height"] == -1.0

        env.reset()
        env.sim.forward()
        mdp.maybe_set_random_prone_orientation(
            env, ids[:4], prone_prob=1.0, face_down_prob=1.0,
            prone_z_min=PRONE_Z[0], prone_z_max=PRONE_Z[1])
        timer_kw = dict(gate_z_below=TERM_GATE_Z, gate_tilt_above_deg=TERM_GATE_TILT_DEG,
                        max_duration_s=FALLEN_TIMEOUT_S)
        action = torch.zeros(8, env.action_space.shape[-1])
        for _ in range(3):
            obs, *_ = env.step(action)
        # The clock runs for the fallen four and never starts for the upright
        # four; 0.06 s into an 8 s window nothing may have been recycled yet.
        assert env._fallen_timer_s[:4].min() > 0.0, env._fallen_timer_s
        assert torch.equal(env._fallen_timer_s[4:], torch.zeros(4)), env._fallen_timer_s
        assert not bool(mdp.fallen_too_long(env, **timer_kw).any())
        for _ in range(17):
            obs, *_ = env.step(action)
        assert obs["actor"].shape == (8, NUM_ACTOR_OBS)
        assert torch.isfinite(obs["actor"]).all()
        assert not bool(mdp.fallen_too_long(env, **timer_kw).any()), env._fallen_timer_s
    finally:
        env.close()

