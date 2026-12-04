# Copyright 2026 Marc Duclusaud

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:

#     http://www.apache.org/licenses/LICENSE-2.0

"""Microduck roulade: complete supported 2π forward roll and stand recovery.

Episodic maneuver, same deployment shape as sitstand / standup: switching to
the policy starts the gesture. There is no phase clock and no reference motion;
the twist slot is inert and the head/body command slots are zero padding.

The reward stack, state gates, spawn distribution and curriculum follow the
production ``microduck_roulade_env_cfg.py`` recipe. The training neck/head joint
ranges now match production, so the task no longer uses the former 105/115 deg
bounded pivot or direct-recovery births. A complete roll is 360 deg; supported
sagittal rotation opens the landing rewards from 260 deg, and upward velocity is
shaped from 180 deg to bootstrap the supine-to-standing recovery.

Robot variant: MICRODUCK_ALLCOLLISION_ROBOT_CFG. The trunk, head and folded knees
rest on the ground during the maneuver; the support and head-contact sensors
need those collision geoms. The tuck uses the production neck -1.0 / head +1.0
anchor, and the landing gate requires evidence of rotation over the flat head
top. Re-measure the head-top response after any change to the neck limits, head
mesh, HOME or soft-limit factor.

Observation contract: unchanged 61D layout. The runtime must keep head(4) and
body(6) command slots at zero for this policy. Symmetry remains enabled to fight
shoulder-led rolls; it has no inference cost.
"""

import math
from dataclasses import fields
from copy import deepcopy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp as mjlab_mdp

from mjlab_microduck.robot.microduck_constants import MICRODUCK_ALLCOLLISION_ROBOT_CFG
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    make_microduck_velocity_env_cfg,
    MicroduckVelocityRlCfg,
    NUM_STEPS_PER_ENV,
)
from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg, SYMMETRY_CFG

# Mirror loss on (see the module docstring). Turning it off leaves the recipe
# otherwise intact and is the first knob to try if the policy favours one
# shoulder: the loss is the only thing in this env that says "roll flat".
ENABLE_SYMMETRY = True

# A complete supported roll plus recovery needs room to finish on policy.
EPISODE_LENGTH_S = 5.0

# Deployment always enters from standstill. Giving standing births free forward
# speed hides the initiation problem instead of teaching the policy to create it.
ROULADE_FORWARD_VEL_RANGE = (0.0, 0.0)

# Empirically measured standing trunk height (standup lesson: do not guess).
STAND_Z = 0.115

# ── Mid-roll spawn (reverse curriculum) ───────────────────────────────────────
# 90° = balanced on the head, 180° = on the back, 270° = supine, ~340° = seated
# leaning back. Spawns beyond 260° open the landing gate at birth and train the
# crouch-to-standing last mile.
MIDROLL_PITCH_MIN = math.radians(50.0)
MIDROLL_PITCH_MAX = math.radians(340.0)
MIDROLL_OMEGA_RANGE = (0.0, 3.0)

# Tuck anchor: folded legs plus the production chin tuck. Servo-index keyed,
# mirrored left/right; all values are inside the reference hard limits.
TUCK_OVERRIDES = {
    2: -1.15,  # left  hip_pitch
    3: 1.25,   # left  knee
    4: 1.05,   # left  ankle
    5: -1.0,   # neck_pitch
    6: 1.0,    # head_pitch
    11: 1.15,  # right hip_pitch
    12: -1.25, # right knee
    13: -1.05, # right ankle
}

# State-based rotation gates shared by the landing and rise rewards.
# Landing rewards must never pay for the 290-310 deg local optimum: the
# previous 260-330 deg window made standing up early more valuable than finishing
# the roll. A zero-width hard gate opens only at one complete supported 2π.
LANDING_GATE_LO = 2 * math.pi
LANDING_GATE_HI = 2 * math.pi
# Keep a rise signal through the final approach instead of going dark at 260 deg.
RISE_GATE_LO = math.radians(180.0)
RISE_GATE_HI = math.radians(350.0)
ROLL_TARGET_ANGLE = 2 * math.pi

_LEG_JOINTS = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]

# Standing-spawn height band, matching the other tasks in this package.
STANDING_Z = (0.11, 0.12)

# Pushes are OFF: a shove during the inverted half of a roll is not a
# perturbation the policy can reject, it is a second, unrelated event. The
# reference recipe turns them off for the same reason ("a push mid-roll is
# incoherent").
ENABLE_VELOCITY_PUSHES = False


def make_microduck_roulade_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Create the Microduck forward-roll (roulade) environment configuration."""

    cfg = make_microduck_velocity_env_cfg(play=play)

    #---------------------------- Sensors ---------------------------
    # Head-ground contact: the roll's pivot signal, and the source of the
    # over-the-head latch. jaw_soft is the body that carries the head collision
    # geoms (top_head_shell = the flat top, jaw, bottom shell).
    # NAME IS LOAD-BEARING: mdp._update_roulade_accum reads it.
    #
    # reduce="maxforce", not "none": "none" samples ONE non-deterministic
    # geom-pair per step from the primary match set. jaw_soft carries multiple
    # collision geoms (top shell, jaw, bottom shell), so a random 1-of-K slot
    # returns found=0 for the majority of steps in which the head IS on the
    # ground — the latch and head-pivot reward both fire on this sensor and
    # were dead in smoke run 2026-11-16_14-36-18 and _15-27-21 for exactly
    # this reason. maxforce picks the strongest geom-pair contact every step,
    # which is the boolean we actually want for "head is grounded".
    head_ground_cfg = ContactSensorCfg(
        name="head_ground_contact",
        primary=ContactMatch(mode="body", pattern="jaw_soft", entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",),
        reduce="maxforce",
        num_slots=1,
    )

    # Whole-robot ground contact: the SUPPORT GATE. The rotation accumulator
    # only integrates while some robot geom touches the terrain, so a ballistic
    # flip ("breakdance") earns no progress and never completes.
    # NAME IS LOAD-BEARING: mdp._update_roulade_accum reads it.
    #
    # reduce="maxforce", not "none": this is the sensor that broke the first
    # two smoke runs. `subtree:trunk_base` matches every descendant body
    # (~20 bodies with several collision geoms each = ~50-80 geom pairs with
    # terrain per step). With reduce="none" and num_slots=1, the sensor keeps
    # ONE randomly-picked pair, so at any given control step the odds of the
    # sampled pair being in contact are ~1/50. The accumulator's support gate
    # therefore closed almost every step — progress stayed pinned at 0.0 and
    # the head-pivot reward never fired even once across 1189+241 iterations
    # while the completion gate (which reads only `max_accum` from spawn) kept
    # opening. maxforce collapses to "is any pair in contact" via the strongest
    # one, which is the semantics this gate was always supposed to have.
    robot_ground_cfg = ContactSensorCfg(
        name="robot_ground_contact",
        primary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",),
        reduce="maxforce",
        num_slots=1,
    )

    # feet_ground_contact and self_collision are inherited from the velocity
    # base with identical match patterns, so they are kept rather than rebuilt;
    # the base's foot_height_scan ray sensor is kept too (the critic foot_height
    # term still reads it — a deviation from the reference recipe, which deletes
    # both; it is privileged critic-only information and cannot reach the actor).
    cfg.scene.sensors = tuple(cfg.scene.sensors) + (head_ground_cfg, robot_ground_cfg)

    #---------------------------- Robot / solver --------------------
    cfg.scene.entities = {"robot": MICRODUCK_ALLCOLLISION_ROBOT_CFG}
    cfg.episode_length_s = EPISODE_LENGTH_S

    # Body-on-ground for most of the episode: same contact budget as the
    # posture tasks. nconmax / njmax are SimulationCfg fields, NOT MujocoCfg
    # ones — setting them in the wrong place silently leaves the defaults.
    cfg.sim.nconmax = 200
    cfg.sim.njmax = 1024
    cfg.sim.mujoco.iterations = 30
    cfg.sim.mujoco.ls_iterations = 50

    #---------------------------- Command: near-zero twist ----------
    # Kept for obs-shape parity only. Resampled once per episode so the value
    # does not flicker, tiny-but-nonzero so the input neurons stay alive.
    command = cfg.commands["twist"]
    command.heading_command = False
    command.ranges.heading = None
    command.rel_standing_envs = 0.0
    command.rel_heading_envs = 0.0
    if hasattr(command, "rel_rotation_envs"):
        command.rel_rotation_envs = 0.0
    # NOT optional: mjlab's UniformVelocityCommand overwrites the sampled vx of
    # `rel_forward_envs` (default 0.2) with |vx|.clamp(min=0.3) AFTER resampling.
    # Left at the default, 20 % of the episodes would be born with a 0.3 m/s
    # forward request in the slot this task declares inert — invisible in the
    # reward logs. Same trap and same fix as microduck_standup_env_cfg.py.
    command.rel_forward_envs = 0.0
    command.resampling_time_range = (EPISODE_LENGTH_S, EPISODE_LENGTH_S * 2)
    command.debug_vis = False
    command.ranges.lin_vel_x = (-0.01, 0.01)
    command.ranges.lin_vel_y = (-0.01, 0.01)
    command.ranges.ang_vel_z = (-0.05, 0.05)

    #---------------------------- Rewards: drop the gait stack -------
    for name in [
        "track_linear_velocity",
        "track_angular_velocity",
        "air_time",
        "foot_clearance",
        "foot_swing_height",
        "foot_slip",
        "pose",
        "soft_landing",
        # The head IS the task (it is the pivot) and its command slot is zero
        # padding, so head-pose tracking/bias would fight the tuck.
        "head_pose_tracking",
        "head_pose_bias",
    ]:
        cfg.rewards.pop(name, None)

    # Both key their behaviour off "is a velocity command active", which is
    # never true here, and a roll legitimately needs the feet to leave the
    # ground wherever they have to. feet_distance in particular is weighted
    # -1000 in the walking recipe: a tucked roll folds the knees under the
    # trunk, which is exactly what it punishes.
    cfg.rewards["no_stepping"].weight = 0.0
    cfg.rewards["feet_distance"].weight = 0.0

    # An always-on upright term opposes the initial pivot. Uprightness belongs
    # only to the completion-gated landing rewards.
    cfg.rewards.pop("upright", None)

    #---------------------------- Rewards: complete roll --------------------
    # One dense progress signal: paid increments of the supported max-so-far
    # rotation, clamped at one full 2π roll. Faster motion forfeits excess payout.
    cfg.rewards["roulade_progress"] = RewardTermCfg(
        func=mdp.roulade_progress,
        weight=8.0,
        params={"target_angle": ROLL_TARGET_ANGLE, "max_paid_rate": 5.0},
    )

    cfg.rewards["roulade_overspeed"] = RewardTermCfg(
        func=mdp.roulade_overspeed_penalty,
        weight=-0.1,
        params={"omega_max": 7.0},
    )

    cfg.rewards["roulade_head_pivot"] = RewardTermCfg(
        func=mdp.roulade_head_pivot,
        weight=0.5,
        params={
            "sensor_name": head_ground_cfg.name,
            "angle_lo": math.radians(30.0),
            "angle_hi": math.radians(240.0),
            "rate_norm": 2.0,
        },
    )

    #---------------------------- Rewards: landing and recovery ------------
    # Completion-gated standing annuity: zero until a full supported 2π, so
    # neither the standing spawn nor a partial roll can farm it.
    cfg.rewards["roulade_landing_composite"] = RewardTermCfg(
        func=mdp.roulade_landing_composite,
        weight=4.0,
        params={
            "target_height": STAND_Z,
            "height_std": 0.04,
            "upright_std": 0.40,
            "pose_std": 0.40,
            "joint_indices": _LEG_JOINTS,
            "gate_lo": LANDING_GATE_LO,
            "gate_hi": LANDING_GATE_HI,
            "target_overrides": None,
        },
    )

    # Broad bootstrap layers retain gradient where the composite product is
    # nearly zero; the sharp layer finishes the last mile instead of parking at
    # the 27 deg / 1 cm crouch basin.
    cfg.rewards["roulade_upright_after_roll"] = RewardTermCfg(
        func=mdp.roulade_upright_after_roll,
        weight=1.5,
        params={"gate_lo": LANDING_GATE_LO, "gate_hi": LANDING_GATE_HI},
    )
    cfg.rewards["roulade_height_after_roll"] = RewardTermCfg(
        func=mdp.roulade_height_after_roll,
        weight=1.0,
        params={
            "target_height": STAND_Z,
            "std": 0.04,
            "gate_lo": LANDING_GATE_LO,
            "gate_hi": LANDING_GATE_HI,
        },
    )
    cfg.rewards["roulade_landing_sharp"] = RewardTermCfg(
        func=mdp.roulade_landing_sharp,
        weight=2.0,
        params={
            "target_height": STAND_Z,
            "height_std": 0.015,
            "upright_std": 0.3,
            "gate_lo": LANDING_GATE_LO,
            "gate_hi": LANDING_GATE_HI,
        },
    )

    # Self-negating height tax: after the roll, a crumpled heap must cost more
    # than it gains by avoiding corrective motion.
    cfg.rewards["roulade_stand_tax"] = RewardTermCfg(
        func=mdp.roulade_stand_tax,
        weight=5.0,
        params={
            "target_height": STAND_Z,
            "gate_lo": LANDING_GATE_LO,
            "gate_hi": LANDING_GATE_HI,
        },
    )

    # Supine-to-seated rise bootstrap; opens at 180 deg and stays active until
    # 350 deg so the last 10 deg still has an upward-velocity guide. It closes
    # at standing height so pre-roll bobbing cannot farm it.
    cfg.rewards["roulade_rise_velocity"] = RewardTermCfg(
        func=mdp.roulade_rise_velocity,
        weight=0.75,
        params={
            "max_height": STAND_Z + 0.01,
            "gate_lo": RISE_GATE_LO,
            "gate_hi": RISE_GATE_HI,
        },
    )

    #---------------------------- Rewards: keep it in the sagittal plane --
    # The reference run-4 rolled over the SHOULDER — a lower-energy path than
    # straight over the head, because it avoids the fully inverted
    # configuration. The structural fix is the flatness + rate-direction gates
    # on the accumulator plus flat-top head-contact evidence; these penalties add
    # the dense per-step gradient back toward the plane.
    cfg.rewards["roulade_sagittal"] = RewardTermCfg(
        func=mdp.roulade_sagittal_penalty, weight=-0.1,
    )
    cfg.rewards["roulade_lateral_vel"] = RewardTermCfg(
        func=mdp.roulade_lateral_velocity_penalty, weight=-0.5,
    )
    cfg.rewards["roulade_flatness"] = RewardTermCfg(
        func=mdp.roulade_flatness_penalty, weight=-0.5,
    )

    #---------------------------- Rewards: sim2real regularisers -----
    # Motion-blockers stay near zero during discovery: the roll IS a large
    # angular-velocity, large-impact event, and taxing attempts prevents the
    # maneuver from being found at all (proven twice on standup). The settle
    # pressure comes from the LATE-introduced terms below.
    cfg.rewards["action_rate_l2"].weight = -0.1
    cfg.rewards["joint_torque_rate_l2"] = RewardTermCfg(
        func=mdp.joint_torque_rate_l2, weight=0.0
    )
    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("trunk_base",)
    cfg.rewards["body_ang_vel"].weight = -0.002  # must stay ≈0: the roll is ω
    cfg.rewards["angular_momentum"].weight = -0.001

    # Trunk ω_xy² gated on standing height AND low tilt, so the roll is never
    # taxed; introduced at 0 and ramped by curriculum.
    cfg.rewards["arrival_damping"] = RewardTermCfg(
        func=mdp.body_ang_vel_at_height,
        weight=0.0,
        params={
            "height_low": 0.09,
            "height_high": 0.11,
            "tilt_full_deg": 20.0,
            "tilt_zero_deg": 45.0,
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
        },
    )

    # |a_z| impact shaping, ACTIVE FROM STEP 0 (reference run-2 change: run 1
    # discovered a violent solution under zero impact cost and locked it in;
    # discovery is easy in this env, so shaping style from the start is the
    # priority). NOTE: trunk_vertical_accel_penalty is SELF-NEGATING (returns
    # -|a_z|) -> POSITIVE weight; a negative weight here would reward violence.
    cfg.rewards["gentle_landing"] = RewardTermCfg(
        func=mdp.trunk_vertical_accel_penalty,
        weight=0.002,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",))},
    )

    # Self-collision, LIGHT: a tucked roll needs body-on-body contact (knees
    # against trunk), so the posture tasks' -1.0 would fight the tuck. The
    # sensor is the inherited base one (trunk subtree vs trunk subtree).
    cfg.rewards["self_collisions"].weight = -0.1

    #---------------------------- Observations ----------------------
    # head_pose(4) / body_pose(6) become constant zeros. The 61D layout and the
    # term ORDER are untouched, so the runtime still feeds one shared buffer;
    # the policy is told nothing about a head command because it owns the head.
    # Replacing the value in place keeps the dict position, which is part of the
    # contract. Same treatment as ground_pick.
    for group in ("actor", "critic"):
        cfg.observations[group].terms["head_command"] = ObservationTermCfg(
            func=mdp.zero_command_padding, params={"dim": 4},
        )
        cfg.observations[group].terms["body_command"] = ObservationTermCfg(
            func=mdp.zero_command_padding, params={"dim": 6},
        )

    #---------------------------- Events ----------------------------
    cfg.events["reset_action_history"] = EventTermCfg(
        func=mdp.reset_action_history,
        mode="reset",
    )
    cfg.events["reset_base"].params["pose_range"]["z"] = STANDING_Z

    # Standing start + mid-roll reverse-curriculum spawns; also resets the
    # rotation accumulator. MUST be registered after reset_robot_joints (dict
    # insertion order decides event order here): the tucked bucket lerps FROM the
    # HOME pose that event just wrote.
    cfg.events["set_roulade_state"] = EventTermCfg(
        func=mdp.reset_roulade_state,
        mode="reset",
        params={
            "standing_prob": 0.50,
            "midroll_prob": 0.50,
            "standing_z_min": STANDING_Z[0],
            "standing_z_max": STANDING_Z[1],
            "standing_tilt_max": math.radians(5.0),
            "forward_vel_range": ROULADE_FORWARD_VEL_RANGE,
            "midroll_pitch_min": MIDROLL_PITCH_MIN,
            "midroll_pitch_max": MIDROLL_PITCH_MAX,
            "midroll_z_min": 0.05,
            "midroll_z_max": 0.10,
            "midroll_omega_range": MIDROLL_OMEGA_RANGE,
            "tuck_overrides": TUCK_OVERRIDES,
            "tuck_factor_range": (0.3, 1.0),
            "joint_noise_std": 0.08,
        },
    )

    # Domain randomisation is inherited from the velocity base verbatim (com,
    # armature, joint friction, encoder bias, IMU misalignment) — the same
    # decision the standup / sitstand / ground_pick cfgs make, and the reason a
    # roulade checkpoint lives in the same sim2real regime as the walking one.
    # Two deliberate differences worth naming: the base's foot-friction range is
    # (0.3, 1.2) and its joint-friction scale (0.7, 1.3), both wider than the
    # reference recipe because this robot is 3D-printed; and pushes are OFF.
    if not ENABLE_VELOCITY_PUSHES:
        cfg.events.pop("push_robot", None)

    #---------------------------- Terminations ----------------------
    # Falling over IS the task — keep only the NaN guard and the timeout.
    cfg.terminations.pop("fell_over", None)
    cfg.terminations["nan_state"] = TerminationTermCfg(
        func=mdp.robot_state_is_nan,
        time_out=False,
        params={"sensor_names": ("feet_ground_contact",)},
    )

    #---------------------------- Curriculum ------------------------
    # The walking recipe's ramps rewrite the twist ranges, re-arm the gait
    # bonuses and open the head-pose command: none of that exists here.
    cfg.curriculum = {}

    # Production reverse curriculum: heavy mid-roll early, then shift toward
    # standing initiation only after the second half has had time to consolidate.
    cfg.curriculum["roulade_spawn_mix"] = CurriculumTermCfg(
        func=mdp.event_param_curriculum,
        params={
            "event_name": "set_roulade_state",
            "param_stages": [
                {"step": 0, "params": {"standing_prob": 0.50, "midroll_prob": 0.50}},
                {"step": 3000 * NUM_STEPS_PER_ENV, "params": {"standing_prob": 0.65, "midroll_prob": 0.35}},
                {"step": 6000 * NUM_STEPS_PER_ENV, "params": {"standing_prob": 0.80, "midroll_prob": 0.20}},
            ],
        },
    )

    # Production style schedules. Action smoothing is present during discovery;
    # arrival damping and torque-rate taxes wait until the roll skill exists.
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=mdp.reward_weight,
        params={
            "reward_name": "action_rate_l2",
            "weight_stages": [
                {"step": 0, "weight": -0.1},
                {"step": 1500 * NUM_STEPS_PER_ENV, "weight": -0.2},
                {"step": 3000 * NUM_STEPS_PER_ENV, "weight": -0.4},
            ],
        },
    )
    cfg.curriculum["arrival_damping_weight"] = CurriculumTermCfg(
        func=mdp.reward_weight,
        params={
            "reward_name": "arrival_damping",
            "weight_stages": [
                {"step": 0, "weight": 0.0},
                {"step": 2500 * NUM_STEPS_PER_ENV, "weight": -0.025},
                {"step": 3500 * NUM_STEPS_PER_ENV, "weight": -0.05},
            ],
        },
    )
    cfg.curriculum["torque_rate_weight"] = CurriculumTermCfg(
        func=mdp.reward_weight,
        params={
            "reward_name": "joint_torque_rate_l2",
            "weight_stages": [
                {"step": 0, "weight": 0.0},
                {"step": 2500 * NUM_STEPS_PER_ENV, "weight": -5e-4},
                {"step": 3500 * NUM_STEPS_PER_ENV, "weight": -1e-3},
            ],
        },
    )
    cfg.curriculum["gentle_landing_weight"] = CurriculumTermCfg(
        func=mdp.reward_weight,
        params={
            # POSITIVE weights: the func is self-negating (returns -|a_z|).
            "reward_name": "gentle_landing",
            "weight_stages": [
                {"step": 0, "weight": 0.002},
                {"step": 2500 * NUM_STEPS_PER_ENV, "weight": 0.005},
            ],
        },
    )

    #---------------------------- Play mode -------------------------
    if play:
        # Inspect the maneuver, do not fight it: every env starts standing and no
        # mid-roll teleport or spawn jitter is applied.
        cfg.events["set_roulade_state"].params.update({
            "standing_prob": 1.0,
            "midroll_prob": 0.0,
            "standing_tilt_max": 0.0,
            "joint_noise_std": 0.0,
            "forward_vel_range": (0.0, 0.0),
        })
        # And drop the term that would rewrite them. mdp.event_param_curriculum
        # patches the LIVE event cfg (env.event_manager.get_term_cfg), and its
        # stage 0 already qualifies at common_step_counter 0, so keeping it
        # would flip a play session back onto the training spawn mix before the
        # first reset -- most ducks would start tilted in the viewer. Mid-roll
        # births are a training device and not part of the standing demo.
        cfg.curriculum.pop("roulade_spawn_mix", None)

    return cfg


# ── RL runner config ─────────────────────────────────────────────────────────

MicroduckRouladeRlCfg: RslRlOnPolicyRunnerCfg = deepcopy(MicroduckVelocityRlCfg)
MicroduckRouladeRlCfg.experiment_name = "mjlab_microduck_roulade"
MicroduckRouladeRlCfg.wandb_project = "mjlab_microduck_roulade"
MicroduckRouladeRlCfg.run_name = "mjlab_microduck_roulade"

# Rebuild the algorithm cfg as the symmetry-capable subclass, carrying every
# hyperparameter the walking recipe already uses (512-256-128 MLP, obs
# normalisation ON so export.py bakes it into the ONNX, adaptive LR, γ 0.99,
# entropy 0.01). The mirror loss is the only addition, and it exists purely at
# training time — the exported policy is an ordinary MLP.
_alg = MicroduckRouladeRlCfg.algorithm
MicroduckRouladeRlCfg.algorithm = PpoWithSymmetryCfg(
    **{f.name: getattr(_alg, f.name) for f in fields(_alg)},
    symmetry_cfg=SYMMETRY_CFG if ENABLE_SYMMETRY else None,
)

# Keep the walking recipe's 0.01 entropy coefficient. Exploration now has to
# discover a complete supported roll rather than only the first few degrees.
MicroduckRouladeRlCfg.algorithm.entropy_coef = MicroduckVelocityRlCfg.algorithm.entropy_coef

# Production training budget: the spawn mix reaches 80/20 at iter 6000, leaving
# a 4000-iteration tail to consolidate controlled standing initiation.
MicroduckRouladeRlCfg.max_iterations = 10_000
MicroduckRouladeRlCfg.save_interval = 250
