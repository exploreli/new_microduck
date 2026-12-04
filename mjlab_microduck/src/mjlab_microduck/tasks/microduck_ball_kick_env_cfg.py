# Copyright 2026 Marc Duclusaud

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:

#     http://www.apache.org/licenses/LICENSE-2.0

"""Microduck BallKick task — kick a 70 mm / 15 g ball forward with one foot.

Episodic maneuver, same deployment shape as roulade / ground_pick: switching to
the policy starts the gesture. The duck spawns STANDING with the ball at its
toe, kicks it forward (its own heading at reset), collects a few seconds of
ball-rolling reward and settles back into a clean stand. There is no phase clock
and no reference motion: the twist slot carries (essentially) zero and the kick
is driven entirely by the reward stack.

Key design decisions, all inherited from the reference recipe:

  * The policy is BLIND to the ball — no ball term reaches the actor. The real
    duck has no ball sensing; the operator aims the robot at the ball by hand.
    Robustness to that aiming error comes from the ±BALL_POS_NOISE_XY placement
    DR at reset, not from an observation. The CRITIC does see ball pos/vel
    (asymmetric actor-critic) so the value function can anticipate the payoff.
  * No phase command: the kick reward is available from t=0 and an earlier kick
    collects more rolling reward, so the policy kicks immediately. At deployment
    this is a hard ONNX swap into the slot (à la roulade), a kick, and a swap
    back out.
  * One-footedness is enforced GEOMETRICALLY and ECONOMICALLY, not by a mask:
    the ball spawns at the KICK_FOOT toe, and an always-on support-FOOT-GROUNDED
    reward makes the other leg the standing leg — lifting it costs reward every
    step (anti-hop, and it also kills the walk/dribble exploit, which loses this
    term half the time).
  * Kick reward is LINEAR in ball forward speed, capped at BALL_TARGET_SPEED,
    plus an overshoot penalty above the target. The cap alone does NOT tame the
    kick — a harder strike keeps the ball at the cap for more steps, so the
    integral still grows with speed; the overshoot term is what makes the target
    the actual optimum.
  * Observation contract unchanged: 61D, byte-identical to velocity / stand /
    sitstand / ground_pick / roulade. The twist slot carries ~0 and the
    head(4) / body(6) pose slots are constant-zero padding — the deployment
    consequence is that the runtime MUST send zeros in those slots for this
    policy (same rule as ground_pick and roulade).

Hardware reality check for this print (MEASURED 2026-11, straight off
robot_allcollisions.xml at the STAND2 HOME joints): the foot collision meshes
span x in [-0.020, 0.034] with centers at y = ±0.041 — geometrically the same
paw placement as the reference robot, so the reference's ball offsets carry over
unchanged (see BALL_OFFSET_* below). The standing trunk height does NOT: this
print measures STAND_Z = 0.111, imported from the sitstand cfg instead of the
reference's hard-coded 0.115.

Robot variant: MICRODUCK_ALLCOLLISION_ROBOT_CFG, the same choice the posture
tasks and the roulade make. The ball must be able to contact the whole leg, not
just the foot pads of the walk model, and the support leg is a flat sole on the
floor for the entire maneuver.

THE HAND-OVER PROBLEM (and the 2026-11 v2 recipe that fixes it). An episodic
slot is only useful if it fires from the state the previous policy leaves
behind, and the v1 recipe never trained that state: every episode was born at
HOME ± RESET_JOINT_RANGE, so the checkpoint became an open-loop swing keyed to
that one observation. Measured on the deployed v1 ONNX
(``scripts/probe_ballkick_trigger.py --gate``, birth injected, action history
cleared — the cold insert the runtime does), the gate is not a radius, it is a
DIRECTION: measured per row, ``stand`` kicks up to 0.340 rad off HOME along its own
row and ``velstand`` up to 0.519 rad, while ``sitstand`` is dead from 0.256 rad
along ITS row — a smaller displacement in a different direction. Its row is the one
that leads out of a sit-to-stand, the pose an operator actually presses the button
on, and the swing collapses to a 0.06 rad twitch there: the ball does not move at
all. That is why the complaint was "kicking a standing duck does nothing", in
simulation and on hardware alike, and why no single radius can accept this task.

v2 trains the trigger, not the trajectory:

  * ``set_kick_handover_state`` spawns episodes from the MEASURED hand-over
    poses (``HANDOVER_ANCHORS``) scaled by a uniform factor, with per-joint
    noise and per-joint velocity on top, so a birth is a DISTRIBUTION around the
    attractors rather than the HOME point. All three rows are in the table
    because the gate is directional: the one that is dead (sitstand) is not the
    one that is farthest. The spread opens by curriculum
    (``HANDOVER_SPREAD_STAGES``) once the swing already exists — the same pacing
    lesson the push ramp learned — so discovery is never taxed and a warm-start
    resume keeps v1's skill.
  * ``KICK_WINDOW_S`` is handed to both ball reward terms, so the MDP scores a
    kick only inside the window the runtime actually gives the slot. Without it
    the "kick whenever you feel like it" policy is optimal in training and dead
    on deployment.
  * four ``kick_*`` metrics report the behaviour by BIRTH BUCKET (success rate
    warm vs all, and the largest birth spread a kick still happened from). The
    aggregate reward cannot see this: a mixed birth batch pays for the easy
    cold-start bucket and looks like progress while the warm bucket stays 0.
    They bucket by RADIUS, so they are a proxy: the decisive instrument is
    ``scripts/probe_ballkick_trigger.py --gate``, which answers the same
    question per anchor row on the exported ONNX itself.

The two kicking feet are two TASKS (``...BallKick-Right-Microduck`` and
``...BallKick-Left-Microduck``, plus the v1 right-foot alias): the 61D contract
has no slot to say which foot to kick, so the choice lives in the cfg and in the
trained weights, exactly like the reference package ships ball_kick_left.onnx
and ball_kick_right.onnx as two files.

Terrain: FLAT ONLY, and deliberately so — a ball on 1.5 cm cobbles is a different
task (the kick direction and the roll path both become stochastic). This is the
one slot in the package with no *-Rough sibling.

Symmetry: must stay OFF. The task is inherently one-footed; a mirror loss would
average a right-foot kick and a left-foot kick into a policy that does neither.
"""

import math
from dataclasses import fields
from copy import deepcopy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp as mjlab_mdp

from mjlab_microduck.robot.microduck_constants import (
    MICRODUCK_ALLCOLLISION_ROBOT_CFG,
    MICRODUCK_BALL_CFG,
)
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_sitstand_env_cfg import STAND_Z
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    make_microduck_velocity_env_cfg,
    MicroduckVelocityRlCfg,
    NUM_STEPS_PER_ENV,
)
from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg, SYMMETRY_CFG

# ── Kicking foot: "right" or "left" ───────────────────────────────────────────
# Flips the ball spawn side and the support-foot (anti-hop) sensor. Everything
# else is left/right symmetric (HOME has mirrored leg signs). This flag only
# picks what an argument-less `make_microduck_ball_kick_env_cfg()` trains: both
# feet are registered as their own task ids (BALL_KICK_TASK_IDS, bottom of this
# file) with their own runner/experiment names, so they are two independent runs
# and two independent ONNX files — never one policy asked to do both.
KICK_FOOT = "right"
assert KICK_FOOT in ("right", "left")

# Mirror loss must stay OFF (see the module docstring). Kept as a flag so the
# assertion in tests/test_61d_obs_contract.py can state it out loud.
ENABLE_SYMMETRY = False

# ── Task constants ────────────────────────────────────────────────────────────
# Long enough for kick + several seconds of ball-rolling reward + settle-back.
# Also the number the deployment slot window must exceed (the runtime waits this
# out plus a settle margin before handing the duck back to the stand policy).
EPISODE_LENGTH_S = 5.0

# 70 mm-diameter / 15 g ball (see robot/microduck/ball.xml).
BALL_RADIUS = 0.035
# Nominal ball-center offset in the robot's yaw frame, measured at HOME above:
# with radius 0.035 and ±0.015 noise the ball's rear surface is at worst
# x = 0.075 - 0.035 = 0.040, i.e. always 6 mm clear of the 0.034 toe tip. The
# reference recipe's first attempt (0.08 ± 0.02) DID allow spawn penetration,
# and the solver ejected the ball at reset: a free "kick" reward with no kick.
# The lateral sign follows the kicking foot (right = -y, left = +y).
BALL_OFFSET_X = 0.09
BALL_OFFSET_ABS_Y = 0.042
# Uniform ± placement noise per axis. This is the DR that makes the BLIND
# policy's swing robust to real-world aiming error.
BALL_POS_NOISE_XY = 0.015

# Target kick speed (m/s). The reference recipe's first policy (linear reward
# capped at 5 m/s) kicked far harder than anyone wants from a 1 N.m servo duck;
# this tames the maneuver to a controlled tap. NOTE: the two kick weights below
# are scaled to keep the at-target payoff ≈ +3/step regardless of this value
# (weight ≈ 3/target for the capped term) — if you change the target, rescale
# the weights with it.
BALL_TARGET_SPEED = 1.0

# Trunk standing height: imported, never hard-coded (this print sits 4 mm lower
# than the reference robot). The spawn band below is built around it.
STANDING_Z = (0.11, 0.12)

# Joint noise on the standing start: deployment hands off from the walk / stand
# policy, whose settled stand will not match HOME exactly. This stays the FLOOR
# of the birth spread — the hand-over curriculum below adds to it, it never
# replaces it (a resume from a v1 checkpoint must not lose the cold-start skill).
RESET_JOINT_RANGE = (-0.05, 0.05)

# ── Hand-over birth (the v2 warm-spawn curriculum) ───────────────────────────
# The gesture window the deployment slot is given: infer_onnx_viser.py imports
# this number for the ballkick slot timeout, and the microduck runtime's
# CommandProfile hands the pipeline back on the same clock. Paying the ball
# reward outside it would train a kick the robot never gets to finish.
KICK_WINDOW_S = 2.0

# A touch only counts as a kick once the ball leaves the foot at this speed
# (m/s). Well under BALL_TARGET_SPEED, so it measures contact, not force.
KICK_FIRED_SPEED = 0.4

# Births at or above this ‖q−HOME‖ (rad, over the 14 servos) count as "warm" in
# the bucketed metrics. It has to sit ABOVE the cold birth floor the reset jitter
# alone produces (~0.11 rad measured in training logs) and BELOW the lightest
# hand-over (stand, 0.272 rad), so the warm bucket is never empty by accident and
# never the whole batch. The gate itself is directional, not radial — this cut
# only makes the mixed batch readable, see the probe note on HANDOVER_ANCHORS.
WARM_BIRTH_MIN_DEV = 0.15

# MEASURED hand-over poses: (qpos − HOME) of each idle slot's settled stand, read
# off the deployed ONNX in the MuJoCo mirror of the runtime
# (scripts/probe_ballkick_trigger.py --attractors, 2026-11-19, scene_ball.xml,
# BAM 7.5 V / kp_fw 125 / 1.75 A, live look-around OFF because it does not move
# the pose more than a few mrad). Servo order: left leg (yaw, roll, pitch, knee,
# ankle), neck_pitch, head_pitch, head_yaw, head_roll, right leg (same).
# ROWNAMES ARE EVIDENCE, NOT OBSERVATION: the actor stays ball-blind and these
# rows only ever enter through the reset event.
#   sitstand   ‖·‖ = 0.342   stand   ‖·‖ = 0.272   velstand ‖·‖ = 0.416 (0.524 worst)
# The same probe answers "does the exported kick fire from this row?" per anchor
# (--gate, v1 onnx, 2026-11-19): gate 0.340 rad along 'stand' and 0.519 rad along
# 'velstand' (both still kicking at 1.25x, ball travels ~3.0 m), but only
# 0.171 rad along 'sitstand' — dead from 0.75x (0.256 rad) up, where the leg
# twitches 0.06-0.08 rad and the ball moves 0.000 m. Note 0.256 < 0.340: the same
# radius is alive in one direction and dead in another, which is what "radius is
# only a proxy" means concretely. Rows the checkpoint cannot fire from are exactly
# what this curriculum has to add, so all three stay in the table even though
# only one of them is broken, and none of them is redundant.
# No mirrored rows: the hand-over pose does not depend on which foot kicks, and
# the per-joint noise plus the ±jitter of reset_robot_joints already covers both
# signs. Seated hand-overs are deliberately NOT here — kicking out of a sit is a
# different maneuver (see the cfg README), and the runtime keeps that request as
# a stand-first transition instead.
HANDOVER_ANCHORS: dict[str, tuple[float, ...]] = {
    "sitstand_stand": (
        -0.086, -0.032, +0.067, +0.094, +0.026,
        -0.249, -0.045, +0.100, -0.003,
        +0.075, -0.021, -0.085, -0.083, +0.012,
    ),
    "stand_zero": (
        +0.022, +0.020, -0.061, -0.098, -0.086,
        -0.074, +0.025, -0.041, +0.022,
        +0.034, -0.003, +0.160, +0.128, +0.028,
    ),
    "velstand_idle": (
        +0.034, +0.007, -0.165, -0.179, -0.081,
        -0.095, +0.057, -0.067, -0.031,
        +0.019, +0.005, +0.115, +0.217, +0.165,
    ),
}

# Iteration at which the birth spread starts opening. 500 for a run from scratch
# (the left foot): the swing has to be discovered against a clean HOME birth
# first, and the package's own training lessons are explicit that hardening the
# spawn mix during discovery makes "do nothing" win.
#
# The stages below are ABSOLUTE iterations (_handover_param_stages multiplies them
# by NUM_STEPS_PER_ENV), and `--agent.resume True` restores common_step_counter
# with the weights, so reusing the v1 right-foot checkpoint
# (logs/rsl_rl/mjlab_microduck_ball_kick_right/2026-11-16_14-36-25, model_3500)
# does NOT mean dropping this to 50-100: that counter comes back at
# 3500 * 24 = 84000 steps, every stage would already read as elapsed, and the
# birth would open to its full 1.40x spread on the first resumed iteration. Set
# it to the checkpoint's own iteration plus the ramp you want (3500 + 50 = 3550)
# -- the same step-counter trap the README notes for the posture runs.
HANDOVER_START_ITER = 500

# (scale hi, joint-velocity hi, noise) at each stage, in iterations after
# HANDOVER_START_ITER. scale 1.0 == the measured hand-over pose, so the last
# stage's 1.40 is that pose plus 40 % margin — the velstand stand is the worst
# row at 0.416 rad (0.52 rad in its worst observed frame), and 1.40 x 0.416 =
# 0.58 rad of birth spread is what this curriculum has to reach for the deployed
# hand-over to sit INSIDE the training distribution rather than outside it.
# Scale LOW is 0.0 in every stage, so the cold start stays in the batch for the
# whole run.
HANDOVER_SPREAD_STAGES = [
    (0,    0.30, 0.0, 0.02),
    (250,  0.55, 0.5, 0.03),
    (500,  0.80, 1.0, 0.04),
    (750,  1.00, 1.5, 0.05),
    (1000, 1.40, 2.0, 0.05),
]

# The single number to beat, straight off the measurements above: the largest
# hand-over spread the runtime has been seen to produce. Reported by the
# `kick_birth_gate_max` metric, which must climb past it before a re-deploy.
HANDOVER_GATE_TARGET_RAD = 0.55

_LEG_JOINTS = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]
_NECK_JOINTS = [5, 6, 7, 8]


def _handover_param_stages() -> list[dict]:
    """Curriculum stages for the ``handover_state`` event params.

    Stage 0 keeps the v1 birth (scale 0 == nothing added on top of
    reset_robot_joints) so a run from scratch discovers the swing against a
    clean HOME, and so resuming the existing checkpoint changes nothing until
    HANDOVER_START_ITER. Every later stage samples u UNIFORMLY in [0, hi], so
    the cold start never leaves the batch — the spread only grows upwards.
    """
    stages = [{
        "step": 0,
        "params": {
            "scale_range": (0.0, 0.0),
            "velocity_range": (0.0, 0.0),
            "noise_std": 0.0,
        },
    }]
    for offset_iter, scale_hi, vel_hi, noise_std in HANDOVER_SPREAD_STAGES:
        stages.append({
            "step": (HANDOVER_START_ITER + offset_iter) * NUM_STEPS_PER_ENV,
            "params": {
                "scale_range": (0.0, scale_hi),
                "velocity_range": (-vel_hi, vel_hi),
                "noise_std": noise_std,
            },
        })
    return stages


def make_microduck_ball_kick_env_cfg(
    play: bool = False,
    kick_foot: str | None = None,
) -> ManagerBasedRlEnvCfg:
    """Create the Microduck BallKick environment configuration.

    ``kick_foot`` overrides the module-level KICK_FOOT flag (used by tests);
    normal training just sets the flag at the top of this file.
    """
    kick_foot = kick_foot or KICK_FOOT
    assert kick_foot in ("right", "left"), f"bad kick_foot: {kick_foot}"
    support_foot = "left" if kick_foot == "right" else "right"

    # Support-foot sensor: the non-kicking foot must stay planted through the
    # kick. NAME IS LOAD-BEARING only for this cfg (the reward reads the name),
    # but the pattern must match geoms that exist in the all-collision asset —
    # both `*_foot_collision` soles do.
    support_foot_ground_cfg = ContactSensorCfg(
        name="support_foot_ground_contact",
        primary=ContactMatch(
            mode="geom",
            pattern=rf"^{support_foot}_foot_collision$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",),
        reduce="netforce",
        num_slots=1,
    )

    # feet_ground_contact and self_collision are inherited from the velocity
    # base with the patterns this task wants (both soles / trunk subtree), so
    # they are kept rather than rebuilt — same decision as the roulade cfg.
    cfg = make_microduck_velocity_env_cfg(play=play)

    #---------------------------- Robot / ball / solver -------------
    # Robot MUST stay the FIRST entity: reset_root_state_uniform,
    # set_random_ground_state and reset_ball_in_front_of_foot all write robot
    # root state at the head of the qpos row.
    cfg.scene.entities = {
        "robot": MICRODUCK_ALLCOLLISION_ROBOT_CFG,
        "ball": MICRODUCK_BALL_CFG,
    }
    cfg.scene.sensors = tuple(cfg.scene.sensors) + (support_foot_ground_cfg,)
    cfg.viewer.body_name = "trunk_base"
    cfg.episode_length_s = EPISODE_LENGTH_S

    # Extra contact headroom: ball-vs-terrain and ball-vs-robot contacts land on
    # top of the full-collision robot's budget. The posture tasks budget 200
    # because bodies rest on the ground for most of an episode; a kick is the
    # opposite (the robot is upright on two soles, and the only extra pair in the
    # world is the ball), so half that is generous. nconmax / njmax are
    # SimulationCfg fields, NOT MujocoCfg ones — setting them in the wrong place
    # silently leaves the defaults (see the roulade cfg).
    cfg.sim.nconmax = 50
    cfg.sim.njmax = 1024

    #---------------------------- Actions ----------------------------
    joint_pos_action = cfg.actions["joint_pos"]
    joint_pos_action.scale = 1.0

    #---------------------------- Rewards: drop the gait stack -------
    for name in [
        "track_linear_velocity",
        "track_angular_velocity",
        "air_time",
        "foot_clearance",
        "foot_swing_height",
        "foot_slip",
        "pose",           # gait-conditioned; replaced by pose_stand_* below
        "soft_landing",   # not present in this package's base, popped for luck
        # The head takes no part in the kick and its command slot is zero
        # padding, so head-pose tracking/bias would only fight the arm swing.
        "head_pose_tracking",
        "head_pose_bias",
    ]:
        cfg.rewards.pop(name, None)

    # Both key their behaviour off "is a velocity command active", which is
    # never true here; feet_distance in particular is a large negative in the
    # walking recipe and would tax the one-legged stance the kick needs.
    cfg.rewards["no_stepping"].weight = 0.0
    cfg.rewards["feet_distance"].weight = 0.0

    #---------------------------- Rewards: the kick ------------------
    # Capped-linear forward speed, weight 12.0. The reference recipe wrote this
    # as "3.0 / target" when the target was a 0.25 m/s tap; BALL_TARGET_SPEED
    # later moved to 1.0 m/s and the weight stayed put, so the at-target payoff
    # is 12/step -- deliberately MORE than the ~7/step standing stack, which is
    # what buys the transient pose/upright cost of the swing. Kept as-is: this
    # is the number the reference run trained with, and dividing it by 4 to fit
    # the stale comment is a retune, not a port.
    cfg.rewards["ball_forward_velocity"] = RewardTermCfg(
        func=mdp.ball_forward_velocity,
        weight=12.0,
        params={
            "asset_name": "ball",
            "max_speed": BALL_TARGET_SPEED,
            # The gesture window is part of the task: past KICK_WINDOW_S the
            # runtime has already handed the pipeline back, so a kick landed
            # then earns the robot nothing. This is also what makes "re-balance
            # first, then kick immediately" the argmax from a warm birth, which
            # is the behaviour the hand-over curriculum is teaching.
            "window_s": KICK_WINDOW_S,
        },
    )
    # Overshoot tax, slope gentler than the payoff slope (+12 vs -4 per m/s):
    # erring hard stays much cheaper than not kicking at all. SAME window as the
    # payoff — taxing after the payoff has stopped would move the optimum out of
    # the window instead of inside it.
    cfg.rewards["ball_speed_overshoot"] = RewardTermCfg(
        func=mdp.ball_speed_overshoot_penalty,
        weight=-4.0,
        params={
            "asset_name": "ball",
            "target_speed": BALL_TARGET_SPEED,
            "window_s": KICK_WINDOW_S,
        },
    )
    # Support foot: binary +1 while the non-kicking foot touches the ground.
    # Always-on anti-hop — swinging the kicking leg is free, lifting the support
    # foot costs this every step, which also suppresses walking/dribbling.
    cfg.rewards["support_foot_grounded"] = RewardTermCfg(
        func=mdp.single_foot_grounded_reward,
        weight=2.0,
        params={"sensor_name": support_foot_ground_cfg.name},
    )

    #---------------------------- Rewards: stand cleanly around it ---
    # Legs at HOME. std=0.5 is deliberately loose: the kick itself is a big
    # transient leg deviation and must stay affordable.
    cfg.rewards["pose_stand_legs"] = RewardTermCfg(
        func=mdp.pose_target_match,
        weight=2.0,
        params={"std": 0.5, "joint_indices": _LEG_JOINTS, "target_overrides": None},
    )
    # Neck/head at HOME (tighter std — the head takes no part, so there is no
    # reason for it to move at all).
    cfg.rewards["pose_stand_neck"] = RewardTermCfg(
        func=mdp.pose_target_match,
        weight=1.0,
        params={"std": 0.3, "joint_indices": _NECK_JOINTS, "target_overrides": None},
    )
    # Upright is NOT rebuilt: the base already carries velocity's exact recipe
    # here (weight 2.0, std = sqrt(0.05), trunk_base) — the test asserts it.
    #
    # Trunk at standing height — this is what stops a crouch being a free kick
    # prep. Broad std on purpose: the standing annuity above has to stay
    # affordable, so the height term is a Gaussian and not a hard gate.
    cfg.rewards["height_stand"] = RewardTermCfg(
        func=mdp.height_target_gaussian,
        weight=1.0,
        params={
            "std": 0.04,
            "target_height": STAND_Z,
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
        },
    )

    #---------------------------- Rewards: sim2real regularisers -----
    # Velocity-parity recipe (the standup / ground_pick decision, restated in
    # their cfgs): task reward mass ~10 ≈ velocity's ~11, so the shared
    # regularizer weights act at the same relative strength.
    cfg.rewards["action_rate_l2"].weight = -0.1  # stage 0; curriculum -> -1.0
    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("trunk_base",)
    cfg.rewards["body_ang_vel"].weight = -0.05
    cfg.rewards["angular_momentum"].weight = -0.02
    cfg.rewards["self_collisions"].weight = -1.0

    #---------------------------- Observations ----------------------
    # 61D parity: head_pose(4) / body_pose(6) become constant zeros. The layout
    # and the term ORDER are untouched (base_lin_vel is already actor-free and
    # height_scan is already deleted in this package's base), so the runtime
    # still feeds one shared buffer.
    for group in ("actor", "critic"):
        cfg.observations[group].terms["head_command"] = ObservationTermCfg(
            func=mdp.zero_command_padding, params={"dim": 4},
        )
        cfg.observations[group].terms["body_command"] = ObservationTermCfg(
            func=mdp.zero_command_padding, params={"dim": 6},
        )

    # CRITIC-ONLY ball state (asymmetric actor-critic): the actor stays blind to
    # the ball because the real duck cannot sense it; the critic uses it to
    # predict the kick payoff. Both are APPENDED after the existing critic terms,
    # which is fine — only the actor layout is a deployment contract.
    cfg.observations["critic"].terms["ball_position"] = ObservationTermCfg(
        func=mdp.ball_pos_in_base, params={"asset_name": "ball"},
    )
    cfg.observations["critic"].terms["ball_velocity"] = ObservationTermCfg(
        func=mdp.ball_vel_in_base, params={"asset_name": "ball"},
    )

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
    # `rel_forward_envs` (default 0.2) with |vx|.clamp(min=0.3) AFTER
    # resampling. Left at the default, 20 % of the episodes would be born with a
    # 0.3 m/s forward request in the slot this task declares inert — invisible
    # in the reward logs. Same trap as microduck_standup / roulade cfgs.
    command.rel_forward_envs = 0.0
    command.resampling_time_range = (EPISODE_LENGTH_S, EPISODE_LENGTH_S * 2)
    command.debug_vis = False
    command.ranges.lin_vel_x = (-0.01, 0.01)
    command.ranges.lin_vel_y = (-0.01, 0.01)
    command.ranges.ang_vel_z = (-0.05, 0.05)

    #---------------------------- Events ----------------------------
    cfg.events["reset_action_history"] = EventTermCfg(
        func=mdp.reset_action_history,
        mode="reset",
    )
    cfg.events["reset_base"].params["pose_range"]["z"] = STANDING_Z
    cfg.events["reset_robot_joints"].params["position_range"] = RESET_JOINT_RANGE

    # Standing-only start. Reuses the recovery machinery of this package
    # (``set_random_ground_state``) for the noisy upright spawn: random yaw,
    # ±5° tilt, z in the standing band, joints at the HOME written by
    # reset_robot_joints. ``sitting_tilt_max`` is the upright-tilt knob of the
    # standing bucket too (see the function's mode table).
    cfg.events["set_ground_state"] = EventTermCfg(
        func=mdp.set_random_ground_state,
        mode="reset",
        params={
            "face_down_prob": 0.0,
            "face_up_prob": 0.0,
            "sitting_prob": 0.0,
            "standing_prob": 1.0,
            "sitting_tilt_max": math.radians(5.0),
            "standing_z_min": STANDING_Z[0],
            "standing_z_max": STANDING_Z[1],
        },
    )

    # Hand-over birth — MUST come after reset_robot_joints (it ADDS to the jitter
    # it left, so the v1 floor of the spread survives) and before reset_ball (the
    # ball is placed from the final pose, which is what keeps a warm birth
    # solvable: the foot still starts in front of the ball, only the whole state
    # is not the one the v1 checkpoint memorised).
    cfg.events["handover_state"] = EventTermCfg(
        func=mdp.set_kick_handover_state,
        mode="reset",
        params={
            "anchors": HANDOVER_ANCHORS,
            # Rewritten by the `handover_spawn` curriculum; this is stage 0.
            "scale_range": (0.0, 0.0),
            "velocity_range": (0.0, 0.0),
            "noise_std": 0.0,
        },
    )

    # Ball placement — MUST come AFTER set_ground_state (events run in dict
    # insertion order; the ball position derives from the final robot pose) and
    # it also stores the per-env kick direction.
    ball_offset_y = -BALL_OFFSET_ABS_Y if kick_foot == "right" else BALL_OFFSET_ABS_Y
    cfg.events["reset_ball"] = EventTermCfg(
        func=mdp.reset_ball_in_front_of_foot,
        mode="reset",
        params={
            "offset": (BALL_OFFSET_X, ball_offset_y),
            "noise_xy": BALL_POS_NOISE_XY,
            "ball_radius": BALL_RADIUS,
            "asset_name": "ball",
        },
    )

    # Pushes stay IN (the reference keeps them): the kick is a one-legged
    # transient and rejecting a shove during it is the transfer-relevant
    # robustness. They ramp in by curriculum so a full-strength shove never
    # lands during the discovery of the swing itself.
    cfg.events["push_robot"].params["velocity_range"] = {
        "x": (0.0, 0.0),
        "y": (0.0, 0.0),
    }

    # Everything else about domain randomisation is inherited from the velocity
    # base verbatim (com, armature, BAM joint friction, encoder bias, foot
    # friction, IMU misalignment) — the same decision the standup / sitstand /
    # ground_pick / roulade cfgs make, and the reason a kick checkpoint lives in
    # the same sim2real regime as the walking one.

    #---------------------------- Terrain ---------------------------
    # Flat, always: this task never forwards a `rough` flag to the base, and the
    # two lines below re-assert that so a future change to the base default
    # cannot quietly make the kick a terrain task. Stated in the docstring too:
    # a ball on 1.5 cm cobbles changes the task, not just its domain randomisation.
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None

    #---------------------------- Terminations ----------------------
    # fell_over KEPT (root 0.10 m terrain-relative in this package): the duck
    # starts standing and must stay up through the kick. A 0.111 m equilibrium
    # and a 0.10 m floor is a real margin, but it is the reason the standing
    # annuity above is broad rather than tight — a deep crouch must be cheap,
    # not terminal.
    cfg.terminations["nan_state"] = TerminationTermCfg(
        func=mdp.robot_state_is_nan,
        time_out=False,
        params={"sensor_names": ("feet_ground_contact",)},
    )

    #---------------------------- Curriculum ------------------------
    # The walking recipe's ramps rewrite the twist ranges, re-arm the gait
    # bonuses and open the head-pose command: none of that exists here.
    cfg.curriculum = {}

    # action_rate ramp, velocity's stages (-0.1 -> -1.0 by iter 1500). NOTE: the
    # kick is a fast one-shot swing; if the converged kick is too weak, softening
    # the ramp end (-1.0 -> -0.6) is the first knob to try.
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=mdp.reward_weight,
        params={
            "reward_name": "action_rate_l2",
            "weight_stages": [
                {"step": 0, "weight": -0.1},
                {"step": 500 * NUM_STEPS_PER_ENV, "weight": -0.2},
                {"step": 750 * NUM_STEPS_PER_ENV, "weight": -0.4},
                {"step": 1000 * NUM_STEPS_PER_ENV, "weight": -0.6},
                {"step": 1250 * NUM_STEPS_PER_ENV, "weight": -0.8},
                {"step": 1500 * NUM_STEPS_PER_ENV, "weight": -1.0},
            ],
        },
    )

    # Push ramp: nothing until the swing exists, then the full trip magnitude.
    cfg.curriculum["push_magnitude"] = CurriculumTermCfg(
        func=mdp.push_curriculum,
        params={
            "event_name": "push_robot",
            "push_stages": [
                {"step": 0, "velocity_range": {"x": (0.0, 0.0), "y": (0.0, 0.0)}},
                {"step": 500 * NUM_STEPS_PER_ENV,
                 "velocity_range": {"x": (-0.08, 0.08), "y": (-0.08, 0.08)}},
                {"step": 1000 * NUM_STEPS_PER_ENV,
                 "velocity_range": {"x": (-0.3, 0.3), "y": (-0.3, 0.3)}},
            ],
        },
    )

    # The birth-spread ramp — the term that actually fixes the hand-over. Same
    # pacing rule as the pushes: the spawn mix only hardens once the skill it
    # has to fire from exists, and each stage widens the UNIFORM draw from HOME
    # towards the measured hand-over poses (scale 1.0 == the pose the idle slot
    # actually stands at, 1.30 == that plus margin).
    cfg.curriculum["handover_spawn"] = CurriculumTermCfg(
        func=mdp.event_param_curriculum,
        params={"event_name": "handover_state",
                "param_stages": _handover_param_stages()},
    )

    #---------------------------- Metrics: behaviour by birth bucket ----------
    # WHY four curves instead of one: the batch mixes cold and warm births, so
    # the aggregate reward and the aggregate kick rate both keep rising while the
    # warm bucket is still at zero. An upward reward curve is not evidence of a
    # behaviour; this is the sitstand lesson (see the README's training notes).
    # `kick_birth_gate_max` is the number to read before re-deploying: the v1
    # checkpoint's gate was 0.17 rad, the deployment needs >= HANDOVER_GATE_TARGET_RAD,
    # and nothing else in the log says which one you have.
    _kick_metric_params = {
        "asset_name": "ball",
        "speed_threshold": KICK_FIRED_SPEED,
        "window_s": KICK_WINDOW_S,
    }
    cfg.metrics["kick_rate"] = MetricsTermCfg(
        func=mdp.kick_fired_rate, reduce="last", params=dict(_kick_metric_params),
    )
    cfg.metrics["kick_rate_warm"] = MetricsTermCfg(
        func=mdp.kick_fired_rate, reduce="last",
        params={**_kick_metric_params, "min_birth_dev": WARM_BIRTH_MIN_DEV},
    )
    cfg.metrics["kick_birth_gate_max"] = MetricsTermCfg(
        func=mdp.kick_birth_spread, reduce="last",
        params={**_kick_metric_params, "stat": "max", "only_fired": True},
    )
    cfg.metrics["birth_spread_mean"] = MetricsTermCfg(
        func=mdp.kick_birth_spread, reduce="last",
        params={**_kick_metric_params, "stat": "mean", "only_fired": False},
    )

    #---------------------------- Play mode -------------------------
    if play:
        # Inspect the maneuver, do not fight it: no pushes, no action-rate
        # ramp past its stage-0 value, HOME ± 0 jitter for the pose terms — but
        # KEEP the hand-over birth, and keep it at full strength. Play is exactly
        # where "does it kick when it is handed a standing duck" is worth
        # watching, and the curriculum's stage 0 would switch it off (the
        # param-curriculum patches the LIVE event cfg and its stage-0 entry
        # qualifies at step 0). So: fixed uniform spread, no schedule.
        cfg.events["reset_robot_joints"].params["position_range"] = (0.0, 0.0)
        cfg.events["set_ground_state"].params["sitting_tilt_max"] = 0.0
        cfg.events["handover_state"].params["scale_range"] = (0.0, 1.0)
        cfg.events["handover_state"].params["noise_std"] = 0.02
        cfg.curriculum.pop("push_magnitude", None)
        cfg.curriculum.pop("handover_spawn", None)

    return cfg


# ── RL runner config ─────────────────────────────────────────────────────────

# Same network and optimiser as every other slot in this package (512-256-128
# MLP, obs normalisation ON so export.py bakes it into the ONNX, adaptive LR,
# gamma 0.99, entropy 0.01), rebuilt as the symmetry-capable subclass purely so
# the flag has somewhere honest to live: symmetry_cfg is None because the task
# is one-footed.
#
# One factory per kicking foot. The two feet are TWO SEPARATE RUNS, not one
# multi-task policy: the 61D actor contract has no spare slot to say which foot
# should kick (the twist is ~0 and the head/body pose slots are zero padding by
# definition), and the mirror loss would average a right-foot kick and a
# left-foot kick into a policy that does neither. Each factory output owns its
# own experiment_name, so `logs/rsl_rl/<experiment>/` never mixes the two.
MAX_ITERATIONS = 10_000

# 10 000 iterations: the action_rate ramp alone runs to iter 1500 and the kick
# needs the tail to sharpen, on top of the hand-over curriculum which only
# reaches full spread at HANDOVER_START_ITER + 1000; save_interval 250 so a
# closed-loop sweep can pick the best checkpoint instead of assuming the last
# one is it (standup's lesson, shared with roulade).
SAVE_INTERVAL = 250


def _ball_kick_rl_cfg(kick_foot: str) -> RslRlOnPolicyRunnerCfg:
    """RSL-RL runner config for one kicking foot ("right" or "left")."""
    assert kick_foot in ("right", "left"), f"bad kick_foot: {kick_foot}"
    rl_cfg: RslRlOnPolicyRunnerCfg = deepcopy(MicroduckVelocityRlCfg)
    rl_cfg.experiment_name = f"mjlab_microduck_ball_kick_{kick_foot}"
    rl_cfg.wandb_project = "mjlab_microduck_ball_kick"
    rl_cfg.run_name = f"ball_kick_{kick_foot}"

    _alg = rl_cfg.algorithm
    rl_cfg.algorithm = PpoWithSymmetryCfg(
        **{f.name: getattr(_alg, f.name) for f in fields(_alg)},
        symmetry_cfg=SYMMETRY_CFG if ENABLE_SYMMETRY else None,
    )
    rl_cfg.max_iterations = MAX_ITERATIONS
    rl_cfg.save_interval = SAVE_INTERVAL
    return rl_cfg


# The module-level KICK_FOOT decides which one `make_microduck_ball_kick_env_cfg`
# trains by default; both are always available for registration.
MicroduckBallKickRlCfg = _ball_kick_rl_cfg(KICK_FOOT)
MicroduckBallKickRightRlCfg = _ball_kick_rl_cfg("right")
MicroduckBallKickLeftRlCfg = _ball_kick_rl_cfg("left")

# Task ids registered in tasks/__init__.py. "legacy" is the v1 id, kept as an
# alias of the right foot so existing play/export commands and the deployed
# runtime's "Mjlab-BallKick-Microduck" reference keep working unchanged.
BALL_KICK_TASK_IDS = {
    "right": "Mjlab-BallKick-Right-Microduck",
    "left": "Mjlab-BallKick-Left-Microduck",
    "legacy": "Mjlab-BallKick-Microduck",
}
