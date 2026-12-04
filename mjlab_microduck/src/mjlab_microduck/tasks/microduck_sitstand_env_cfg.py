# Copyright 2026 Marc Duclusaud

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:

#     http://www.apache.org/licenses/LICENSE-2.0

"""Microduck sitstand task: commanded sit <-> stand, gently.

One policy, both directions, driven by a posture flag written into the twist
slot of the unified command vector:

    command[:3] = [sit_flag, 0, 0]      sit_flag in {0.0 = STAND, 1.0 = SIT}

"Stand" is the all-zero command, i.e. the same deployment idle every other
policy uses, so the runtime only has to write 0 or 1 into the vx slot. The flag
flips mid-episode after a dwell time, so a single episode trains descents,
seated rest, rises and standing rest — reset state and command are independent,
which covers all four combinations including "hold what you are already doing".

The observation contract, the DR recipe, the IMU delays and the head-pose
command are inherited from the velocity task unchanged, so walk.onnx,
stand.onnx and sitstand.onnx all consume the same 61D buffer.

Robot variant: MICRODUCK_ALLCOLLISION_ROBOT_CFG. The seated pose rests the
trunk and the folded legs on the ground, so the body collision meshes must
exist; robot_walk.xml sinks through the floor.

MEASURED CONSTANTS — re-measure before changing anything:
    uv run python scripts/measure_posture_heights.py --backend bam

Prints the settled height of each candidate posture (the trunk attitude is
imposed, the contacts decide the height) and the passive-stability probe. On
this model + the BAM M6 actuator the numbers are:

    STAND (HOME joints, trunk vertical)  z = 0.111 m, feet on the ground
    SIT   (knee 1.35, hip_pitch -0.408)  z = 0.058 m

Both were cross-checked against the SIT keyframe of robot/scene.xml. Note that
NO posture is passively stable under the BAM actuator held open-loop: the
policy must actively balance in STAND and in SIT alike, which is exactly what
the upright / stillness / composite stack below pays for. A few millimetres of
error in STAND_Z or SIT_Z makes the goal unreachable and the policy converges
to a compromise lean instead, so never copy these numbers across robot or
keyframe revisions.

HOW THE RISE WORKS — measured, not assumed. The 2026-11-14 joint-by-joint trace
of the released policy in this exact physics (scripts/probe_closed_loop.py
sit-trace, seated spawn, STAND for the whole episode) says:

  * extending the legs does NOT lift the trunk: the stroke starts with
    hip_pitch swinging from -0.41 to -0.71 rad over 0.25 s while the knees are
    still folded, and the trunk only climbs (0.064 -> 0.099 m) as the hips come
    back to about -0.2 and the knees uncurl to ~0.5;
  * the trunk never leans: tilt stays under ~3 deg the whole way up, and the
    neck excursion at the apex is 0.15 rad. So the head terms are NOT what the
    rise needs — but they are what killed it: the inherited head_pose_bias
    ramped to 3.0 charged that 0.15 rad plus everything the head has to do to
    keep balance, and with it on, 0.0 % of envs ever crossed 0.095 m
    (apex max 0.0719 m) while the official recipe, which has no such term,
    reaches 73.8 %;
  * the top of the stroke is NOT held: the same envs sink back to 0.053 m with
    legs straight and hips at HOME within 0.2 s. That configuration is a
    crouch — it satisfies the entire leg-POSE stack while the height stack, a
    Gaussian centred on STAND_Z = 0.111, pays 0.03 of 1. What the mechanism can
    hold is a ball-of-foot stand at 0.098-0.105 m (the schedule search in
    scripts/measure_sit_stand_reach.py found exactly that: hip +0.2..+0.35 and
    ankle ±0.35 OUTSIDE the HOME target, apex 0.103-0.108). STAND_REACH_Z and
    the stand_attainment term below exist for that reason;
  * the two phases are LEARNED IN ORDER, which is the fact that decides the
    shape of the attainment reward. Re-tracing the same probe on our own
    checkpoint (run 2026-11-14_18-31-18, iter 500) shows a policy that does
    phase 1 and nothing else: hip_pitch -0.50 -> -0.61 with the knees still at
    1.42 takes the trunk 0.0676 -> 0.0700 m — the best moment it ever has —
    then it extends the knees to HOME, returns the hips, sinks to 0.053 m and
    spends the rest of the episode there without retrying. Phase 1 therefore
    ends at ~0.070 m, 25 mm short of the pay-off: with attainment gated at
    0.095 the entire reachable range scored exactly zero, so this term is a
    LADDER from STAND_LIFT_FLOOR_Z = 0.066, paid per centimetre.

THE LADDER CLOSED THE TASK (run 2026-11-14_19-32-14, model_2499, exported as
microduck/src/agents/sitstand.onnx). Closed-loop replay from a seated spawn
(script/probe_closed_loop.py sit-rise, 128 envs, two episodes) crosses the
0.095 m gate in 96.9 % / 96.1 % of envs and STILL HOLDS them standing in the
final frame (terminal trunk z 0.110 / 0.111 m, apex mean 0.1120, max 0.1166).
The released production policy measured at the same 128 envs crosses in only
74.2 % and holds just 5.5 % / 7.8 % at the end (mean terminal z 0.056): it
makes the climb and drops back into the crouch. The mid-run checkpoint at iter
2250 already scored 97.7 % / 96.9 %, so the late rise_speed curriculum did not
take the ability back. scripts/infer_onnx_viser.py --scene posture --headless
reports 0 step(s) below expectation for the deployed file.
"""

import math
from copy import deepcopy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.velocity import mdp as mjlab_mdp

from mjlab_microduck.robot.microduck_constants import MICRODUCK_ALLCOLLISION_ROBOT_CFG
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    make_microduck_velocity_env_cfg,
    MicroduckVelocityRlCfg,
    HEAD_POSE_RANGE_FINAL,
    NUM_STEPS_PER_ENV,
)

# ── Posture timing ───────────────────────────────────────────────────────────
# Room for 3-4 posture segments (dwell 3.0-5.0 s each), i.e. at least one full
# sit -> rest -> rise -> rest cycle per episode. Trimming the old 3.5-6.5 s
# dwell buys ~40% more TRANSITION STARTS per iteration, which is what this run
# is short of (the rest states are learned by iter ~500, the rise is the rare
# event), while still leaving 1-3 s of rest after every ~1.5 s glide so the
# stillness / composite rest terms keep getting on-policy data.
EPISODE_LENGTH_S = 12.0
# Dwell in each commanded posture before a resample may flip it. The lower
# bound must comfortably exceed a gentle transition (~1.5 s) plus some rest, so
# "arrive, then hold still" is always trained.
POSTURE_DWELL_S = (3.0, 5.0)
# Probability that a resample commands SIT (vs STAND). 0.5 gives all four
# (reset state x command) combinations equal coverage.
SIT_PROB = 0.5

# ── SIT keyframe (servo joint index -> absolute angle in rad) ────────────────
# The measured stable seated equilibrium: knees folded 1.35 rad (~77 deg),
# hips swung forward to -0.408 (a slight forward lean), ankles and hip_roll
# neutral, right leg mirrored about the sagittal plane. neck/head are
# intentionally absent so the head stays under head_pose command control —
# a transient head assist during a transition is allowed.
SITTING_TARGET_OVERRIDES = {
    1: 0.0,       # left  hip_roll   (HOME -0.0873)
    2: -0.4079,   # left  hip_pitch  (HOME -0.4579)
    3: 1.35,      # left  knee       (HOME -0.0049)
    4: 0.0,       # left  ankle      (HOME +0.4530)
    10: 0.0,      # right hip_roll   (HOME +0.0873)
    11: 0.4079,   # right hip_pitch  (HOME +0.4579)
    12: -1.35,    # right knee       (HOME +0.0049)
    13: 0.0,      # right ankle      (HOME -0.4530)
}

_LEG_JOINTS = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]

# Trunk height targets (m) — measured, see the module docstring.
STAND_Z = 0.111
SIT_Z = 0.058

# Upright gating window for ``upright_while_tall``: full upright incentive above
# STAND_UPRIGHT_Z, fading to zero at SIT_UPRIGHT_Z (once the sit is committed).
# Blocks the "tip backward while still high" descent exploit; the always-on
# upright_linear floor covers the seated regime.
STAND_UPRIGHT_Z = 0.095
SIT_UPRIGHT_Z = 0.070

# Target-ramp duration (s): the command term slews an internal STAND<->SIT
# target blend at a constant rate, and the posture rewards track the MOVING
# target. THE anti-crash mechanism. With a binary target, arriving early pays
# the full goal jackpot for every step saved while the linear speed caps only
# integrate to a bounded excess-distance cost, so an instant drop wins by
# several times. With the ramp, being AHEAD of the setpoint scores ~0 on the
# height/composite stack for the rest of the ramp, so tracking the slow
# setpoint is the argmax and the caps stay as overshoot backstops.
# The 53 mm of travel over 1.5 s is ~0.035 m/s, still under both backstops.
# 1.5 instead of 2.0: it matches the 1.5 s slot-switch ramp the deployment
# harness (scripts/infer_onnx_viser.py SWITCH_RAMP_S) applies, so the trained
# glide and the demo's expected latency are the same number.
POSTURE_RAMP_S = 1.5

# The RISE gets its own, much shorter ramp. WHY: 1.5 s is the anti-crash pace
# for a descent, where gravity supplies the speed. The rise is the opposite:
# measured, it is a 0.4-0.7 s ballistic stroke (the released policy apexes at
# 0.099 m 0.44 s after the flip, scripts/probe_closed_loop.py sit-trace; the
# parameterised-schedule search scripts/measure_sit_stand_reach.py finds its
# best lifts in the same window), and a setpoint that crawls at 0.035 m/s puts
# the rewarded target BELOW the duck exactly at the moment it is over the heels
# — the height/composite stack then scores ~0 on the only part of the stroke
# where the trunk actually moves, and posture_stillness's ramp-done gate is
# still shut, so holding the top pays nothing either. 0.5 s is the measured
# stroke time, rounded up; it is NOT a speed limit (the speed backstops are
# MAX_RISE_SPEED and they stay late and loose), it only decides when the goal
# stops being "ahead of schedule".
POSTURE_RAMP_UP_S = 0.5

# Height (m) the MECHANISM can hold after a seated start, measured with the two
# scripts above: 0.094-0.099 for the released policy, 0.103-0.108 for the best
# open-loop schedules. STAND_Z (0.111) is the height of a robot that SPAWNED
# standing; it is not reachable from the seated keyframe with the feet where the
# sit puts them, so the rise goal is stated at the reachable band instead.
STAND_REACH_Z = 0.098

# Bottom of the attainment ladder (m). The rise is not one move: sit-trace on
# a trained checkpoint shows a PHASE-1 hip back-swing that lifts the trunk from
# the seated 0.058 to ~0.070 m while the knees are still folded, and only then
# a phase-2 (hips back towards HOME, knees uncurling to ~0.5) that carries it to
# 0.095+. 0.066 sits a hair above the seated rest height and clearly below that
# phase-1 apex, so "start lifting" is already on the pay scale and every mm
# between the seat and the stand is worth the same. A hard gate at the top
# instead (this constant used to be STAND_UPRIGHT_Z = 0.095) leaves the whole
# reachable range at exactly zero — measured on run 2026-11-14_18-31-18: iter
# 500 still 0.0 % crossings from a seated spawn (apex max 0.0720 m) while the
# logged term climbed to 1.42 purely off envs that spawned standing.
STAND_LIFT_FLOOR_Z = 0.066

# Vertical-speed backstops (m/s). The rise cap is looser (rising against
# gravity needs some momentum to get over the heels) and is only introduced by
# curriculum once the rise has been discovered.
# 2026-11 checkpoint sweep: 0.08 was BELOW the burst the heel-crossing actually
# needs, and arming the cap at 2000/3000 iters is what took the rise away again
# — ``posture_composite`` went 1.49 @ iter 1068 -> 0.60 @ 2706 and no later
# checkpoint could stand back up (closed-loop: 40 s from a seated start, z
# stalled at 0.067). A cap that sits under the only working speed is a speed
# LIMIT, and the limit was the failure. Both numbers are now backstops above
# the working speed; the pace comes from the setpoint ramp (being ahead of it
# scores ~0 on the height stack), which is the real gentleness mechanism.
MAX_DESCENT_SPEED = 0.06
MAX_RISE_SPEED = 0.15

# Pushes are kept weak and late: a push mid-transition tips the robot into
# configurations it cannot recover from before the motions have consolidated.
VELOCITY_PUSH_RANGE = (-0.3, 0.3)


def make_microduck_sitstand_env_cfg(
    play: bool = False,
    rough: bool = False,
) -> ManagerBasedRlEnvCfg:
    # ``rough`` is handled entirely by the velocity base: terrain grid, softened
    # box contacts, solver budget and terrain-relative spawn heights. The 61D
    # actor observation does not change, so a rough checkpoint exports to the same
    # ``sitstand.onnx`` slot as a flat one.
    cfg = make_microduck_velocity_env_cfg(play=play, rough=rough)

    if rough:
        # mjlab's terrain curriculum grades a patch by DISTANCE WALKED, and this
        # task never walks -- every env would be judged "too slow", demoted to row 0
        # and the rough run would quietly collapse back onto the flattest rung of
        # every column. Drop the term and instead seed the envs across ALL rows once,
        # statically: that is the difficulty mix a stationary task can train on.
        cfg.curriculum.pop("terrain_levels", None)
        cfg.scene.terrain.max_init_terrain_level = None

    #---------------------------- Robot / solver ---------------------
    cfg.scene.entities = {"robot": MICRODUCK_ALLCOLLISION_ROBOT_CFG}
    cfg.episode_length_s = EPISODE_LENGTH_S

    # Seated + fallen poses put trunk, legs and head in close contact with the
    # ground. The default contact budget overflows there ("nefc overflow -
    # please increase njmax"), which NaNs out the descent attempt itself: the
    # policy learns to sit, then unlearns it. nconmax / njmax live on
    # SimulationCfg, not on MujocoCfg.
    cfg.sim.nconmax = 200
    cfg.sim.njmax = 1024
    cfg.sim.mujoco.iterations = 30
    cfg.sim.mujoco.ls_iterations = 50

    #---------------------------- Command: posture flag --------------
    # Replaces the velocity command in the twist slot. The three-slot width is
    # unchanged, so the 61D contract holds; "stand" is the all-zero command.
    base_command = cfg.commands["twist"]
    cfg.commands["twist"] = mdp.SitStandCommandCfg(
        resampling_time_range=POSTURE_DWELL_S,
        debug_vis=False,
        entity_name=base_command.entity_name,
        heading_command=False,
        rel_standing_envs=0.0,
        rel_heading_envs=0.0,
        ranges=mjlab_mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(0.0, 0.0),
            lin_vel_y=(0.0, 0.0),
            ang_vel_z=(0.0, 0.0),
            heading=None,
        ),
        sit_prob=SIT_PROB,
        ramp_s=POSTURE_RAMP_S,
        ramp_up_s=POSTURE_RAMP_UP_S,
        sit_z=SIT_Z,
        stand_z=STAND_Z,
    )

    #---------------------------- Rewards: drop the gait stack -------
    for name in [
        "track_linear_velocity",
        "track_angular_velocity",
        "air_time",
        "foot_clearance",
        "foot_swing_height",
        "foot_slip",
        "pose",
    ]:
        cfg.rewards.pop(name, None)

    # feet_distance / no_stepping read the twist slot to decide whether the
    # robot "should be walking"; with a posture flag in that slot the test is
    # meaningless (a SIT command looks like full speed). Both are gait-width
    # terms for walking, and the seated pose legitimately brings the feet
    # together, so they are switched off here.
    cfg.rewards["no_stepping"].weight = 0.0
    cfg.rewards["feet_distance"].weight = 0.0

    # The base "upright" Gaussian is replaced by the two-layer upright stack
    # (always-on linear floor + height-gated booster) below.
    cfg.rewards.pop("upright", None)

    # Head tracking is kept but light: the head may transiently assist a
    # transition, and the goal state demands the commanded head pose through
    # posture_composite's head factor.
    #
    # 0.75 -> 1.5 (2026-11). The finished 2500-iteration run localises a
    # regression that is NOT the rise backstop: posture_composite slid
    # 1.15 (iter 1500) -> 0.61 (iter 2499) while every physical posture term got
    # BETTER (posture_height 0.703 -> 0.725, upright_linear 2.04 -> 2.24,
    # posture_stillness 0.51 -> 0.60) and rise_speed charged only -0.0001. What
    # actually moved is the head: head_pose_bias -0.19 -> -0.81 and
    # head_pose_tracking 0.68 -> 0.47, i.e. a double loss, as soon as the
    # inherited head_pose_range curriculum reached HEAD_POSE_RANGE_FINAL at iter
    # 2000 (5 of the run's last 500 iterations to adapt). Tracking was the term
    # being starved, so it now carries the command-authority signal outright.
    cfg.rewards["head_pose_tracking"].weight = 1.5

    # head_pose_bias is INHERITED from the velocity env (curriculum 0 -> 1.0 @
    # iter 600 -> 3.0 @ 1200) and taxes any neck/head deviation from the
    # commanded head pose. Production carries no such term and documents why: "no
    # head-ground contact penalty here (unlike the sit env). Using the head as a
    # third support point during transitions is explicitly allowed"
    # (microduck_rl/src/mjlab_microduck/tasks/microduck_sitstand_env_cfg.py). On
    # this model nothing is passively stable, so a deviation tax is a tax on
    # whatever the balance controller happens to need at that instant.
    #
    # Switched off on that reading, then MEASURED (2026-11-14, seated spawn +
    # STAND for the whole episode, same env and physics for every row, 256 envs
    # via scripts/probe_closed_loop.py sit-rise):
    #   official sitstand.onnx           apex max 0.1206 m, 73.8 % above 0.095 m
    #     -> the rise IS reachable here (the tutorial model is 768 g vs official
    #        737 g, a 4 % authority difference, not the cause)
    #   our recipe WITH the bias on      apex max 0.0719 m,  0.0 % above 0.095 m
    #   our recipe with the bias OFF     apex max 0.0700 m,  0.0 % above 0.095 m
    # The last row is the honest part: the tax was real but deleting it was NOT
    # sufficient, and the "the rise is a head/trunk counterweight swing" story
    # that used to sit in this comment is FALSE. The joint-by-joint trace shows
    # trunk tilt under 3 deg and a 0.15 rad neck excursion at the apex; the
    # mechanism is the hip swing and knee uncurl in the module docstring. The two
    # blockers that survived that measurement are the symmetric target ramp
    # (POSTURE_RAMP_UP_S below) and a destination height a seated start cannot
    # hold (stand_attainment below).
    #
    # Anti-plank protection stays where production puts it --
    # posture_composite and posture_stillness are both ~0 at plank tilt/height,
    # so a head-on-the-floor plank cannot out-earn either rest state.
    cfg.rewards["head_pose_bias"].weight = 0.0
    cfg.curriculum.pop("head_pose_bias_weight", None)

    #---------------------------- Rewards: posture stack -------------
    # Positive task mass ~12 plus the 5.0 transition bootstrap below (~17),
    # matching the velocity env so the shared sim2real regularisers act at the
    # same relative strength (transfer lesson).
    cfg.rewards["posture_pose_legs"] = RewardTermCfg(
        func=mdp.posture_pose_match,
        weight=4.0,
        params={
            "command_name": "twist",
            "std": 0.5,
            "joint_indices": _LEG_JOINTS,
            "sit_overrides": SITTING_TARGET_OVERRIDES,
        },
    )
    # L1 bootstrap: constant gradient toward the commanded pose.
    cfg.rewards["posture_pose_l1"] = RewardTermCfg(
        func=mdp.posture_pose_l1,
        weight=1.0,
        params={
            "command_name": "twist",
            "joint_indices": _LEG_JOINTS,
            "sit_overrides": SITTING_TARGET_OVERRIDES,
        },
    )
    # Two-layer height Gaussian: the wide layer pulls across the 53 mm travel,
    # the sharp layer keeps a real gradient for the final centimetre.
    cfg.rewards["posture_height"] = RewardTermCfg(
        func=mdp.posture_height_gaussian,
        weight=1.0,
        params={
            "command_name": "twist",
            "sit_z": SIT_Z,
            "stand_z": STAND_Z,
            "std": 0.04,
        },
    )
    cfg.rewards["posture_height_sharp"] = RewardTermCfg(
        func=mdp.posture_height_gaussian,
        weight=1.0,
        params={
            "command_name": "twist",
            "sit_z": SIT_Z,
            "stand_z": STAND_Z,
            "std": 0.015,
        },
    )
    # The transition driver: resting in the WRONG posture charges a constant
    # per-step cost (~|delta z| = 53 mm), which is what makes "ignore the
    # command" net-negative in both directions.
    cfg.rewards["posture_height_l1"] = RewardTermCfg(
        func=mdp.posture_height_l1,
        weight=6.0,
        params={
            "command_name": "twist",
            "sit_z": SIT_Z,
            "stand_z": STAND_Z,
        },
    )
    # Rise bootstrap: destination-only rewards have zero gradient at zero
    # motion, so "stay seated and eat the L1" is a local optimum. Paying for the
    # upward motion itself makes any attempt immediately positive. Gated just
    # ABOVE STAND_Z so the last centimetres still count, and zero under a SIT
    # command so it can never fight the descent.
    #
    # WEIGHT 0.75 -> 3.0 (2026-11): the same arithmetic that took posture_motion
    # from 1.5 to 5.0. At 0.75 a genuine 0.1 m/s rise earns
    # 0.75 * (0.1 / 0.15) = 0.5 per second while a parked rest pose earns ~9, so
    # the term could never compete for the part of the stroke where the trunk
    # DOES move (the last ~0.4 s of the rise, over the heels). With
    # head_pose_bias switched off above, this is now the ONLY term that pays for
    # upward trunk motion, and it has to carry the endgame: the official model in
    # this physics gets the trunk up but does not keep it there -- 73.8 % of 256
    # envs cross 0.095 m while only ~5 % are still standing at the end of the
    # episode (scripts/probe_closed_loop.py sit-rise). The centimetres above the
    # heels are where the reward has to be loudest, not where it has to stop
    # paying (and see stand_attainment below: paying for the MOTION alone is what
    # left the 2500-iteration run at 0.0 % crossings).
    # NOT farmable by bobbing: the function pays only while vz > 0 and z stays
    # below STAND_Z + 0.014; a seated bob is bounded by the measured seated reach
    # (apex mean 0.066 / p90 0.069 m over 2048 parameterised strokes,
    # scripts/measure_sit_stand_reach.py) so the paid half of a cycle is worth
    # ~1/step at realistic speeds and the return half is charged by descent_speed
    # (10 -> 15 by curriculum, exempt only under 0.06 m/s), while a COMPLETED
    # posture pays the ~9-13/step rest stack for the remaining 3-5 s of the
    # dwell. Finishing the rise strictly dominates pumping it.
    cfg.rewards["rise_bootstrap"] = RewardTermCfg(
        func=mdp.posture_rise_bootstrap,
        weight=3.0,
        params={
            "command_name": "twist",
            "max_height": STAND_Z + 0.014,
            "max_vz": MAX_RISE_SPEED,
        },
    )

    # STAND_ATTAINMENT: the hold-side companion to rise_bootstrap, and the term
    # that the 2026-11-14 mechanism measurements demanded. Two facts from
    # scripts/probe_closed_loop.py sit-trace (released policy, seated spawn,
    # STAND all episode) and scripts/measure_sit_stand_reach.py (2048
    # parameterised open-loop strokes in the same physics):
    #
    #   * the crossing EXISTS: apex 0.094-0.099 m at t = 0.44 s for the released
    #     policy, 0.103-0.108 m for the best schedules;
    #   * it is not KEPT: the same envs sink back to z = 0.053 m within 0.2 s,
    #     legs straight and hips at HOME, because from a seated start the HOME
    #     leg pose is a crouch, not a stand — the pose stack is FULLY satisfied
    #     there (the logged posture_pose_legs of a stalled run is 3.35 of a
    #     possible 4.0) while the height stack, being Gaussian on STAND_Z =
    #     0.111, pays ~0.03.
    #
    # So every destination term in the stack points at a height the seated
    # start cannot hold, and the transient crossings that DO happen are worth
    # ~0.1 s of nothing. This term pays on the LADDER from STAND_LIFT_FLOOR_Z
    # (seated rest, pays 0) up to STAND_REACH_Z (pays full, 32 mm of linear
    # slope), gated on trunk upright so a plank or a flop collects nothing,
    # zero under a SIT command so it can never fight the descent, and — unlike
    # the vz bootstrap — paid at ZERO velocity, because holding is the
    # behaviour under reward here. Saturating at the reachable band is what
    # keeps it unfarmable by hopping: extra height beyond it earns exactly
    # nothing more, while the hop itself pays action_rate, gentle_motion and
    # (from iter 1600) the rise backstop.
    #
    # THE SLOPE HAS TO REACH DOWN TO PHASE 1. The first version of this term
    # gated at 0.095 with a 3 mm band — a step function — and it failed exactly
    # the way step functions do: the policy learned the phase-1 hip swing (z
    # 0.0676 -> 0.0700, its best moment) and then abandoned it, because nothing
    # between 0.070 and 0.095 paid anything and the phase-2 target was 25 mm of
    # zero-gradient exploration away. A 30 mm climb has to be bought per
    # centimetre. WEIGHT 8.0 follows the same arithmetic as before, on the new
    # band: at the stalled crouch the positive stack is worth ~6.2/s (legs at
    # HOME pay the pose terms, nothing pays height), a held stand pays ~11.8/s
    # of that stack plus 8.0/s here = ~19.8/s, i.e. three times the crouch, and
    # it still stays inside the ~17/s of task mass the sim2real regularisers
    # are tuned against.
    cfg.rewards["stand_attainment"] = RewardTermCfg(
        func=mdp.posture_stand_attainment,
        weight=8.0,
        params={
            "command_name": "twist",
            "floor_z": STAND_LIFT_FLOOR_Z,
            "full_z": STAND_REACH_Z,
            "upright_std": 0.40,
        },
    )

    # The transition bootstrap that actually has a gradient at the stuck state.
    # WHY THIS EXISTS: the 2026-11-12/13 checkpoint sweep (0 -> 14400 iter, every
    # 500th export, closed-loop in scripts/infer_onnx_viser.py --headless) found
    # NO checkpoint able to stand back up from a seated start, and
    # ``rise_bootstrap`` pinned at ~0.002 for all 14400 iterations — the trunk
    # never moved upward once. A vz-based bootstrap cannot fix that: the first
    # centimetre of a rise is knee extension, and knee extension does not lift
    # the trunk until the duck is over its heels, so the reward the policy needs
    # to take the first step only appears after the hard part is already over.
    # This term pays for the joint CLOSURE RATE instead, one-sided (a return
    # stroke earns nothing) and faded out by an error-magnitude gate so neither
    # rest state earns anything. Kept at a constant weight from step 0: it is the
    # discovery driver, and a step-keyed curriculum for it would be skipped
    # entirely by --agent.resume (see the rise_cap comment below).
    # Symmetric by construction: it drives the descent too (that direction already
    # exists in some checkpoints, so this mostly buys it a firmer, earlier gradient).
    #
    # WEIGHT 1.5 -> 5.0 (2026-11): at 1.5 the term logged ~0.106 raw, i.e.
    # ~0.16/step, while the stack pays ~9/step once it is parked in either rest
    # pose. A half-finished, noisy attempt additionally pays action_rate and the
    # height L1, so the only robust gradient direction was "stay where you are".
    # The discovery driver has to be worth several units per step for the whole
    # ~1.5 s of the stroke — that is what makes the attempt, not the rest pose,
    # the locally attractive move while the skill is still being found. The
    # max_rate / travel caps keep it unfarmable at rest (both factors go to 0 at
    # the commanded pose), so raising the weight raises the transition, not a
    # wobble tax loophole.
    cfg.rewards["posture_motion"] = RewardTermCfg(
        func=mdp.posture_motion_bootstrap,
        weight=5.0,
        params={
            "command_name": "twist",
            "sit_overrides": SITTING_TARGET_OVERRIDES,
            "joint_indices": _LEG_JOINTS,
            # 1.0 rad/s is ~1.5x the pace the 1.5 s DESCENT ramp asks for (knee
            # travels 1.35 rad), so a correctly paced glide scores ~0.7 and a
            # whip cannot out-earn it. The 0.5 s RISE ramp is deliberately
            # faster than this cap: the rise saturates the rate factor and is
            # paid full for the whole stroke, which is the point — the descent
            # already exists and needs pacing, the rise does not exist and
            # needs attempts.
            "max_rate": 1.0,
            # Error normalisation: the knee's 1.35 rad saturates the gate, the
            # hip_yaw / hip_roll slivers (~0.05-0.09 rad) stay near zero and
            # cannot dominate the mean.
            "travel": 0.5,
        },
    )

    #---------------------------- Rewards: gentleness ----------------
    # NOTE the POSITIVE weights: these three helpers already return a negative
    # value, so a negative weight would double-negate them into a reward for
    # violence (this exact bug trained a crash-sitting, butt-hopping policy in
    # the source repo). After any weight change, check that the logged
    # Episode_Reward/<term> stays <= 0.
    cfg.rewards["descent_speed"] = RewardTermCfg(
        func=mdp.trunk_downward_velocity_penalty,
        weight=10.0,
        params={
            "max_down_vel": MAX_DESCENT_SPEED,
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
        },
    )
    cfg.rewards["rise_speed"] = RewardTermCfg(
        func=mdp.trunk_upward_velocity_penalty,
        weight=0.0,  # introduced by curriculum once the rise exists
        params={
            "max_up_vel": MAX_RISE_SPEED,
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
        },
    )
    cfg.rewards["gentle_motion"] = RewardTermCfg(
        func=mdp.trunk_vertical_accel_penalty,
        weight=0.05,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",))},
    )

    #---------------------------- Rewards: rest quality --------------
    cfg.rewards["upright_linear"] = RewardTermCfg(
        func=mdp.body_upright_linear,
        weight=2.5,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",))},
    )
    cfg.rewards["upright_while_tall"] = RewardTermCfg(
        func=mdp.upright_while_tall,
        weight=1.5,
        params={
            "height_low": SIT_UPRIGHT_Z,
            "height_high": STAND_UPRIGHT_Z,
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
        },
    )
    # "Rest quietly, upright, at the commanded height" as an explicit peak.
    cfg.rewards["posture_stillness"] = RewardTermCfg(
        func=mdp.posture_stillness,
        weight=2.0,
        params={
            "command_name": "twist",
            "sit_z": SIT_Z,
            "stand_z": STAND_Z,
            "band_full": 0.012,
            "band_zero": 0.03,
            "vel_std": 0.05,
            "tilt_full_deg": 25.0,
            "tilt_zero_deg": 60.0,
        },
    )
    # Multiplicative goal score (height x upright x pose x head): a deficiency
    # in any factor collapses the term, so partial-sum compromises (plank, flop,
    # lean, park-one-cm-short) never pay. The head factor is what keeps the
    # head from dangling to the floor at rest.
    cfg.rewards["posture_composite"] = RewardTermCfg(
        func=mdp.posture_composite,
        weight=3.0,
        params={
            "command_name": "twist",
            "sit_overrides": SITTING_TARGET_OVERRIDES,
            "joint_indices": _LEG_JOINTS,
            "sit_z": SIT_Z,
            "stand_z": STAND_Z,
            "height_std": 0.03,
            "upright_std": 0.40,
            "pose_std": 0.40,
            # 0.40 -> 0.60: this factor is MULTIPLICATIVE on the head tracking
            # error, and the final head command envelope is +-1.10/1.10/1.40/
            # 0.31 rad. A 0.40 std scores any large-but-correct head sweep close
            # to zero, so widening the commands silently de-weighted the whole
            # posture goal. 0.60 keeps "head frozen at HOME while commanded"
            # penalised without taxing a sweep that is still learning.
            "head_std": 0.60,
        },
    )

    # Anti-jitter, phased in once both transition motions exist.
    cfg.rewards["joint_torque_rate_l2"] = RewardTermCfg(
        func=mdp.joint_torque_rate_l2,
        weight=0.0,
    )

    #---------------------------- Events -----------------------------
    cfg.events["reset_action_history"] = EventTermCfg(
        func=mdp.reset_action_history,
        mode="reset",
    )

    # Standing reset height: just above the measured equilibrium.
    cfg.events["reset_base"].params["pose_range"]["z"] = (0.11, 0.12)

    # Reset-state mix: half standing, half already seated (keyframe + noise).
    # Combined with the independent 50/50 posture command this trains all four
    # (start state x command) cases and hands the policy both goal states'
    # values directly.
    cfg.events["set_ground_state"] = EventTermCfg(
        func=mdp.set_random_ground_state,
        mode="reset",
        params={
            "face_down_prob": 0.0,
            "face_up_prob": 0.0,
            "sitting_prob": 0.5,
            "standing_prob": 0.5,
            "sitting_joint_overrides": SITTING_TARGET_OVERRIDES,
            "sitting_joint_noise_std": 0.10,
            "sitting_tilt_max": math.radians(8),
            "sitting_z_min": 0.05,
            "sitting_z_max": 0.07,
            "standing_z_min": 0.11,
            "standing_z_max": 0.12,
        },
    )

    # Pushes off at step 0 and ramped late (see the push_magnitude curriculum).
    cfg.events["push_robot"].params["velocity_range"] = {
        "x": (0.0, 0.0),
        "y": (0.0, 0.0),
    }

    #---------------------------- Terminations -----------------------
    # No fall termination: a wobble or tip during a transition must play out so
    # the policy experiences the impact and upright costs instead of getting a
    # truncated (free) episode.
    cfg.terminations.pop("fell_over", None)
    cfg.terminations["nan_state"] = TerminationTermCfg(
        func=mdp.robot_state_is_nan,
        time_out=False,
        params={"sensor_names": ("feet_ground_contact",)},
    )

    #---------------------------- Curriculum ------------------------
    # TIMING BUDGET. Every stage below is written against a 2500-iteration run
    # (the production released policies are all in the ~2000-iteration range),
    # so the old velocity-inherited schedule is compressed ~2x. Two rules the
    # 2026-11 run paid for and that the compressed schedule must keep:
    #   1. nothing may TAX the transition while it is being discovered -- the
    #      rise appears by iter ~1000 (posture_composite 1.49 @ 1068) and the
    #      old rise cap at 2000/3000 deleted it again (0.60 @ 2706);
    #   2. the polish terms still have to arrive, or the behaviour stays jittery
    #      and will not transfer, so they land between iter 600 and 1600 rather
    #      than never.
    # The velocity recipe's staged curriculum rewrites the twist command
    # ranges and re-arms the gait bonuses: not applicable to a posture task.
    cfg.curriculum.pop("staged_curriculum", None)

    cfg.curriculum["push_magnitude"] = CurriculumTermCfg(
        func=mdp.push_curriculum,
        params={
            "event_name": "push_robot",
            "push_stages": [
                {"step": 0, "velocity_range": {"x": (0.0, 0.0), "y": (0.0, 0.0)}},
                {"step": 500 * NUM_STEPS_PER_ENV, "velocity_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05)}},
                {"step": 800 * NUM_STEPS_PER_ENV, "velocity_range": {"x": (-0.10, 0.10), "y": (-0.10, 0.10)}},
                {"step": 1100 * NUM_STEPS_PER_ENV, "velocity_range": {"x": (-0.20, 0.20), "y": (-0.20, 0.20)}},
                {"step": 1400 * NUM_STEPS_PER_ENV, "velocity_range": {"x": VELOCITY_PUSH_RANGE, "y": VELOCITY_PUSH_RANGE}},
            ],
        },
    )

    # action_rate ramp, the velocity task's shape compressed. Stops one stage
    # short of -1.0 on purpose: with the task mass now ~17 instead of ~13.5,
    # -0.8 is the same task:regulariser ratio the well-transferring velocity
    # run used, and every further unit of this tax comes straight off the value
    # of a fast stroke.
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=mdp.reward_weight,
        params={
            "reward_name": "action_rate_l2",
            "weight_stages": [
                {"step": 0, "weight": -0.1},
                {"step": 300 * NUM_STEPS_PER_ENV, "weight": -0.2},
                {"step": 600 * NUM_STEPS_PER_ENV, "weight": -0.4},
                {"step": 900 * NUM_STEPS_PER_ENV, "weight": -0.6},
                {"step": 1200 * NUM_STEPS_PER_ENV, "weight": -0.8},
            ],
        },
    )

    # Descent cap tightening: discover the sit under magnitude 10 (a crash-sit
    # is already net-negative there), then tighten. 20 -> 15: the cap itself
    # moved from 0.05 to 0.06 m/s so the fast-but-controlled sit the deployment
    # wants (~2 s glide) is not taxed; the product stays in the same range.
    cfg.curriculum["descent_speed_weight"] = CurriculumTermCfg(
        func=mdp.reward_weight,
        params={
            "reward_name": "descent_speed",
            "weight_stages": [
                {"step": 0, "weight": 10.0},
                {"step": 500 * NUM_STEPS_PER_ENV, "weight": 15.0},
            ],
        },
    )

    # Rise backstop: introduced only AFTER the rise motion exists, and now a
    # single late, gentle stage. The previous recipe armed a 0.08 m/s limit at
    # 2000 (weight 5) and 3000 (weight 10) and both runs lost the rise right
    # there -- an explosive stand-up is worth (weight x excess speed) per step,
    # which at 10 x 0.1 = 1/step is more than the whole transition bootstrap
    # pays, so the rational policy stops rising. With the backstop at 0.15 m/s
    # the working speed is untaxed and only a real launch off the ground gets
    # charged.
    #
    # MEASURED HARMLESS (2026-11, full 2500-iteration run): with this stage
    # armed from iter 1600 the term logged -0.0001 per step to the end, i.e. the
    # policy never once exceeded 0.15 m/s, and the late posture_composite drop
    # was NOT it (see head_pose_tracking / head_std). Do not read a
    # composite dip around iter 1600-1800 as this backstop firing again; check
    # the head terms first.
    cfg.curriculum["rise_speed_weight"] = CurriculumTermCfg(
        func=mdp.reward_weight,
        params={
            "reward_name": "rise_speed",
            "weight_stages": [
                {"step": 0, "weight": 0.0},
                {"step": 1600 * NUM_STEPS_PER_ENV, "weight": 4.0},
            ],
        },
    )

    cfg.curriculum["torque_rate_weight"] = CurriculumTermCfg(
        func=mdp.reward_weight,
        params={
            "reward_name": "joint_torque_rate_l2",
            "weight_stages": [
                {"step": 0, "weight": 0.0},
                {"step": 600 * NUM_STEPS_PER_ENV, "weight": -5e-4},
                {"step": 1000 * NUM_STEPS_PER_ENV, "weight": -1e-3},
            ],
        },
    )

    # Head command envelope, OVERRIDDEN from the velocity task's 5-stage ramp.
    # The inherited schedule only reaches HEAD_POSE_RANGE_FINAL at iter 2000 of
    # this run's 2500, and the finished run shows what that costs: the policy
    # spends its last 500 iterations discovering that big head commands exist,
    # loses head_pose_tracking (0.68 -> 0.47) and pays head_pose_bias 4x harder
    # (-0.19 -> -0.81), with posture_composite dragged down with it because the
    # two share the head factor. Walking gets away with the slow ramp because it
    # runs far longer; a 2500-iteration posture task does not. Fully open by
    # iter 1200 leaves 1300 iterations to actually consolidate the sweep.
    cfg.curriculum["head_pose_range"] = CurriculumTermCfg(
        func=mdp.pose_command_range_curriculum,
        params={
            "command_name": "head_pose",
            "range_stages": [
                {"step": 0, "ranges": ((-0.05, 0.05), (-0.05, 0.05), (-0.07, 0.07), (-0.015, 0.015))},
                {"step": 400 * NUM_STEPS_PER_ENV, "ranges": ((-0.17, 0.17), (-0.17, 0.17), (-0.21, 0.21), (-0.047, 0.047))},
                {"step": 800 * NUM_STEPS_PER_ENV, "ranges": ((-0.39, 0.39), (-0.39, 0.39), (-0.49, 0.49), (-0.11, 0.11))},
                {"step": 1200 * NUM_STEPS_PER_ENV, "ranges": HEAD_POSE_RANGE_FINAL},
            ],
        },
    )

    #---------------------------- Play mode --------------------------
    if play:
        # Both rest states reachable by hand: flip the flag every few seconds
        # from a seated or standing start.
        cfg.commands["twist"].resampling_time_range = (4.0, 4.0)
        cfg.commands["twist"].sit_prob = 0.5
        cfg.events["push_robot"].params["velocity_range"] = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
        }

    return cfg


MicroduckSitStandRlCfg: RslRlOnPolicyRunnerCfg = deepcopy(MicroduckVelocityRlCfg)
MicroduckSitStandRlCfg.experiment_name = "mjlab_microduck_sitstand"
MicroduckSitStandRlCfg.wandb_project = "mjlab_microduck_sitstand"
# 2500 iterations, ~3x denser checkpointing than the old 12k / 500 schedule.
# The previous run proved the budget is not the binding constraint: every
# curriculum stage now lands by iter 1600, the transition bootstrap is on from
# step 0 and the rise was already visible by iter ~1000, so the remaining ~900
# iters are consolidation + the late polish stages. With save_interval 250 the
# best checkpoint can be picked from a closed-loop sweep instead of trusting
# the last one.
MicroduckSitStandRlCfg.max_iterations = 2_500
MicroduckSitStandRlCfg.save_interval = 250

# Rough-terrain twin: same recipe, own log directory (see the velocity cfg's
# MICRODUCK_ROUGH_TERRAINS_CFG for what "rough" means here).
MicroduckSitStandRoughRlCfg: RslRlOnPolicyRunnerCfg = deepcopy(MicroduckSitStandRlCfg)
MicroduckSitStandRoughRlCfg.experiment_name = "mjlab_microduck_sitstand_rough"
MicroduckSitStandRoughRlCfg.wandb_project = "mjlab_microduck_sitstand_rough"
