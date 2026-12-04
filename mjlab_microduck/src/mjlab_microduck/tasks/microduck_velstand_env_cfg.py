# Copyright 2026 Marc Duclusaud

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:

#     http://www.apache.org/licenses/LICENSE-2.0

"""Microduck VelStand task — walking and fall recovery in ONE policy.

This is the "walk layer + a recovery layer bolted on top" recipe the reference
repo arrived at after seven training runs, rebased verbatim on this package's
proven walking recipe. Everything the good walker has — tracking weights, the
turn-in-place and standing buckets, air-time stepping, command ramps, domain
randomisation, the 61D observation — flows in by construction, because the base
is :func:`make_microduck_velocity_env_cfg` and this file only ADDS a gated
recovery layer plus the termination choreography around it.

Why not train recovery separately and route between two policies? Because the
deployed duck would then need a third ONNX that is only correct in the states
the other two never visit, and a walk policy that is never trained against its
own failures keeps failing. One policy walks, falls, and gets up inside the same
episode, and the runtime slot it exports into replaces both ``walk.onnx`` and
the recovery behaviour (see the deployment-side ``velstand`` slot).

Design (the four lessons the reference runs paid for, restated for this print):

  * GATE POSITIVE REWARDS ON TILT ONLY. Every run that gated a recovery reward
    on a LOW trunk ended up farming it from some comfortable pose — sitting
    (z ~ 0.058 here), lying flat, a head-tripod lean. "Gating a positive reward
    on a bad state rewards entering the state." Past 40 deg of trunk tilt you
    are genuinely toppled and no comfortable pose reaches it, so
    ``REWARD_GATE_TILT_DEG`` is the only arming condition for the recovery
    layer, and the two orientation/height progress terms are POTENTIAL-BASED
    (a per-step delta): rising pays, falling charges, holding anything pays
    exactly zero. That makes them unfarmable by construction and also pays for
    catching a stumble mid-walk.
  * A FALL MUST STOP ENDING THE EPISODE — BUT NOT BECOME FREE. Phase 1 keeps
    the walk recipe's fall termination so the gait is trained first; from
    ``FELL_OVER_DISABLE_ITER`` the termination is switched off and a stumble
    becomes recovery data. ``fallen_too_long`` is the backstop: a failed
    attempt is recycled after one honest window instead of farming the recovery
    terms for the full 20 s episode (the reference audit of its own abandoned
    design measured only ~25 % clean walking experience, and this is the term
    that fixes that).
  * THE LAST MILE NEEDS DATA, NOT JUST A GRADIENT. A prone birth spends most of
    its fallen window getting TO a deep crouch and is recycled right there, so
    the crouch -> stand mile never becomes on-policy. ``crouch_prob`` resets a
    slice of envs directly into random mid-recovery crouches — a reverse
    curriculum, dense from step 0.
  * TIMING BEATS MAGNITUDE. The tax/bounty economics must NOT switch on before
    the walk is stable and before the prone births exist: a per-step tax on
    being fallen, paid for episodes the policy cannot yet finish, teaches
    "avoid tilt at all costs" and freezes the batch in a crouch (reference
    run-3) or spends the whole PPO capacity on the easy crouch slice while prone
    recovery collapses (run-6, which turned everything on 400 iterations too
    early). Hence ``RECOVERY_ECON_KICKIN_ITER`` = 1200, with the prone ramp
    starting after it.

Deviations from the reference recipe, all deliberate and each explained at its
use site:

  * the fall termination in THIS package's walk recipe is the terrain-relative
    height test (``root_height_below_terrain_minimum``), not
    ``bad_orientation``, so the Phase 1 -> 2 switch stages ``minimum_height``
    instead of ``limit_angle``;
  * the robot is ``MICRODUCK_ALLCOLLISION_ROBOT_CFG`` (this package has no
    separate standup asset) and heights/gates come from the tutorial's own
    measurements (``STAND_Z`` = 0.111, ``RECOVERED_UP_*``, ``PRONE_Z``,
    ``MAX_RISE_HEIGHT``) rather than from the reference robot's numbers;
  * the recovery bounty stays at the reference's +10, NOT the standup env's +30:
    here it is one term inside a live walking stack, and a loud payout for
    toppling is an invitation to fall on purpose.

Terrain: both flat and rough make sense for this task (it really walks), so it
is the only tutorial task with a ``-Rough`` sibling that keeps mjlab's
terrain-difficulty curriculum — unlike the standup env, which pops it because it
never travels.

Observation contract unchanged: 61D, byte-identical to velocity / stand /
sitstand / ground_pick / roulade / ballkick. Nothing about the recovery layer
adds an actor input; the critic sees the same terms as the walk critic.
"""

from copy import deepcopy

from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg

from mjlab_microduck.robot.microduck_constants import MICRODUCK_ALLCOLLISION_ROBOT_CFG
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_sitstand_env_cfg import STAND_Z
from mjlab_microduck.tasks.microduck_standup_env_cfg import (
    FALLEN_TILT_DEG,
    MAX_RISE_HEIGHT,
    PRONE_Z,
    RECOVERED_UP_TILT_DEG,
    RECOVERED_UP_Z,
)
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    make_microduck_velocity_env_cfg,
    MicroduckVelocityRlCfg,
    NUM_STEPS_PER_ENV,
)

# ── Phase boundaries (PPO iterations; the env step counter scales by 24) ──────
# Phase 1 -> 2: the walk recipe's fall termination is switched off here, so a
# stumble stops ending the episode and becomes recovery training. Early enough
# that a few thousand iterations of fallen-state data still exist afterwards,
# late enough that the gait exists first — the reference pinned this at 500 and
# never moved it.
FELL_OVER_DISABLE_ITER = 500

# ── Fallen gates ──────────────────────────────────────────────────────────────
# REWARDS arm on tilt only (see the module docstring). The TERMINATION may also
# read trunk height because it can only cost an episode, never open a loophole:
# it is what stops a sitter (z ~ 0.058 on this print) from camping in the
# recovery reward. TERM_GATE_Z is 0.08 and NOT the walk recipe's 0.10: a
# normally wobbling stand on this robot dips to 0.084-0.096, so a 0.10 floor
# inside the fallen definition would recycle every crouch-walking explorer and
# read as "always fallen".
REWARD_GATE_TILT_DEG = FALLEN_TILT_DEG  # 40 deg, the same measured bar standup uses
TERM_GATE_Z = 0.08
TERM_GATE_TILT_DEG = 40.0

# "Recovery COMPLETE" — one definition shared by the bounty and the tax release
# so the two can never disagree (reference run-5: they did, and a deep crouch
# just under the gate became a zero-cost rest state that ended every recovery).
# Both values are the tutorial's own measurements, imported from the standup
# cfg: RECOVERED_UP_Z must sit INSIDE the policy's real standing envelope, not
# at the keyframe height (STAND_Z = 0.111 settles, a wobbling stand dips to
# 0.084-0.096), which is exactly how the reference's 0.105 bounty starved.
# The 25 deg / 0.095 m bar is also what the DEPLOYMENT router checks before it
# hands a finished recovery back to the walking slot, so training and runtime
# agree on what "up" means.

# ── Recovery economics timing ─────────────────────────────────────────────────
RECOVERY_ECON_KICKIN_ITER = 1200

# Failed-recovery backstop: continuously fallen this long -> recycle the env.
# 5 s -> 8 s is the reference run-6 fix (a face-down recovery needs the whole
# window just to reach the crouch frontier), and 8 s is also what this package's
# standup task and deployment harness give a get-up attempt.
FALLEN_TIMEOUT_S = 8.0

# The bounty needs the env to have actually BEEN down, not just to have crossed
# the gate on the way past it. The reference uses 0.5 s here and the tutorial
# standup uses 1.0 s — the extra half second exists there because the standup
# spawn is BORN MOVING (tucked legs plus 1.5-3 rad/s of pitch rate throw the duck
# through the gates in mid-air) and one launch was otherwise sold as several
# recoveries. Velstand's prone and crouch births are passive teleports at zero
# velocity, so 0.5 s is enough to reject them and it costs 4 x less of the
# arming window, which matters when the window is the 8 s above.
MIN_FALLEN_S = 0.5

# Prone + crouch init ramp (Phase 3), the reference run-7 schedule after two
# failed attempts to pull it earlier:
#   0-800     nothing: pure walking, and the fallen window is whatever natural
#             stumbles produce with the termination disabled at 500 — the tax-FREE
#             exploration window where getting up costs nothing and only the
#             dense progress terms speak (run-6 deleted this and prone recovery
#             never bootstrapped);
#   800       the crouch slice alone first: it is near-upright, harmless before
#             the economics switch on, and doubles as stand-tall data;
#   1500+     prone opens, face-down dominant (the easier half) and annealed
#             towards a belly/back split;
#   2500      capped at 45 % prone so the clean-walking share stays above ~55 %.
#             The reference's abandoned design used 2/3 prone and starved the gait.
# Tutorial smoke 2026-11-16 (iter 3799, recovery_success still 0.0): 45 %
# prone starved the walking gait (track_linear_velocity 1.28 -> 0.88) without
# ever bootstrapping a completed recovery in 2300 iters of the ramp. Halve
# the cap so the walk keeps primacy; the completion bar is relaxed below so
# partial rises can finally collect the bounty within the 5000-iter smoke.
#
# Tutorial smoke run-3 (2026-11-16, iter 5024, still recovery_success=0.0 even
# after lowering prone_prob to 0.25, raising the bounty to 25 and relaxing the
# completion bar to 35 deg / 0.085 m): the reference's ramp starts recovery
# practice at iter 800 — TOO EARLY. The walk policy has not converged by then,
# so the value function treats the fallen state as "noise on top of a still
# unstable gait" and the dense recovery gradient gets crowded out by gait
# discovery. This time: 3000 iters of pure walking, then a CROUCH-DOMINANT
# middle stage (0.35 crouch, 0.0 prone) that teaches the last-mile rise
# before ever teleporting the duck fully flat, then prone phased in over
# 5000->10000 with crouch staying at 0.30-0.35. Requires max_iterations 15000
# (the reference budget) to actually reach the prone-heavy tail — this is the
# long-budget path the 5000-iter smoke deliberately avoided.
PRONE_RAMP_STAGES = [
    # 0-3000: pure walking, no recovery spawn at all. The gait must be
    # reflex-quality before we start asking it to be recalled from a prone
    # state; every earlier attempt that interleaved prone with gait discovery
    # starved one or the other.
    {"step": 0,                        "params": {"prone_prob": 0.00, "face_down_prob": 1.00, "crouch_prob": 0.00}},
    # 3000-5000: crouch only. Crouch (z~0.07, tilt<20 deg) is the intermediate
    # state every completed prone->stand rise passes through; teaching the
    # crouch->stand last mile first means when prone spawns arrive, the
    # "one more push" from crouch already exists in the policy.
    {"step": 3000 * NUM_STEPS_PER_ENV, "params": {"prone_prob": 0.00, "face_down_prob": 1.00, "crouch_prob": 0.35}},
    # 5000-7500: introduce prone at 10 % alongside crouch.
    {"step": 5000 * NUM_STEPS_PER_ENV, "params": {"prone_prob": 0.10, "face_down_prob": 0.70, "crouch_prob": 0.35}},
    # 7500-10000: prone at 25 %, crouch still 0.35 (the recovery-practice
    # majority is still the near-upright intermediate, not full-flat).
    {"step": 7500 * NUM_STEPS_PER_ENV, "params": {"prone_prob": 0.25, "face_down_prob": 0.55, "crouch_prob": 0.35}},
    # 10000-15000: prone cap 0.35, crouch 0.30. Walking share stays above
    # 35 % so the gait never regresses; recovery practice dominates the tail.
    # Run-8 (2026-11-18): +0.05 prone on top of the run-7 0.30, because the
    # prone slice now spawns with fall momentum (omega_range below) so the
    # recovery bootstrap finally gets gradient; a passive 0.30 starved it.
    {"step": 10000 * NUM_STEPS_PER_ENV, "params": {"prone_prob": 0.35, "face_down_prob": 0.50, "crouch_prob": 0.30}},
]

# Potential-based height shaping caps just above this print's measured stand
# (STAND_Z = 0.111): a completed rise therefore collects the full delta, while
# hopping above stance height pays nothing extra. The reference's 0.115 was the
# same +4 mm margin on its own 0.111-0.117 stand.
HEIGHT_PROGRESS_CEILING = STAND_Z + 0.004

# The reference velstand's numbers for the four added terms, on the record
# because a weight here is a PER-SECOND rate (the reward manager scales every
# term by dt = 0.02): a full prone -> stand rise collects
#   upright_progress  5.0 * 1.0   * dt = 0.10
#   height_progress  30.0 * 0.055 * dt = 0.033
# while holding a walk pays the tracking stack at ~4/s. The progress terms are
# deliberately the quietest voice in the room: they exist to give the recovery
# PATH a slope, not to outbid walking.
UPRIGHT_PROGRESS_WEIGHT = 15.0
HEIGHT_PROGRESS_WEIGHT = 60.0
# Run-7 fix (2026-11-17 18:35): soften the tax so failed attempts stay cheap
# relative to the reward from walking. Run-6 measurements at iter 17300 showed
# fallen_tax hitting -0.39 per batch while mean_reward only 57, so a policy
# that never completes recovery pays ~10 % of its total income just to remain
# in a fallen state -- that pushes PPO toward "never risk the fall" instead of
# "try to get up." Halve the tax weight.
FALLEN_TAX_WEIGHT = -0.5
# Tutorial smoke 2026-11-16: 10.0 was too quiet against a per-step walking
# stack worth ~4/s — a prone->crouch attempt pays 0.10 upright_progress +
# 0.033 height_progress across an 8s window, and the one-shot 0.2-in-dt
# bounty at 10.0 never crossed the noise floor in 3800 iters. Raise the
# bounty 2.5x and the dense com_upward companion 2.5x so the shape of a
# completed rise becomes visible to the value function inside the smoke
# budget; revert toward the reference values once the roll exists.
# Run-7 fix: 25.0 produced only max recovery_success ~0.004 (0.10 per fire)
# across 3000 bootstrap iters at gate 50 deg / 0.068 m, and the reward signal
# was 3x weaker than the reference standup task's 30 bounty. Raise to 40 so a
# single completed rise is worth ~14 s of walking income.
RECOVERY_BOUNTY_WEIGHT = 40.0
COM_UPWARD_WEIGHT = 15.0
TORQUE_RATE_WEIGHT = -2e-3


def make_microduck_velstand_env_cfg(play: bool = False, rough: bool = False,
                                    warmstart: bool = False):
    """Walking recipe + gated recovery layer. See the module docstring.

    ``warmstart`` selects the run-9 regime: the get-up primitive is seeded by
    loading the standup teacher's ACTOR at iter 0 (see
    ``scripts/train_velstand_warmstart.py``), so the recovery behaviour already
    exists at step 0 and crosses the final gate. The gate squeeze ladder then
    does the OPPOSITE of what it is for in the from-scratch runs -- it is there
    to bootstrap an exploration PPO cannot do, but with warm-start it would only
    loosen the incentive to KEEP a solved recovery. So ``warmstart=True`` pins
    the gate and the recovery economics at their FINAL tightness from step 0:
    falling is taxed at full strength and staying down can never pay, which is
    what protects the inherited get-up while PPO adds the velocity gait on top.
    """
    # ── Walk layer: the proven velocity recipe, verbatim ─────────────────────
    cfg = make_microduck_velocity_env_cfg(play=play, rough=rough)

    # Run-9 warm-start gait-lever (2026-11-18): seeding the actor from the
    # standup teacher put the policy in a deep, low-entropy "just stand and get
    # up" attractor -- over iters 1320..5021 track_linear_velocity never moved
    # off ~1.2 even after the iter-3000 stepping curriculum fired, because the
    # free standing income (upright 2.0 + pose 1.0 + head_pose_tracking 2.0) paid
    # as much as the walking upside. Raise the velocity-tracking weights so
    # following the command strictly dominates idling; this is the reward-shape
    # half of the fix (the exploration half is the entropy_coef bump in the
    # warm-start launcher). track_* weights are NOT set by staged_curriculum, so
    # they survive into training instead of being reset on step 3000.
    if warmstart:
        cfg.rewards["track_linear_velocity"].weight = 3.0
        cfg.rewards["track_angular_velocity"].weight = 3.0

    # In play mode the curriculum never runs, so the Phase-1->2 termination
    # switch below would never fire and every fall would still end the episode.
    # Delete the term outright instead — `termination_param_curriculum` no-ops
    # on a missing term, so the curriculum entry stays harmless.
    if play:
        cfg.terminations.pop("fell_over", None)

    # ── Robot / solver ───────────────────────────────────────────────────────
    # The recovery starts with the body ON the ground, so the geoms have to
    # collide with it: with the walking asset (robot_walk.xml) the trunk and
    # head fall straight through the floor and the policy trains a get-up that
    # never touches a surface. Same measurement-driven choice the posture tasks,
    # the roulade and the kick make, and it needs the same bigger solver budget
    # or MuJoCo overflows the contact buffer and drops exactly the contacts the
    # recovery pushes against. (A rough run already carries this budget from the
    # velocity base; the flat one needs it for the lying-down contacts.)
    cfg.scene.entities = {"robot": MICRODUCK_ALLCOLLISION_ROBOT_CFG}
    cfg.sim.nconmax = 200
    cfg.sim.njmax = 1024
    cfg.sim.mujoco.iterations = 30
    cfg.sim.mujoco.ls_iterations = 50

    # Episode length stays the walk recipe's 20 s: the walk needs the horizon and
    # the recovery does not, because `fallen_too_long` recycles a stuck env after
    # FALLEN_TIMEOUT_S. Truncating the episode to standup's 8 s would silently
    # cut the walking data that is this policy's primary objective.

    # ── Rewards: the recovery layer ──────────────────────────────────────────
    # The head-droop bias term flows in UNGATED from the walk recipe. That is
    # fine there (a fallen episode simply ends); here episodes SURVIVE falls, so
    # an ungated EMA would charge head droop all through the ground phase — a
    # flat tax on being prone, on a head position the duck cannot control while
    # lying on it. Gate it on the same upright window the recovery terms use:
    # zero below z = 0.09 or beyond 40 deg, full above z = 0.11 and inside
    # 20 deg. The gate multiplies the ERROR before the EMA, so an arriving
    # upright policy starts its droop clock from ~0.
    cfg.rewards["head_pose_bias"].params.update({
        "gate_height_low": 0.09,
        "gate_height_high": 0.11,
        "gate_tilt_full_deg": 20.0,
        "gate_tilt_zero_deg": REWARD_GATE_TILT_DEG,
    })

    # Δcos(tilt): the unfarmable orientation gradient, worth +1 for a completed
    # prone -> stand rise and exactly 0 for any held pose. This is the term that
    # replaced the gated ±2*cos(tilt) posture reward after the reference's run-4
    # escaped it with a head-tripod at ~55 deg — a state reward on a bad state
    # is a destination, a potential difference is only a slope.
    cfg.rewards["upright_progress"] = RewardTermCfg(
        func=mdp.upright_progress,
        weight=UPRIGHT_PROGRESS_WEIGHT,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",))},
    )
    # Δ min(trunk z, ceiling): the z-axis companion. The crouch -> stand last
    # mile is mostly a HEIGHT change at modest tilt, exactly where the tilt
    # potential is tiny and the walk's pose/upright Gaussians are flat.
    cfg.rewards["height_progress"] = RewardTermCfg(
        func=mdp.height_progress,
        weight=HEIGHT_PROGRESS_WEIGHT,
        params={
            "ceiling": HEIGHT_PROGRESS_CEILING,
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
        },
    )
    # Pay for the upward MOTION, gated on tilt so a gait bounce cannot farm it
    # (gate_z_below = 0.0 disables the height half of the gate on purpose — the
    # reference's first runs used a low-z gate here and got a bounce incentive).
    # Weight 0 until the economics switch on at RECOVERY_ECON_KICKIN_ITER.
    cfg.rewards["com_upward_velocity"] = RewardTermCfg(
        func=mdp.com_upward_velocity,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
            # Slightly above standing (this print's measured MAX_RISE_HEIGHT) so
            # the rise keeps paying until the duck is actually up.
            "max_height": MAX_RISE_HEIGHT,
            "gate_z_below": 0.0,
            "gate_tilt_above_deg": REWARD_GATE_TILT_DEG,
        },
    )
    # The walking recipe's stepping bonus, re-expressed so it cannot be farmed
    # from the floor: a duck lying on its trunk can still tap its feet through
    # the air-time window. Same params, same weight — only the function gains an
    # upright gate — so the gait incentive is bit-identical while walking.
    _air_time = cfg.rewards["air_time"]
    cfg.rewards["air_time"] = RewardTermCfg(
        func=mdp.feet_air_time_upright,
        weight=_air_time.weight,
        params={
            **dict(_air_time.params),
            "gate_tilt_above_deg": REWARD_GATE_TILT_DEG,
        },
    )
    # Lying still must be strictly worse than trying. Without the tax, waiting
    # out the fallen window costs 0 per step while an attempt pays action-rate
    # and torque-rate regularisers, so "do nothing" beat "fail" for exactly the
    # states the policy has not mastered. Hysteresis: a fall ARMS it (tilt > 40)
    # and only a FINISHED stand releases it, so the sub-40 deg crouch is not a
    # free rest state either. Weight 0 until the economics switch on.
    cfg.rewards["fallen_tax"] = RewardTermCfg(
        func=mdp.fallen_state_penalty,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
            "gate_tilt_above_deg": REWARD_GATE_TILT_DEG,
            "release_tilt_below_deg": 50.0,
            "release_z_above": 0.068,
        },
    )
    # One-shot bounty on a COMPLETED recovery, re-armed only by falling again.
    # The dense gated terms price the path and the destination; this prices the
    # END OF THE PATH, whose discounted value a gamma = 0.99 value function
    # otherwise cannot see across a 3-4 s recovery. +10 (0.2 in dt units), not
    # the standup task's +30: see the module docstring.
    cfg.rewards["recovery_success"] = RewardTermCfg(
        func=mdp.recovery_success,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
            "fallen_tilt_deg": REWARD_GATE_TILT_DEG,
            "min_fallen_s": MIN_FALLEN_S,
            # Tutorial run-3 (2026-11-17, iter 15000): the gate at 35 deg / 0.085 m was
            # NEVER crossed in 10000 iters of 30 % prone. Root cause: PRONE_Z ceiling is
            # 0.065, and the bounty required 20 mm of rise with no initial positive
            # endpoint — a standstill bootstrap failure identical to the problem the
            # standup task solved with its gate curriculum. Fix: start the gate just
            # above PRONE_Z (0.068) and tilt just below the fallen bar (50 deg) so even
            # a tiny exploratory wiggle gets paid; then tighten in lockstep with the
            # recovery_gate_bounty curriculum below.
            "up_tilt_deg": 50.0,
            "up_z": 0.068,
        },
    )
    # NO trunk/head impact penalties, unlike a naive reading of "falling is
    # violent": the reference's standup SPECIALIST has none, because the duck's
    # recovery pushes off WITH the head and trunk, and a -1.0 impact cost at 2 N
    # taxed precisely that strategy — falls stayed cheaper than getting up.
    # Landing harshness is handled by the torque-rate term below.
    # Standup's proven anti-jitter term: penalises torque CHANGE (not magnitude,
    # not rotation), so it smooths sim2real transfer without blocking the flip.
    # It is the one polish term safe to run from step 0.
    cfg.rewards["joint_torque_rate_l2"] = RewardTermCfg(
        func=mdp.joint_torque_rate_l2,
        weight=TORQUE_RATE_WEIGHT,
    )

    # ── Events: prone / crouch init ──────────────────────────────────────────
    # Appended last, so it runs AFTER reset_base and reset_robot_joints in
    # "reset" mode and only has to overwrite what those two wrote. The z band is
    # this print's measured prone resting band (imported from the standup cfg),
    # not the reference function default of 0.20-0.25 — a 15-20 cm free fall
    # that opened every prone episode with an uncontrolled impact.
    cfg.events["random_prone_init"] = EventTermCfg(
        func=mdp.maybe_set_random_prone_orientation,
        mode="reset",
        params={
            "prone_prob": 0.0,      # ramped by the prone_init_prob curriculum
            "face_down_prob": 1.0,
            "prone_z_min": PRONE_Z[0],
            "prone_z_max": PRONE_Z[1],
            "crouch_prob": 0.0,     # ramped by the same curriculum
            # Run-8 fix (2026-11-18): the prone slice arrives ROLLING, exactly
            # the standup task's fallen_omega_range. The run-7 closed-loop probe
            # (128 envs x 20 s, passive face-down birth) got up 0 / 128 times --
            # the walker never explores the prone state. This is a fixed event
            # attribute, not a curriculum axis, so it is live from the first
            # prone spawn (iter 5000).
            "omega_range": (1.5, 3.0),
        },
    )

    # ── Terminations ─────────────────────────────────────────────────────────
    # The recovery backstop. Note it reads the trunk against the terrain patch,
    # so it gates identically on flat ground and in every rough column.
    cfg.terminations["fallen_too_long"] = TerminationTermCfg(
        func=mdp.fallen_too_long,
        time_out=False,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
            "gate_z_below": TERM_GATE_Z,
            "gate_tilt_above_deg": TERM_GATE_TILT_DEG,
            "max_duration_s": FALLEN_TIMEOUT_S,
        },
    )
    # Lying across several terrain boxes at once, with the all-collision asset
    # and 30 solver iterations, is this package's known NaN regime; every task
    # that can end up on the floor terminates on it so a diverged contact set
    # recycles the env instead of poisoning the observation.
    cfg.terminations["nan_state"] = TerminationTermCfg(
        func=mdp.robot_state_is_nan,
        time_out=False,
        params={"sensor_names": ("feet_ground_contact",)},
    )

    # ── Curricula ────────────────────────────────────────────────────────────
    # The walking recipe's own ramps (head-command envelope, bias ramp,
    # `staged_curriculum` velocity/stepping stage at iter 3000) stay exactly as
    # they are: this task must keep learning to walk. Only the recovery layer is
    # added on top, and it is deleted wholesale in play mode below.

    # Phase 1 -> 2: disable the fall termination. In THIS package that
    # termination is the terrain-relative height test the walk recipe installed
    # (root below 0.10 m), not the reference's bad_orientation(70 deg), so the
    # same switch is expressed as a floor no env can reach. Semantics differ by
    # a hair — a Phase-1 episode now ends on a low trunk instead of on 70 deg of
    # tilt — which is the behaviour the shipped walk policy already trains
    # against, so the Phase-1 data stays comparable with the walking task.
    if not play:
        cfg.curriculum["fell_over_disable"] = CurriculumTermCfg(
            func=mdp.termination_param_curriculum,
            params={
                "term_name": "fell_over",
                "param_stages": [
                    {"step": 0, "params": {"minimum_height": 0.10}},
                    {
                        "step": FELL_OVER_DISABLE_ITER * NUM_STEPS_PER_ENV,
                        # -1 m: the trunk never gets a metre below its own patch,
                        # so the term is arithmetic-never-true rather than deleted
                        # (deleting it would also delete the logged curve).
                        "params": {"minimum_height": -1.0},
                    },
                ],
            },
        )

    # Phase 3: the prone + crouch ramp described at PRONE_RAMP_STAGES.
    cfg.curriculum["prone_init_prob"] = CurriculumTermCfg(
        func=mdp.event_param_curriculum,
        params={
            "event_name": "random_prone_init",
            "param_stages": PRONE_RAMP_STAGES,
        },
    )

    # ── Recovery gate curriculum (run-6 fix 2026-11-17 17:35) ───────────────
    # The standup task proves that recovery bootstraps ONLY when the completion
    # gate starts within reach of random exploration from prone (z barely above
    # PRONE_Z ceiling) and tightens as the policy improves. Without this, the
    # bounty endpoint is unreachable, recovery_success stays 0, and 15000 iters
    # of PPO produce a perfect walker that cannot get up.
    #
    # Run-4 (13:19) squeezed 50 -> 40 deg in one step (1500 iters into the resume
    # window) and run-5 (16:29) used 5 deg / 3000 iters per rung BUT bumped
    # entropy_coef from 0.01 to 0.02 and gamma from 0.99 to 0.995 as an "extra
    # exploration boost." Measured at iter 20553: Train/mean_reward fell from
    # +7.9 (iter 19700) to -672 (iter 20500) while Loss/entropy climbed from
    # 15.8 to 39.9 — PPO blew up on the third run in a row from this pair of
    # hyperparameters. The reference standup task NEVER raises entropy_coef or
    # gamma above the walking defaults, and its gate squeeze works precisely
    # because the PPO signal stays stable. Fix: keep entropy_coef=0.01 and
    # gamma=0.99, resume from model_14999.pt (before the poisoning), and give
    # 3000 bootstrap iters at the widest gate before the first 5 deg squeeze.
    #
    # Run-9 (warmstart): the ladder is skipped entirely -- the teacher's actor is
    # loaded at iter 0 and already holds the 25 deg / 0.095 gate, so the gate is
    # PINNED at the final tightness from step 0 to defend it rather than squeeze
    # toward it. See the recovery-gate note in scripts/train_velstand_warmstart.py.
    if warmstart:
        _gate_stages = [
            {"step": 0, "params": {"up_tilt_deg": RECOVERED_UP_TILT_DEG,
                                   "up_z": RECOVERED_UP_Z}},
        ]
        _tax_stages = [
            {"step": 0, "params": {"release_tilt_below_deg": RECOVERED_UP_TILT_DEG,
                                   "release_z_above": RECOVERED_UP_Z}},
        ]
    else:
        _gate_stages = [
            {"step": 0,                          "params": {"up_tilt_deg": 50.0, "up_z": 0.068}},
            {"step": 13000 * NUM_STEPS_PER_ENV,  "params": {"up_tilt_deg": 45.0, "up_z": 0.072}},
            {"step": 16000 * NUM_STEPS_PER_ENV,  "params": {"up_tilt_deg": 40.0, "up_z": 0.076}},
            {"step": 19000 * NUM_STEPS_PER_ENV,  "params": {"up_tilt_deg": 35.0, "up_z": 0.080}},
            {"step": 22000 * NUM_STEPS_PER_ENV,  "params": {"up_tilt_deg": 30.0, "up_z": 0.088}},
            {"step": 24500 * NUM_STEPS_PER_ENV,  "params": {"up_tilt_deg": RECOVERED_UP_TILT_DEG, "up_z": RECOVERED_UP_Z}},
        ]
        _tax_stages = [
            {"step": 0,                          "params": {"release_tilt_below_deg": 50.0, "release_z_above": 0.068}},
            {"step": 13000 * NUM_STEPS_PER_ENV,  "params": {"release_tilt_below_deg": 45.0, "release_z_above": 0.072}},
            {"step": 16000 * NUM_STEPS_PER_ENV,  "params": {"release_tilt_below_deg": 40.0, "release_z_above": 0.076}},
            {"step": 19000 * NUM_STEPS_PER_ENV,  "params": {"release_tilt_below_deg": 35.0, "release_z_above": 0.080}},
            {"step": 22000 * NUM_STEPS_PER_ENV,  "params": {"release_tilt_below_deg": 30.0, "release_z_above": 0.088}},
            {"step": 24500 * NUM_STEPS_PER_ENV,  "params": {"release_tilt_below_deg": RECOVERED_UP_TILT_DEG, "release_z_above": RECOVERED_UP_Z}},
        ]
    cfg.curriculum["recovery_gate_bounty"] = CurriculumTermCfg(
        func=mdp.reward_param_curriculum,
        params={
            "reward_name": "recovery_success",
            "param_stages": _gate_stages,
        },
    )
    # Tax release MUST match the bounty gate (the run-5 free-rest-state lesson:
    # a gap between them lets a deep crouch stop the tax without paying bounty).
    cfg.curriculum["recovery_gate_tax_release"] = CurriculumTermCfg(
        func=mdp.reward_param_curriculum,
        params={
            "reward_name": "fallen_tax",
            "param_stages": _tax_stages,
        },
    )

    # The economics, all three on the SAME step: the tax, the bounty it pays and
    # the upward-velocity term that only makes sense once being fallen is both
    # taxed and rewarded. Switching the tax on without the bounty is the
    # run-3/run-6 mistake (pay for not falling, get up for free).
    #
    # Run-9 (warmstart): all three switch on at step 0, because the behaviour
    # they reward is already there to protect -- there is no bootstrap phase to
    # wait out.
    if warmstart:
        _tax_weights = [{"step": 0, "weight": FALLEN_TAX_WEIGHT}]
        _bounty_weights = [{"step": 0, "weight": RECOVERY_BOUNTY_WEIGHT}]
        _upward_weights = [{"step": 0, "weight": COM_UPWARD_WEIGHT}]
    else:
        _econ_step = RECOVERY_ECON_KICKIN_ITER * NUM_STEPS_PER_ENV
        _tax_weights = [{"step": 0, "weight": 0.0},
                        {"step": _econ_step, "weight": FALLEN_TAX_WEIGHT}]
        _bounty_weights = [{"step": 0, "weight": 0.0},
                           {"step": _econ_step, "weight": RECOVERY_BOUNTY_WEIGHT}]
        _upward_weights = [{"step": 0, "weight": 0.0},
                           {"step": _econ_step, "weight": COM_UPWARD_WEIGHT}]
    cfg.curriculum["fallen_tax_weight"] = CurriculumTermCfg(
        func=mdp.reward_weight,
        params={
            "reward_name": "fallen_tax",
            "weight_stages": _tax_weights,
        },
    )
    cfg.curriculum["recovery_success_weight"] = CurriculumTermCfg(
        func=mdp.reward_weight,
        params={
            "reward_name": "recovery_success",
            "weight_stages": _bounty_weights,
        },
    )
    cfg.curriculum["com_upward_weight"] = CurriculumTermCfg(
        func=mdp.reward_weight,
        params={
            "reward_name": "com_upward_velocity",
            "weight_stages": _upward_weights,
        },
    )

    # ── Play mode ────────────────────────────────────────────────────────────
    if play:
        # Inspect the policy as deployed: no prone lottery, no crouch teleport,
        # no recycling of a long toppling — just walk, and get up if you fall.
        # The curriculum dict is dropped, which is also what deletes the
        # `staged_curriculum` velocity ramp (play uses the FINAL command ranges,
        # as the walking task's own play branch already guarantees).
        cfg.curriculum = {}
        cfg.terminations.pop("fallen_too_long", None)
        cfg.events["random_prone_init"].params.update({
            "prone_prob": 0.0,
            "crouch_prob": 0.0,
        })
        # A hand-placed duck must not be recycled the moment it wobbles.
        cfg.rewards["recovery_success"].weight = RECOVERY_BOUNTY_WEIGHT
        cfg.rewards["fallen_tax"].weight = FALLEN_TAX_WEIGHT
        cfg.rewards["com_upward_velocity"].weight = COM_UPWARD_WEIGHT

    return cfg


# ── RL runner config ─────────────────────────────────────────────────────────
# Identical to the walking slot's (512-256-128 MLP, obs normalisation baked in
# for export, adaptive LR, gamma 0.99, entropy 0.01) and deliberately NOT the
# standup task's gamma 0.995 / 2500-iteration budget: this policy's primary
# objective is the walk, its horizon is a 20 s episode, and the reference trains
# it as a velocity run. A separate experiment_name keeps the logs and
# checkpoints apart from the flat walker's; the exported ONNX still drops into
# the walk-replacing ``velstand`` slot.
MicroduckVelStandRlCfg: RslRlOnPolicyRunnerCfg = deepcopy(MicroduckVelocityRlCfg)
MicroduckVelStandRlCfg.experiment_name = "mjlab_microduck_velstand"
MicroduckVelStandRlCfg.wandb_project = "mjlab_microduck_velstand"
MicroduckVelStandRlCfg.run_name = "velstand"

# Run-8 (2026-11-18): the run-7 deployed ONNX measured 0 / 128 recoveries from
# a passive face-down birth (see the omega_range note in random_prone_init), so
# the whole recipe is retrained FROM SCRATCH with the prone slice arriving on a
# fall momentum. A new spawn distribution makes any resume from a walker-only
# checkpoint inconsistent, so this run does NOT use --agent.resume. The gate
# squeeze is re-anchored to absolute iters: widest 50 deg through the whole
# prone-bootstrap ramp (prone first spawns at iter 5000, cap 0.35 at 10000) and
# the first 5 deg tighten only at iter 13000, giving 8000 iters of bootstrap at
# the reachable gate before any squeeze -- the run-7 lesson was that 3000 was
# too few and every tighten from there crushed the signal back to zero.
MicroduckVelStandRlCfg.max_iterations = 25_000

# Rough twin: same recipe, own log directory. Unlike every other recovery task in
# this package it keeps mjlab's terrain-difficulty curriculum, because it really
# travels — see the module docstring.
MicroduckVelStandRoughRlCfg: RslRlOnPolicyRunnerCfg = deepcopy(MicroduckVelStandRlCfg)
MicroduckVelStandRoughRlCfg.experiment_name = "mjlab_microduck_velstand_rough"
MicroduckVelStandRoughRlCfg.wandb_project = "mjlab_microduck_velstand_rough"
MicroduckVelStandRoughRlCfg.run_name = "velstand_rough"
