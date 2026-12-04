# Copyright 2026 Marc Duclusaud

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License at:

#     http://www.apache.org/licenses/LICENSE-2.0

"""Microduck standup task: recover to a standing pose from any ground state.

One fixed goal — the HOME joint pose at STAND_Z, upright — rewarded from the
first step of the episode. No trajectory, no waypoints, no progress gating: the
policy is free to discover its own rise path out of whatever position it was
dropped in. What the stack below does is (1) pay for the destination, (2) pay
for the *upward motion* so the destination is not a plateau, (3) keep the trunk
vertical during the climb, and (4) tax violence only once the skill exists.

Resets are the actual curriculum, and after the 2026-11 measurements below the
shape of that curriculum changed twice. It used to be a difficulty ladder, then
a TWO-SIDED squeeze on the lie angle, and it is now a squeeze on the one axis
that measurably changes difficulty: the momentum the duck is falling with.

  * fallen spawns are FLAT (75-90 deg) in a TUCK, entering with 1.5-3 rad/s of
    pitch rate - where a real trip while walking actually puts the robot;
  * the "recovered" gate starts at (tilt<40 deg AND z>0.070 m) — i.e. within
    reach of what the policy can already do — and tightens to the deployment
    target (25 deg / 0.095 m) on the same 0/400/800/1200 schedule;
  * the buckets ramp easy -> hard, but the on-the-back bucket is EMPTY: an
    open-loop search from any supine spawn never got the trunk under 60 deg,
    even with élan, so there is no curriculum that could reach it.

Why a momentum curriculum and not a lie-angle one: a flat +-90 deg spawn with a
60 % belly-down batch logged ``recovery_success = 0.0`` for its entire 2500
iterations, and an 8000-iteration run with the [45, 90] squeeze logged the same
constant zero. Both were arithmetic, not bad luck: Microduck has NO stable
posture between upright and flat (pitch 15-75 deg spawns all collapse to 80-91
deg inside 2 s), so the lie-angle band was only ever editing a 0.8 s transient.

  CORRECTED 2026-11-14: the sentence this paragraph used to end with -- "the
  flat prone state is not recoverable from a standstill, the tucked
  momentum-carrying birth is the only solved one in the search space" -- was an
  OPEN-LOOP measurement, and closed loop it is false. The iter-1000 checkpoint
  of the recipe below holds the recovery gate in 100.0 % of 256 envs spawned
  belly-down at 0 rad/s (median 0.54 s, worst 0.66 s), the same 100.0 % it
  reaches with the trip momentum on (median 0.55 s, worst 0.80 s), and the
  harness recovers it even from HOME joints with no tuck at all
  (scripts/probe_closed_loop.py stand-time, scripts/README_ONNX_INFERENCE.md). The élan band
  is therefore kept for the reason deployment gives it -- a trip while walking
  IS a 2-3 rad/s fall, and momentum makes the first 600 iterations cheaper --
  not because it is the only birth with a solution. The supine bucket is still
  empty for the original reason: the same checkpoint leaves a face-up spawn at
  87 deg tilt for the whole 8 s.

MEASURED CONSTANTS — re-measure before changing anything:
    uv run python scripts/measure_posture_heights.py --backend bam
    uv run python scripts/measure_ground_pick_reach.py
    uv run python scripts/probe_closed_loop.py stand-time <run>.onnx --spawn
        passive    # closed-loop acceptance on the exported policy; the held-gate
        percentiles are the "reachable band" this task states its gates in

    STAND (HOME joints, trunk vertical)   z = 0.111 m
    SIT   (knee 1.35, hip_pitch -0.408)   z = 0.058 m
    prone, AT REST with HOME joints held  z = 0.032 m
    supine, at rest                       z = 0.046 m
    side-rest                             z = 0.037 m

The prone/supine bands below spawn just above those RESTING heights instead of
the old (0.05, 0.09): dropped from 0.07-0.09 the trunk falls 30-60 mm onto the
carpace in the first 0.1 s of every fallen episode, which is exactly the
free-fall-start the original comment warned about, just at a smaller scale — and
with a policy that has to fight an impact before it can feel any gradient.

Command slot: the twist stays at (essentially) zero. This policy is not
velocity-commandable; the slot is kept only so the 61D observation layout is
shared with walk / stand / sitstand / ground_pick, and head_pose stays live so
the head can still be steered once upright.

Robot variant: MICRODUCK_ALLCOLLISION_ROBOT_CFG, chosen for this task by
measurement rather than by taste. Recovery starts with the body ON the ground,
so the geoms have to collide with it:

  * prone / supine / side rests put the trunk, head and legs in contact — with
    robot_walk.xml those bodies fall through the floor and the policy trains a
    "stand up from nothing" behaviour that never touches a real surface;
  * the extra contacts need a bigger solver budget (nconmax / njmax on
    SimulationCfg), otherwise MuJoCo reports "nefc overflow" and truncates the
    very contacts the recovery pushes against.

Known deviation resolved (2026-11): the head-droop penalty
(``head_pose_bias``) now carries the same height/tilt gate the production
velstand env uses, so it stops charging a flat tax on being prone; see
the reward config below.

Recovery-progress bootstrap (2026-11): two potential-based terms —
``upright_progress`` (Δcos tilt, weight 45) and ``height_progress``
(Δ min(z, ceiling), weight 180) — mirror the production velstand recipe
and drive the flip/rise directly, plus the two recovery-economics terms that
make the attempt itself net-positive (``fallen_tax`` while toppled, one-shot
``recovery_success`` bounty on a finished stand). These two shaping terms are
THE bootstrap of this task, which the gate measurements below make explicit:
the reward manager scales every term by dt, so a completed prone->stand rise
collects (45 * 1 + 180 * 0.050) * dt = 1.08 while a finished stand pays the
dense stack at ~3.75/s — the path is what moves a policy, the endpoint is what
keeps it there. Without them, the tutorial standup plateaued with
``standing_composite`` stuck at ~0.3 and raw trunk vz averaging ~0 (a low-crouch
"do nothing" basin): destination Gaussians + the tiny ``com_upward_velocity``
term don't produce a gradient on the intermediate poses of the recovery path,
so exploration never pays off.
Potential-based shaping is policy-invariant (Ng et al. 1999) and cannot
be farmed by any held pose — rising pays, falling charges symmetrically.

Recovery-GATE curriculum (2026-11): shaping gives a slope, but a slope only
helps if the top of it can be reached. ``recovery_success`` and the
``fallen_tax`` release used to share one fixed bar (tilt<25 deg AND z>0.095 m),
which put the ONLY positive endpoint outside the policy's reachable set until
the flip was already solved — an all-or-nothing landscape with no rung. Both
gates now start at (tilt<40 deg AND z>0.070 m) and tighten to the deployment bar
over four stages, driven by ``reward_param_curriculum`` so the reward WEIGHT
never moves: a finished stand is worth exactly as much at iter 0 as at 2500,
only the distance to it shrinks. The gate floor is deliberately below the spawn
band's lower edge (75 deg) and paired with a z condition, so no spawn can be
"recovered" on the frame it is created.

2500-iteration budget (2026-11): with the spawn restated as a solvable birth,
the task no longer needs a long schedule to find an impossible one, so the four
gate stages land at 0/400/800/1200 and the whole polish ramp (push, action rate,
arrival damping, head bias) is packed after iter 1400. The bounty is raised to
+30 (0.6 in dt units) for the same reason: it is the signal that has to arrive
inside ~1200 iterations instead of ~6000.

HOW TO READ THIS RUN — the bounty is an amplifier, not a bootstrap. Measured on
the shipped gate, no exploration proxy whatsoever collects it: 0 fires per 2048
eight-second episodes under white-noise actions, 0 under actions resampled every
0.2 s, 3 (from 1 env) under a fixed random joint target, while the same batch
with a 0.5 s re-arm leaks 660 fires from the launch alone
(/tmp/gate_reach2.py, /tmp/gate_candidates.py). A held posture cannot be found
by accident, so ``recovery_success`` is EXPECTED to sit at 0.0 for the first few
hundred iterations and only leave zero once ``upright_progress`` /
``height_progress`` have carried the batch through the rise.

It is ALSO expected to come back to 0.0 late, for exactly the opposite reason
(see the last bullet below): RECOVERY_MIN_FALLEN_S = 1.0 s of continuous topple
arms the bounty, and a strong policy is not fallen for that long any more.

Two unit traps, because both have already caused this task to be misread:

  * ``Episode_Reward/*`` is the episode sum divided by episode_length_s, and the
    manager dt-scales every term — so it is a PER-SECOND RATE, not a total. One
    bounty fire per episode logs 30 * 0.02 / 8 = 0.075, not 30: the previous
    run's ``recovery_success`` max of 0.0004 was not "a small bounty", it was
    ZERO bounties, and ANY nonzero value is the signal being hunted. The tax
    saturates at -0.5 x (fraction of steps fallen), so ~-0.3 to -0.5 at iter 0
    falling towards ~-0.1 is what "the batch got up" looks like here.
  * The first ~17 iterations of a run ramp linearly and mean nothing: an episode
    is 400 steps and an iteration is 24, so nothing has completed yet while the
    partial sums are already divided by the full 8 s.

Judging the run, from iter ~50 on:

  * ``recovery_success`` off zero and RISING (one gate crossing logs ~0.075),
    ``standing_composite`` climbing, and ``fallen_tax`` leaving its -0.5 x
    fallen-fraction saturation. Measured on the 2026-11-14 recipe (4096 envs,
    run 2026-11-14_16-33-50): 0.0 / 0.04 / -0.49 at iter 19, then
    0.057 / 0.12 / -0.47 at 69, 0.133 / 0.49 / -0.40 at 168, 0.198 / 0.61 /
    -0.29 at 289 - i.e. the gate is first crossed around iter ~60, five
    hundred iterations before the last gate stage, and the old "0.0 forever"
    signature is gone.
  * Do NOT read the two progress terms as "is it getting up" — that was a
    misreading in this file and it is arithmetic, not luck. Potential-based
    shaping TELESCOPES over an episode: sum_t [Phi(s_t) - Phi(s_{t-1})] =
    Phi(end) - Phi(start), path-independent, so a rise followed by a fall
    reports ~0 no matter how much motion happened, and the ceiling of the
    logged per-second rate is only (45 * 1 + 180 * 0.05) * dt / 8 = 0.14. The
    -0.012 at iter 289 says "the batch ends where it started" — with 2.6 gate
    crossings per episode that means it is rising and dropping back, which the
    bounty and ``fallen_tax`` both report correctly.
  * Repeated rising IS what the early run should look like, and it is not
    worth more than finishing: 2.6 payouts = 2.6 * 0.6 = 1.56 of bounty per
    episode, while holding the stand pays the dense stack at ~3.75/s, so 3.4 s
    upright is ~12.7. The tightening gate (40 -> 25 deg, 0.070 -> 0.095 m at
    iter 1200) then deletes shallow pop-ups outright.
  * If the bounty saturates at the re-arm ceiling (8 s / (1.0 s fallen to
    re-arm + 0.25 s held to fire) = 6 fires per episode) while
    ``standing_composite`` stays low, the policy is farming the gate and the
    fix is the re-arm, not the weight. 2.6 at iter 289 is well under that.
  * If ``recovery_success`` is still exactly 0.0 at iter ~1200 while the
    progress terms plateau, read ``fallen_tax`` BEFORE blaming the gate -- the
    two cases look identical on the bounty and are opposites in behaviour:
      tax near -0.5 x fallen-fraction, i.e. -0.3 and worse -> the batch is
        lying there, the gate really is outside the reachable set, and the
        answer is the gate, not more iterations;
      tax near zero -> the batch is UP, and simply not toppled for the full
        RECOVERY_MIN_FALLEN_S = 1.0 s the bounty needs to arm, so it has
        outgrown its own anti-bounce floor. This is a SUCCESS signature.
    Measured at iter 1140 of the current recipe: recovery_success 0.0003,
    fallen_tax -0.029, standing_composite 3.34, mean_reward 73.1. The run then
    finished its 2500 iterations and the acceptance probe
    (scripts/probe_closed_loop.py stand-time <run>.onnx --spawn ..., 128 envs,
    one 8 s episode each, logged scalars readable with
    scripts/read_tb_scalars.py) says on the FINAL checkpoint:
      tripped (the élan band) 100.0 % hold the gate, median 0.56 s, max 0.68 s,
                                100.0 % still holding on the last frame
      passive (0 rad/s drop)  100.0 % hold, median 0.56 s, max 0.66 s, 100.0 %
                                still holding
      seated start             98.4 % hold, median 0.50 s, max 0.54 s
    Re-measured after the rel_forward_envs fix below, on run
    2026-11-14_19-32-25 (model_2499, exported as the shipped
    microduck/src/agents/standup.onnx), 128 envs: ALL THREE births hold the gate
    100.0 % of the time -- medians 0.58 s / 0.56 s / 0.54 s, worst 0.66 s /
    0.62 s / 1.08 s, last frame still standing 100.0 % across the board. The
    seated start's missing 1.6 % was exactly this switch.
    with fallen_tax -0.031, standing_composite 3.34 and mean_reward 65.1 at iter
    2496, and at most 0.40 s spent above the fallen bar per env in either
    belly-down bucket. The bounty peaked at 0.20 (2.7 fires) around iter 285 and
    fell to zero as the rise got faster, so never quote it as this task's
    acceptance number -- use the probe, or ``fallen_tax`` + ``standing_composite``
    from the logs. The one check that must stay in the logs is that the bounty
    was NONZERO somewhere in the run: 0.0 at every iteration means the gate was
    never crossed, which is the failure this file has been wrong about twice.

ONE MORE DEFECT, FOUND BY A TEST AND NOT BY THE LOGS. Until 2026-11-14 this task
inherited mjlab's ``rel_forward_envs = 0.2`` from the velocity config, and that
fraction of envs get their sampled vx OVERWRITTEN by ``|vx|.clamp(min=0.3)`` (with
vy and wz zeroed) inside ``UniformVelocityCommand._resample_command`` — after the
tiny ``ranges.lin_vel_x`` set here. So 20 % of the recovery envs were trained with
a 0.3 m/s FORWARD request in the very slot this file declares inert. Nothing in
the reward logs could show it: the terms that read "is a velocity command active"
(``no_stepping``, ``feet_distance``) are zeroed here. The only thing that caught
it was the real-env contract test
(tests/test_61d_obs_contract.py::test_standup_keeps_the_head_slot_live_and_the_twist_near_zero),
which started failing nondeterministically with one env's twist at exactly 0.3000.
Fixed by ``command.rel_forward_envs = 0.0`` below; the numbers quoted above
were re-accepted on run 2026-11-14_19-32-25 with the slot actually inert, and
all three births hold the gate 100 % of the time now. ``microduck_stand_env_cfg.py``
inherits the same switch and was left alone only because that policy is shipped
and validated as-is — anyone retraining it should zero it first.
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

from mjlab_microduck.robot.microduck_constants import MICRODUCK_ALLCOLLISION_ROBOT_CFG
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_sitstand_env_cfg import (
    SITTING_TARGET_OVERRIDES,
    SIT_Z,
    STAND_Z,
)
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    make_microduck_velocity_env_cfg,
    MicroduckVelocityRlCfg,
    NUM_STEPS_PER_ENV,
)

# Long enough for a slow roll + rise + a moment of stabilisation. 6 s -> 8 s
# (production velstand run-6 lesson: "at 5 s a face-down recovery spent most of
# its budget getting TO the deep crouch and was recycled right at the frontier —
# almost no on-policy data for the crouch->stand last mile"). The same applies
# to the episode timeout here: at 6 s the rare successful flip arrives just as
# the clock runs out, so its tail is never practised. It also matches the 8 s
# the deployment harness gives a standup attempt (infer_onnx_viser.py
# STANDUP_ATTEMPT_S).
EPISODE_LENGTH_S = 8.0

_LEG_JOINTS = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]

# Reset heights, measured. The prone/supine band now sits just above the
# MEASURED resting heights (0.032 belly-down / 0.046 on the back, HOME joints
# held, no policy) instead of the production foot-model number, so a fallen
# spawn starts in contact rather than in free fall. See the module docstring.
# 2026-11 re-measurement (/tmp/feasible_band_probe.py, tucked legs): the duck
# settles at 0.038-0.055 from every flat spawn, so the band is raised to start
# just above contact - the spawn now carries a pitch rate (FALLEN_SPAWN_OMEGA),
# which needs a little headroom to be meaningful at all.
PRONE_Z = (0.050, 0.065)
SITTING_Z = (0.05, 0.07)
STANDING_Z = (0.11, 0.12)

# Rise bootstrap gates off just ABOVE STAND_Z: at 0.11 the wide-std Gaussian was
# already saturated and the policy parked a centimetre short of the top.
MAX_RISE_HEIGHT = 0.125

# ── Recovery economics (ported from the production velstand recipe, 2026-11) ──
# "Fallen" means trunk tilt beyond FALLEN_TILT_DEG and NOTHING else — tilt only,
# never low height. Gating a positive reward on a low-z state gets farmed from
# the sit (z = 0.058, trunk upright): that is how three production velstand runs
# ended up sitting, lying or head-tripod-ing instead of recovering. A tilt past
# 40 deg cannot be farmed from any comfortable pose — you are genuinely toppled.
FALLEN_TILT_DEG = 40.0
# "Recovery complete", shared by the one-shot bounty and the tax release so the
# two cannot disagree (production run-5 crouch-endpoint lesson: a deep crouch
# just under the arming gate sat past every dense recovery term, so the tax went
# away and the stand never got finished). RECOVERED_UP_Z must sit INSIDE the
# policy's real standing envelope, not at the keyframe height: the measured
# stand here settles at 0.111 but a wobbling stand dips to 0.084-0.096, and the
# production runs that demanded 0.105 never collected the bounty at all.
RECOVERED_UP_TILT_DEG = 25.0
RECOVERED_UP_Z = 0.095
# The gate the two recovery terms START at, and the band the fallen spawns
# START in. Both ends of the gate are curriculum now (see the recovery_gate_*
# terms below), and the numbers are set from what the machine can actually do,
# not from taste:
#
#   * it converges to trunk tilt 62 deg / z 0.036 from every PASSIVE fallen
#     start, and an open-loop search from that state never crossed a 40 deg /
#     0.070 m bar at all,
#   * the tucked start WITH 2-3 rad/s of pitch rate crosses it thousands of
#     times (/tmp/elan_probe.py), and that is the birth this task now uses,
#   * the working sitstand policy finishes a stand from tilt 15 deg / z 0.105 and
#     fails from 25 deg / z 0.100 — the rise is a ~20 deg, ~5 cm manoeuvre.
#
# A gate at 40 deg / 0.070 m is therefore one honest rung above the crouch a
# momentum-carrying roll ends in, and still short of "standing". The gate tilt
# MUST stay below the spawn band's lower edge (75 deg) or a spawn would satisfy
# it on the frame it is created; the z condition is what actually makes that
# impossible (spawns start at 0.050-0.065), and both are asserted.
START_RECOVERED_UP_TILT_DEG = 40.0
START_RECOVERED_UP_Z = 0.070
# ── The fallen spawn, restated from what the physics can actually do ─────────
# Two measurements (2026-11) retired the [45, 58] deg band this cfg used until
# now, and both came from the sim the task trains in, not from taste:
#
#   1. /tmp/feasible_band_probe.py Part A: Microduck has NO stable posture
#      between upright and flat. Teleported to pitch 15/30/45/60/75/90 deg with
#      HOME legs and held there, it settles at 80-83 deg in under 2 s every time
#      (and 84-90 deg from the sitting and tuck joints too). A "45 deg fallen
#      spawn" is therefore not a mild fall that the policy gets good at - it is
#      a 0.8 s transient that decays into the flat-prone state, so a curriculum
#      that widens the band teaches nothing about difficulty.
#   2. /tmp/reach_probe.py + /tmp/asset_right_probe.py: from that flat-prone
#      state nothing works passively. 180 held joint configurations (HOME, SIT,
#      tuck, crouch, 160 random draws, plus neck-only variations) never put the
#      trunk under 61 deg, and an open-loop CEM over piecewise-constant joint
#      targets - 57 600 sampled states, 0.06 s resolution, both collision
#      assets - crossed the START gate (tilt < 40, z > 0.070) ZERO times from a
#      0 rad/s prone spawn and ZERO times from any supine spawn.
#
# What DOES work (same CEM): the tucked prone spawn ENTERING WITH MOMENTUM.
# At 2 rad/s of pitch rate the gate was crossed in 1003 sampled states and the
# final bar (tilt < 25, z > 0.095) in 137; at 3 rad/s in 512/511; at 0 rad/s in
# 0/0, and with straight legs at 3 rad/s also 0/0. That is the production
# roulade recipe saying the same thing - it spawns mid-roll with omega in
# 0-3 rad/s and a chin tuck, never passively.
#
# So the fallen bucket now spawns where real falls are (flat, 75-90 deg), in the
# configuration that has a solution (tucked), with the momentum a trip while
# walking carries. "Recovered" keeps meaning "standing": the gate was NOT
# lowered to something the passive state can reach, because the only thing the
# passive state can reach is a 61 deg arch, and calling that recovered would be
# a lie about the task. Being set down flat on the belly by hand is genuinely
# out of scope for 1 N.m servos and is written into the cfg, the harness
# scenario and scripts/README_ONNX_INFERENCE.md rather than hidden.
FALLEN_SPAWN_TILT_MIN_DEG = 75.0
FALLEN_SPAWN_TILT_MAX_DEG = 90.0
# Servo-indexed tuck (production microduck_roulade_env_cfg.TUCK_OVERRIDES, same
# crouch anchor the velstand crouch reset uses): legs folded under, chin in.
FALLEN_TUCK_OVERRIDES = {
    2: -1.15, 3: 1.25, 4: 1.05, 5: -1.0, 6: 1.0,
    11: 1.15, 12: -1.25, 13: -1.05,
}
# Body-frame pitch rate at spawn, + = nose down (the direction the successful
# searches rolled). Sampled uniformly in the range per env, so the curriculum
# can widen the floor towards 0 without ever deleting the solvable draws.
FALLEN_SPAWN_OMEGA = (1.5, 3.0)
FALLEN_SPAWN_OMEGA_EASY = (2.0, 3.0)
# Tuck DEPTH per env, lerped HOME -> FALLEN_TUCK_OVERRIDES, and joint jitter.
# Use the production roulade range. The former shallow cap was measured with
# the old neck limits, when a deep qpos write against HOME actuators launched the
# duck to 0.21-0.27 m. Re-measured after the neck-range update (32 envs, zero
# actions, 3 s): factor 0.6 reaches mean apex 0.116-0.118 m and factor 1.0 reaches
# 0.125-0.128 m (max 0.155 m), with no NaNs. The deep tuck is therefore a valid
# mid-roll birth rather than the old catapult.
FALLEN_TUCK_FACTOR = (0.3, 1.0)
FALLEN_JOINT_NOISE_STD = 0.08
# Supine is NOT given élan: with 3 rad/s backwards the same search still never
# got the trunk under 60 deg, so the on-the-back bucket stays empty.
FACE_UP_PROB = 0.0
# How long an env must actually be DOWN before the bounty arms, and before it
# re-arms after a payout. This is the anti-bounce requirement, and it is a
# measurement, not a margin: the momentum spawn keeps rocking the trunk past
# 40 deg between launches, so a short re-arm lets ONE launch be sold as several
# recoveries. Counting the reward manager's own per-step deltas with no policy
# in the loop (2048 envs x the full 8 s episode, /tmp/gate_candidates.py):
# min_fallen_s 0.5 leaks 660 bounty fires, 1.0 leaks 1. The two floors together
# are what makes the launch uncollectable -- the vertical-velocity bound alone
# changes NOTHING (1226 qualifying frames with it, 1226 without).
#
# The price of that safety is a fact this recipe now states out loud: with the
# gate armed and held, NO exploration proxy ever collects it -- 0 fires in 2048
# episodes under white-noise actions, 0 under actions resampled every 0.2 s and
# 3 (1 env) under a FIXED random joint target (/tmp/gate_reach2.py). A 0.25 s
# hold of "tilt < 40 deg, z > 0.070 m, not moving" is a posture, and a posture
# is only reachable once something can produce it. So recovery_success is an
# AMPLIFIER that starts paying after the dense path terms have taught the rise,
# never the bootstrap, and the run must be judged on that sequence: the progress
# terms and the falling tax first, the bounty only from the last gate stage on.
# An earlier probe that called the term by hand inside the loop reported 3.22
# payouts/episode; the double call eats the arming the manager earned, so that
# number measured the probe, not the gate, and must not be quoted as one.
RECOVERY_MIN_FALLEN_S = 1.0
# "Recovered" has to be a state that PERSISTS and is SUPPORTED, not a frame.
# The reason is the birth, not the policy: the tucked legs plus the pitch rate
# throw the duck through tilt/height gates on the way up of a half-somersault
# (23 of 64 envs entered the START gate with no policy, dwelling 0.09 s on
# average and up to 0.84 s while airborne, /tmp/gate_dwell_probe.py). The dwell
# is leaky (-2 dt outside, + dt inside) so a wobbling stand that dips for a
# frame still collects, and the vertical-velocity bound rejects the flight
# phase. 0.25 s is half the 0.5 s the DEPLOYMENT router waits before it declares
# a recovery done (infer_onnx_viser.RECOVERY_UPRIGHT_HOLD_S), so the bounty is
# never easier than what the runtime checks.
RECOVERED_HOLD_S = 0.25
RECOVERED_VZ_ABS_MAX = 0.5

# Arrival damping gate: full penalty above 0.105 m and within 20 deg of
# vertical, zero below 0.09 m or past 45 deg. Prices only the last-centimetre
# overshoot-and-retry loop seen on hardware.
ARRIVAL_HEIGHT_LOW = 0.09
ARRIVAL_HEIGHT_HIGH = 0.105

# Pushes ramp to the velocity task's envelope, but only after ground_state_mix
# has fully opened: a shove during a half-learned flip is a second fall, not a
# perturbation.
VELOCITY_PUSH_RANGE = (-0.3, 0.3)


def make_microduck_standup_env_cfg(
    play: bool = False,
    rough: bool = False,
) -> ManagerBasedRlEnvCfg:
    # ``rough`` is handled by the velocity base: terrain grid, softened box
    # contacts, solver budget. Crucially for this task the base also makes the
    # fallen/sitting/standing spawns terrain-relative -- ``set_random_ground_state``
    # adds the patch origin z, so a prone birth on a 1.5 cm column lies ON the patch
    # instead of inside it. The 61D actor observation is unchanged.
    cfg = make_microduck_velocity_env_cfg(play=play, rough=rough)

    if rough:
        # Stationary-ish task (the duck recovers in place): mjlab's terrain
        # curriculum scores patches by distance walked, would demote every env to the
        # flattest row and collapse the run back onto flat ground. Drop it and spread
        # the envs over ALL rows instead, so the fallen spawn mix is drawn from
        # stairs, cobbles and slopes as often as from the flat patches.
        cfg.curriculum.pop("terrain_levels", None)
        cfg.scene.terrain.max_init_terrain_level = None

    #---------------------------- Robot / solver ---------------------
    cfg.scene.entities = {"robot": MICRODUCK_ALLCOLLISION_ROBOT_CFG}
    cfg.episode_length_s = EPISODE_LENGTH_S

    cfg.sim.nconmax = 200
    cfg.sim.njmax = 1024
    cfg.sim.mujoco.iterations = 30
    cfg.sim.mujoco.ls_iterations = 50

    #---------------------------- Command: near-zero twist -----------
    # Kept for contract parity only. Resampled once per episode so the value
    # does not flicker, and tiny-but-nonzero so the input neurons stay alive.
    command = cfg.commands["twist"]
    command.heading_command = False
    command.ranges.heading = None
    command.rel_standing_envs = 0.0
    command.rel_heading_envs = 0.0
    if hasattr(command, "rel_rotation_envs"):
        command.rel_rotation_envs = 0.0
    # NOT optional, and it was missing: mjlab's UniformVelocityCommand also has a
    # `rel_forward_envs` fraction (default 0.2, inherited from the velocity task)
    # whose _resample_command OVERWRITES the sampled vx with |vx|.clamp(min=0.3)
    # and zeroes vy/wz (velocity_command.py:88-97). Left at the default, 20 % of
    # the recovery envs were born with a 0.3 m/s FORWARD request in the very slot
    # this task declares inert -- a walk command during a get-up, invisible in the
    # reward logs (the terms that would read it are zeroed below) and only
    # detected by the contract test stepping the real env. Same trap exists in
    # microduck_stand_env_cfg.py, left alone there because that model is shipped
    # and validated as-is.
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
    ]:
        cfg.rewards.pop(name, None)

    # Both key their behaviour off "is a velocity command active", which is
    # never true here; and a recovery legitimately needs the feet to move
    # wherever they have to.
    cfg.rewards["no_stepping"].weight = 0.0
    cfg.rewards["feet_distance"].weight = 0.0

    # The base "upright" Gaussian is replaced by the two-layer upright stack.
    cfg.rewards.pop("upright", None)

    #---------------------------- Rewards: the destination -----------
    # Task mass ~12, matched to the velocity env on purpose. This is the 2026-07
    # transfer fix: at the old task mass (~49) the shared sim2real regularisers
    # were effectively 4x weaker here than in the well-transferring velocity
    # task, and the policy jittered / limit-cycled around the standing point for
    # free. Only the task<->regulariser RATIO matters (PPO normalises
    # advantages), so the whole task stack is scaled, not re-tuned.
    cfg.rewards["pose_stand_legs"] = RewardTermCfg(
        func=mdp.pose_target_match,
        weight=2.0,
        params={
            "std": 0.5,
            "joint_indices": _LEG_JOINTS,
            # None -> the model's own default = HOME = standing.
            "target_overrides": None,
        },
    )
    # L1 keeps a constant gradient when the robot is far from HOME (a Gaussian
    # alone is flat at the prone start).
    cfg.rewards["pose_stand_l1"] = RewardTermCfg(
        func=mdp.pose_l1_penalty,
        weight=1.25,
        params={"joint_indices": _LEG_JOINTS, "target_overrides": None},
    )
    cfg.rewards["height_stand"] = RewardTermCfg(
        func=mdp.height_target_gaussian,
        weight=1.0,
        params={
            "std": 0.04,
            "target_height": STAND_Z,
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
        },
    )
    cfg.rewards["height_stand_sharp"] = RewardTermCfg(
        func=mdp.height_target_gaussian,
        weight=1.0,
        params={
            "std": 0.015,
            "target_height": STAND_Z,
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
        },
    )
    # The "stay lying down" tax: at this weight, parked at the seated/rest height
    # the L1 alone costs ~-1.4 per step, which is what makes the static basin net
    # negative and forces exploration of the rise.
    cfg.rewards["height_stand_l1"] = RewardTermCfg(
        func=mdp.height_l1_penalty,
        weight=7.5,
        params={
            "target_height": STAND_Z,
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
        },
    )

    #---------------------------- Rewards: the motion ----------------
    # Pay for rising, not only for having risen. Destination-only rewards are
    # flat at zero velocity, which leaves "sit upright and collect most of the
    # pose + upright" as the dominant local optimum. No max_vz cap: two runs
    # proved that capping the rewarded rise speed (even generously) shrinks the
    # payoff of noisy recovery attempts during discovery and the face-up /
    # face-down flips were never learned. Smoothing is done by the LATE
    # penalties below instead.
    cfg.rewards["com_upward_velocity"] = RewardTermCfg(
        func=mdp.com_upward_velocity,
        weight=0.75,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
            "max_height": MAX_RISE_HEIGHT,
        },
    )
    # POSITIVE weight: trunk_vertical_accel_penalty already returns -|a_z|, so a
    # negative weight would double-negate it into a reward for vertical shocks.
    # Deliberately tiny: |a_z| is unavoidable during a prone flip, so a large
    # weight is a motion-blocker.
    cfg.rewards["gentle_rise"] = RewardTermCfg(
        func=mdp.trunk_vertical_accel_penalty,
        weight=0.005,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",))},
    )
    cfg.rewards["arrival_damping"] = RewardTermCfg(
        func=mdp.body_ang_vel_at_height,
        weight=0.0,  # introduced by arrival_damping_weight curriculum
        params={
            "height_low": ARRIVAL_HEIGHT_LOW,
            "height_high": ARRIVAL_HEIGHT_HIGH,
            "tilt_full_deg": 20.0,
            "tilt_zero_deg": 45.0,
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
        },
    )

    #---------------------------- Rewards: recovery progress (potential-based) --
    # Two UNFARMABLE Δ-potentials that directly price the recovery motion, not
    # just the destination. Empirically the destination-only stack above lets
    # the policy stall at a low crouch: ``com_upward_velocity`` reads ~0 once
    # the robot stops attempting to rise, and the Gaussian / L1 terms are flat
    # on the intermediate poses between prone and standing. Potential-based
    # shaping fixes the gradient without adding a new optimum.
    #
    # ``upright_progress`` — Δcos(tilt). Full prone→stand rise collects Δ ≈ +1
    # per episode; a fall charges the same, a held pose pays zero. This is the
    # same term the production velstand
    # uses to escape the sitting / lying / head-tripod farms (its comments
    # track three separate broken runs on this same failure signature).
    #
    # WEIGHT 5 -> 20 -> 30 -> 45 (2026-11). The 7000-iteration run is the first
    # evidence: it logged upright_progress at +0.0019/step flat for 5600
    # iterations, i.e. the policy never moved toward upright once, and
    # Policy/mean_std had annealed to 0.19 (exploration collapsed). Units, stated
    # once because every earlier number in this file was wrong without them: the
    # reward manager multiplies EVERY term by dt, so a weight is a per-second
    # rate and a completed rise collects weight * Δphi * dt — at weight 5 that is
    # 0.1 against a destination stack worth ~3.75/s once held (standing_composite
    # alone), a 35x gap between the goal and the only signal available on the
    # way to it. At 45 a rise is worth 0.90, the companion height term adds 0.18,
    # and the pair together still clears the +30 bounty's 0.60: the invariant the
    # contract test asserts is that a COMPLETED rise collects at least as much
    # from the two potentials as the one-shot spike pays, because the 2026-11
    # gate measurements show NOTHING explores into that spike (0 fires per 2048
    # episodes under random or slow-resampled actions, /tmp/gate_reach2.py) — the
    # path is the only thing that can start the run moving. Scaling a
    # potential-based term changes nothing about the optimal policy (Ng et al.
    # 1999), only how loudly the path speaks.
    cfg.rewards["upright_progress"] = RewardTermCfg(
        func=mdp.upright_progress,
        weight=45.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
        },
    )
    # ``height_progress`` — Δ min(trunk z, ceiling). z-axis companion: the last
    # crouch→stand mile is mostly a height change at modest tilt, exactly
    # where upright Gaussians are flat and Δcos(tilt) is tiny. Ceiling set
    # just above STAND_Z so a completed stand collects the full Δ, and any
    # bobbing above stance pays nothing. Full prone→stand rise ≈ +0.050 of
    # clipped height, so at weight 180 that is 0.18 per rise — deliberately the
    # smaller half of the pair, because tilt is what the fallen spawn actually
    # has to change.
    cfg.rewards["height_progress"] = RewardTermCfg(
        func=mdp.height_progress,
        weight=180.0,
        params={
            "ceiling": 0.115,
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
        },
    )

    # ── Recovery economics: make waiting strictly worse than trying ───────────
    # Both ported from the production velstand recipe, which is the run that
    # learned this recovery in ~2000 iterations. The dense stack above prices the
    # path and the destination; these two price the DECISION to attempt at all.
    #
    # ``fallen_tax``: -0.5 per step while toppled. Without it, lying flat costs
    # ~0 while every attempt pays action_rate / torque_rate, so "wait out the
    # episode" beat "try and fail" for exactly the states the policy has not yet
    # mastered — the production lesson #3. It arms on a genuine fall (>40° tilt)
    # and releases only on a finished stand (hysteresis, see RECOVERED_UP_*), so
    # the crouch just under the gate is not a free rest state either. Unlike the
    # velstand this env spawns already fallen, so the tax is honest from step 0
    # and needs no "protect the walking phase" delay.
    cfg.rewards["fallen_tax"] = RewardTermCfg(
        func=mdp.fallen_state_penalty,
        weight=-0.5,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
            "gate_tilt_above_deg": FALLEN_TILT_DEG,
            # Both release values are the START of a tightening ramp, not the
            # deployment bar — see recovery_gate_tax_release below. Releasing on
            # a 40 deg / 0.070 m stand means the crouch the policy CAN reach
            # stops the bleeding; at the final 25 deg / 0.095 m bar it could not,
            # so the tax ran for the whole episode no matter what it did.
            "release_tilt_below_deg": START_RECOVERED_UP_TILT_DEG,
            "release_z_above": START_RECOVERED_UP_Z,
            # The same "sustained and supported" definition as the bounty, so
            # the two can never disagree about what a finished stand is.
            "release_vz_abs_max": RECOVERED_VZ_ABS_MAX,
            "release_hold_s": RECOVERED_HOLD_S,
        },
    )
    # ``recovery_success``: +30 per fire the frame a fallen env is genuinely up
    # (tilt < 25° AND z > 0.095, held and supported), re-armed only by falling
    # again. Note the reward manager multiplies EVERY term by dt, so this weight
    # is a rate and one fire is worth 30 * POLICY_DT_S = 0.6, not 30 -- against
    # the 0.72 a completed prone->stand rise collects from the two progress
    # terms, which is the invariant the contract test pins. This is the endpoint
    # gradient the dense gated terms cannot provide: with gamma=0.995 and a 3-4 s
    # recovery, the destination mass arrives so late in the episode that its
    # discounted value is a fraction of a unit. Production runs at +10; raised
    # here because this run has 2500 iterations to find it AND because the 2026-11
    # version of this term sat at exactly 0.0 for two full runs — a bounty that
    # never pays is not a gradient no matter how loud it is, so the fix was the
    # spawn, and this number only decides how hard the path gets reinforced once
    # it exists.
    cfg.rewards["recovery_success"] = RewardTermCfg(
        func=mdp.recovery_success,
        weight=30.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
            "fallen_tilt_deg": FALLEN_TILT_DEG,
            "min_fallen_s": RECOVERY_MIN_FALLEN_S,
            # Starts at the reachable rung, ends at RECOVERED_UP_*, always
            # together with the tax release above (see recovery_gate_bounty).
            "up_tilt_deg": START_RECOVERED_UP_TILT_DEG,
            "up_z": START_RECOVERED_UP_Z,
            "up_vz_abs_max": RECOVERED_VZ_ABS_MAX,
            "up_hold_s": RECOVERED_HOLD_S,
        },
    )

    #---------------------------- Rewards: stay vertical -------------
    cfg.rewards["upright_linear"] = RewardTermCfg(
        func=mdp.body_upright_linear,
        weight=1.5,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",))},
    )
    # cos-like pull runs out of gradient near vertical; this Gaussian is strongest
    # exactly there and stops the ~37 deg back-lean compromise. Gated on height so
    # "crouch low and vertical" cannot farm it.
    cfg.rewards["upright_sharp"] = RewardTermCfg(
        func=mdp.upright_gaussian_at_height,
        weight=1.5,
        params={
            "std": 0.3,
            "height_low": SIT_Z,
            "height_high": STAND_Z,
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
        },
    )
    # Multiplicative goal score: a deficiency in any factor collapses the whole
    # term, so the lean / crouch / half-pose compromises never pay. Broad stds on
    # purpose — with tight ones the lean basin scored ~5e-5 and the term was
    # invisible to the policy.
    cfg.rewards["standing_composite"] = RewardTermCfg(
        func=mdp.standing_composite_score,
        weight=3.75,
        params={
            "target_height": STAND_Z,
            "height_std": 0.04,
            "upright_std": 0.40,
            "pose_std": 0.40,
            "joint_indices": _LEG_JOINTS,
            "target_overrides": None,
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
        },
    )

    # Head is commandable here (unlike ground_pick): the recovery does not need
    # the neck, and the runtime still wants to look around once the duck is up.
    cfg.rewards["head_pose_tracking"].weight = 0.75

    #---------------------------- Rewards: regularisation ------------
    # Identical to the velocity task's set and absolute weights — see the task
    # mass note above for why the parity is real now. joint_torque_rate_l2 and
    # arrival_damping start at 0 and are phased in late by the smoothness-polish
    # curricula: two runs proved that ANY attempt-tax active during recovery
    # DISCOVERY (while ground_state_mix is still ramping the hard poses) prevents
    # the flip from being found at all. Timing, not magnitude.
    cfg.rewards["joint_torque_rate_l2"] = RewardTermCfg(
        func=mdp.joint_torque_rate_l2, weight=0.0
    )
    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("trunk_base",)
    cfg.rewards["body_ang_vel"].weight = -0.05
    cfg.rewards["angular_momentum"].weight = -0.02
    if "head_pose_bias" in cfg.rewards:
        # Upright gate (ported from the production velstand recipe, 2026-11):
        # the ground/rising phase must contribute NOTHING to the head-bias EMA
        # so arriving upright starts the droop clock from ~0 and the recovery
        # is not taxed on a head position it cannot control while prone. The
        # gate multiplies the error BEFORE the EMA (see mdp.head_pose_bias_-
        # penalty) so this is a hard exemption, not just a scaled output.
        # Values match arrival_damping: full exemption below z=0.09 or beyond
        # 45° tilt, full charge above z=0.11 and inside 20° tilt.
        cfg.rewards["head_pose_bias"].weight = 0.0  # ramped by curriculum
        cfg.rewards["head_pose_bias"].params.update({
            "gate_height_low":    0.09,
            "gate_height_high":   0.11,
            "gate_tilt_full_deg": 20.0,
            "gate_tilt_zero_deg": 45.0,
        })

    #---------------------------- Events ----------------------------
    cfg.events["reset_action_history"] = EventTermCfg(
        func=mdp.reset_action_history,
        mode="reset",
    )
    cfg.events["reset_base"].params["pose_range"]["z"] = STANDING_Z

    # The start state IS the curriculum. Stage-0 mix is already FLIP-DOMINANT
    # (see ground_state_mix below); the two upright buckets only keep the hold and
    # the sit hand-off alive.
    cfg.events["set_ground_state"] = EventTermCfg(
        func=mdp.set_random_ground_state,
        mode="reset",
        params={
            "face_down_prob": 0.45,   # belly down, flat + tucked + falling forward
            "face_up_prob": FACE_UP_PROB,  # on the back: measured unsolvable, see above
            "sitting_prob": 0.25,     # the sit<->standup hand-off state
            "standing_prob": 0.30,    # also learn to HOLD a stand, not just rise
            "prone_z_min": PRONE_Z[0],
            "prone_z_max": PRONE_Z[1],
            "sitting_joint_overrides": SITTING_TARGET_OVERRIDES,
            "sitting_joint_noise_std": 0.12,
            "sitting_tilt_max": math.radians(10),
            "sitting_z_min": SITTING_Z[0],
            "sitting_z_max": SITTING_Z[1],
            "standing_z_min": STANDING_Z[0],
            "standing_z_max": STANDING_Z[1],
            # Partial-roll noise on face-up spawns. Back-recovery was
            # seed-lucky before this: the reward landscape from a flat supine
            # start to prone is FLAT until the roll completes, so near-on-side
            # starts (partway along the roll) are a built-in reverse curriculum.
            # Kept for the day the on-the-back bucket becomes reachable; today
            # face_up_prob is 0 so this multiplies an empty bucket.
            "face_up_roll_max": math.radians(90),
            # The same treatment used to be applied to the belly-down bucket at
            # +-90 deg, and /tmp/elan_probe.py measured the result: an on-side
            # (roll 90 deg) spawn is its own trap — the search crossed the gate
            # ZERO times from it, in both joint configurations, and the best
            # score it found was NEGATIVE. Rolling the prone spawn also cannot
            # change cos(tilt), so all the +-90 deg noise did was move a third
            # of the batch into an unsolvable state. +-25 deg keeps the shoulder
            # asymmetry (real DR: a fall is never perfectly square) without any
            # of the dead weight.
            "face_down_roll_max": math.radians(25),
            # The fallen bucket is dropped in the configuration that has a
            # solution and with the momentum a trip carries. Both are the
            # measurement, not a guess: from the flat prone state at 0 rad/s,
            # 57 600 CEM-sampled states across both collision assets crossed the
            # START gate zero times; the same search at 2 rad/s crossed it 1003
            # times and the deployment bar 137 times. Legs folded under + chin in
            # is the production roulade's own mid-roll birth state.
            "fallen_joint_overrides": FALLEN_TUCK_OVERRIDES,
            "fallen_tuck_factor_range": FALLEN_TUCK_FACTOR,
            "fallen_joint_noise_std": FALLEN_JOINT_NOISE_STD,
            "fallen_omega_range": FALLEN_SPAWN_OMEGA_EASY,
            "face_up_omega_range": (0.0, 0.0),
            # The lie angle is NOT a curriculum axis any more (see
            # spawn_elan_band below): every non-zero pitch spawn collapses flat
            # inside 0.8 s, so widening the band only renamed a transient. The
            # band is pinned at the flat, genuinely-fallen 75-90 deg it collapses
            # to, and it must stay above the "genuinely fallen" gate so every
            # fallen spawn is an armed recovery.
            "face_up_tilt_min": math.radians(FALLEN_SPAWN_TILT_MIN_DEG),
            "face_down_tilt_min": math.radians(FALLEN_SPAWN_TILT_MIN_DEG),
            "face_up_tilt_max": math.radians(FALLEN_SPAWN_TILT_MAX_DEG),
            "face_down_tilt_max": math.radians(FALLEN_SPAWN_TILT_MAX_DEG),
        },
    )

    cfg.events["push_robot"].params["velocity_range"] = {
        "x": (0.0, 0.0),
        "y": (0.0, 0.0),
    }

    #---------------------------- Terminations ----------------------
    # fell_over is a height test in this repo (root below 0.10 m): every valid
    # start state here is below it, so it would kill episodes on step 1.
    cfg.terminations.pop("fell_over", None)
    cfg.terminations["nan_state"] = TerminationTermCfg(
        func=mdp.robot_state_is_nan,
        time_out=False,
        params={"sensor_names": ("feet_ground_contact",)},
    )

    #---------------------------- Curriculum ------------------------
    cfg.curriculum.pop("staged_curriculum", None)

    # Easy -> hard start states, the shape the production recipe uses, and the
    # 60 %-belly-down experiment it replaces is now MEASURED WRONG: with that
    # mix the upright buckets went backwards (sit->stand, which a mostly-upright
    # batch had taken to standing_composite 1.38, ended at 0.19 and a closed-loop
    # sit spawn still sitting at z 0.068). The recovery is not a separate skill
    # the batch can be spent on -- it is the rise, executed from a worse start
    # pose, so the rise has to stay funded.
    #
    # What changed (2026-11): the on-the-back bucket is no longer introduced at
    # all. Its stage-3 20 % used to be paid for with 20 % of the batch that is
    # physically incapable of ever collecting a reward (0 gate crossings from any
    # supine spawn, with or without momentum), i.e. pure gradient noise plus a
    # fallen_tax drain that only teaches "stop moving". Difficulty now comes from
    # the share of the fallen bucket and from spawn_elan_band, not from a pose
    # the robot cannot rise from. Stages are spaced for the 2500-iteration budget.
    cfg.curriculum["ground_state_mix"] = CurriculumTermCfg(
        func=mdp.event_param_curriculum,
        params={
            "event_name": "set_ground_state",
            "param_stages": [
                # step,        standing, sitting, face_down, face_up
                {"step": 0, "params": {"standing_prob": 0.30, "sitting_prob": 0.25, "face_down_prob": 0.45, "face_up_prob": 0.00}},
                {"step": 400 * NUM_STEPS_PER_ENV, "params": {"standing_prob": 0.25, "sitting_prob": 0.20, "face_down_prob": 0.55, "face_up_prob": 0.00}},
                {"step": 800 * NUM_STEPS_PER_ENV, "params": {"standing_prob": 0.20, "sitting_prob": 0.20, "face_down_prob": 0.60, "face_up_prob": 0.00}},
                {"step": 1200 * NUM_STEPS_PER_ENV, "params": {"standing_prob": 0.15, "sitting_prob": 0.20, "face_down_prob": 0.65, "face_up_prob": 0.00}},
            ],
        },
    )

    # THE AXIS THAT ACTUALLY CORRELATES WITH DIFFICULTY. The lie-angle band this
    # term replaced was decorative: measured, every spawn from 15 to 75 deg falls
    # to 80-91 deg within 2 s whatever the joints are, so widening it changed the
    # first 0.8 s of an episode and nothing else. Pitch rate changes the answer:
    # at omega in [2, 3] rad/s the tucked prone spawn is solvable in 1003 of the
    # states an open-loop search visits, at [0, 0] it is solvable in 0. Widen the
    # floor towards zero as the policy gets strong, but never to zero — the
    # range is sampled UNIFORMLY, so stage 3's [1.5, 3] still contains the easy
    # draws, and the deployment case (tripped while walking) is a 2-3 rad/s fall,
    # not a 0 rad/s one. A passive placement stays out of scope by physics, not
    # by curriculum choice.
    cfg.curriculum["spawn_elan_band"] = CurriculumTermCfg(
        func=mdp.event_param_curriculum,
        params={
            "event_name": "set_ground_state",
            "param_stages": [
                {"step": 0, "params": {"fallen_omega_range": FALLEN_SPAWN_OMEGA_EASY}},
                {"step": 400 * NUM_STEPS_PER_ENV, "params": {"fallen_omega_range": (1.75, 3.0)}},
                {"step": 800 * NUM_STEPS_PER_ENV, "params": {"fallen_omega_range": FALLEN_SPAWN_OMEGA}},
                {"step": 1200 * NUM_STEPS_PER_ENV, "params": {"fallen_omega_range": FALLEN_SPAWN_OMEGA}},
            ],
        },
    )

    # The recovery gate, tightened in step with the élan floor above. Two
    # curriculum terms because two reward terms read the gate, and they MUST move
    # together: the tax release and the bounty are the same "a stand counts"
    # decision, and production run-5's crouch-endpoint lesson is exactly what a
    # disagreement between them looks like (tax stops, bounty never fires, the
    # half-stand is a free rest state). The weight never changes here -- only the
    # bar.
    #
    # Invariants asserted by tests/test_61d_obs_contract.py:
    #   * gate tilt stays BELOW the spawn band floor (75 deg) at every stage,
    #   * gate z stays ABOVE the prone spawn height (PRONE_Z ceiling), so no
    #     spawn can satisfy the gate on the frame it is created,
    #   * the last stage is the deployment bar RECOVERED_UP_*,
    #   * all three squeeze terms share the same 0/400/800/1200 step table.
    cfg.curriculum["recovery_gate_bounty"] = CurriculumTermCfg(
        func=mdp.reward_param_curriculum,
        params={
            "reward_name": "recovery_success",
            "param_stages": [
                {"step": 0, "params": {"up_tilt_deg": 40.0, "up_z": 0.070}},
                {"step": 400 * NUM_STEPS_PER_ENV, "params": {"up_tilt_deg": 36.0, "up_z": 0.080}},
                {"step": 800 * NUM_STEPS_PER_ENV, "params": {"up_tilt_deg": 30.0, "up_z": 0.088}},
                {"step": 1200 * NUM_STEPS_PER_ENV, "params": {"up_tilt_deg": RECOVERED_UP_TILT_DEG, "up_z": RECOVERED_UP_Z}},
            ],
        },
    )
    cfg.curriculum["recovery_gate_tax_release"] = CurriculumTermCfg(
        func=mdp.reward_param_curriculum,
        params={
            "reward_name": "fallen_tax",
            "param_stages": [
                {"step": 0, "params": {"release_tilt_below_deg": 40.0, "release_z_above": 0.070}},
                {"step": 400 * NUM_STEPS_PER_ENV, "params": {"release_tilt_below_deg": 36.0, "release_z_above": 0.080}},
                {"step": 800 * NUM_STEPS_PER_ENV, "params": {"release_tilt_below_deg": 30.0, "release_z_above": 0.088}},
                {"step": 1200 * NUM_STEPS_PER_ENV, "params": {"release_tilt_below_deg": RECOVERED_UP_TILT_DEG, "release_z_above": RECOVERED_UP_Z}},
            ],
        },
    )

    cfg.curriculum["push_magnitude"] = CurriculumTermCfg(
        func=mdp.push_curriculum,
        params={
            "event_name": "push_robot",
            "push_stages": [
                {"step": 0, "velocity_range": {"x": (0.0, 0.0), "y": (0.0, 0.0)}},
                {"step": 1400 * NUM_STEPS_PER_ENV, "velocity_range": {"x": (-0.08, 0.08), "y": (-0.08, 0.08)}},
                {"step": 2000 * NUM_STEPS_PER_ENV, "velocity_range": {"x": VELOCITY_PUSH_RANGE, "y": VELOCITY_PUSH_RANGE}},
            ],
        },
    )

    # The attempt tax. Every earlier stage of the old ramp landed INSIDE the
    # discovery window and helped teach "do nothing": a recovery flip is the
    # largest action swing in the whole task family. The shape is now flat-and-tiny
    # through the whole squeeze (the élan band and the recovery gate both stop
    # moving at iter 1200) and only tightens afterwards, stopping at -0.5 so the
    # flip stays cheaper than the tax it used to carry.
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=mdp.reward_weight,
        params={
            "reward_name": "action_rate_l2",
            "weight_stages": [
                {"step": 0, "weight": -0.1},
                {"step": 1400 * NUM_STEPS_PER_ENV, "weight": -0.2},
                {"step": 1800 * NUM_STEPS_PER_ENV, "weight": -0.35},
                {"step": 2100 * NUM_STEPS_PER_ENV, "weight": -0.5},
            ],
        },
    )

    # Smoothness polish, all introduced AFTER the ground_state_mix / élan-band
    # squeeze finishes at iter 1200. If recovery degrades after this point,
    # soften the last stage — do NOT move the introduction earlier.
    cfg.curriculum["arrival_damping_weight"] = CurriculumTermCfg(
        func=mdp.reward_weight,
        params={
            "reward_name": "arrival_damping",
            "weight_stages": [
                {"step": 0, "weight": 0.0},
                {"step": 1500 * NUM_STEPS_PER_ENV, "weight": -0.025},
                {"step": 1900 * NUM_STEPS_PER_ENV, "weight": -0.05},
            ],
        },
    )
    cfg.curriculum["head_pose_bias_weight"] = CurriculumTermCfg(
        func=mdp.reward_weight,
        params={
            "reward_name": "head_pose_bias",
            "weight_stages": [
                {"step": 0, "weight": 0.0},
                {"step": 1500 * NUM_STEPS_PER_ENV, "weight": 0.35},
                {"step": 1900 * NUM_STEPS_PER_ENV, "weight": 1.0},
            ],
        },
    )
    # torque-rate smoothing is the one polish term the production standup recipe
    # runs from step 0 at -2e-3 ("penalises torque CHANGE, not magnitude or
    # rotation -> smooths transfer without blocking the recovery flip"), so it
    # can land well before the arrival / head terms and buy the sim2real
    # smoothness while there is still budget left to absorb it. Timed against the
    # squeeze finishing at 1200: the first stage lands during discovery but is
    # the term that measurably does not block it.
    cfg.curriculum["torque_rate_weight"] = CurriculumTermCfg(
        func=mdp.reward_weight,
        params={
            "reward_name": "joint_torque_rate_l2",
            "weight_stages": [
                {"step": 0, "weight": 0.0},
                {"step": 600 * NUM_STEPS_PER_ENV, "weight": -1e-3},
                {"step": 1200 * NUM_STEPS_PER_ENV, "weight": -2e-3},
            ],
        },
    )

    #---------------------------- Play mode -------------------------
    if play:
        # Drop into one bucket by hand without having the batch beat you to it.
        cfg.events["set_ground_state"].params.update({
            "face_down_prob": 0.0,
            "face_up_prob": 0.0,
            "sitting_prob": 0.5,
            "standing_prob": 0.5,
        })
        cfg.events["push_robot"].params["velocity_range"] = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
        }

    return cfg


MicroduckStandUpRlCfg: RslRlOnPolicyRunnerCfg = deepcopy(MicroduckVelocityRlCfg)
MicroduckStandUpRlCfg.experiment_name = "mjlab_microduck_standup"
MicroduckStandUpRlCfg.wandb_project = "mjlab_microduck_standup"
# 2500 iterations, the same order as the rest of the released task family. The
# 8000 this used to carry was bought with the wrong asset: it existed because
# the four curriculum stages needed 4500 iterations of squeeze to reach a flat
# prone spawn, and the spawn it reached was the one measured to have NO solution
# (0 gate crossings in 57 600 searched states). Buying more iterations to search
# longer for an unsolvable goal is how the previous run spent 49 minutes and
# logged recovery_success = 0.0 the whole way. Now the squeeze finishes at iter
# 1200 against a birth that IS solvable, leaving 1300 iterations of policy
# training against the true 25 deg / 0.095 m deployment bar -- the same tail the
# sitstand squeeze gets -- and the reward economics are already net-positive at
# iter 0 instead of iter 6000. save_interval 250 so a closed-loop sweep can pick
# the best checkpoint instead of assuming the last one is it.
MicroduckStandUpRlCfg.max_iterations = 2_500
MicroduckStandUpRlCfg.save_interval = 250
# Discount: 0.99 -> 0.995. At 50 policy Hz the old gamma has a ~100-step (2 s)
# effective horizon, so a recovery that arrives 3-4 s after the drop is worth
# less than 20% of its face value to the value function — with a destination-only
# stack that is a self-inflicted "never discovered". 0.995 doubles the horizon
# to ~200 steps (4 s), which is one full roll-and-rise. Paired with the +30
# bounty (0.6 in dt units), whose whole purpose is to survive that discount.
MicroduckStandUpRlCfg.algorithm.gamma = 0.995
# Entropy bonus left at the velocity task's 0.01. It was doubled to 0.02 for the
# "exploration is the scarce resource" argument, and the measured result was a
# mean action std that climbed from 0.57 (iter 58) straight THROUGH its 1.0
# initial value to 1.09 while the mean reward fell from +7.6 to -13.8: in the
# region where the task has no gradient (a flat-prone episode) the entropy term is
# the only gradient there is, so the policy was paid to get noisier. Exploration
# for this task comes from the spawn distribution -- which is now a spread of
# climb lengths -- not from a wider sampling of the same action.
MicroduckStandUpRlCfg.algorithm.entropy_coef = 0.01

# Rough-terrain twin: same recipe, own log directory (see the velocity cfg's
# MICRODUCK_ROUGH_TERRAINS_CFG for what "rough" means here).
MicroduckStandUpRoughRlCfg: RslRlOnPolicyRunnerCfg = deepcopy(MicroduckStandUpRlCfg)
MicroduckStandUpRoughRlCfg.experiment_name = "mjlab_microduck_standup_rough"
MicroduckStandUpRoughRlCfg.wandb_project = "mjlab_microduck_standup_rough"
