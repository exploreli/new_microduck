# Copyright 2026 Marc Duclusaud

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:

#     http://www.apache.org/licenses/LICENSE-2.0

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner


class MicroduckOnPolicyRunner(VelocityOnPolicyRunner):
    """Runner for tasks that train with a symmetry (mirror-loss) term.

    rsl_rl's ``resolve_symmetry_config`` injects ``_env`` into the SAME dict
    object that ends up in ``train_cfg["algorithm"]["symmetry_cfg"]``, and that
    dict is written to the run's params.yaml. An ``_env`` holds an MjSpec, which
    is not picklable, so a plain runner crashes at checkpoint time. Dropping the
    key from the train_cfg copy -- and only from the copy -- leaves the PPO's own
    reference intact.

    Only the roulade slot uses this runner today: it is the only task with
    ``symmetry_cfg`` set. The walking/posture slots keep plain
    ``VelocityOnPolicyRunner`` because their algorithm cfg has no symmetry dict
    for ``_env`` to appear in.
    """

    def __init__(self, env, train_cfg: dict, log_dir=None, device="cpu", **kwargs):
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        alg = train_cfg.get("algorithm", {})
        sym = alg.get("symmetry_cfg") if isinstance(alg, dict) else None
        if isinstance(sym, dict) and "_env" in sym:
            alg["symmetry_cfg"] = {k: v for k, v in sym.items() if k != "_env"}


from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    make_microduck_velocity_env_cfg,
    MicroduckVelocityRlCfg,
    MicroduckVelocityRoughRlCfg,
)
from mjlab_microduck.tasks.microduck_stand_env_cfg import (
    make_microduck_stand_env_cfg,
    MicroduckStandRlCfg,
)
from mjlab_microduck.tasks.microduck_sitstand_env_cfg import (
    make_microduck_sitstand_env_cfg,
    MicroduckSitStandRlCfg,
    MicroduckSitStandRoughRlCfg,
)
from mjlab_microduck.tasks.microduck_ground_pick_env_cfg import (
    make_microduck_ground_pick_env_cfg,
    MicroduckGroundPickRlCfg,
    MicroduckGroundPickRoughRlCfg,
)
from mjlab_microduck.tasks.microduck_standup_env_cfg import (
    make_microduck_standup_env_cfg,
    MicroduckStandUpRlCfg,
    MicroduckStandUpRoughRlCfg,
)
from mjlab_microduck.tasks.microduck_roulade_env_cfg import (
    make_microduck_roulade_env_cfg,
    MicroduckRouladeRlCfg,
)
from mjlab_microduck.tasks.microduck_ball_kick_env_cfg import (
    make_microduck_ball_kick_env_cfg,
    MicroduckBallKickRightRlCfg,
    MicroduckBallKickLeftRlCfg,
    BALL_KICK_TASK_IDS,
)
from mjlab_microduck.tasks.microduck_velstand_env_cfg import (
    make_microduck_velstand_env_cfg,
    MicroduckVelStandRlCfg,
    MicroduckVelStandRoughRlCfg,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Microduck",
    env_cfg=make_microduck_velocity_env_cfg(),
    play_env_cfg=make_microduck_velocity_env_cfg(play=True),
    rl_cfg=MicroduckVelocityRlCfg,
    runner_cls=VelocityOnPolicyRunner,
)

# Stand slot: hold the stance under pushes, zero twist command, still tracks
# head-pose commands. Same 61D observation contract as the velocity task, so
# the runtime feeds both policies from one observation buffer.
register_mjlab_task(
    task_id="Mjlab-Stand-Microduck",
    env_cfg=make_microduck_stand_env_cfg(),
    play_env_cfg=make_microduck_stand_env_cfg(play=True),
    rl_cfg=MicroduckStandRlCfg,
    runner_cls=VelocityOnPolicyRunner,
)

# Posture tasks. All three train on robot_allcollisions.xml (the seated, bowed
# and fallen poses all rest bodies on the ground) and all three keep the 61D
# actor observation, so the runtime feeds every slot from one buffer. Their
# twist slot carries task-specific semantics instead of a velocity:
#   sitstand   [sit_flag, 0, 0]        posture command, ramped internally
#   groundpick [cos(2*pi*phi), sin(2*pi*phi), 0]   cyclic phase clock
#   standup    ~zero                   not commandable, slot kept for parity
register_mjlab_task(
    task_id="Mjlab-SitStand-Microduck",
    env_cfg=make_microduck_sitstand_env_cfg(),
    play_env_cfg=make_microduck_sitstand_env_cfg(play=True),
    rl_cfg=MicroduckSitStandRlCfg,
    runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-GroundPick-Microduck",
    env_cfg=make_microduck_ground_pick_env_cfg(),
    play_env_cfg=make_microduck_ground_pick_env_cfg(play=True),
    rl_cfg=MicroduckGroundPickRlCfg,
    runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-StandUp-Microduck",
    env_cfg=make_microduck_standup_env_cfg(),
    play_env_cfg=make_microduck_standup_env_cfg(play=True),
    rl_cfg=MicroduckStandUpRlCfg,
    runner_cls=VelocityOnPolicyRunner,
)

# ---------------------------------------------------------------------------
# Roulade — forward roll over the head, land back on the feet.
#
# Episodic, not commandable: the twist slot carries ~0 and the head(4)/body(6)
# pose slots are constant-zero padding, because the head IS the task (it is the
# roll's pivot). The deployment consequence, same as ground_pick: the runtime
# must send zeros in the pose slots while this slot is active.
#
# Observation contract unchanged (61D, byte-identical layout), so the runtime
# still feeds it from the shared buffer. This is the only tutorial task trained
# with the mirror loss, hence MicroduckOnPolicyRunner.
# ---------------------------------------------------------------------------
register_mjlab_task(
    task_id="Mjlab-Roulade-Microduck",
    env_cfg=make_microduck_roulade_env_cfg(),
    play_env_cfg=make_microduck_roulade_env_cfg(play=True),
    rl_cfg=MicroduckRouladeRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# ---------------------------------------------------------------------------
# BallKick — kick a 70 mm / 15 g ball forward off the kicking foot.
#
# The only task in the package with a SECOND scene entity (the ball), and the
# only one trained FLAT with no *-Rough sibling: a ball on 1.5 cm cobbles is a
# different task, not a harder version of this one.
#
# Observation contract unchanged (61D). The twist slot carries ~0 and the
# head(4)/body(6) slots are zero padding, same rule as ground_pick and roulade.
# The ball never reaches the actor -- the printed duck has no ball sensing, so
# an exported kick policy is byte-compatible with the six-slot buffer the
# runtime already builds. Plain VelocityOnPolicyRunner: the mirror loss is
# deliberately OFF (a one-footed skill has no mirror image to average with).
#
# TWO TASKS, ONE PER KICKING FOOT. There is no spare actor slot to encode which
# foot should kick, and a mirror loss would blend the two into a policy that
# does neither, so right and left are separate runs with separate log dirs
# (mjlab_microduck_ball_kick_right / _left) and separate ONNX files. The v1 id
# `Mjlab-BallKick-Microduck` stays registered as an alias of the RIGHT foot so
# the deployed runtime's slot reference and existing play/export commands keep
# working; the left foot has no deployed consumer yet.
# ---------------------------------------------------------------------------
register_mjlab_task(
    task_id=BALL_KICK_TASK_IDS["right"],
    env_cfg=make_microduck_ball_kick_env_cfg(kick_foot="right"),
    play_env_cfg=make_microduck_ball_kick_env_cfg(play=True, kick_foot="right"),
    rl_cfg=MicroduckBallKickRightRlCfg,
    runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
    task_id=BALL_KICK_TASK_IDS["left"],
    env_cfg=make_microduck_ball_kick_env_cfg(kick_foot="left"),
    play_env_cfg=make_microduck_ball_kick_env_cfg(play=True, kick_foot="left"),
    rl_cfg=MicroduckBallKickLeftRlCfg,
    runner_cls=VelocityOnPolicyRunner,
)

# v1 alias == the right foot, always (independent of the cfg's KICK_FOOT flag,
# which only decides what an argument-less make_* call trains).
register_mjlab_task(
    task_id=BALL_KICK_TASK_IDS["legacy"],
    env_cfg=make_microduck_ball_kick_env_cfg(kick_foot="right"),
    play_env_cfg=make_microduck_ball_kick_env_cfg(play=True, kick_foot="right"),
    rl_cfg=MicroduckBallKickRightRlCfg,
    runner_cls=VelocityOnPolicyRunner,
)

# ---------------------------------------------------------------------------
# VelStand — walking and fall recovery in ONE policy.
#
# The seventh slot is not a new skill, it is two existing ones fused: the walk
# recipe plus a recovery layer gated on trunk tilt, so a duck that is toppled
# while walking gets up inside the same episode instead of waiting for the
# router to notice. It therefore replaces the walk/recovery PAIR at deployment
# (see the runtime's `velstand` slot), while keeping the exact same contract:
# 61D actor observation, twist slot = a real velocity command (the one slot
# besides plain velocity that is commandable), head_pose live, body_pose
# padding.
#
# Robot is the all-collision asset (a recovery pushes off the floor) and the
# task is trained with the plain velocity runner and hyperparameters -- the
# recovery is a reward layer and a reset distribution, not a different way to
# learn. Unlike the other tasks this one does have BOTH a flat and a rough run:
# it travels, so mjlab's terrain-difficulty curriculum is kept for the rough
# variant (the standup task drops it because it never moves).
# ---------------------------------------------------------------------------
register_mjlab_task(
    task_id="Mjlab-VelStand-Microduck",
    env_cfg=make_microduck_velstand_env_cfg(),
    play_env_cfg=make_microduck_velstand_env_cfg(play=True),
    rl_cfg=MicroduckVelStandRlCfg,
    runner_cls=VelocityOnPolicyRunner,
)

# ---------------------------------------------------------------------------
# Rough-terrain variants of the five trainable slots that need them.
#
# Same robot, same sensors, same 61D actor observation: the only difference is
# the ground (see MICRODUCK_ROUGH_TERRAINS_CFG in the velocity cfg -- 1.5 cm
# stairs, 1 cm cobbles, 5.7 deg slopes, 25% of the patches still flat). No
# height_scan reaches the policy in either variant, so a *-Rough checkpoint
# exports to exactly the same onnx slot as its flat twin and the runtime needs
# no change; it is a robustness retrain, not a new capability.
#
# They are separate task ids because they are separate training runs: use the
# rough play cfg to inspect a checkpoint on terrain.
# ---------------------------------------------------------------------------
_ROUGH_TASKS = (
    (
        "Mjlab-Velocity-Rough-Microduck",
        make_microduck_velocity_env_cfg,
        MicroduckVelocityRoughRlCfg,
    ),
    (
        "Mjlab-SitStand-Rough-Microduck",
        make_microduck_sitstand_env_cfg,
        MicroduckSitStandRoughRlCfg,
    ),
    (
        "Mjlab-GroundPick-Rough-Microduck",
        make_microduck_ground_pick_env_cfg,
        MicroduckGroundPickRoughRlCfg,
    ),
    (
        "Mjlab-StandUp-Rough-Microduck",
        make_microduck_standup_env_cfg,
        MicroduckStandUpRoughRlCfg,
    ),
    (
        "Mjlab-VelStand-Rough-Microduck",
        make_microduck_velstand_env_cfg,
        MicroduckVelStandRoughRlCfg,
    ),
)
for _task_id, _make_cfg, _rl_cfg in _ROUGH_TASKS:
    register_mjlab_task(
        task_id=_task_id,
        env_cfg=_make_cfg(rough=True),
        play_env_cfg=_make_cfg(play=True, rough=True),
        rl_cfg=_rl_cfg,
        runner_cls=VelocityOnPolicyRunner,
    )
