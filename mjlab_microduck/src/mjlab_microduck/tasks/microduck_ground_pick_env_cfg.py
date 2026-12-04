# Copyright 2026 Marc Duclusaud

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License at:

#     http://www.apache.org/licenses/LICENSE-2.0

"""Microduck ground pick: reach for the floor, then return to STAND.

One policy, one cyclic gesture, driven by a phase clock in the twist slot:

    command[:3] = [cos(2*pi*phase), sin(2*pi*phase), 0]
    phase = (t / GP_PERIOD) % 1, randomised per env at reset

The 4.0 s cycle has a 1.5 s descent, a 0.2 s low hold, a 1.5 s rise and a
0.8 s upright rest. The reward stack follows the production microduck_rl task:

* mouth height (target 0 m, std 0.10 m) pulls the bill toward the floor;
* mouth orientation points the bill downward;
* head impact forbids touching the ground;
* separate leg and neck HOME rewards plus return-upright restore STAND;
* neck velocity is penalised during descent and the low hold, not during return;
* grounded, flat feet prevent stepping or rolling onto the foot edges.

The tutorial neck/head ranges now match production, so the former 35 deg folded-
knee reference and staged depth curriculum are intentionally gone. The policy
must discover the reach with the expanded neck workspace instead of tracking a
hand-picked low pose. Pinned geometry and open-loop probes remain diagnostics,
not substitutes for closed-loop training.

The tutorial keeps all-collision meshes, feet-flat protection and a delayed push
curriculum because its simplified BAM actuator has kp_fw=125 rather than the
production 200. Action smoothness follows the production three-stage schedule.
The 61D observation contract is unchanged; head_pose(4) and body_pose(6) stay
zero because the head IS part of this gesture. Re-measure after changing neck
limits, foot meshes, actuator gains or the HOME keyframe.
"""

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

# ── Gesture timing ──────────────────────────────────────────────────────────
# Same 4.0 s segmented clock as production: 1.5 s down, 0.2 s low, 1.5 s up,
# 0.8 s upright rest. Deployment must run the whole cycle, not stop at phase 0.7.
GP_PERIOD = 4.0
DESCENT_END = 0.375
HOLD_END = 0.425
RISE_END = 0.80
EPISODE_LENGTH_S = 15.0

# Production task-space target. Head contact, rather than an artificial positive
# height floor, defines "as close as possible without touching".
MOUTH_TARGET_Z = 0.0
MOUTH_REWARD_STD = 0.10

# Head commands are zero padding; these joints still need a clean HOME return.
_NECK_JOINTS = [5, 6, 7, 8]
_LEG_JOINTS = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]

# Production smoothness curriculum: learn the gross gesture first, then tighten.
ACTION_RATE_STAGES = [
    {"step": 0, "weight": -0.8},
    {"step": 250 * NUM_STEPS_PER_ENV, "weight": -1.5},
    {"step": 500 * NUM_STEPS_PER_ENV, "weight": -2.0},
]

# Hardware adaptation: the tutorial BAM has kp_fw=125 (production uses 200), so
# disturbances are introduced only after the reach and return have formed.
VELOCITY_PUSH_RANGE = (-0.15, 0.15)
VELOCITY_PUSH_INTERVAL_S = (3.0, 6.0)
PUSH_STAGES = [
    {"step": 0, "velocity_range": {"x": (0.0, 0.0), "y": (0.0, 0.0)}},
    {"step": 3000 * NUM_STEPS_PER_ENV, "velocity_range": {"x": (-0.03, 0.03), "y": (-0.03, 0.03)}},
    {"step": 6000 * NUM_STEPS_PER_ENV, "velocity_range": {"x": (-0.07, 0.07), "y": (-0.07, 0.07)}},
    {"step": 9000 * NUM_STEPS_PER_ENV, "velocity_range": {"x": (-0.10, 0.10), "y": (-0.10, 0.10)}},
    {"step": 11000 * NUM_STEPS_PER_ENV, "velocity_range": {"x": VELOCITY_PUSH_RANGE, "y": VELOCITY_PUSH_RANGE}},
]


def make_microduck_ground_pick_env_cfg(
    play: bool = False,
    rough: bool = False,
) -> ManagerBasedRlEnvCfg:
    # ``rough`` is handled by the velocity base (terrain grid, softened contacts,
    # solver budget, terrain-relative spawn heights). The head-vs-ground sensor this
    # task adds matches on the body named "terrain", which both the flat plane and
    # the generated grid use -- so the "do not touch your beak" term keeps working.
    cfg = make_microduck_velocity_env_cfg(play=play, rough=rough)

    if rough:
        # Stationary task: mjlab's terrain curriculum would grade every env as
        # "walked too little" and demote it to the flattest row, collapsing the run
        # back onto flat ground. Drop it and spread the envs over ALL rows instead.
        cfg.curriculum.pop("terrain_levels", None)
        cfg.scene.terrain.max_init_terrain_level = None

    #---------------------------- Robot / solver ---------------------
    cfg.scene.entities = {"robot": MICRODUCK_ALLCOLLISION_ROBOT_CFG}
    cfg.episode_length_s = EPISODE_LENGTH_S

    # Deep bow = trunk, head and folded legs all near the floor: many concurrent
    # contact pairs. The default contact budget overflows there and NaNs the
    # attempt out, so the solver is hardened exactly as in the sitstand cfg.
    # nconmax / njmax are SimulationCfg fields, NOT MujocoCfg ones — setting
    # them in the wrong place silently leaves the defaults in force.
    cfg.sim.nconmax = 200
    cfg.sim.njmax = 1024
    cfg.sim.mujoco.iterations = 30
    cfg.sim.mujoco.ls_iterations = 50

    #---------------------------- Sensor: head vs ground --------------
    # The neck subtree (neck, head, jaw) against the terrain. Contact remains an
    # explicit hard cost even though the new height reward has a lower floor.
    head_impact_cfg = ContactSensorCfg(
        name="head_impact_contact",
        primary=ContactMatch(mode="subtree", pattern="neck", entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("force",),
        reduce="netforce",
        num_slots=1,
    )
    cfg.scene.sensors = tuple(cfg.scene.sensors) + (head_impact_cfg,)

    #---------------------------- Command: phase clock ---------------
    # Built explicitly rather than by spreading vars(): the velocity task's
    # command cfg carries extra non-field attributes (build hooks,
    # rotation-env ranges) that the derived dataclass does not declare.
    base_command = cfg.commands["twist"]
    cfg.commands["twist"] = mdp.GroundPickPhaseCommandCfg(
        resampling_time_range=(GP_PERIOD, GP_PERIOD),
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
        period=GP_PERIOD,
        # Random start phase per env: decorrelates the batch so the value
        # function sees every segment at every iteration. In play mode the
        # cycle starts from standing instead (see the play section).
        randomize_phase=True,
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
        # The head is part of the gesture and its command slot is zero padding,
        # so head-pose tracking would fight the descent.
        "head_pose_tracking",
        "head_pose_bias",
    ]:
        cfg.rewards.pop(name, None)

    # Both read the twist slot to decide whether the duck "should be walking".
    # With a phase clock in that slot the test is meaningless (|command| == 1
    # always), and the gesture wants the feet planted rather than the gait
    # width, so they are switched off.
    cfg.rewards["no_stepping"].weight = 0.0
    cfg.rewards["feet_distance"].weight = 0.0

    # Weak always-on upright leaves room for the production near-floor reach.
    cfg.rewards["upright"].weight = 0.2
    cfg.rewards["body_ang_vel"].weight = -0.05
    cfg.rewards["angular_momentum"].weight = -0.02

    #---------------------------- Rewards: production task objectives ---
    cfg.rewards["mouth_ground_proximity"] = RewardTermCfg(
        func=mdp.mouth_ground_proximity_phased,
        weight=3.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", site_names=["mouth_tip"]),
            "std": MOUTH_REWARD_STD,
            "target_height": MOUTH_TARGET_Z,
            "command_name": "twist",
            "descent_end": DESCENT_END,
            "hold_end": HOLD_END,
            "rise_end": RISE_END,
        },
    )
    cfg.rewards["mouth_perpendicular_to_ground"] = RewardTermCfg(
        func=mdp.mouth_perpendicular_phased,
        weight=2.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", site_names=["mouth_tip"]),
            "command_name": "twist",
            "descent_end": DESCENT_END,
            "hold_end": HOLD_END,
            "rise_end": RISE_END,
        },
    )
    cfg.rewards["ground_pick_return_pose_legs"] = RewardTermCfg(
        func=mdp.ground_pick_return_pose_phased,
        weight=6.0,
        params={
            "std": 0.3,
            "command_name": "twist",
            "joint_indices": _LEG_JOINTS,
            "hold_end": HOLD_END,
            "rise_end": RISE_END,
        },
    )
    cfg.rewards["ground_pick_return_pose_neck"] = RewardTermCfg(
        func=mdp.ground_pick_return_pose_phased,
        weight=6.0,
        params={
            "std": 0.15,
            "command_name": "twist",
            "joint_indices": _NECK_JOINTS,
            "hold_end": HOLD_END,
            "rise_end": RISE_END,
        },
    )
    cfg.rewards["return_upright"] = RewardTermCfg(
        func=mdp.ground_pick_return_upright_phased,
        weight=4.0,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "std": 0.4,
            "command_name": "twist",
            "hold_end": HOLD_END,
            "rise_end": RISE_END,
        },
    )
    cfg.rewards["neck_vel_descent"] = RewardTermCfg(
        func=mdp.neck_vel_descent_penalty,
        weight=-0.1,
        params={
            "command_name": "twist",
            "joint_indices": _NECK_JOINTS,
            "hold_end": HOLD_END,
        },
    )

    #---------------------------- Rewards: feet planted --------------
    # The bow walks a tightrope over the front support edge; stepping forward is
    # a valid way to reach lower and would be a cheat, so both feet must stay
    # on the ground for the entire cycle.
    cfg.rewards["feet_grounded"] = RewardTermCfg(
        func=mdp.feet_grounded_reward,
        weight=3.0,
        params={"sensor_name": "feet_ground_contact"},
    )
    # ... and flat: contact alone still allows the foot to pivot on the ankle
    # and load the toe edge, which is how this robot silently tips.
    cfg.rewards["feet_flat"] = RewardTermCfg(
        func=mdp.feet_flat_penalty,
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot", site_names=["left_foot", "right_foot"])},
    )

    #---------------------------- Rewards: no face plant -------------
    # POSITIVE-returning cost function -> NEGATIVE weight. Any head/neck contact
    # above 1 N is charged; a bow must never turn into a face plant.
    cfg.rewards["head_impact_penalty"] = RewardTermCfg(
        func=mdp.body_impact_cost,
        weight=-2.0,
        params={"sensor_name": head_impact_cfg.name, "threshold": 1.0},
    )

    #---------------------------- Rewards: production regularisation ---
    # The production task deliberately smooths this careful reach more strongly
    # than walking. Action-rate weight is opened by the curriculum below.
    cfg.rewards["action_rate_l2"].weight = ACTION_RATE_STAGES[0]["weight"]
    cfg.rewards["neck_action_rate_l2"] = RewardTermCfg(
        func=mdp.neck_action_rate_l2, weight=-1.0
    )
    cfg.rewards["joint_torques_l2"] = RewardTermCfg(
        func=mdp.joint_torques_l2, weight=-5e-3
    )
    cfg.rewards["self_collisions"].weight = -1.0

    #---------------------------- Observations ----------------------
    # head_pose(4) / body_pose(6) become constant zeros. The 61D layout and the
    # term ORDER are untouched, so the runtime still feeds one shared buffer,
    # but the policy is told nothing about a head command because it owns the
    # head. Replacing the value in place keeps the dict position, which is part
    # of the contract.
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
    cfg.events["reset_base"].params["pose_range"]["z"] = (0.11, 0.12)

    cfg.events["push_robot"] = EventTermCfg(
        func=mjlab_mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=VELOCITY_PUSH_INTERVAL_S,
        params={
            # Off at step 0, ramped by the push_magnitude curriculum below. The
            # weaker tutorial BAM needs the gesture learned before disturbances.
            "velocity_range": {"x": (0.0, 0.0), "y": (0.0, 0.0)},
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    # NOTE not ported to the tutorial repo, on purpose:
    #  - sample_mouth_payload / apply_mouth_payload_force (an object "in the
    #    bill" as an external force): needs the jaw_soft body wiring of the
    #    production model and the payload randomisation hook.
    #  - randomize_delayed_actuator_gains: predates the canonical BAM actuator
    #    and is inert against BamActuator.set_gains.

    #---------------------------- Terminations ----------------------
    # fell_over (root below 0.10 m) is REMOVED, not re-tuned: the legitimate low
    # phase sits at z ~0.07, so no height threshold can separate a crouch from a
    # fall here, and no tilt threshold can either (the production reach can lean
    # deeply). Falling forward is priced by head_impact_penalty / feet_flat and
    # the runtime fall guard; recovery belongs to the standup policy.
    cfg.terminations.pop("fell_over", None)
    cfg.terminations["nan_state"] = TerminationTermCfg(
        func=mdp.robot_state_is_nan,
        time_out=False,
        params={"sensor_names": ("feet_ground_contact", "head_impact_contact")},
    )

    #---------------------------- Curriculum ------------------------
    # The velocity recipe's staged curriculum rewrites the twist ranges and
    # re-arms the gait bonuses: meaningless for a phase clock.
    cfg.curriculum.pop("staged_curriculum", None)
    # head_pose ranges / bias no longer have a command or a reward to drive.
    cfg.curriculum.pop("head_pose_range", None)
    cfg.curriculum.pop("head_pose_bias_weight", None)

    # Production action-rate curriculum: -0.8 -> -1.5 -> -2.0 by iteration 500.
    # There is no artificial depth gate now that the full neck workspace is legal.
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=mdp.reward_weight,
        params={
            "reward_name": "action_rate_l2",
            "weight_stages": ACTION_RATE_STAGES,
        },
    )
    cfg.curriculum["push_magnitude"] = CurriculumTermCfg(
        func=mdp.push_curriculum,
        params={"event_name": "push_robot", "push_stages": PUSH_STAGES},
    )

    #---------------------------- Play mode -------------------------
    if play:
        # Start every episode standing, at phase 0, and keep the pose clean:
        # the gesture is judged best on an unperturbed cycle.
        cfg.commands["twist"].randomize_phase = False
        cfg.commands["twist"].resampling_time_range = (GP_PERIOD, GP_PERIOD)
        cfg.events["push_robot"].params["velocity_range"] = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
        }

    return cfg


MicroduckGroundPickRlCfg: RslRlOnPolicyRunnerCfg = deepcopy(MicroduckVelocityRlCfg)
MicroduckGroundPickRlCfg.experiment_name = "mjlab_microduck_groundpick"
MicroduckGroundPickRlCfg.wandb_project = "mjlab_microduck_groundpick"
# Match the production 20k-iteration budget; checkpoints remain frequent enough
# to select a stable reach rather than only the final policy.
MicroduckGroundPickRlCfg.max_iterations = 20_000
MicroduckGroundPickRlCfg.save_interval = 250

# Rough-terrain twin: same recipe, own log directory (see the velocity cfg's
# MICRODUCK_ROUGH_TERRAINS_CFG for what "rough" means here).
MicroduckGroundPickRoughRlCfg: RslRlOnPolicyRunnerCfg = deepcopy(MicroduckGroundPickRlCfg)
MicroduckGroundPickRoughRlCfg.experiment_name = "mjlab_microduck_groundpick_rough"
MicroduckGroundPickRoughRlCfg.wandb_project = "mjlab_microduck_groundpick_rough"
