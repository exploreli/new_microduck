# Copyright 2026 Marc Duclusaud

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:

#     http://www.apache.org/licenses/LICENSE-2.0

"""Closed-loop acceptance probes for the exported posture policies.

The task configs are full of numbers like "the rise was found" or "this spawn
has no solution", and NONE of them can be read off the training logs: a reward
manager reports a per-second rate, potential-based shaping telescopes over an
episode, and the standup bounty is not even armable once the rise gets faster
than its re-arm window. The only instrument that answers those sentences is a
closed-loop replay of the exported ONNX in the training env, which is what this
script is. It is the reproducable form of the probes the cfg comments cite.

Three modes, one ONNX each:

  sit-rise     Mjlab-SitStand-Microduck  seated spawn + STAND for the whole
               episode, so only the rise itself is measured. Prints the apex
               distribution and the fraction of envs above the standing gate.
  sit-trace    Mjlab-SitStand-Microduck  one env's whole stroke as a table
               (z, trunk pitch, every joint), so a working policy and a stalled
               one can be compared MECHANICALLY. Percentages alone cannot tell
               "the knees move but the trunk does not" from "nothing moves".
  sit-replay   Mjlab-SitStand-Microduck  the env's OWN posture command schedule,
               split by command. This is what separates "the policy ignores the
               flag" from "it holds whichever basin it spawned in".
  stand-time   Mjlab-StandUp-Microduck   one start state for every env, and the
               time it takes to reach and HOLD the recovery gate.

Usage:
  uv run python scripts/probe_closed_loop.py sit-rise logs/.../{ts}.onnx
  uv run python scripts/probe_closed_loop.py stand-time logs/.../{ts}.onnx --spawn passive
  uv run python scripts/probe_closed_loop.py sit-replay logs/.../{ts}.onnx --envs 512

The ONNX exported next to a run directory is always the LATEST checkpoint, so
pin the file you mean (``model_*.pt`` exports are documented in README.md).

Two pitfalls this script handles explicitly, because both already produced a
wrong measurement once:

  * the actor observation group is keyed ``actor`` (not ``policy``), and the
    exported network has a FIXED batch size of 1 -- every env is inferred
    separately, which is why N is small;
  * step-keyed CURRICULA rewrite the reset event's spawn probabilities at
    startup, so editing ``cfg.events[...]`` alone is silently reverted and every
    "spawn bucket" measures the same mixed batch (identical numbers across
    buckets is the symptom). stand-time therefore pops them.
"""

import argparse
import math

import numpy as np
import onnxruntime as ort
import torch

from mjlab.envs import ManagerBasedRlEnv

DT_FALLEN_TILT_DEG = 40.0  # mdp.recovery_success' default fallen bar


def _infer_all(sess, in_name, out_name, obs_np, n_envs: int) -> np.ndarray:
    """Batch-1 ONNX, one call per env (the export is not batched)."""
    return np.stack([
        sess.run([out_name], {in_name: obs_np[k:k + 1].reshape(1, -1)})[0]
        .astype(np.float32)[0]
        for k in range(n_envs)
    ])


def _open(onnx_path: str, cfg, device: str):
    """Build the env from an ALREADY MUTATED cfg.

    Mutating after construction is not enough: the spawn probabilities are read
    when the event terms are created, and a reset that has already happened
    would have used the training distribution.
    """
    env = ManagerBasedRlEnv(cfg, device=device)
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    return env, sess, sess.get_inputs()[0].name, sess.get_outputs()[0].name


def _state(env):
    """(z above the terrain origin, tilt deg, trunk vz) for every env."""
    robot = env.scene["robot"]
    origin = env.scene.terrain.env_origins
    z = (robot.data.root_link_pos_w[:, 2] - origin[:, 2]).cpu().numpy()
    q = robot.data.root_link_quat_w.cpu().numpy()
    cos_tilt = 1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2)
    tilt = np.degrees(np.arccos(np.clip(cos_tilt, -1.0, 1.0)))
    vz = robot.data.root_link_lin_vel_w[:, 2].cpu().numpy()
    return z, cos_tilt, tilt, vz


def _percentiles(name: str, values: np.ndarray) -> str:
    got = ~np.isnan(values)
    if not got.any():
        return f"  {name}: 0.0 % of envs"
    return (f"  {name}: {got.mean():.1%} of envs, median "
            f"{np.nanmedian(values):.2f}s p90 {np.nanpercentile(values, 90):.2f}s "
            f"max {np.nanmax(values):.2f}s")


# ───────────────────────────── sitstand ──────────────────────────────────────

STAND_GATE_Z = 0.095   # upright_while_tall's full-incentive floor
SIT_GATE_Z = 0.075     # above the measured 0.058 rest, below any stand


def sit_rise(args) -> None:
    from mjlab_microduck.tasks.microduck_sitstand_env_cfg import (
        make_microduck_sitstand_env_cfg, SIT_Z, STAND_Z,
    )

    cfg = make_microduck_sitstand_env_cfg()
    cfg.scene.num_envs = args.envs
    # Only the rise is under test: everyone starts seated, the flag says STAND
    # for the whole episode.
    cfg.events["set_ground_state"].params.update({
        "sitting_prob": 1.0, "standing_prob": 0.0,
        "face_down_prob": 0.0, "face_up_prob": 0.0})
    cfg.commands["twist"].sit_prob = 0.0
    env, sess, in_name, out_name = _open(args.onnx, cfg, args.device)
    obs, _ = env.reset()
    steps = int(env.max_episode_length)
    apex = np.zeros(env.num_envs)
    terminal = np.zeros(env.num_envs)
    for ep in range(args.episodes):
        for i in range(steps):
            act = _infer_all(sess, in_name, out_name,
                             obs["actor"].cpu().numpy().astype(np.float32),
                             env.num_envs)
            obs, *_ = env.step(torch.from_numpy(act))
            z = _state(env)[0]
            if ep == 0:  # one clean attempt, before reset blending starts
                apex = np.maximum(apex, z)
            # one frame BEFORE the time-out: frame steps-1 is already the next
            # episode's spawn, which would report every env as freshly seated.
            if i == steps - 2:
                terminal = z
        print(f"  episode {ep}: mean terminal z={terminal.mean():.4f}  "
              f"standing (z>{STAND_Z - 0.015:.3f}) "
              f"{(terminal > STAND_Z - 0.015).mean():.1%}  "
              f"seated (z<{SIT_Z + 0.012:.3f}) "
              f"{(terminal < SIT_Z + 0.012).mean():.1%}")
    print(f"  first-episode apex: mean={apex.mean():.4f} max={apex.max():.4f} "
          f"envs ever above {STAND_GATE_Z:.3f} m: {(apex > STAND_GATE_Z).mean():.1%}")
    print(f"  REFERENCE: official release 0.1206 m max / 73.8 % above the gate;"
          f" the head-taxed recipe reached 0.0719 m / 0.0 %.")
    env.close()


def sit_trace(args) -> None:
    from mjlab_microduck.tasks.microduck_sitstand_env_cfg import (
        make_microduck_sitstand_env_cfg, STAND_Z,
    )

    cfg = make_microduck_sitstand_env_cfg()
    cfg.scene.num_envs = args.envs
    cfg.events["set_ground_state"].params.update({
        "sitting_prob": 1.0, "standing_prob": 0.0,
        "face_down_prob": 0.0, "face_up_prob": 0.0})
    cfg.commands["twist"].sit_prob = 0.0
    env, sess, in_name, out_name = _open(args.onnx, cfg, args.device)
    obs, _ = env.reset()
    robot = env.scene["robot"]
    origin = env.scene.terrain.env_origins
    steps, dt = int(env.max_episode_length), env.step_dt
    every = max(1, int(args.trace_every / dt))
    names = [n.replace("_joint", "") for n in robot.joint_names]
    print(f"  env {args.env}: {list(names)}")
    print(f"  {'t':>5} {'z':>7} {'pitch':>6}   "
          + " ".join(f"{j[:8]:>6}" for j in names))
    for i in range(steps):
        act = _infer_all(sess, in_name, out_name,
                         obs["actor"].cpu().numpy().astype(np.float32), env.num_envs)
        obs, *_ = env.step(torch.from_numpy(act))
        if i % every == 0:  # default every 0.2 s, the whole stroke is under 1.5 s
            # ONE FIXED env: following "whichever env is highest" would hop
            # between trajectories and read as a stroke that no env performed.
            z_all = _state(env)[0]
            q = robot.data.joint_pos.cpu().numpy()[args.env]
            rq = robot.data.root_link_quat_w.cpu().numpy()[args.env]
            # SIGNED pitch: "tilt 40 deg" cannot tell a forward counterweight
            # lean from a backward flop, and those are opposite strategies.
            pitch = np.degrees(np.arctan2(
                2.0 * (rq[0] * rq[1] + rq[2] * rq[3]),
                1.0 - 2.0 * (rq[1] ** 2 + rq[2] ** 2)))
            print(f"  {i * dt:5.2f} {z_all[args.env]:7.4f} {pitch:6.1f}   "
                  + " ".join(f"{v:6.2f}" for v in q))
    print(f"  (every row is env {args.env}; STAND_Z={STAND_Z}, "
          f"positive pitch = leaning forward)")
    env.close()


def sit_replay(args) -> None:
    from mjlab_microduck.tasks.microduck_sitstand_env_cfg import (
        make_microduck_sitstand_env_cfg,
    )

    cfg = make_microduck_sitstand_env_cfg()
    cfg.scene.num_envs = args.envs
    env, sess, in_name, out_name = _open(args.onnx, cfg, args.device)
    obs, _ = env.reset()
    steps = int(env.max_episode_length)
    counts = {"SIT": np.zeros(2), "STAND": np.zeros(2)}  # [in-gate, total]
    for _ in range(args.episodes):
        for _i in range(steps):
            act = _infer_all(sess, in_name, out_name,
                             obs["actor"].cpu().numpy().astype(np.float32),
                             env.num_envs)
            obs, *_ = env.step(torch.from_numpy(act))
            z = _state(env)[0]
            # the raw flag, as the deployment writes it: >= 0.5 means SIT
            sit = env.command_manager.get_command("twist")[:, 0].cpu().numpy() > 0.5
            counts["SIT"][1] += sit.sum()
            counts["SIT"][0] += (z[sit] < SIT_GATE_Z).sum()
            counts["STAND"][1] += (~sit).sum()
            counts["STAND"][0] += (z[~sit] > STAND_GATE_Z).sum()
    for name, (hit, total) in counts.items():
        print(f"  command {name:5s}: z in the commanded basin "
              f"{hit / max(1, total):.1%} of steps ({total:.0f} steps)")
    print("  RECIPE: a policy that only defends its spawn basin shows ~90 % SIT"
          " and ~27 % STAND; both numbers must be high to call the flag learned.")
    env.close()


# ────────────────────────────── standup ──────────────────────────────────────

def stand_time(args) -> None:
    from mjlab_microduck.tasks.microduck_standup_env_cfg import (
        make_microduck_standup_env_cfg, RECOVERED_HOLD_S, RECOVERED_UP_TILT_DEG,
        RECOVERED_UP_Z, RECOVERED_VZ_ABS_MAX,
    )

    def factory():
        cfg = make_microduck_standup_env_cfg()
        # Their step-0 stages rewrite these very probabilities at startup.
        for name in ("ground_state_mix", "spawn_elan_band"):
            cfg.curriculum.pop(name, None)
        p = cfg.events["set_ground_state"].params
        p.update({"standing_prob": 0.0, "sitting_prob": 0.0,
                  "face_up_prob": 0.0, "face_down_prob": 0.0})
        if args.spawn == "sit":
            p["sitting_prob"] = 1.0
        else:
            p["face_down_prob"] = 1.0
            if args.spawn == "passive":
                p["fallen_omega_range"] = (0.0, 0.0)
        return cfg

    cfg = factory()
    cfg.scene.num_envs = args.envs
    env, sess, in_name, out_name = _open(args.onnx, cfg, args.device)
    obs, _ = env.reset()
    dt, steps = env.step_dt, int(env.max_episode_length)
    hold = int(round(RECOVERED_HOLD_S / dt))
    cos_up = math.cos(math.radians(RECOVERED_UP_TILT_DEG))
    cos_fallen = math.cos(math.radians(DT_FALLEN_TILT_DEG))
    gate = np.full(env.num_envs, np.nan)
    streak = np.zeros(env.num_envs)
    fallen_s = np.zeros(env.num_envs)
    final_ok = np.zeros(env.num_envs, dtype=bool)
    for i in range(steps):
        act = _infer_all(sess, in_name, out_name,
                         obs["actor"].cpu().numpy().astype(np.float32),
                         env.num_envs)
        obs, *_ = env.step(torch.from_numpy(act))
        z, cos_tilt, _tilt, vz = _state(env)
        fallen_s += (cos_tilt < cos_fallen) * dt
        ok = ((cos_tilt > cos_up) & (z > RECOVERED_UP_Z)
              & (np.abs(vz) < RECOVERED_VZ_ABS_MAX))
        streak = np.where(ok, streak + 1, 0.0)
        gate = np.where((streak == hold) & np.isnan(gate), i * dt, gate)
        # NOT on the last frame: a time-out resets inside step(), so frame
        # steps-1 is already the NEXT episode's fallen spawn and would report
        # 0 % holding the gate on a policy that stood for 7.5 s.
        if i == steps - 2:
            final_ok = ok
    print(f"  spawn '{args.spawn}', {env.num_envs} envs, one "
          f"{steps * dt:.1f} s episode")
    print(_percentiles("held the recovery gate for "
                       f"{RECOVERED_HOLD_S:.2f} s", gate))
    print(f"  STILL holding it on the last frame: {final_ok.mean():.1%}"
          "  (an env that rises and then drops back is a real failure mode the"
          " hold alone cannot see)")
    print(f"  time above the {DT_FALLEN_TILT_DEG:.0f} deg fallen bar: "
          f"mean={fallen_s.mean():.2f}s max={fallen_s.max():.2f}s")
    print("  WHY THIS AND NOT recovery_success: the bounty only arms after"
          " RECOVERY_MIN_FALLEN_S of continuous topple, so a rise faster than"
          " that logs 0.0 fires while working perfectly. Reference (iter-1000"
          " recipe): 100.0 % of envs, median 0.55 s with the trip momentum on,"
          " 0.54 s from a passive 0 rad/s drop, 96.5 % from the sit.")
    env.close()


# ─────────────────────────────── roulade ─────────────────────────────────────


def roulade_recover(args) -> None:
    """Measure a complete supported roll from standing or mid-roll births.

    ``standing`` is the deployment entry pose. ``midroll`` keeps the production
    reverse-curriculum birth over 50–340 deg with forward momentum. The probe
    reports the rotation frontier, flat-top head evidence, landing-gate opening
    and a held controlled stand; it does not equate crossing 115 deg with success.
    """
    from mjlab_microduck.tasks import mdp
    from mjlab_microduck.tasks.microduck_roulade_env_cfg import (
        LANDING_GATE_HI,
        LANDING_GATE_LO,
        RISE_GATE_HI,
        RISE_GATE_LO,
        ROLL_TARGET_ANGLE,
        STAND_Z,
        make_microduck_roulade_env_cfg,
    )

    cfg = make_microduck_roulade_env_cfg()
    cfg.scene.num_envs = args.envs
    cfg.curriculum.pop("roulade_spawn_mix", None)
    spawn = cfg.events["set_roulade_state"].params
    spawn.update({
        "standing_prob": 1.0 if args.spawn == "standing" else 0.0,
        "midroll_prob": 1.0 if args.spawn == "midroll" else 0.0,
        "joint_noise_std": 0.0,
    })

    env, sess, in_name, out_name = _open(args.onnx, cfg, args.device)
    try:
        obs, _ = env.reset()

        robot = env.scene["robot"]
        dt, steps = env.step_dt, int(env.max_episode_length)
        hold = 5
        max_tilt = np.zeros(env.num_envs)
        apex_z = np.zeros(env.num_envs)
        streak = np.zeros(env.num_envs)
        held = np.zeros(env.num_envs, dtype=bool)
        final_ok = np.zeros(env.num_envs, dtype=bool)
        head_seen = np.zeros(env.num_envs, dtype=bool)
        top_seen = np.zeros(env.num_envs, dtype=bool)
        valid_head_seen = np.zeros(env.num_envs, dtype=bool)
        min_top_axis_z = np.full(env.num_envs, np.inf)
        neck_at_min = np.zeros(env.num_envs)
        head_at_min = np.zeros(env.num_envs)
        neck_idx = robot.joint_names.index("neck_pitch")
        head_idx = robot.joint_names.index("head_pitch")
        initial_z, _cos, initial_tilt, _vz = _state(env)

        for i in range(steps - 1):
            act = _infer_all(
                sess, in_name, out_name,
                obs["actor"].cpu().numpy().astype(np.float32), env.num_envs,
            )
            obs, *_ = env.step(torch.from_numpy(act))
            z, cos_tilt, tilt, _vz = _state(env)
            max_tilt = np.maximum(max_tilt, tilt)
            apex_z = np.maximum(apex_z, z)

            omega_y = robot.data.root_link_ang_vel_b[:, 1].cpu().numpy()
            max_accum = env._roulade_max.cpu().numpy()
            accum = env._roulade_accum.cpu().numpy()
            contact = mdp._sensor_any_contact(env, mdp._ROULADE_HEAD_SENSOR)
            if contact is not None:
                contact = contact.cpu().numpy()
                top = mdp._head_top_down(env, robot).cpu().numpy()
                in_window = (accum > mdp._HEAD_LATCH_LO) & (accum < mdp._HEAD_LATCH_HI)
                head_seen |= contact
                top_seen |= contact & top
                valid_head_seen |= contact & top & in_window
                q = robot.data.body_link_quat_w[:, env._roulade_head_body_id].cpu().numpy()
                w, x, y, zq = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
                a, b, c = mdp._HEAD_TOP_AXIS
                axis_z = (
                    2.0 * (x * zq - w * y) * a
                    + 2.0 * (y * zq + w * x) * b
                    + (1.0 - 2.0 * (x * x + y * y)) * c
                )
                lower = contact & in_window & (axis_z < min_top_axis_z)
                min_top_axis_z = np.where(lower, axis_z, min_top_axis_z)
                joints = robot.data.joint_pos.cpu().numpy()
                neck_at_min = np.where(lower, joints[:, neck_idx], neck_at_min)
                head_at_min = np.where(lower, joints[:, head_idx], head_at_min)

            stable = (
                env._roulade_head_latch.cpu().numpy()
                & (max_accum >= LANDING_GATE_HI)
                & (z >= STAND_Z - 0.005)
                & (tilt <= 15.0)
                & (np.abs(omega_y) <= 1.0)
            )
            streak = np.where(stable, streak + 1, 0)
            held |= streak >= hold
            if i == steps - 2:
                final_ok = stable

        landing_gate = mdp._roulade_completion_gate(
            env, LANDING_GATE_LO, LANDING_GATE_HI, require_head=True
        ).cpu().numpy()
        rise_gate = mdp._roulade_completion_gate(
            env, RISE_GATE_LO, RISE_GATE_HI, require_head=True
        ).cpu().numpy()
        final_z, _cos, final_tilt, _vz = _state(env)
        reached_full_roll = env._roulade_max.cpu().numpy() >= ROLL_TARGET_ANGLE
        print(f"  roulade spawn '{args.spawn}', {env.num_envs} envs, "
              f"one {(steps - 1) * dt:.1f} s episode")
        print(f"  initial: z={initial_z.mean():.4f} tilt={initial_tilt.mean():.1f} deg")
        print(f"  apex: max_tilt={max_tilt.mean():.1f} deg "
              f"(p90 {np.percentile(max_tilt, 90):.1f}), "
              f"max_z={apex_z.mean():.4f} m")
        print(f"  final: z={final_z.mean():.4f} tilt={final_tilt.mean():.1f} deg")
        print(f"  rotation: max_accum={np.degrees(env._roulade_max.cpu().numpy()).mean():.1f} deg, "
              f"landing_gate={landing_gate.mean():.3f}, rise_gate={rise_gate.mean():.3f}, "
              f"head_latch={env._roulade_head_latch.float().mean().item():.1%}")
        print(f"  head evidence: contact={head_seen.mean():.1%}, "
              f"flat_top={top_seen.mean():.1%}, "
              f"valid_latch_frame={valid_head_seen.mean():.1%}")
        finite = np.isfinite(min_top_axis_z)
        axis_mean = min_top_axis_z[finite].mean() if finite.any() else np.nan
        print(f"  lowest head-top axis in pivot window: {axis_mean:.3f}; "
              f"neck={neck_at_min[finite].mean() if finite.any() else np.nan:.3f}, "
              f"head={head_at_min[finite].mean() if finite.any() else np.nan:.3f} rad "
              f"(latch needs axis < {-mdp._HEAD_TOP_DOWN_MIN:.2f})")
        print(f"  held controlled stand: {held.mean():.1%}; "
              f"still stable: {final_ok.mean():.1%}")
        print(f"  complete 2π roll: {reached_full_roll.mean():.1%}; "
              f"complete roll + held controlled stand: {(reached_full_roll & held).mean():.1%}")
    finally:
        env.close()


# ────────────────────────────── velstand ─────────────────────────────────────

def velstand_recover(args) -> None:
    """Prone-only spawn in the velstand env: how often does the shipped policy
    actually cross the recovery gate?  The training logs report
    ``recovery_success`` as a per-second rate and the gate curriculum squeezes
    it at high iters, so neither the curve nor the ONNX metadata answers
    "can this checkpoint still get up?".  This probe pops every curriculum
    that would rewrite the spawn probabilities or the gate at startup and
    measures the raw closed-loop pass rate from a face-down placement.
    """
    from mjlab_microduck.tasks.microduck_velstand_env_cfg import (
        make_microduck_velstand_env_cfg, MIN_FALLEN_S,
    )
    from mjlab_microduck.tasks.microduck_standup_env_cfg import (
        RECOVERED_HOLD_S, RECOVERED_UP_TILT_DEG, RECOVERED_UP_Z,
        RECOVERED_VZ_ABS_MAX,
    )

    cfg = make_microduck_velstand_env_cfg()
    # These curricula rewrite the spawn probs and the recovery gate on step 0.
    # ``staged_curriculum`` is the walking recipe's own velocity ramp: it calls
    # set_command_velocity on step 0 and would blow away the forced ``--vx``
    # below, so it has to go for the walk-command bucket to mean anything.
    for name in ("prone_init_prob", "recovery_gate_bounty",
                 "recovery_gate_tax_release", "fell_over_disable",
                 "staged_curriculum"):
        cfg.curriculum.pop(name, None)
    # DEPLOYMENT-FAITHFUL, AND A FIX: popping fell_over_disable above leaves the
    # walking recipe's height termination (root z < 0.10 m) ACTIVE at its cfg
    # default, and a prone duck sits at ~0.065 m -- so it is reset on every step
    # and can NEVER build the RECOVERED_HOLD streak, making any policy read 0 %
    # (this confound was present in the first run-8 measurement). The real duck
    # is not teleported back when it lies down, so the honest test removes both
    # fall terminations and gives the actor the whole episode to rise.
    cfg.terminations.pop("fell_over", None)
    cfg.terminations.pop("fallen_too_long", None)
    # Force a 100 % prone birth. The run-8 training cfg spawns the prone slice
    # WITH fall momentum (omega_range=(1.5,3.0)); "tripped" reproduces that
    # on-distribution birth, "passive" zeroes it to the harder off-distribution
    # belly-down placement standup reports but does not score against.
    p = cfg.events["random_prone_init"].params
    p["prone_prob"] = 1.0
    p["face_down_prob"] = 1.0
    p["omega_range"] = (0.0, 0.0) if args.spawn == "passive" else (1.5, 3.0)
    # Deployment-faithful recovery test: every non-zero recovery_success the
    # run-8 logs came from a duck that was WALKING when it tripped (vx != 0), so
    # the gait controller was already mid-stride and could leverage the step into
    # a rise. A vx=0.0 birth is off-distribution for recovery -- it only ever
    # saw walk commands. --vx pins the twist command to a forward walk for every
    # env (rel_standing/rotation/heading forced to 0 so no env is snapped back to
    # stand or spin) and measures whether the shipped policy can rise WHEN IT IS
    # BEING ASKED TO WALK, which is the actual deployed recovery scenario.
    if args.vx > 0.0:
        cmd = cfg.commands["twist"]
        cmd.ranges.lin_vel_x = (args.vx, args.vx)
        cmd.ranges.lin_vel_y = (0.0, 0.0)
        cmd.ranges.ang_vel_z = (0.0, 0.0)
        cmd.rel_standing_envs = 0.0
        cmd.rel_heading_envs = 0.0
        cmd.rel_rotation_envs = 0.0
    cfg.scene.num_envs = args.envs
    env, sess, in_name, out_name = _open(args.onnx, cfg, args.device)
    obs, _ = env.reset()
    dt, steps = env.step_dt, int(env.max_episode_length)
    hold = int(round(RECOVERED_HOLD_S / dt))
    cos_up = math.cos(math.radians(RECOVERED_UP_TILT_DEG))
    cos_fallen = math.cos(math.radians(DT_FALLEN_TILT_DEG))
    gate = np.full(env.num_envs, np.nan)
    streak = np.zeros(env.num_envs)
    fallen_s = np.zeros(env.num_envs)
    final_ok = np.zeros(env.num_envs, dtype=bool)
    for i in range(steps):
        act = _infer_all(sess, in_name, out_name,
                         obs["actor"].cpu().numpy().astype(np.float32),
                         env.num_envs)
        obs, *_ = env.step(torch.from_numpy(act))
        z, cos_tilt, _tilt, vz = _state(env)
        fallen_s += (cos_tilt < cos_fallen) * dt
        ok = ((cos_tilt > cos_up) & (z > RECOVERED_UP_Z)
              & (np.abs(vz) < RECOVERED_VZ_ABS_MAX))
        streak = np.where(ok, streak + 1, 0.0)
        gate = np.where((streak == hold) & np.isnan(gate), i * dt, gate)
        if i == steps - 2:
            final_ok = ok
    print(f"  velstand spawn '{args.spawn}' vx={args.vx:.2f} m/s, "
          f"{env.num_envs} envs, one {steps * dt:.1f} s episode")
    print(_percentiles(f"crossed the {RECOVERED_UP_TILT_DEG:.0f} deg / "
                       f"{RECOVERED_UP_Z:.3f} m gate and held "
                       f"{RECOVERED_HOLD_S:.2f} s", gate))
    print(f"  STILL holding it on the last frame: {final_ok.mean():.1%}")
    print(f"  time above the {DT_FALLEN_TILT_DEG:.0f} deg fallen bar: "
          f"mean={fallen_s.mean():.2f}s max={fallen_s.max():.2f}s "
          f"(min_fallen_s={MIN_FALLEN_S} re-arms the bounty)")
    env.close()


MODES = {
    "sit-rise": sit_rise,
    "sit-trace": sit_trace,
    "sit-replay": sit_replay,
    "stand-time": stand_time,
    "velstand-recover": velstand_recover,
    "roulade-recover": roulade_recover,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=sorted(MODES))
    ap.add_argument("onnx", help="exported policy for that task")
    ap.add_argument("--envs", type=int, default=256,
                    help="parallel envs; inference is one ONNX call per env")
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--env", type=int, default=0, help="sit-trace only")
    ap.add_argument("--trace-every", type=float, default=0.5,
                    help="sit-trace sampling period in seconds")
    ap.add_argument("--spawn", default="tripped",
                    choices=["tripped", "passive", "sit", "standing", "midroll"],
                    help="stand-time: tripped/passive/sit; roulade-recover: "
                         "standing/midroll")
    ap.add_argument("--vx", type=float, default=0.0,
                    help="velstand-recover only: pin the twist command to this "
                         "forward walk (m/s) for every env, to test recovery "
                         "while walking (the on-distribution case)")
    args = ap.parse_args()
    if args.mode != "stand-time" and args.episodes < 1:
        ap.error("--episodes must be >= 1")
    MODES[args.mode](args)


if __name__ == "__main__":
    main()
