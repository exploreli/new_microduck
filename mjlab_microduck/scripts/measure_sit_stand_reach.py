# Copyright 2026 Marc Duclusaud

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:

#     http://www.apache.org/licenses/LICENSE-2.0

"""Is STAND_Z reachable AND HOLDABLE from the seated spawn? Open-loop schedule search.

WHY THIS EXISTS. ``sit-rise`` measures what the learned policy does; it cannot
say whether a recipe is asking for something the mechanism can do. Random
HELD joint targets (the first version of this experiment) cannot answer it
either -- a sit-to-stand is a schedule, and holding a target set is a strictly
smaller policy class, so a negative result there only proves "no static pose
stands up" (which is true: with the feet planted forward, HOME joints sink to
z = 0.047 m and stay). This searches the shape the released policy actually
uses: a two-phase leg schedule (countermovement, then extension) plus a
neck/head sweep, sampled over 10 dimensions, executed open loop.

WHAT IT ANSWERS, with one number each:

  * ``hold >= 0.5 s``  how many schedules put the trunk above the standing gate
    and KEEP it there, i.e. is the STAND goal reachable at all;
  * the printed top schedules, i.e. which joints have to move, how far, in what
    order -- the thing a reward has to pay for;
  * if the best schedule still falls back, the height target or the sit
    keyframe (where the feet end up) is wrong, not the reward weights.

Nothing here involves the reward stack or a policy: it is a mechanical
feasibility statement about MICRODUCK_ALLCOLLISION_ROBOT_CFG + the BAM M6
actuator, and it is the measurement that has to precede any change to
STAND_Z / SITTING_TARGET_OVERRIDES / the upright taxes.

Usage:
  uv run python scripts/measure_sit_stand_reach.py --envs 2048 --device cuda:0
"""

import argparse

import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv

from mjlab_microduck.tasks.microduck_sitstand_env_cfg import (
    SITTING_TARGET_OVERRIDES,
    STAND_UPRIGHT_Z,
    STAND_Z,
    make_microduck_sitstand_env_cfg,
)

# Sagittal joint indices (left); the right leg is the mirrored copy at +9.
HIP_YAW, HIP_ROLL, HIP_PITCH, KNEE, ANKLE = 0, 1, 2, 3, 4
NECK_PITCH, HEAD_PITCH = 5, 6
GATE_TILT_DEG = 30.0  # what this repo's sitstand calls "standing", not "high"


def _schedule(n_envs: int, rng: np.random.Generator):
    """Sample the 10-D stroke parameterisation, one per env.

    Targets are ABSOLUTE joint angles; the sagittal deltas are applied with the
    mirror convention the SIT keyframe uses (left +d, right -d).
    """
    p = {
        # phase A = countermovement: how long, and how far the hips/ankles/knees
        # move BEFORE the lift. Bending the knees deeper is allowed.
        "t_a": rng.uniform(0.0, 0.5, n_envs).astype(np.float32),
        "hip_a": rng.uniform(-0.6, 0.6, n_envs).astype(np.float32),
        "knee_a": rng.uniform(-0.3, 0.4, n_envs).astype(np.float32),
        "ankle_a": rng.uniform(-0.6, 0.6, n_envs).astype(np.float32),
        # phase B = the lift itself, and the pose it ends in (held to the end).
        "t_b": rng.uniform(0.1, 1.2, n_envs).astype(np.float32),
        "hip_f": rng.uniform(-0.7, 0.7, n_envs).astype(np.float32),
        "knee_f": rng.uniform(-0.15, 0.45, n_envs).astype(np.float32),
        "ankle_f": rng.uniform(-0.7, 0.7, n_envs).astype(np.float32),
        # head/neck counterweight, ramped in over phase B and then held.
        "neck_f": rng.uniform(-1.0, 1.0, n_envs).astype(np.float32),
        "head_f": rng.uniform(-1.0, 1.0, n_envs).astype(np.float32),
    }
    return p


def _targets(p: dict, i: int, dt: float, home: np.ndarray, sit: np.ndarray) -> np.ndarray:
    """Absolute joint targets at step i for every env's own schedule."""
    t = i * dt
    a = np.clip(t / np.maximum(p["t_a"], 1e-3), 0.0, 1.0)[:, None]
    b = np.clip((t - p["t_a"]) / np.maximum(p["t_b"], 1e-3), 0.0, 1.0)[:, None]
    tgt = np.repeat(sit[None, :], len(p["t_a"]), axis=0)

    # legs: start at the SIT keyframe, swing through phase A, end at the phase B
    # target. The stand side of a transition is HOME + the sampled delta.
    for li, key in ((HIP_PITCH, "hip"), (KNEE, "knee"), (ANKLE, "ankle")):
        ri = li + 9
        base_l, base_r = sit[li], sit[ri]
        mid_l = base_l + p[f"{key}_a"][:, None]
        mid_r = base_r - p[f"{key}_a"][:, None]
        goal_l = home[li] + p[f"{key}_f"][:, None]
        goal_r = home[ri] - p[f"{key}_f"][:, None]
        tgt[:, li:li + 1] = base_l + (mid_l - base_l) * a + (goal_l - mid_l) * b
        tgt[:, ri:ri + 1] = base_r + (mid_r - base_r) * a + (goal_r - mid_r) * b

    # head/neck have no phase A in this parameterisation: one ramp over B.
    for j, key in ((NECK_PITCH, "neck"), (HEAD_PITCH, "head")):
        tgt[:, j:j + 1] = home[j] + b * p[f"{key}_f"][:, None]
    return tgt


def _replay(p: dict, k_idx: np.ndarray, args, home, sit) -> None:
    """Run the top-k schedules again, alone and for longer.

    The search window has to be short (2048 schedules in parallel), but a
    4 s window cannot separate "stood up and stayed" from "stood up for 2 s
    and drifted": the BAM actuator holds a position open loop, and NO posture
    is passively stable under an open-loop hold. This is where that is checked.
    """
    n = len(k_idx)
    cfg = make_microduck_sitstand_env_cfg()
    cfg.scene.num_envs = n
    cfg.episode_length_s = 1000.0
    cfg.events["set_ground_state"].params.update({
        "sitting_prob": 1.0, "standing_prob": 0.0,
        "face_down_prob": 0.0, "face_up_prob": 0.0})
    cfg.commands["twist"].sit_prob = 0.0
    for name in list(cfg.curriculum):
        cfg.curriculum.pop(name)
    env = ManagerBasedRlEnv(cfg, device=args.device)
    env.reset()
    robot = env.scene["robot"]
    origin = env.scene.terrain.env_origins
    sub = {key: val[k_idx] for key, val in p.items()}
    lo = np.asarray(env.action_space.low, dtype=np.float32).reshape(-1)
    hi = np.asarray(env.action_space.high, dtype=np.float32).reshape(-1)
    steps = int(args.replay_seconds / env.step_dt)
    print(f"  replay of the top {n} schedules for {args.replay_seconds:.0f} s each "
          f"(open-loop hold, so drift is expected and informative):")
    print(f"    {'t':>5} " + " ".join(f"{'z' + str(j):>7}" for j in range(n))
          + "   " + " ".join(f"{'tilt' + str(j):>7}" for j in range(n)))
    for i in range(steps):
        tgt = _targets(sub, i, env.step_dt, home, sit)
        env.step(torch.from_numpy(np.clip(tgt - home, lo, hi).astype(np.float32)))
        if i % max(1, int(0.5 / env.step_dt)) == 0:
            z = (robot.data.root_link_pos_w[:, 2]
                 - origin[:, 2]).cpu().numpy()
            q = robot.data.root_link_quat_w.cpu().numpy()
            cos_t = 1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2)
            tilt = np.degrees(np.arccos(np.clip(cos_t, -1.0, 1.0)))
            print(f"    {i * env.step_dt:5.2f} "
                  + " ".join(f"{v:7.4f}" for v in z[:n]) + "   "
                  + " ".join(f"{v:7.1f}" for v in tilt[:n]))
    env.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--envs", type=int, default=2048)
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--replay-top", type=int, default=3,
                    help="re-run this many of the best schedules, alone and longer")
    ap.add_argument("--replay-seconds", type=float, default=8.0)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    cfg = make_microduck_sitstand_env_cfg()
    cfg.scene.num_envs = args.envs
    cfg.episode_length_s = 1000.0  # one continuous attempt, no reset blending
    cfg.events["set_ground_state"].params.update({
        "sitting_prob": 1.0, "standing_prob": 0.0,
        "face_down_prob": 0.0, "face_up_prob": 0.0})
    cfg.commands["twist"].sit_prob = 0.0
    for name in list(cfg.curriculum):
        cfg.curriculum.pop(name)
    env = ManagerBasedRlEnv(cfg, device=args.device)
    env.reset()

    robot = env.scene["robot"]
    names = list(robot.joint_names)
    for want in ("left_hip_pitch", "left_knee", "left_ankle", "neck_pitch"):
        assert any(want in n for n in names), f"{want} missing from {names}"
    home = robot.data.default_joint_pos[0].cpu().numpy().astype(np.float32)
    sit = home.copy()
    for idx, val in SITTING_TARGET_OVERRIDES.items():
        sit[idx] = val
    z0 = (robot.data.root_link_pos_w[:, 2]
          - env.scene.terrain.env_origins[:, 2]).cpu().numpy()
    print(f"  seated spawn: z mean={z0.mean():.4f} "
          f"[{z0.min():.4f}, {z0.max():.4f}]  (SIT_Z target band, STAND_Z={STAND_Z})")

    dt, steps = env.step_dt, int(args.seconds / env.step_dt)
    p = _schedule(args.envs, rng)
    lo = np.asarray(env.action_space.low, dtype=np.float32).reshape(-1)
    hi = np.asarray(env.action_space.high, dtype=np.float32).reshape(-1)

    origin = env.scene.terrain.env_origins
    apex = np.zeros(args.envs)
    hold = np.zeros(args.envs)          # consecutive in-gate frames, max over run
    streak = np.zeros(args.envs)
    final_in = np.zeros(args.envs, dtype=bool)
    for i in range(steps):
        tgt = _targets(p, i, dt, home, sit)
        act = np.clip(tgt - home, lo, hi).astype(np.float32)
        env.step(torch.from_numpy(act))
        z = (robot.data.root_link_pos_w[:, 2] - origin[:, 2]).cpu().numpy()
        q = robot.data.root_link_quat_w.cpu().numpy()
        cos_tilt = 1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2)
        tilt = np.degrees(np.arccos(np.clip(cos_tilt, -1.0, 1.0)))
        gate = (z > STAND_UPRIGHT_Z) & (tilt < GATE_TILT_DEG)
        apex = np.maximum(apex, z)
        streak = np.where(gate, streak + 1, 0)
        hold = np.maximum(hold, streak)
        if i == steps - 2:  # a time-out reset happens inside step(); see probe
            final_in = gate
    hold_s = hold * dt

    print(f"  {args.envs} open-loop schedules, {steps * dt:.1f} s each")
    print(f"  apex z:    mean={apex.mean():.4f} p90={np.percentile(apex, 90):.4f} "
          f"max={apex.max():.4f}   envs ever above {STAND_UPRIGHT_Z}: "
          f"{(apex > STAND_UPRIGHT_Z).mean():.1%}")
    for need in (0.2, 0.5, 1.0, 2.0):
        print(f"  HELD the gate (z>{STAND_UPRIGHT_Z}, tilt<{GATE_TILT_DEG:.0f}) for "
              f">= {need:.1f} s: {(hold_s >= need).mean():.2%}")
    print(f"  still in the gate at the end: {final_in.mean():.2%}")

    order = np.argsort(-hold_s)[:8]
    print("  best schedules (hold_s, apex, then the stroke parameters):")
    keys = ["t_a", "hip_a", "ankle_a", "hip_f", "knee_f", "ankle_f",
            "neck_f", "head_f"]
    print("    " + "  ".join(f"{k:>7}" for k in ["hold", "apex"] + keys))
    for k in order:
        row = [f"{hold_s[k]:7.2f}", f"{apex[k]:7.4f}"] + \
              [f"{p[key][k]:7.2f}" for key in keys]
        print("    " + "  ".join(row))
    env.close()

    if args.replay_top > 0:
        _replay(p, order[:args.replay_top], args, home, sit)


if __name__ == "__main__":
    main()
