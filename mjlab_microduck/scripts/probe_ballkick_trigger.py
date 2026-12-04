# Copyright 2026 Marc Duclusaud

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:

#     http://www.apache.org/licenses/LICENSE-2.0

"""BallKick trigger probe: what state does the kick policy actually fire from?

WHY this exists. The kick is an episodic slot: the operator presses a button, the
router hands the pipeline over from whatever idle policy is running, and the
network has ``KICK_WINDOW_S`` seconds to move the ball. The v1 checkpoint was
trained with every episode born at HOME +/- the reset jitter, and it became an
open-loop swing keyed to exactly that observation: pressing kick on a STANDING
duck did nothing, in the viewer and on hardware. No training log can see that —
the aggregate reward keeps climbing on the cold-start bucket while the warm
bucket stays at zero. The only instrument is the deployed ONNX, replayed in the
MuJoCo mirror of the runtime (``infer_onnx_viser.py``), which is this script.

Two measurements, one per question the cfg comments cite:

  --attractors  Where do the idle policies actually leave the duck?
                Pins each idle slot, lets it settle, prints the signed
                ``(qpos - HOME)`` vector and its norm over the 14 servos. Those
                rows ARE ``HANDOVER_ANCHORS`` in the ball-kick cfg, so this is
                the mode to re-run after any retrain of an idle slot (a new
                stand policy moves the hand-over pose, and with it the spread
                the kick has to cover).

  --gate        How far off HOME does the kick still fire?
                Injects ``HOME + alpha * anchor`` as the birth pose, hands
                control to the kick slot with a cleared history (the cold
                insert the runtime does), and measures the ball travel inside
                the gesture window. The largest alpha that still travels is
                the checkpoint's trigger gate, in radians of ``||q - HOME||``:
                it must clear ``HANDOVER_GATE_TARGET_RAD`` in the cfg before a
                re-deploy is worth trying.

Usage:
  uv run python scripts/probe_ballkick_trigger.py --attractors
  uv run python scripts/probe_ballkick_trigger.py --gate
  uv run python scripts/probe_ballkick_trigger.py --gate --kick-foot left \
      --agents-dir logs/rsl_rl/mjlab_microduck_ball_kick_left/<run>   # the left network
  uv run python scripts/probe_ballkick_trigger.py            # both

``--kick-foot`` picks the FOOT, and with it the deployed slot that gets measured
(``ballkick.onnx`` for the right, ``ballkick_left.onnx`` for the left): the two
feet are two networks, so a left-foot gate read off the right-foot file would
just be a miss.

Read the numbers with the same care the cfg comments ask for: a kick that fires
at alpha = 0 but not at alpha = 1 is a checkpoint that has never seen a hand-over,
whatever its reward curve says. ``kick_birth_gate_max`` in the training log is
the in-training version of the same question; this script answers it for the
artifact that actually ships.
"""

import argparse
import importlib.util
import math
import os
import sys

import mujoco
import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPTS, ".."))

# The viewer is a script, not a module: load it by path so the probe uses the
# SAME router, the SAME BAM actuator model and the SAME observation builder as
# the interactive session. Re-implementing any of them here would measure a
# deployment that does not exist.
_spec = importlib.util.spec_from_file_location(
    "infer_onnx_viser", os.path.join(SCRIPTS, "infer_onnx_viser.py"))
iov = importlib.util.module_from_spec(_spec)
sys.modules["infer_onnx_viser"] = iov
_spec.loader.exec_module(iov)

AGENTS_DIR = os.path.abspath(
    os.path.join(REPO_ROOT, "..", "microduck", "src", "agents"))

IDLE_SLOTS = ("sitstand", "velstand", "stand")
# One deployed slot per kicking foot, exactly like the viewer's slot table: the
# gate of a foot is a property of THAT foot's network.
KICK_SLOT_BY_FOOT = {"right": "ballkick", "left": "ballkick_left"}
# Servo columns of each leg, in the actuator order the exports use.
LEG_BY_FOOT = {
    "left": [0, 1, 2, 3, 4],
    "right": [9, 10, 11, 12, 13],
}
NECK_JOINTS = [5, 6, 7, 8]
SIM_DT = 0.02           # policy decimation period: 50 Hz, as in the viewer
SIM_SUBSTEPS = 4        # 5 ms solver steps


def _cfg_numbers() -> tuple[str, float]:
    """(KICK_FOOT, HANDOVER_GATE_TARGET_RAD) from the training cfg, or defaults."""
    try:
        sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
        from mjlab_microduck.tasks.microduck_ball_kick_env_cfg import (  # noqa: PLC0415
            HANDOVER_GATE_TARGET_RAD, KICK_FOOT,
        )
        return KICK_FOOT, HANDOVER_GATE_TARGET_RAD
    except Exception:  # pragma: no cover - training package not installed
        return "right", 0.55


def build_runner(slot_names, agents_dir, kick_foot_note=""):
    """One viewer-style runner per measurement: fresh model, fresh slot state."""
    bam_model = iov.load_bam_model(iov.BAM_KP_FW, 7.5)
    model, data, bam_ctrl, _ = iov.load_mujoco_with_bam(
        iov.MICRODUCK_XML_BALL, bam_model, 0.005, 0.1, iov.BAM_VIN_MIN, 1.75)
    names = tuple(iov.model_actuator_names(model))
    slots = {}
    for name in slot_names:
        path = os.path.join(agents_dir, f"{name}.onnx")
        if not os.path.isfile(path):
            # Not "uv run export <task>": this project has no such entry point,
            # and telling people to run a command that does not exist is how a
            # missing left-foot checkpoint gets mistaken for a broken probe.
            raise SystemExit(
                f"missing {path} — export it first: uv run python "
                f"src/mjlab_microduck/scripts/export_onnx.py "
                f"--task {iov.SLOT_BY_NAME[name].task_id} --num-envs 1")
        slots[name] = iov.PolicySlot(iov.SLOT_BY_NAME[name], path, model.nu, names)
    runner = iov.PolicyRunner(
        model, data, slots, bam_ctrl=bam_ctrl,
        delay_min_lag=3, delay_max_lag=6, switch_ramp_s=1.5)
    return runner, model, data, names


def _step(runner, model, data, seconds, observe=None):
    """Advance the mirror at policy rate, calling ``observe(t)`` every tick."""
    ticks = int(round(seconds / SIM_DT))
    for i in range(ticks):
        runner.step(SIM_DT)
        for _ in range(SIM_SUBSTEPS):
            if runner.use_delay:
                runner.advance_and_apply_delay()
            runner.bam_ctrl.update()
            mujoco.mj_step(model, data)
        if observe is not None:
            observe(i * SIM_DT)
    return ticks


def _gravity_tilt(runner, data):
    quat = data.qpos[runner.qpos_adr + 3:runner.qpos_adr + 7]
    gz = float(runner.quat_apply(quat, np.array([0.0, 0.0, -1.0]))[2])
    return math.degrees(math.acos(max(-1.0, min(1.0, -gz))))


# ── --attractors: the pose the kick is handed ────────────────────────────────


def measure_attractors(agents_dir, slots=IDLE_SLOTS, settle_s=6.0, live_head=False):
    """Settled ``(qpos - HOME)`` per idle slot, in the cfg's servo order."""
    print("\n=== hand-over attractors (qpos - HOME, rad, 14 servos) ===")
    print(f"    scene {os.path.basename(iov.MICRODUCK_XML_BALL)}, "
          f"BAM kp_fw={iov.BAM_KP_FW}, vin_min={iov.BAM_VIN_MIN}, live_head={live_head}")
    rows = {}
    for name in slots:
        runner, model, data, names = build_runner([name], agents_dir)
        runner.live_head = live_head
        runner.set_pin(name)
        runner.reset("stand")
        runner.set_posture_sit(False)
        runner.set_vel_cmd(0.0, 0.0, 0.0)
        home = runner.default_pose
        worst = np.zeros(len(home))
        final = np.zeros(len(home))

        # Track the whole settle, then read the LAST frame: the stand attractor
        # breathes, so the cfg wants both the settled row and its worst case.
        def _track(_t):
            nonlocal final
            d = runner.joint_positions() - home
            final = d
            worst[...] = np.maximum(worst, np.abs(d))

        _step(runner, model, data, settle_s, observe=_track)
        absd = np.abs(final)
        norm = float(np.linalg.norm(final))
        worst_norm = float(np.linalg.norm(worst))
        rows[name] = final.copy()
        print(f"\n### {name}: ||q-HOME|| = {norm:.3f} rad "
              f"(worst {worst_norm:.3f}), tilt {_gravity_tilt(runner, data):.1f} deg, "
              f"max joint {absd.max():.3f}")
        for i, joint in enumerate(names):
            print(f"    {joint:<18} {final[i]:+.3f}   worst {worst[i]:.3f}")
        print(f"    ||legs|| {np.linalg.norm(final[LEG_BY_FOOT['left'] + LEG_BY_FOOT['right']]):.3f}"
              f"   ||neck|| {np.linalg.norm(final[NECK_JOINTS]):.3f}")
    print("\n=== cfg-ready rows (paste into HANDOVER_ANCHORS) ===")
    label = {"sitstand": "sitstand_stand", "velstand": "velstand_idle", "stand": "stand_zero"}
    for name, row in rows.items():
        print(f'    "{label.get(name, name)}": (')
        for group in (row[0:5], row[5:9], row[9:14]):
            print("        " + ", ".join(f"{v:+.3f}" for v in group) + ",")
        print("    ),")
    print("\n    norms: " + ", ".join(
        f"{label.get(k, k)} = {np.linalg.norm(v):.3f}" for k, v in rows.items()))
    return rows


# ── --gate: how far off HOME the exported kick still fires ────────────────────


def _injection_writer(runner, data):
    def write(pose):
        for i, idx in enumerate(runner.joint_qpos_indices):
            data.qpos[idx] = pose[i]
        # Zero the leg velocities: the birth must be a settled stand, not a
        # falling one, so a missed kick cannot be blamed on a momentum artifact.
        for idx in runner.joint_qvel_indices:
            data.qvel[idx] = 0.0
        mujoco.mj_forward(runner.model, data)
    return write


def measure_gate(anchors, alphas, kick_foot, agents_dir, window_s=None,
                 settle_s=1.0, min_travel_m=None):
    """Ball travel inside the gesture window, from ``HOME + alpha * anchor``."""
    window_s = float(window_s if window_s is not None else iov.KICK_WINDOW_S)
    min_travel = float(min_travel_m if min_travel_m is not None else iov.KICK_MIN_TRAVEL_M)
    kick_slot = KICK_SLOT_BY_FOOT[kick_foot]
    leg = LEG_BY_FOOT[kick_foot]
    print("\n=== kick trigger gate ===")
    print(f"    policy {os.path.join(agents_dir, kick_slot + '.onnx')} "
          f"(slot '{kick_slot}'), kicking foot {kick_foot}, window {window_s:.1f}s, "
          f"contact bar travel > {min_travel:.2f} m "
          "(the viewer's KICK_MIN_TRAVEL_M)")
    print("    birth = HOME + alpha * anchor, injected, history cleared "
          "(the cold insert the runtime does); no ramp blend.")

    runner, model, data, _names = build_runner([kick_slot], agents_dir)
    # The prop belongs on this foot's side; place_ball reads it off the loaded
    # slot, so it is already right -- say it anyway, because a gate measured
    # against a ball on the wrong side is a gate of 0.000 for every alpha.
    print(f"    ball spawn offset {iov.KICK_BALL_OFFSETS[kick_foot]} "
          f"(foot {runner.kick_foot})")
    write_pose = _injection_writer(runner, data)
    home = runner.default_pose.copy()
    results = {}
    for label, row in anchors.items():
        row = np.asarray(row, dtype=np.float64)
        print(f"\n--- anchor '{label}' (||row|| = {np.linalg.norm(row):.3f} rad) ---")
        print(f"    {'alpha':>6} {'||q-HOME||':>11} {'travel_m':>9} "
              f"{'leg_swing':>10} {'tilt':>6}  fired")
        fired_alphas = []
        for alpha in alphas:
            birth = home + alpha * row
            runner.set_pin(kick_slot)
            runner.reset("stand")           # clears histories, routes to the pin
            write_pose(birth)
            runner.place_ball(noise=True)   # ball at the injected pose, DR on
            mujoco.mj_forward(model, data)
            ball0 = runner.ball_position()
            if ball0 is None:
                raise SystemExit("the ball scene has no ball joint — check --scene")
            kdir = np.asarray(runner.ball_kick_dir, dtype=np.float64)
            state = {"swing": 0.0}

            def _observe(_t):
                swing = float(np.abs(runner.joint_positions()[leg] - birth[leg]).max())
                state["swing"] = max(state["swing"], swing)

            _step(runner, model, data, window_s + settle_s, observe=_observe)
            travel = float(np.dot(runner.ball_position()[:2] - ball0[:2], kdir))
            dev = float(np.linalg.norm(alpha * row))
            fired = travel > min_travel
            if fired:
                fired_alphas.append((alpha, dev))
            print(f"    {alpha:>6.2f} {dev:>11.3f} {travel:>9.3f} "
                  f"{state['swing']:>10.3f} {_gravity_tilt(runner, data):>6.1f}  "
                  f"{'YES' if fired else 'no'}")
        gate = max((dev for _, dev in fired_alphas), default=0.0)
        results[label] = gate
        print(f"    gate for '{label}': {gate:.3f} rad of birth spread")
    target = _cfg_numbers()[1]
    print("\n=== verdict ===")
    for label, gate in results.items():
        ok = gate >= target
        print(f"    {label:<16} gate {gate:.3f} rad vs HANDOVER_GATE_TARGET_RAD "
              f"{target:.2f}: {'COVERED' if ok else 'NOT COVERED — do not deploy'}")
    return results


def _parse_anchors(text):
    """``name:y,y,...;name:...`` or the cfg table by name (default)."""
    if not text:
        return None
    out = {}
    for chunk in text.split(";"):
        if not chunk.strip():
            continue
        name, _, values = chunk.partition(":")
        out[name.strip()] = tuple(float(v) for v in values.split(",") if v.strip())
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--agents-dir", default=AGENTS_DIR,
                        help=f"directory holding the deployed ONNX (default {AGENTS_DIR})")
    parser.add_argument("--attractors", action="store_true",
                        help="measure the settled hand-over pose of each idle slot")
    parser.add_argument("--gate", action="store_true",
                        help="sweep the kick's trigger gate from injected births")
    parser.add_argument("--idle-slots", default=",".join(IDLE_SLOTS),
                        help="comma list for --attractors")
    parser.add_argument("--alpha", default="0.0,0.25,0.5,0.75,1.0,1.25",
                        help="comma list of birth scales for --gate")
    parser.add_argument("--anchor", default=None,
                        help="restrict --gate to these anchor names (comma list)")
    parser.add_argument("--anchors-text", default=None,
                        help="extra anchors as name:v,v,...;name:...")
    parser.add_argument("--kick-foot", choices=("right", "left"), default=None,
                        help="which foot to measure: picks the deployed slot "
                             "(ballkick.onnx / ballkick_left.onnx), the leg columns "
                             "read for the swing and the side the ball is spawned on "
                             "(default: the cfg's KICK_FOOT)")
    parser.add_argument("--live-head", action="store_true",
                        help="let the idle head behavior run during --attractors")
    args = parser.parse_args(argv)

    cfg_foot, _gate_target = _cfg_numbers()
    kick_foot = args.kick_foot or cfg_foot
    alphas = [float(a) for a in args.alpha.split(",") if a.strip()]

    if not (args.attractors or args.gate):
        args.attractors = args.gate = True

    if args.attractors:
        measure_attractors(args.agents_dir,
                           slots=[s for s in args.idle_slots.split(",") if s],
                           live_head=args.live_head)

    if args.gate:
        try:
            sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
            from mjlab_microduck.tasks.microduck_ball_kick_env_cfg import (  # noqa: PLC0415
                HANDOVER_ANCHORS,
            )
        except Exception as exc:  # pragma: no cover - training package missing
            raise SystemExit(f"--gate needs the training cfg for HANDOVER_ANCHORS ({exc}); "
                             "pass --anchors-text instead")
        anchors = dict(HANDOVER_ANCHORS)
        if args.anchors_text:
            anchors.update(_parse_anchors(args.anchors_text))
        if args.anchor:
            wanted = [a.strip() for a in args.anchor.split(",") if a.strip()]
            missing = [a for a in wanted if a not in anchors]
            if missing:
                raise SystemExit(f"unknown anchor(s) {missing}, have {sorted(anchors)}")
            anchors = {k: anchors[k] for k in wanted}
        print(f"\n    anchors from microduck_ball_kick_env_cfg, kicking foot {kick_foot}")
        measure_gate(anchors, alphas, kick_foot, args.agents_dir)


if __name__ == "__main__":
    main()
