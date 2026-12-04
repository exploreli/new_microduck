# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Marc Duclusaud

"""Local simulation entry point — never deployed to the robot.

Usage:
    uv run --group sim src/sim/sim_main.py --hz 50
    make sim 
"""

import argparse

from constants import WALK_POLICY_NAME
from scheduler import Scheduler
from sim.mujoco_input import MuJoCoInputSource
from sim.mujoco_controller import MuJoCoController
from moves import head_behavior
from moves.policy_move import build_policy_moves
from moves.rotate_head import RotateHeadMove
from moves.squat import SquatMove

# Posture / gesture bindings, identical to the real robot's keyboard layout.
# "k" / "l" run the two kick networks here, but src/model/mjcf/scene.xml has no
# ball body: the swing plays out in mid-air. Use mjlab_microduck's
# scripts/infer_onnx_viser.py --ballkick / --ballkick-left for the scene the tasks
# were trained against.
POSTURE_KEY = "c"
GESTURE_KEYS = {"p": "groundpick", "u": "standup", "r": "roulade",
                "k": "ballkick", "l": "ballkick_left"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run microduck scheduler in MuJoCo simulation.")
    parser.add_argument("--hz", type=float, default=50.0, metavar="FREQ", help="Scheduler frequency in Hz (default: 50)")
    parser.add_argument("--delay-act", type=int, default=2, metavar="STEPS", help="Actuation delay in simulator steps (1 step = 0.005 s)")
    parser.add_argument("--delay-pos", type=int, default=0, metavar="TICKS", help="Motor position read delay in scheduler ticks (1 tick = 20 ms at 50 Hz)")
    parser.add_argument("--delay-vel", type=int, default=1, metavar="TICKS", help="Motor velocity read delay in ticks")
    parser.add_argument("--delay-gyro", type=int, default=3, metavar="TICKS", help="Gyro read delay in ticks")
    parser.add_argument("--delay-quat", type=int, default=4, metavar="TICKS", help="Quaternion (projected gravity) read delay in ticks")
    parser.add_argument("--trunk-com-offset", type=float, nargs=3, default=[0.0, 0.0, 0.0], metavar=("X", "Y", "Z"), help="CoM offset on trunk body in meters (body frame)")
    args = parser.parse_args()

    input_source = MuJoCoInputSource(move_keys={"h": "head", "s": "squat", "v": "walk"})
    input_source.set_emotion_hooks(
        emotions={"1": "yes", "2": "no", "3": "curious"},
        idle_toggle_key="g",
        posture_key=POSTURE_KEY,
        gesture_keys=GESTURE_KEYS,
        on_emotion=head_behavior.play_emotion,
        on_idle_toggle=lambda enabled: head_behavior.set_idle_enabled(enabled),
    )
    controller = MuJoCoController(
        mjcf_path="src/model/mjcf/scene.xml",
        key_callback=input_source.key_callback,
        reset_source=input_source,
        delay_act_steps=args.delay_act,
        delay_pos_ticks=args.delay_pos,
        delay_vel_ticks=args.delay_vel,
        delay_gyro_ticks=args.delay_gyro,
        delay_quat_ticks=args.delay_quat,
        trunk_com_offset=tuple(args.trunk_com_offset),
    )
    input_source.set_viewer_opt(controller.viewer_opt)

    scheduler = Scheduler(
        frequency_hz=args.hz,
        controller=controller,
        input_source=input_source,
        moves=build_sim_moves(controller),
    )
    scheduler.run()


def build_sim_moves(controller: MuJoCoController) -> dict:
    """Direct-drive moves plus the RL policy slots that have a policy installed."""
    moves: dict = {
        "head": RotateHeadMove(),
        "squat": SquatMove(),
    }
    moves.update(build_policy_moves(controller))
    if WALK_POLICY_NAME not in [getattr(m, "policy_name", "") for m in moves.values()]:
        print(f"[INFO] no {WALK_POLICY_NAME} in src/agents: only the direct moves run")
    return moves


if __name__ == "__main__":
    main()