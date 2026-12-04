# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Marc Duclusaud

import time
import numpy as np
import os
from pathlib import Path

from constants import MOTOR_TO_ID, NEUTRAL_POSE, KP_DEFAULT
from robot_controller import RobotController
from scheduler import Scheduler
from input.input_source import InputSource
from input.keyboard_input import KeyboardInputSource
from moves import head_behavior
# PolicyMove is only a name in the annotation below, but annotations are evaluated
# at def time: importing it under the build_slot_moves alias alone made "import
# main" raise NameError before anything else ran.
from moves.policy_move import PolicyMove, build_policy_moves as build_slot_moves

PID_FILE = Path("/tmp/microduck_scheduler.pid")


def _another_session_running() -> bool:
    """True if a live control loop already owns the PID file (e.g. launched by the
    gamepad daemon). Avoids two instances fighting over the motor bus."""
    if not PID_FILE.exists():
        return False
    try:
        pid = int(PID_FILE.read_text(encoding="ascii").strip())
        os.kill(pid, 0)
    except (ValueError, OSError):
        return False
    return True

# Which moves can be toggled from the gamepad / keyboard. 'walk' switches the RL
# policies on; PolicyRouter then picks walk or stand from the velocity command --
# or velstand alone, if that policy is installed (it walks AND gets up, so it
# takes both branches and the 'u' standup request stops doing anything: see
# constants.SELF_RECOVERING_POLICY_SLOTS).
MOVE_KEYS = {"v": "walk"}
GAMEPAD_BUTTON_MOVES = {"A": "walk"}

# Posture and gesture bindings for the extra RL slots. The posture is a held
# flag (sit / stand), the gestures are one-shot episodes: each press asks the
# router for one cycle of that policy. Slots whose policy is not installed are
# simply never routed, so an untrained binding does nothing.
POSTURE_KEY = "c"
# Two kick keys, because two kick networks: `k` the right foot (the original
# binding, matching ballkick.onnx), `l` the left foot (ballkick_left.onnx). A
# slot whose file is not installed is never routed, so pressing `l` on a duck
# that has only been trained on one foot does nothing at all.
GESTURE_KEYS = {"p": "groundpick", "u": "standup", "r": "roulade",
                "k": "ballkick", "l": "ballkick_left"}
GAMEPAD_POSTURE_BUTTON = "L3"
# START, not a GUIDE chord: the joystick event loop only reports button PRESSES
# (JS_EVENT_BUTTON with value 1) and never a release, so a "second layer" while
# GUIDE is held cannot be detected. START is the free face button on the pad.
# The kicks go on the two TRIGGERS instead of buttons: by the time the five
# gestures above are bound, every button of XBOX_BUTTONS is claimed -- B is the
# stop flag, BACK the IMU display, and the rest moves / emotions / posture /
# idle. LT for the left foot, RT for the right one: mirrors the keyboard, and
# the reference runtime asks for skills on a trigger the same way.
GAMEPAD_GESTURE_BUTTONS = {
    "R3": "groundpick",
    "GUIDE": "standup",
    "START": "roulade",
    "RT": "ballkick",
    "LT": "ballkick_left",
}

# Head expression triggers: one-shot emotion keyframes and the idle glance toggle.
EMOTION_KEYS = {"1": "yes", "2": "no", "3": "curious"}
GAMEPAD_EMOTION_BUTTONS = {"X": "yes", "Y": "no", "LB": "curious"}
IDLE_TOGGLE_KEY = "g"
GAMEPAD_IDLE_BUTTON = "RB"


def build_input_source() -> InputSource:
    """Use the gamepad when one is connected, otherwise fall back to the keyboard.

    Override with MICRODUCK_INPUT=keyboard|gamepad.
    """
    requested = os.environ.get("MICRODUCK_INPUT", "auto").lower()

    if requested in ("auto", "gamepad"):
        from input.gamepad_input import GamepadInputSource, find_gamepad_path

        if find_gamepad_path() is not None:
            return GamepadInputSource(
                button_moves=GAMEPAD_BUTTON_MOVES,
                button_emotions=GAMEPAD_EMOTION_BUTTONS,
                posture_button=GAMEPAD_POSTURE_BUTTON,
                gesture_buttons=GAMEPAD_GESTURE_BUTTONS,
                idle_button=GAMEPAD_IDLE_BUTTON,
                on_emotion=head_behavior.play_emotion,
                on_idle_toggle=lambda enabled: head_behavior.set_idle_enabled(enabled),
            )
        if requested == "gamepad":
            raise RuntimeError("MICRODUCK_INPUT=gamepad but no gamepad was found.")
        print("No gamepad detected; using keyboard input.")

    return KeyboardInputSource(
        move_keys=MOVE_KEYS,
        emotion_keys=EMOTION_KEYS,
        posture_key=POSTURE_KEY,
        gesture_keys=GESTURE_KEYS,
        idle_toggle_key=IDLE_TOGGLE_KEY,
        on_emotion=head_behavior.play_emotion,
        on_idle_toggle=lambda enabled: head_behavior.set_idle_enabled(enabled),
    )


def build_policy_moves(controller: RobotController) -> dict[str, PolicyMove]:
    """Register the RL policy slots that have a policy file installed."""
    moves = build_slot_moves(controller)
    if not moves:
        print("No RL policy found in src/agents (expected at least walk.onnx)")
    return moves


def ramp_to_neutral(controller: RobotController, duration_s: float = 2.0) -> None:
    """Ramp all motors smoothly to neutral position before starting the control loop."""
    motor_ids = list(MOTOR_TO_ID.values())
    initial_positions = np.array(controller.sync_read_present_position(motor_ids))
    target_neutral = np.array([NEUTRAL_POSE[name] for name in MOTOR_TO_ID])

    print("Ramping all motors to neutral position...")
    start_time = time.perf_counter()
    elapsed_time = 0.0

    while elapsed_time < duration_s:
        elapsed_time = time.perf_counter() - start_time
        progress = min(elapsed_time / duration_s, 1.0)
        target_positions = initial_positions + progress * (target_neutral - initial_positions)
        controller.sync_write_goal_position(motor_ids, target_positions.flatten().tolist())

    controller.sync_write_goal_position(motor_ids, target_neutral.tolist())
    print("All motors reached neutral position.")


def main() -> None:
    if _another_session_running():
        print("A control loop is already running (see the PID file); aborting.")
        return

    PID_FILE.write_text(f"{os.getpid()}\n", encoding="ascii")

    try:
        controller = RobotController()
        motor_ids = list(MOTOR_TO_ID.values())

        # Load the policies before anything gets torque: a model that does not
        # match the 61D contract must fail while the robot is still safe to pick up.
        moves = build_policy_moves(controller)
        for move in moves.values():
            move.preload()
        if not moves:
            print("Aborting: no RL policy to run.")
            return

        controller.sync_write_torque_enable(motor_ids, [True] * len(motor_ids))
        controller.sync_write_status_return_level(motor_ids, [1] * len(motor_ids))
        controller.sync_write_kp(motor_ids, [KP_DEFAULT] * len(motor_ids))

        ramp_to_neutral(controller)

        scheduler = Scheduler(
            frequency_hz=50.0,
            controller=controller,
            input_source=build_input_source(),
            moves=moves,
        )

        # Flush stale UART bytes accumulated during preload
        for _ in range(10):
            try:
                controller.sync_read_present_position(motor_ids)
            except RuntimeError:
                pass

        scheduler.run()

    finally:
        if PID_FILE.exists():
            PID_FILE.unlink()


if __name__ == "__main__":
    main()