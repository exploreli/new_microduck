# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Marc Duclusaud

import threading
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco

from input.input_source import InputSource, UserInput, copy_user_input, request_gesture

if TYPE_CHECKING:
    from mujoco import MjvOption

# GLFW key codes (no glfw import needed — values are stable)
_GLFW_KEY_UP = 265
_GLFW_KEY_DOWN = 264
_GLFW_KEY_RIGHT = 262
_GLFW_KEY_LEFT = 263

VELOCITY_STEP = 0.1
VELOCITY_MAX = 1.0


class MuJoCoInputSource(InputSource):
    """Keyboard input captured through the MuJoCo viewer GLFW callback.

    Key events are received in the viewer window instead of the terminal,
    so control works regardless of which window has OS focus.

    Pass ``key_callback`` to ``mujoco.viewer.launch_passive``.
    """

    def __init__(
        self,
        move_keys: dict[str, str],
        stop_flag_path: str = "/tmp/microduck_scheduler.stop",
    ) -> None:
        # Convert single-char keys to GLFW keycodes (letters = uppercase ASCII)
        self._keycode_to_move: dict[int, str] = {ord(k.upper()): v for k, v in move_keys.items()}
        self._move_keys_display = move_keys
        # Head emotion / idle-glance hooks, installed by set_emotion_hooks().
        self._keycode_to_emotion: dict[int, str] = {}
        self._on_emotion = None
        self._idle_keycode: int | None = None
        self._on_idle_toggle = None
        self._idle_display: str | None = None
        self._idle_enabled = True
        # Posture flag and one-shot gesture requests, forwarded to UserInput.
        self._posture_keycode: int | None = None
        self._posture_display: str | None = None
        self._keycode_to_gesture: dict[int, str] = {}
        self._stop_flag_path = Path(stop_flag_path)
        self._state = UserInput()
        self._lock = threading.Lock()
        self._reset_requested = threading.Event()
        self._viewer_opt: "MjvOption | None" = None
        self._show_torque = False

    def set_viewer_opt(self, opt: "MjvOption") -> None:
        """Bind the viewer MjvOption so [i] can toggle the IMU site frame."""
        self._viewer_opt = opt

    def set_emotion_hooks(
        self,
        emotions: dict[str, str],
        on_emotion,
        idle_toggle_key: str | None = None,
        on_idle_toggle=None,
        posture_key: str | None = None,
        gesture_keys: dict[str, str] | None = None,
    ) -> None:
        """Bind head-emotion, posture, gesture and idle-glance keys to their hooks.

        ``emotions`` maps a character to an emotion name; the GLFW callback only ever
        sees uppercase keycodes, so digits and letters both work as long as the char
        is single and unambiguous. ``gesture_keys`` maps a character to a policy slot
        name (one episode per press); ``posture_key`` toggles the sitstand flag.
        """
        self._keycode_to_emotion = {ord(k.upper()): v for k, v in emotions.items()}
        self._on_emotion = on_emotion
        self._idle_keycode = ord(idle_toggle_key.upper()) if idle_toggle_key else None
        self._on_idle_toggle = on_idle_toggle
        self._idle_display = idle_toggle_key
        self._posture_keycode = ord(posture_key.upper()) if posture_key else None
        self._posture_display = posture_key
        self._keycode_to_gesture = {
            ord(k.upper()): v for k, v in (gesture_keys or {}).items()
        }

    @property
    def show_torque(self) -> bool:
        with self._lock:
            return self._show_torque

    def consume_reset(self) -> bool:
        """Return True (and clear the flag) if a reset was requested since last call."""
        return self._reset_requested.is_set() and not self._reset_requested.clear() or False

    def start(self) -> None:
        print("MuJoCo viewer keyboard controls:")
        for char, name in self._move_keys_display.items():
            print(f"  [{char}]      toggle move '{name}'")
        print("  [i]       toggle IMU frame + terminal display")
        print("  [t]       toggle torque sum display")
        for char, emotion in self._keycode_to_emotion_display().items():
            print(f"  [{char}]       play head emotion '{emotion}'")
        if self._posture_display is not None:
            print(f"  [{self._posture_display}]       toggle posture sit / stand")
        for char, slot in self._keycode_to_gesture_display().items():
            print(f"  [{char}]       request policy gesture '{slot}'")
        if self._idle_display is not None:
            print(f"  [{self._idle_display}]       toggle head idle look-around")
        print("  [arrows]  vx (up/down), vtheta (left/right)")
        print("  [x]       reset velocity")
        print("  [r]       reset robot to initial pose")
        print("  [q]       quit")

    def stop(self) -> None:
        pass

    def read(self) -> UserInput:
        with self._lock:
            return copy_user_input(self._state)

    def key_callback(self, keycode: int) -> None:
        if keycode in self._keycode_to_move:
            move_name = self._keycode_to_move[keycode]
            with self._lock:
                if move_name in self._state.active_moves:
                    self._state.active_moves.discard(move_name)
                    print(f"Move '{move_name}' disabled")
                else:
                    self._state.active_moves.add(move_name)
                    print(f"Move '{move_name}' enabled")

        elif keycode == ord("X"):
            with self._lock:
                self._state.velocity = {"vx": 0.0, "vy": 0.0, "vtheta": 0.0}
            print("Velocity reset to zero")

        elif keycode == ord("R"):
            self._reset_requested.set()
            print("Robot reset to initial pose")

        elif keycode == ord("I"):
            with self._lock:
                self._state.show_imu = not self._state.show_imu
                show = self._state.show_imu
            if self._viewer_opt is not None:
                self._viewer_opt.frame = (
                    mujoco.mjtFrame.mjFRAME_SITE if show else mujoco.mjtFrame.mjFRAME_NONE
                )
            status = "enabled" if show else "disabled"
            print(f"IMU display {status}")

        elif keycode == ord("T"):
            with self._lock:
                self._show_torque = not self._show_torque
                show = self._show_torque
            status = "enabled" if show else "disabled"
            print(f"Torque sum display {status}")

        elif keycode == ord("Q"):
            self._stop_flag_path.write_text("stop\n", encoding="ascii")
            print("Stop requested")

        elif keycode in self._keycode_to_emotion and self._on_emotion is not None:
            self._on_emotion(self._keycode_to_emotion[keycode])

        elif self._posture_keycode is not None and keycode == self._posture_keycode:
            with self._lock:
                self._state.posture_sit = not self._state.posture_sit
                sit = self._state.posture_sit
            print(f"Posture: {'sit' if sit else 'stand'}")

        elif keycode in self._keycode_to_gesture:
            slot = self._keycode_to_gesture[keycode]
            with self._lock:
                request_gesture(self._state, slot)
            print(f"Gesture '{slot}' requested")

        elif self._idle_keycode is not None and keycode == self._idle_keycode:
            self._idle_enabled = not self._idle_enabled
            if self._on_idle_toggle is not None:
                self._idle_enabled = bool(self._on_idle_toggle(self._idle_enabled))
            status = "enabled" if self._idle_enabled else "disabled"
            print(f"Head idle look-around {status}")

        elif keycode == _GLFW_KEY_UP:
            self._adjust_velocity("vx", +VELOCITY_STEP)
        elif keycode == _GLFW_KEY_DOWN:
            self._adjust_velocity("vx", -VELOCITY_STEP)
        elif keycode == _GLFW_KEY_RIGHT:
            self._adjust_velocity("vtheta", +VELOCITY_STEP)
        elif keycode == _GLFW_KEY_LEFT:
            self._adjust_velocity("vtheta", -VELOCITY_STEP)

    def _adjust_velocity(self, axis: str, delta: float) -> None:
        with self._lock:
            v = self._state.velocity
            v[axis] = max(-VELOCITY_MAX, min(VELOCITY_MAX, v.get(axis, 0.0) + delta))
        print(f"{axis}={self._state.velocity[axis]:.1f}")

    def _keycode_to_emotion_display(self) -> dict[str, str]:
        """Reverse map of set_emotion_hooks, for the startup help listing."""
        return {chr(code).lower(): name for code, name in self._keycode_to_emotion.items()}

    def _keycode_to_gesture_display(self) -> dict[str, str]:
        return {chr(code).lower(): slot for code, slot in self._keycode_to_gesture.items()}