# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Marc Duclusaud

"""Idle look-around and emotion head motions, driven through the head_pose command.

These behaviors are *not* a separate RL network and never touch the servos: the
sequencer only publishes a 4D pose target (radians delta from HOME, in
HEAD_JOINT_ORDER) into the shared head command slot, which the RL policies read
through the ``head_pose(4)`` part of their 13D command. The policy therefore
remains the single authority over joint targets, and the head motion is just a
request it was trained to track (see ``head_pose_tracking`` in mjlab_microduck).

Two producers feed the slot:
* idle look-around: after HEAD_IDLE_DELAY_S without a velocity command, small
  random glances (yaw / pitch within HEAD_IDLE_RANGE), rate- and time-smoothed;
* one-shot emotion keyframes: ``play_emotion("yes" | "no" | "curious")``.
"""

import math
import random
import threading

from constants import (
    HEAD_CMD_DIM,
    HEAD_CMD_LIMITS,
    HEAD_IDLE_DELAY_S,
    HEAD_IDLE_HOLD_S,
    HEAD_IDLE_MAX_RATE,
    HEAD_IDLE_NEUTRAL_PROB,
    HEAD_IDLE_RANGE,
    HEAD_IDLE_TAU_S,
)
from observer import Observation

# Emotion keyframe tables: (time_s, (neck_pitch, head_pitch, head_yaw, head_roll))
# deltas from HOME. One-shot, 1-2 s long, starting and ending at neutral.
EMOTION_KEYFRAMES: dict[str, tuple[tuple[float, tuple[float, float, float, float]], ...]] = {
    # Nod: two decreasing yes-nods.
    "yes": (
        (0.00, (0.00, 0.00, 0.00, 0.00)),
        (0.25, (0.30, 0.30, 0.00, 0.00)),
        (0.55, (-0.10, -0.10, 0.00, 0.00)),
        (0.85, (0.22, 0.22, 0.00, 0.00)),
        (1.20, (0.00, 0.00, 0.00, 0.00)),
    ),
    # Shake: two decreasing no-shakes on head_yaw.
    "no": (
        (0.00, (0.00, 0.00, 0.00, 0.00)),
        (0.25, (0.00, 0.00, 0.55, 0.00)),
        (0.55, (0.00, 0.00, -0.55, 0.00)),
        (0.85, (0.00, 0.00, 0.35, 0.00)),
        (1.15, (0.00, 0.00, -0.20, 0.00)),
        (1.45, (0.00, 0.00, 0.00, 0.00)),
    ),
    # Curious: tilt and look up/side, hold, return.
    "curious": (
        (0.00, (0.00, 0.00, 0.00, 0.00)),
        (0.45, (0.15, -0.30, 0.45, 0.25)),
        (1.10, (0.15, -0.30, 0.45, 0.25)),
        (1.70, (0.00, 0.00, 0.00, 0.00)),
    ),
}


# ---------------------------------------------------------------------------
# Shared head command slot (single producer: the sequencer below)

_slot_lock = threading.Lock()
_slot = [0.0] * HEAD_CMD_DIM


def set_head_command(values: list[float] | tuple[float, ...]) -> None:
    """Publish the current 4D head pose target (rad delta from HOME)."""
    if len(values) != HEAD_CMD_DIM:
        raise ValueError(f"head command must have {HEAD_CMD_DIM} entries, got {len(values)}")
    clamped = [
        min(max(float(v), lo), hi) for v, (lo, hi) in zip(values, HEAD_CMD_LIMITS)
    ]
    with _slot_lock:
        _slot[:] = clamped


def get_head_command() -> list[float]:
    """Current 4D head pose target fed to the policies' head_command slot."""
    with _slot_lock:
        return list(_slot)


def play_emotion(name: str) -> bool:
    """Queue a one-shot emotion on the sequencer. Returns False if unknown."""
    return _SEQUENCER.play(name)


def set_idle_enabled(enabled: bool) -> bool:
    """Enable/disable the idle look-around generator."""
    _SEQUENCER.idle_enabled = enabled
    return _SEQUENCER.idle_enabled


def is_idle_enabled() -> bool:
    return _SEQUENCER.idle_enabled


def _clamp_pose(pose: tuple[float, ...] | list[float]) -> list[float]:
    return [
        min(max(float(v), lo), hi) for v, (lo, hi) in zip(pose, HEAD_CMD_LIMITS)
    ]


def _smoothstep(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


class HeadBehaviorSequencer:
    """Builds the 4D head command from idle glances and emotion keyframes."""

    def __init__(self) -> None:
        self.idle_enabled: bool = True
        self.idle_delay_s: float = HEAD_IDLE_DELAY_S

        self._pose = [0.0] * HEAD_CMD_DIM
        self._target = [0.0] * HEAD_CMD_DIM
        self._last_motion_s: float | None = None
        self._last_update_s: float | None = None
        self._hold_until_s = 0.0

        self._emotion: tuple[tuple[float, tuple[float, float, float, float]], ...] | None = None
        self._emotion_start_s: float | None = None

        set_head_command(self._pose)

    # ------------------------------------------------------------------
    # Triggers

    def play(self, name: str) -> bool:
        keyframes = EMOTION_KEYFRAMES.get(name)
        if keyframes is None:
            print(f"Unknown head emotion {name!r} (known: {sorted(EMOTION_KEYFRAMES)})", flush=True)
            return False
        self._emotion = keyframes
        self._emotion_start_s = None
        print(f"Head emotion '{name}' queued", end="\r\n", flush=True)
        return True

    # ------------------------------------------------------------------
    # Per-tick update

    def update(self, obs: Observation) -> None:
        now_s = obs.robot_state.time_s
        dt = self._dt_s(now_s)

        velocity = obs.user_input.velocity
        motion = (
            abs(velocity.get("vx", 0.0))
            + abs(velocity.get("vy", 0.0))
            + abs(velocity.get("vtheta", 0.0))
        )
        if motion > 1e-3:
            self._last_motion_s = now_s

        if self._emotion is not None and self._play_emotion(now_s):
            set_head_command(self._pose)
            return

        if self.idle_enabled and self._idle_active(now_s):
            self._update_glance(now_s, dt)
        else:
            # Walking / idle disabled: ease back to the neutral head pose.
            self._advance([0.0] * HEAD_CMD_DIM, dt)

        set_head_command(self._pose)

    def reset(self) -> None:
        self._pose = [0.0] * HEAD_CMD_DIM
        self._target = [0.0] * HEAD_CMD_DIM
        self._last_motion_s = None
        self._last_update_s = None
        self._hold_until_s = 0.0
        self._emotion = None
        self._emotion_start_s = None
        set_head_command(self._pose)

    # ------------------------------------------------------------------
    # Internal

    def _idle_active(self, now_s: float) -> bool:
        if self._last_motion_s is None:
            return False
        return (now_s - self._last_motion_s) >= self.idle_delay_s

    def _update_glance(self, now_s: float, dt: float) -> None:
        """Pick a new glance target once the current one is reached and held."""
        if now_s >= self._hold_until_s and self._reached(self._pose, self._target):
            if random.random() < HEAD_IDLE_NEUTRAL_PROB:
                self._target = [0.0] * HEAD_CMD_DIM
            else:
                self._target = [random.uniform(lo, hi) for lo, hi in HEAD_IDLE_RANGE]
            self._hold_until_s = now_s + random.uniform(*HEAD_IDLE_HOLD_S)
        self._advance(self._target, dt)

    def _play_emotion(self, now_s: float) -> bool:
        """Interpolate the active emotion; returns False when it has finished."""
        assert self._emotion is not None
        if self._emotion_start_s is None:
            self._emotion_start_s = now_s

        elapsed = now_s - self._emotion_start_s
        keyframes = self._emotion
        if elapsed >= keyframes[-1][0]:
            # One-shot done: resume the idle state machine from the neutral pose.
            self._emotion = None
            self._emotion_start_s = None
            self._pose = _clamp_pose(keyframes[-1][1])
            self._target = [0.0] * HEAD_CMD_DIM
            self._hold_until_s = now_s + random.uniform(*HEAD_IDLE_HOLD_S)
            return False

        # Linear segment search, eased with smoothstep for soft starts and stops.
        i = 0
        while i + 1 < len(keyframes) and keyframes[i + 1][0] <= elapsed:
            i += 1
        if i + 1 >= len(keyframes):
            self._pose = _clamp_pose(keyframes[-1][1])
            return True

        t0, p0 = keyframes[i]
        t1, p1 = keyframes[i + 1]
        alpha = _smoothstep((elapsed - t0) / max(t1 - t0, 1e-6))
        self._pose = _clamp_pose([a + (b - a) * alpha for a, b in zip(p0, p1)])
        return True

    def _advance(self, target: list[float], dt: float) -> None:
        """Move the pose toward target with first-order smoothing, rate-limited."""
        alpha = 1.0 - math.exp(-dt / max(HEAD_IDLE_TAU_S, 1e-6))
        max_step = HEAD_IDLE_MAX_RATE * dt
        for i in range(HEAD_CMD_DIM):
            delta = (target[i] - self._pose[i]) * alpha
            delta = min(max(delta, -max_step), max_step)
            lo, hi = HEAD_CMD_LIMITS[i]
            self._pose[i] = min(max(self._pose[i] + delta, lo), hi)

    @staticmethod
    def _reached(pose: list[float], target: list[float], eps: float = 0.02) -> bool:
        return all(abs(p - t) < eps for p, t in zip(pose, target))

    def _dt_s(self, now_s: float) -> float:
        if self._last_update_s is None:
            self._last_update_s = now_s
            return 0.0
        dt = max(0.0, now_s - self._last_update_s)
        self._last_update_s = now_s
        return dt


_SEQUENCER = HeadBehaviorSequencer()


def get_sequencer() -> HeadBehaviorSequencer:
    """The process-wide sequencer fed to the shared head command slot.

    The scheduler drives it once per tick; input sources reach it through the
    module-level ``play_emotion`` / ``set_idle_enabled`` helpers, so both sides
    always talk to the same instance.
    """
    return _SEQUENCER
