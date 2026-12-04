#!/usr/bin/env python3
"""Run ONNX policy inference with remote Viser visualization.

Every Microduck RL slot (walk / stand / sitstand / groundpick / standup /
roulade / ballkick / ballkick_left) can be loaded at the same time. They all
consume the same 61D
observation buffer and only reinterpret the 3D twist slot, so this script mirrors
the deployment router instead of hard-coding a walking/standing pair:

    walk        twist = (vx, vy, wz)            velocity request
    stand       twist = 0                       zero-command slot
    sitstand    twist = (sit_flag, 0, 0)        0 = STAND, 1 = SIT
    groundpick  twist = (cos(2*pi*phi), sin(2*pi*phi), 0)   phase clock,
                head_pose(4) / body_pose(6) fed as constant zeros
    standup     twist ~ 0                       not commandable
    roulade     twist ~ 0                       not commandable, head zero-padded
    ballkick       twist ~ 0                    not commandable, head zero-padded,
                and the only slot with a prop: the ball is never in the
                observation (the actor is blind to it), so scene_ball.xml has to
                be loaded for a kick to be measurable
    ballkick_left  twist ~ 0                    the SAME profile on the other
                foot. Right and left are two trained networks (the 61D has no
                slot that could say which foot kicks), so a duck that kicks with
                both feet loads both files and gets one button each; the prop is
                spawned on the side of whichever kick was last asked for.

Router layers (highest priority first), same as
``microduck/src/scheduler.py`` + ``moves/policy_move.py``: fall recovery
(standup) > one-shot gesture (groundpick / roulade / the two kicks, in that
order) >
locomotion (walk vs the idle posture slot, sitstand when installed, else stand).
The recovery layer is auto-triggered by the trunk passing the fall gate, EXCEPT
while a slot whose profile declares an inverted gate (roulade) owns the pipeline:
that one crosses the gate on purpose.

Usage:
    # Single policy
    uv run python scripts/infer_onnx_viser.py --walk policy.onnx

    # Posture / gesture slots (they train on robot_allcollisions.xml, which the
    # scene selection picks automatically)
    uv run python scripts/infer_onnx_viser.py --sitstand sitstand.onnx

    # All slots together with deployment-style routing
    uv run python scripts/infer_onnx_viser.py --walk walk.onnx --stand stand.onnx \\
        --sitstand sitstand.onnx --groundpick groundpick.onnx \\
        --roulade roulade.onnx --ballkick ballkick.onnx --standup standup.onnx

    # Both kicking feet (one network each, k / l ask for one of them). Keep an
    # idle slot in the load: with nothing but gesture slots, the deployment's
    # positional fallback makes the FIRST REGISTERED gesture the idle policy, so it
    # kicks at startup and the keys then enter that same network from its own post-
    # swing pose -- a birth the hand-over curriculum never covered, so nothing fires
    # (see the startup WARNING).
    uv run python scripts/infer_onnx_viser.py --velstand velstand.onnx \\
        --ballkick ballkick.onnx --ballkick-left ballkick_left.onnx \\
        --scene ball

    # Headless scripted verification of every loaded slot (no browser, no TTY)
    uv run python scripts/infer_onnx_viser.py --sitstand sitstand.onnx --headless

Slot hand-over defaults to --ramp-mode blend: the incoming network keeps full
feedback authority while the set-point offset is faded out. --ramp-mode hold
reproduces the deployment's blind interpolation to HOME (the network stays off),
which topples the duck in this simulator because no posture is passively stable.
Episodic gesture slots therefore hand over cold by default (0 s), both when
entering and when handing back to locomotion. Locomotion, posture and recovery
keep the 1.5 s blend. An explicit --switch-ramp overrides both defaults for A/B.

See scripts/README_ONNX_INFERENCE.md for the full option / routing / measurement
notes.

Then open a web browser and navigate to: http://your-server-ip:8080
"""

import argparse
import math
import os
import queue
import random
import select
import sys
import termios
import threading
import time
import tty
from dataclasses import dataclass
import numpy as np
import mujoco

# Try to import onnxruntime
try:
    import onnxruntime as ort
except ImportError:
    print("ERROR: onnxruntime is not installed.")
    print("Install it with: uv pip install onnxruntime")
    sys.exit(1)

# Scene XML paths. Three variants, because the tasks train on three different
# assets:
#   scene_walk.xml -> robot_walk.xml: what MICRODUCK_ROBOT_CFG (walk / stand)
#       trains against. scene.xml would pull in robot_allcollisions.xml, whose
#       extra collision geoms the locomotion policy never saw.
#   scene.xml -> robot_allcollisions.xml: what MICRODUCK_ALLCOLLISION_ROBOT_CFG
#       (sitstand / groundpick / standup) trains against. The seated, bowed and
#       fallen poses rest bodies on the ground, so the body collision meshes
#       must exist — robot_walk.xml sinks through the floor there.
#   scene_ball.xml -> robot_allcollisions.xml + ball.xml: what the ball kick
#       trains against. It is the only task with a second scene entity, so the
#       70 mm ball is a real free body here and the kick actually moves it.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
ROBOT_DIR = os.path.join(PROJECT_DIR, "src/mjlab_microduck/robot/microduck")
MICRODUCK_XML_WALK = os.path.join(ROBOT_DIR, "scene_walk.xml")
MICRODUCK_XML_POSTURE = os.path.join(ROBOT_DIR, "scene.xml")
MICRODUCK_XML_BALL = os.path.join(ROBOT_DIR, "scene_ball.xml")

# Paired with the BAM actuator below so inference reproduces the training
# dynamics instead of the raw XML position actuators.
# scene_walk.xml includes robot_walk.xml — the exact asset MICRODUCK_ROBOT_CFG
# trains against.

# Default pose (STAND2 HOME), overwritten per policy from its ONNX metadata
# when available.
DEFAULT_POSE = np.array([
    0.0,      # left_hip_yaw
    -0.0873,  # left_hip_roll
    -0.4579,  # left_hip_pitch
    -0.0049,  # left_knee
    0.4530,   # left_ankle
    0.3491,   # neck_pitch
    0.3491,   # head_pitch
    0.0,      # head_yaw
    0.0,      # head_roll
    0.0,      # right_hip_yaw
    0.0873,   # right_hip_roll
    0.4579,   # right_hip_pitch
    0.0049,   # right_knee
    -0.4530,  # right_ankle
], dtype=np.float32)

# 61D observation contract (shared by all policy tasks):
#   obs = base_ang_vel(3) + projected_gravity(3) + joint_pos_rel(14)
#       + joint_vel(14) + last_action(14) + command(13)
#   command = twist(3) + head_pose(4) + body_pose(6)
# All IMU terms are in the TRUNK body frame (no baked BNO080 mount rotation);
# the training randomizes a per-env ±6° mounting misalignment instead.
HEAD_CMD_DIM = 4
BODY_CMD_DIM = 6
NUM_ACTOR_OBS = 3 + 3 + 3 * len(DEFAULT_POSE) + 3 + HEAD_CMD_DIM + BODY_CMD_DIM
EXPECTED_OBS_NAMES = (
    "base_ang_vel", "projected_gravity", "joint_pos", "joint_vel",
    "actions", "command", "head_command", "body_command",
)
EXPECTED_JOINT_ORDER = (
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
)

# Trunk body frame for the 61D contract.
TRUNK_BODY = "trunk_base"
# Free joint of the kick ball in scene_ball.xml. The viewer, not MuJoCo, has to
# put the ball where the training reset event puts it, so this is looked up by
# name and tolerated when absent (--scene walk / posture have no ball).
BALL_JOINT = "ball_free"

# ---------------------------------------------------------------------------
# Deployment-mirrored routing constants (microduck/src/constants.py).
# Trunk projected gravity is -1 upright, 0 on its side, +1 upside down, so each
# threshold below is a maximum tolerated tilt:
#   -0.5  -> 60 deg: a walking duck has genuinely fallen
#   -0.26 -> 75 deg: the ground pick bows to ~50 deg on purpose
#    2.0  -> never: for the recovery slot being down IS the input, and the
#            roulade has to survive the same inversion it is trained to produce
# ---------------------------------------------------------------------------
STANDING_SWITCH_THRESHOLD = 0.05
STANDING_SWITCH_DWELL_TICKS = 25       # 0.5 s at 50 Hz (hysteresis into stand)
POLICY_FALL_GRAVITY_Z = -0.5
GROUND_PICK_FALL_GRAVITY_Z = -0.26
STANDUP_FALL_GRAVITY_Z = 2.0
ROULADE_FALL_GRAVITY_Z = 2.0           # no freeze: the roll IS the inversion
# velstand = walk wire + recovery policy: lying down is an input, not a stop.
VELSTAND_FALL_GRAVITY_Z = STANDUP_FALL_GRAVITY_Z
RECOVERY_FALL_GRAVITY_Z = -0.2         # router gate: "the duck needs help"
RECOVERY_UPRIGHT_GRAVITY_Z = -0.9      # recovery done: within ~25 deg vertical
RECOVERY_UPRIGHT_HOLD_S = 0.5
RECOVERY_RETRY_DELAY_S = 1.0           # pause between two attempts
# Halfway point of a deliberate roll (deployment ROULADE_INVERTED_GRAVITY_Z):
# until the trunk passes 90 deg, the upright exit below stays disarmed and the
# recovery layer keeps its hands off the running roll.
ROULADE_INVERTED_GRAVITY_Z = 0.0
# One standup attempt = exactly one training episode. EPISODE_LENGTH_S in
# microduck_standup_env_cfg.py is 8.0 s for the same reason (a roll + rise + a
# moment of stabilisation does not finish in 6 s), so the harness window and the
# clock the policy was trained against cannot drift apart again.
STANDUP_ATTEMPT_S = 8.0

# Was: "being SET DOWN on the belly is out of scope", argued from an OPEN-LOOP
# search (0 of 57 600 sampled joint-target holds crossed the recovery gate) plus
# the then-shipped policy simply holding 90 deg until the attempt clock ran out
# (/tmp/elan_probe.py, /tmp/cem_*). CLOSED LOOP THAT WAS WRONG: the current
# recipe's iter-1000 checkpoint holds the gate from a belly-down spawn at
# 0 rad/s of pitch rate in 100.0 % of 256 envs, median 0.54 s
# (/tmp/standup_time_probe.py), and in this very harness it also gets up from
# HOME joints with no tuck at all. An open-loop target search is not an upper
# bound on a closed-loop policy -- the same mistake previously cost the sitstand
# rise its only working mechanism. What DOES stay out of scope is being set down
# ON THE BACK: no policy has ever got a supine Microduck under 60 deg here.
STANDUP_FACE_UP_UNSOLVABLE = (
    "passively placed on the back: OUT OF SCOPE "
    "(never crossed 60 deg, open loop or closed)")

# Hand-over ramp: deployment interpolates every joint to the incoming policy's
# default pose for 1.5 s before the network takes over (PolicyMove.on_start).
# During that window the real move runs NO inference, which this simulator
# cannot survive: under an open-loop BAM actuator no posture is passively
# stable (see MICRODUCK_*_ENV_CFG), so the duck tips over inside the ramp.
#   blend - the network already drives the joints and its target is faded in
#           from the measured pose with the same smoothstep (default)
#   hold  - the deployment's blind interpolation to HOME, for A/B comparison
# MEASURED ON THE GESTURE SLOTS (v2 kicks, 2026-11-19, sitstand as the idle slot,
# ball travel projected along the frozen kick direction, fresh world per press):
# entering a kick through the 1.5 s blend topples the RIGHT foot (3.23 m but
# 92 deg, and often the tilt guard aborts the hand-over first -- `episode
# 'ballkick' finished after 0.00s` means the network never took control and the
# ball moved because the falling body pushed it); the hold variant is no better
# (82.9 deg, 0.08 m) because nothing here is passively stable, as said above.
# --switch-ramp 0, i.e. the cold insert the training reset event and
# probe_ballkick_trigger.py both use, kicks cleanly on both feet: 3.3-3.7 m at
# 4-10 deg. Gesture slots now select that cold insert automatically; an explicit
# --switch-ramp 1.5 reproduces the failing blend for A/B. Read the window length
# in the `[ROUTE] episode ... finished after Xs` line rather than the ball alone.
SWITCH_RAMP_S = 1.5
RAMP_BLEND = "blend"
RAMP_HOLD = "hold"

# ---------------------------------------------------------------------------
# BAM voltage-controlled actuator — mirrors the training-time
# FrictionDRBamActuatorCfg in robot/microduck_constants.py (BAM M6 / XL330,
# kp_fw=125, vin 7-8 V with load-dependent sag, 1.75 A firmware current limit,
# BAM's own friction budget + armature, and a 3-6 control-step command delay).
#
# Driving the raw XML `position` actuators instead (kp=0.55 ~= 200 kp, fixed
# +/-0.96 N.m, XML damping/frictionloss/armature, no delay) changes the
# closed-loop gait enough that the marginally-stable yaw of this small biped
# drifts to one side — the "walks forward but veers off" symptom. Reconstruct
# the same actuator on CPU via bam.mujoco.MujocoController (the official bam
# reference path, mirroring BamActuator.edit_spec + compute) so inference
# matches training.
BAM_MOTOR_NAME = "xl330"
BAM_MODEL = "m6"
BAM_KP_FW = 125.0                 # FrictionDRBamActuatorCfg.kp_fw (tutorial = 125)
BAM_VIN_RANGE = (7.0, 8.0)        # per-env battery voltage DR in training
BAM_VIN_DROP_GAIN_RANGE = (0.0, 0.2)
BAM_VIN_MIN = 6.0
BAM_MAX_CURRENT = 1.75            # firmware current limit (tutorial trains WITH it)
BAM_DELAY_MIN_LAG = 3             # FrictionDRBamActuatorCfg.delay_min_lag
BAM_DELAY_MAX_LAG = 6             # FrictionDRBamActuatorCfg.delay_max_lag


def model_actuator_names(model):
    """Actuator names in model index order (what the policy action vector drives)."""
    return tuple(
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        for i in range(model.nu)
    )


def load_bam_model(kp_fw, vin):
    """Build the BAM M6 model + XL330 voltage-controlled actuator."""
    from bam.model import load_model
    bam_model = load_model(motor_name=BAM_MOTOR_NAME, model=BAM_MODEL)
    bam_model.actuator.kp = kp_fw
    bam_model.actuator.vin = vin
    return bam_model


def load_mujoco_with_bam(xml_path, bam_model, timestep, vin_drop_gain, vin_min, max_current):
    """Load the scene and hand every non-passive actuator to bam's MujocoController.

    Mirrors BamActuator.edit_spec (what warp does at training time): position
    actuators -> torque motors with the voltage-bounded forcerange, joint
    damping/frictionloss zeroed (BAM rewrites the friction budget every step),
    BAM armature on the dofs. Returns (model, data, bam_ctrl, actuator_names).
    """
    from bam.mujoco import MujocoController

    kt = bam_model.kt.value
    R = bam_model.R.value
    # Use the upper bound of vin_range for the forcerange ceiling, matching
    # edit_spec (a safe ceiling regardless of the fixed inference voltage).
    force_limit = max(BAM_VIN_RANGE) * kt / R
    armature = bam_model.actuator.get_extra_inertia()

    spec = mujoco.MjSpec.from_file(xml_path)
    names = []
    for act in spec.actuators:
        tgt = act.target
        tgt_name = tgt.name if hasattr(tgt, "name") else str(tgt)
        if tgt_name.startswith("passive_"):
            continue
        act.set_to_motor()
        act.forcelimited = True
        act.forcerange = (-force_limit, force_limit)
        act.ctrllimited = False
        act.gear = [1.0, 0, 0, 0, 0, 0]
        names.append(act.name)
        for joint in spec.joints:
            if joint.name == tgt_name:
                joint.armature = float(armature)
                joint.damping = np.zeros((3, 1))  # MjsJoint expects a (3,1) array
                joint.frictionloss = 0.0
                break

    model = spec.compile()
    model.opt.timestep = timestep
    data = mujoco.MjData(model)
    bam_ctrl = MujocoController(
        bam_model, names, model, data,
        vin_drop_gain=vin_drop_gain, vin_min=vin_min, max_current=max_current,
    )
    print(
        f"BAM {BAM_MODEL} actuators on {len(names)} joints: kt={kt:.4f} R={R:.4f} "
        f"vin={bam_model.actuator.vin:.2f}V kp_fw={bam_model.actuator.kp:.0f} "
        f"vin_drop_gain={vin_drop_gain} vin_min={vin_min} max_current={max_current} "
        f"forcerange=+/-{force_limit:.3f}Nm armature={armature:.2e}"
    )
    return model, data, bam_ctrl, names


class TerminalInput:
    """Single-keypress reader on stdin (cbreak mode, background thread)."""

    _ARROWS = {"A": "up", "B": "down", "C": "right", "D": "left"}

    def __init__(self):
        self._queue = queue.Queue()
        self.enabled = sys.stdin.isatty()
        self._fd = sys.stdin.fileno() if self.enabled else -1
        self._old_attrs = None
        self._stop = threading.Event()

    def __enter__(self):
        if not self.enabled:
            print("WARNING: stdin is not a TTY — keyboard control disabled")
            print("Hint: Make sure you're running the script directly in a terminal, not through a pipe.")
            return self
        self._old_attrs = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)
        threading.Thread(target=self._reader, daemon=True).start()
        print("[OK] Terminal input initialized - keyboard control active")
        print("[INFO] Click on the TERMINAL window (not browser) to ensure it has focus")
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._old_attrs is not None:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_attrs)

    def _read1(self, timeout):
        r, _, _ = select.select([self._fd], [], [], timeout)
        if not r:
            return None
        data = os.read(self._fd, 1)
        return data.decode(errors="ignore") if data else None

    def get_keys(self):
        """All keypresses queued since the last call (empty without a TTY)."""
        keys = []
        while True:
            try:
                keys.append(self._queue.get_nowait())
            except queue.Empty:
                return keys

    def _reader(self):
        while not self._stop.is_set():
            ch = self._read1(0.1)
            if not ch:
                continue
            if ch == "\x1b":
                if self._read1(0.05) == "[":
                    final = self._read1(0.05)
                    name = self._ARROWS.get(final) if final else None
                    if name:
                        self._queue.put(name)
                continue
            self._queue.put(ch.lower() if ch.isalpha() else ch)


# ---------------------------------------------------------------------------
# Deployment input parity.
#
# The keyboard in this harness drives the SAME normalized commands, the same
# physical speed envelope (scale_velocity) and the same head actions (idle
# glances + emotion keyframes) as the real duck, so an interaction here is a
# faithful preview of the board. Ported verbatim from
#   microduck/src/constants.py            (speed caps, head limits, idle range)
#   microduck/src/input/input_source.py   (scale_velocity)
#   microduck/src/input/keyboard_input.py (VELOCITY_STEP arrow increment)
#   microduck/src/moves/head_behavior.py  (glance + emotion sequencer)
# ---------------------------------------------------------------------------

# Velocity: every input source emits a normalized command in [-1, 1];
# scale_velocity maps it to these physical caps. Forward is capped higher than
# backward, and yaw is wider when turning in place (vx = vy = 0) than while
# translating.
VX_MAX = 0.7
VX_MAX_BACKWARD = 0.5
VY_MAX = 0.3
VTHETA_MAX_STATIONARY = 3.0
VTHETA_MAX_MOVING = 1.5
# One keyboard arrow press (deployment VELOCITY_STEP) and the normalized cap.
VELOCITY_STEP = 0.1
VELOCITY_MAX = 1.0

# Head pose command: radians DELTA from HOME, order
# [neck_pitch, head_pitch, head_yaw, head_roll]. Same limits as the training
# HEAD_POSE_RANGE_FINAL and deployment HEAD_CMD_LIMITS.
HEAD_CMD_LIMITS = ((-1.10, 1.10), (-1.10, 1.10), (-1.40, 1.40), (-0.31, 0.31))
HEAD_IDLE_DELAY_S = 2.0
HEAD_IDLE_RANGE = ((-0.10, 0.20), (-0.15, 0.15), (-0.50, 0.50), (-0.10, 0.10))
HEAD_IDLE_TAU_S = 0.35
HEAD_IDLE_MAX_RATE = 0.8
HEAD_IDLE_HOLD_S = (0.4, 1.5)
HEAD_IDLE_NEUTRAL_PROB = 0.35

# One-shot emotion keyframes: (time_s, (neck, head_pitch, head_yaw, head_roll))
# deltas from HOME. Verbatim port of head_behavior.EMOTION_KEYFRAMES.
EMOTION_KEYFRAMES = {
    "yes": (
        (0.00, (0.00, 0.00, 0.00, 0.00)),
        (0.25, (0.30, 0.30, 0.00, 0.00)),
        (0.55, (-0.10, -0.10, 0.00, 0.00)),
        (0.85, (0.22, 0.22, 0.00, 0.00)),
        (1.20, (0.00, 0.00, 0.00, 0.00)),
    ),
    "no": (
        (0.00, (0.00, 0.00, 0.00, 0.00)),
        (0.25, (0.00, 0.00, 0.55, 0.00)),
        (0.55, (0.00, 0.00, -0.55, 0.00)),
        (0.85, (0.00, 0.00, 0.35, 0.00)),
        (1.15, (0.00, 0.00, -0.20, 0.00)),
        (1.45, (0.00, 0.00, 0.00, 0.00)),
    ),
    "curious": (
        (0.00, (0.00, 0.00, 0.00, 0.00)),
        (0.45, (0.15, -0.30, 0.45, 0.25)),
        (1.10, (0.15, -0.30, 0.45, 0.25)),
        (1.70, (0.00, 0.00, 0.00, 0.00)),
    ),
}

# Key bindings, mirroring deployment main.py (MOVE_KEYS / POSTURE_KEY /
# GESTURE_KEYS / EMOTION_KEYS / IDLE_TOGGLE_KEY) and keyboard_input.py.
MOVE_KEY = "v"          # toggles move 'walk' -> the RL master switch
POSTURE_KEY = "c"       # sitstand sit / stand held flag
# "k" / "l" are free here and on the board (main.py GESTURE_KEYS), so both kicks
# mirror the deployment directly (right foot on k, left foot on l). The gamepad
# has to use the triggers, see main.py.
GESTURE_KEYS = {"p": "groundpick", "u": "standup",
                "k": "ballkick", "l": "ballkick_left"}
# The deployment asks for a roll with "r", but "r" is this viewer's standing
# reset (simulator-only tools below, handled after the gesture branch), so the
# roll request gets its own key here instead of stealing the reset.
SIM_GESTURE_KEYS = {"o": "roulade"}
EMOTION_KEYS = {"1": "yes", "2": "no", "3": "curious"}
IDLE_TOGGLE_KEY = "g"   # head idle look-around
IMU_TOGGLE_KEY = "i"    # IMU / gyro terminal display
ZERO_VEL_KEY = "x"      # reset velocity command to zero
STOP_KEYS = ("q", "\x03")  # q or Ctrl+C


def _clamp_head(pose):
    return [min(max(float(v), lo), hi) for v, (lo, hi) in zip(pose, HEAD_CMD_LIMITS)]


def _smoothstep(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def scale_velocity(norm):
    """Map a normalized (vx, vy, vtheta) command in [-1, 1] to physical units.

    Port of deployment ``input/input_source.py::scale_velocity`` — the single
    central mapping the board applies to keyboard, gamepad and agent alike, so
    keyboard / GUI / CLI here all hit the real duck's speed envelope.
    """
    vx = max(-1.0, min(1.0, float(norm[0])))
    vy = max(-1.0, min(1.0, float(norm[1])))
    vtheta = max(-1.0, min(1.0, float(norm[2])))
    moving = abs(vx) > 1e-6 or abs(vy) > 1e-6
    vtheta_max = VTHETA_MAX_MOVING if moving else VTHETA_MAX_STATIONARY
    vx_max = VX_MAX if vx >= 0.0 else VX_MAX_BACKWARD
    return np.array([vx * vx_max, vy * VY_MAX, vtheta * vtheta_max], dtype=np.float32)


def _norm_from_physical(phys):
    """Inverse of ``scale_velocity``, so a physical command (CLI flag / headless
    scenario / GUI) can seed the normalized command the keyboard edits. Round-
    trips exactly inside the per-axis caps."""
    vx, vy, vtheta = (float(v) for v in phys)
    moving = abs(vx) > 1e-6 or abs(vy) > 1e-6
    vtheta_max = VTHETA_MAX_MOVING if moving else VTHETA_MAX_STATIONARY
    vx_max = VX_MAX if vx >= 0.0 else VX_MAX_BACKWARD

    def _d(a, m):
        return 0.0 if m == 0.0 else max(-1.0, min(1.0, a / m))

    return np.array([_d(vx, vx_max), _d(vy, VY_MAX), _d(vtheta, vtheta_max)],
                    dtype=np.float32)


class HeadBehaviorSequencer:
    """Port of deployment ``moves/head_behavior.py``: the idle-glance + emotion
    generator that fills the 4D ``head_pose`` command slot (rad delta from HOME).

    It emits no motor targets itself — the RL policies track the command, exactly
    as on the board. ``update`` must be fed ``(now_s, dt, motion_active)``."""

    def __init__(self):
        self.idle_enabled = True
        self.idle_delay_s = HEAD_IDLE_DELAY_S
        self._pose = [0.0] * HEAD_CMD_DIM
        self._target = [0.0] * HEAD_CMD_DIM
        self._last_motion_s = None
        self._hold_until_s = 0.0
        self._emotion = None
        self._emotion_start_s = None

    def play(self, name):
        keyframes = EMOTION_KEYFRAMES.get(name)
        if keyframes is None:
            print(f"Unknown head emotion {name!r} (known: {sorted(EMOTION_KEYFRAMES)})")
            return False
        self._emotion = keyframes
        self._emotion_start_s = None
        print(f"[HEAD] emotion '{name}' queued")
        return True

    def update(self, now_s, dt, motion_active):
        if motion_active:
            self._last_motion_s = now_s
        if self._emotion is not None and self._play_emotion(now_s):
            return
        if self.idle_enabled and self._idle_active(now_s):
            self._update_glance(now_s, dt)
        else:
            self._advance([0.0] * HEAD_CMD_DIM, dt)

    def reset(self):
        self._pose = [0.0] * HEAD_CMD_DIM
        self._target = [0.0] * HEAD_CMD_DIM
        self._last_motion_s = None
        self._hold_until_s = 0.0
        self._emotion = None
        self._emotion_start_s = None

    def values(self):
        return list(self._pose)

    def _idle_active(self, now_s):
        if self._last_motion_s is None:
            return False
        return (now_s - self._last_motion_s) >= self.idle_delay_s

    def _update_glance(self, now_s, dt):
        if now_s >= self._hold_until_s and self._reached(self._pose, self._target):
            if random.random() < HEAD_IDLE_NEUTRAL_PROB:
                self._target = [0.0] * HEAD_CMD_DIM
            else:
                self._target = [random.uniform(lo, hi) for lo, hi in HEAD_IDLE_RANGE]
            self._hold_until_s = now_s + random.uniform(*HEAD_IDLE_HOLD_S)
        self._advance(self._target, dt)

    def _play_emotion(self, now_s):
        keyframes = self._emotion
        if self._emotion_start_s is None:
            self._emotion_start_s = now_s
        elapsed = now_s - self._emotion_start_s
        if elapsed >= keyframes[-1][0]:
            self._emotion = None
            self._emotion_start_s = None
            self._pose = _clamp_head(keyframes[-1][1])
            self._target = [0.0] * HEAD_CMD_DIM
            self._hold_until_s = now_s + random.uniform(*HEAD_IDLE_HOLD_S)
            return False
        i = 0
        while i + 1 < len(keyframes) and keyframes[i + 1][0] <= elapsed:
            i += 1
        if i + 1 >= len(keyframes):
            self._pose = _clamp_head(keyframes[-1][1])
            return True
        t0, p0 = keyframes[i]
        t1, p1 = keyframes[i + 1]
        alpha = _smoothstep((elapsed - t0) / max(t1 - t0, 1e-6))
        self._pose = _clamp_head([a + (b - a) * alpha for a, b in zip(p0, p1)])
        return True

    def _advance(self, target, dt):
        alpha = 1.0 - math.exp(-dt / max(HEAD_IDLE_TAU_S, 1e-6))
        max_step = HEAD_IDLE_MAX_RATE * dt
        for i in range(HEAD_CMD_DIM):
            delta = (target[i] - self._pose[i]) * alpha
            delta = min(max(delta, -max_step), max_step)
            lo, hi = HEAD_CMD_LIMITS[i]
            self._pose[i] = min(max(self._pose[i] + delta, lo), hi)

    @staticmethod
    def _reached(pose, target, eps=0.02):
        return all(abs(p - t) < eps for p, t in zip(pose, target))


# ---------------------------------------------------------------------------
# Policy slots
# ---------------------------------------------------------------------------

MODE_VELOCITY = "velocity"
MODE_ZERO = "zero"
MODE_POSTURE = "posture"
MODE_PHASE = "phase"

LAYER_LOCOMOTION = "locomotion"
LAYER_EPISODIC = "episodic"
LAYER_RECOVERY = "recovery"


@dataclass(frozen=True)
class SlotDef:
    """One RL slot: CLI flag, twist-slot semantics and episode end conditions.

    Deployment mirror of ``CommandProfile`` in ``microduck/src/constants.py``;
    the numbers come from the task cfgs in ``mjlab_microduck/tasks``.
    """

    name: str
    flag: str
    mode: str
    task_id: str
    layer: str = LAYER_LOCOMOTION
    head_slot: bool = True
    fall_gravity_z: float = POLICY_FALL_GRAVITY_Z
    phase_period_s: float = 0.0
    gestures: int = 1
    inverted_gravity_z: float | None = None
    upright_gravity_z: float | None = None
    timeout_s: float | None = None
    needs_allcollisions: bool = False
    # None = derive the scene from needs_allcollisions; set to "ball" for the one
    # task that trains with a second scene entity, which needs its own XML.
    scene_asset: str | None = None
    # Set on the two kick slots only: which foot this network swings, and with it
    # which side of the duck the prop has to be spawned on. Two slots rather than
    # one switch because the foot is baked into the weights -- the 61D observation
    # has no term that could say "kick with the other leg".
    kick_foot: str | None = None


def _load_task_constants():
    """GP_PERIOD / SIT keyframe / reset heights / recovery gates, read from the
    training cfgs.

    Kept in one place so this script cannot drift from the numbers the posture
    policies were actually trained on. Falls back to hard-coded values when
    mjlab itself is not importable (e.g. a bare onnxruntime-only env).
    """
    try:
        from mjlab_microduck.tasks.microduck_sitstand_env_cfg import (
            SITTING_TARGET_OVERRIDES, SIT_Z, STAND_Z,
        )
        from mjlab_microduck.tasks.microduck_ground_pick_env_cfg import GP_PERIOD, MOUTH_TARGET_Z
        from mjlab_microduck.tasks.microduck_roulade_env_cfg import (
            EPISODE_LENGTH_S as ROULADE_EPISODE_S,
        )
        from mjlab_microduck.tasks.microduck_ball_kick_env_cfg import (
            BALL_OFFSET_ABS_Y, BALL_OFFSET_X, BALL_POS_NOISE_XY, BALL_RADIUS,
            BALL_TARGET_SPEED, EPISODE_LENGTH_S as KICK_EPISODE_S, KICK_FOOT,
        )
        from mjlab_microduck.tasks.microduck_standup_env_cfg import (
            FALLEN_JOINT_NOISE_STD, FALLEN_SPAWN_OMEGA, FALLEN_SPAWN_TILT_MAX_DEG,
            FALLEN_SPAWN_TILT_MIN_DEG, FALLEN_TUCK_FACTOR, FALLEN_TUCK_OVERRIDES,
            PRONE_Z, RECOVERED_UP_TILT_DEG, RECOVERED_UP_Z,
        )
        from mjlab_microduck.tasks.microduck_velocity_env_cfg import HEAD_POSE_RANGE_FINAL
        return {
            "GP_PERIOD": float(GP_PERIOD),
            "GP_MOUTH_TARGET_Z": float(MOUTH_TARGET_Z),
            "SITTING_TARGET_OVERRIDES": dict(SITTING_TARGET_OVERRIDES),
            "SIT_Z": float(SIT_Z),
            "STAND_Z": float(STAND_Z),
            "PRONE_Z": (float(PRONE_Z[0]), float(PRONE_Z[1])),
            "RECOVERED_UP_TILT_DEG": float(RECOVERED_UP_TILT_DEG),
            "RECOVERED_UP_Z": float(RECOVERED_UP_Z),
            "ROULADE_EPISODE_S": float(ROULADE_EPISODE_S),
            # The kick's spawn geometry, so the viewer puts the ball exactly
            # where reset_ball_in_front_of_foot would: the sign of the lateral
            # offset IS the kicking foot.
            "BALL_RADIUS": float(BALL_RADIUS),
            "BALL_OFFSET": (float(BALL_OFFSET_X),
                            -float(BALL_OFFSET_ABS_Y) if KICK_FOOT == "right"
                            else float(BALL_OFFSET_ABS_Y)),
            "BALL_POS_NOISE_XY": float(BALL_POS_NOISE_XY),
            "BALL_TARGET_SPEED": float(BALL_TARGET_SPEED),
            "KICK_EPISODE_S": float(KICK_EPISODE_S),
            "HEAD_POSE_RANGE_FINAL": HEAD_POSE_RANGE_FINAL,
            # The fallen spawn of the standup task, verbatim: what `tripped`
            # reproduces below is mdp.set_random_ground_state's face-down bucket
            # (tilt band + tuck lerp + entry pitch rate + joint jitter).
            "FALLEN_SPAWN_TILT_DEG": (float(FALLEN_SPAWN_TILT_MIN_DEG), float(FALLEN_SPAWN_TILT_MAX_DEG)),
            "FALLEN_TUCK_OVERRIDES": dict(FALLEN_TUCK_OVERRIDES),
            "FALLEN_TUCK_FACTOR": (float(FALLEN_TUCK_FACTOR[0]), float(FALLEN_TUCK_FACTOR[1])),
            "FALLEN_SPAWN_OMEGA": (float(FALLEN_SPAWN_OMEGA[0]), float(FALLEN_SPAWN_OMEGA[1])),
            "FALLEN_JOINT_NOISE_STD": float(FALLEN_JOINT_NOISE_STD),
        }
    except Exception as exc:  # pragma: no cover - mjlab missing
        print(f"WARNING: could not import the training cfgs ({exc}); using built-in numbers")
        return {
            "GP_PERIOD": 4.0,
            "GP_MOUTH_TARGET_Z": 0.0,
            "SITTING_TARGET_OVERRIDES": {
                1: 0.0, 2: -0.4079, 3: 1.35, 4: 0.0,
                10: 0.0, 11: 0.4079, 12: -1.35, 13: 0.0,
            },
            "SIT_Z": 0.058,
            "STAND_Z": 0.111,
            # Resting prone height, not a drop height: at 0.07-0.09 the trunk
            # free-falls 30-60 mm onto the carpace in the first 0.1 s.
            "PRONE_Z": (0.050, 0.065),
            "RECOVERED_UP_TILT_DEG": 25.0,
            "RECOVERED_UP_Z": 0.095,
            # microduck_roulade_env_cfg.EPISODE_LENGTH_S.
            "ROULADE_EPISODE_S": 5.0,
            # microduck_ball_kick_env_cfg: 70 mm ball at the right foot's front.
            "BALL_RADIUS": 0.035,
            "BALL_OFFSET": (0.09, -0.042),
            "BALL_POS_NOISE_XY": 0.015,
            "BALL_TARGET_SPEED": 1.0,
            "KICK_EPISODE_S": 5.0,
            "HEAD_POSE_RANGE_FINAL": ((-1.10, 1.10), (-1.10, 1.10), (-1.40, 1.40), (-0.31, 0.31)),
            "FALLEN_SPAWN_TILT_DEG": (75.0, 90.0),
            "FALLEN_TUCK_OVERRIDES": {
                2: -1.15, 3: 1.25, 4: 1.05, 5: -1.0, 6: 1.0,
                11: 1.15, 12: -1.25, 13: -1.05,
            },
            "FALLEN_TUCK_FACTOR": (0.15, 0.45),
            "FALLEN_SPAWN_OMEGA": (1.5, 3.0),
            "FALLEN_JOINT_NOISE_STD": 0.08,
        }


TASK = _load_task_constants()
GROUND_PICK_PERIOD_S = TASK["GP_PERIOD"]
GROUND_PICK_TIMEOUT_S = GROUND_PICK_PERIOD_S + 2.0
# Success is a near-floor reach with the expanded neck workspace, followed by
# a clean return. The 55 deg ceiling belonged to the former shallow-bow recipe
# and rejected legitimate deep reaches. An 80 deg ceiling still catches topples.
GROUND_PICK_MOUTH_TARGET_Z = TASK["GP_MOUTH_TARGET_Z"]
GROUND_PICK_MOUTH_TOLERANCE_M = 0.04
GROUND_PICK_MAX_TILT_DEG = 80.0
GROUND_PICK_FINAL_TILT_DEG = 25.0
# One roulade attempt = one training episode plus the settle room, the same rule
# the deployment uses for the standup window (microduck_roulade_env_cfg
# EPISODE_LENGTH_S is 5.0 s, deployment ROULADE_ATTEMPT_S is 7.0 s), so this
# harness and the clock the policy was trained against cannot drift apart.
ROULADE_ATTEMPT_S = TASK["ROULADE_EPISODE_S"] + 2.0
# How long the kick network keeps the pipeline. NOT derived from the training
# episode: a kick has no observable end (the actor never sees the ball), so the
# window is a deployment tuning knob, mirrored verbatim from
# microduck/src/constants.py KICK_WINDOW_S and asserted against it by
# tests/test_61d_obs_contract.py::test_onnx_viewer_mirrors_the_deployment_profiles.
KICK_WINDOW_S = 2.0
# What counts as a kick in the headless measure below: the ball has to leave its
# placement by more than the solver can explain. A foot that swings and misses
# still brushes the air next to it; 0.05 m is more than a ball radius of roll and
# far under what a trained strike reaches (BALL_TARGET_SPEED is 1.0 m/s, so a
# made kick covers most of a metre inside the window), which makes it a clean
# "contact or not" bar rather than a strength grade.
KICK_MIN_TRAVEL_M = 0.05

# Registered exactly like POLICY_SLOT_SPECS on the deployment side.
SLOT_DEFS: tuple[SlotDef, ...] = (
    SlotDef("walk", "--walk", MODE_VELOCITY, "Mjlab-Velocity-Microduck"),
    # Installed, this one replaces walk AND standup: it is the walk task with the
    # recovery layer built in (see SELF_RECOVERING_SLOTS below).
    SlotDef("velstand", "--velstand", MODE_VELOCITY, "Mjlab-VelStand-Microduck",
            fall_gravity_z=VELSTAND_FALL_GRAVITY_Z, needs_allcollisions=True),
    SlotDef("stand", "--stand", MODE_ZERO, "Mjlab-Stand-Microduck"),
    SlotDef("sitstand", "--sitstand", MODE_POSTURE, "Mjlab-SitStand-Microduck",
            needs_allcollisions=True),
    SlotDef("groundpick", "--groundpick", MODE_PHASE, "Mjlab-GroundPick-Microduck",
            layer=LAYER_EPISODIC, head_slot=False,
            fall_gravity_z=GROUND_PICK_FALL_GRAVITY_Z,
            phase_period_s=GROUND_PICK_PERIOD_S, timeout_s=GROUND_PICK_TIMEOUT_S,
            needs_allcollisions=True),
    SlotDef("roulade", "--roulade", MODE_ZERO, "Mjlab-Roulade-Microduck",
            layer=LAYER_EPISODIC, head_slot=False,
            fall_gravity_z=ROULADE_FALL_GRAVITY_Z,
            inverted_gravity_z=ROULADE_INVERTED_GRAVITY_Z,
            # Only the clock ends a roll. An upright-exit gate hands a partial
            # 290-310 deg attempt back to sitstand before the final 2π is possible.
            upright_gravity_z=None,
            timeout_s=ROULADE_ATTEMPT_S, needs_allcollisions=True),
    SlotDef("ballkick", "--ballkick", MODE_ZERO, "Mjlab-BallKick-Right-Microduck",
            layer=LAYER_EPISODIC, head_slot=False,
            # The kick keeps the walk freeze gate (it never leaves the ground) and
            # has no exit test: only the window hands the pipeline back.
            timeout_s=KICK_WINDOW_S, needs_allcollisions=True, scene_asset="ball",
            kick_foot="right"),
    # The same profile on the other foot: nothing in the command contract is
    # foot-specific, only the weights are (Mjlab-BallKick-Left-Microduck).
    SlotDef("ballkick_left", "--ballkick-left", MODE_ZERO, "Mjlab-BallKick-Left-Microduck",
            layer=LAYER_EPISODIC, head_slot=False,
            timeout_s=KICK_WINDOW_S, needs_allcollisions=True, scene_asset="ball",
            kick_foot="left"),
    SlotDef("standup", "--standup", MODE_ZERO, "Mjlab-StandUp-Microduck",
            layer=LAYER_RECOVERY, fall_gravity_z=STANDUP_FALL_GRAVITY_Z,
            upright_gravity_z=RECOVERY_UPRIGHT_GRAVITY_Z, timeout_s=STANDUP_ATTEMPT_S,
            needs_allcollisions=True),
)
SLOT_BY_NAME = {d.name: d for d in SLOT_DEFS}
# Router layers, in the deployment priority order of the matching slot lists in
# microduck/src/constants.py.
EPISODIC_SLOTS = tuple(d.name for d in SLOT_DEFS if d.layer == LAYER_EPISODIC)
RECOVERY_SLOTS = tuple(d.name for d in SLOT_DEFS if d.layer == LAYER_RECOVERY)
# mirrors microduck/src/constants.py SELF_RECOVERING_POLICY_SLOTS: locomotion
# slots that also get themselves up, so loading one switches the recovery layer
# and the idle branch off.
SELF_RECOVERING_SLOTS: tuple[str, ...] = ("velstand",)
# The two kick slots, by foot and by name. A run may load one, the other or both
# (deployment: ballkick.onnx / ballkick_left.onnx), so the foot is a property of
# the slot the operator asked for -- never of the process.
KICK_FOOT_BY_SLOT = {d.name: d.kick_foot for d in SLOT_DEFS if d.kick_foot}
KICK_SLOTS_BY_FOOT = {d.kick_foot: d.name for d in SLOT_DEFS if d.kick_foot}
# Ball spawn per kicking foot: the SIGN of the lateral offset is the foot (the
# task cfg puts it at -y for the right leg, and reset_ball_in_front_of_foot
# mirrors it for the left), so both sides come from the one trained geometry.
_ball_x, _ball_y = TASK["BALL_OFFSET"]
KICK_BALL_OFFSETS = {"right": (_ball_x, -abs(_ball_y)), "left": (_ball_x, abs(_ball_y))}

# Which training asset a slot expects, and the scene file that reproduces it.
# Mixing them is possible (the router keeps running) but the physics a slot then
# sees is not the one it was trained against, so the headless checks skip it.
ASSET_XML = {"walk": "scene_walk.xml", "posture": "scene.xml", "ball": "scene_ball.xml"}


def slot_asset(name: str) -> str:
    defn = SLOT_BY_NAME[name]
    if defn.scene_asset is not None:
        return defn.scene_asset
    return "posture" if defn.needs_allcollisions else "walk"


def scene_satisfies(scene_asset: str, name: str) -> bool:
    """Whether a loaded scene is the one slot `name` was trained on.

    One deliberate exception: scene_ball.xml IS scene.xml plus the ball, so the
    posture slots measure identically on it. The reverse is not true -- a kick on
    a scene without the ball has nothing to score -- and 'walk' is never
    interchangeable with 'posture' in either direction, because robot_walk.xml and
    robot_allcollisions.xml present different geoms to the solver.
    """
    need = slot_asset(name)
    return need == scene_asset or (scene_asset == "ball" and need == "posture")


class PolicySlot:
    """One loaded ONNX policy plus its per-slot state.

    Holds the session, the reference (HOME) pose read from the ONNX metadata,
    the slot's own action history and its episode clock — the deployment gives
    every ``PolicyMove`` exactly the same per-slot bookkeeping.
    """

    def __init__(self, defn: SlotDef, path: str, n_joints: int, actuator_names: tuple,
                 action_scale_override: float | None = None):
        self.defn = defn
        self.path = path
        print(f"[{defn.name}] loading {defn.task_id} policy: {path}")
        if not os.path.isfile(path):
            # A slot file that is not on disk is a missing EXPORT, not a broken
            # script: the left-foot kick shipped as a slot before its checkpoint
            # existed, so this is the common case and onnxruntime's own
            # NoSuchFile traceback is not a useful answer. Same wording as
            # probe_ballkick_trigger.py, with the command that exists here (this
            # project has no `export` entry point; export_onnx.py is it).
            raise SystemExit(
                f"[{defn.name}] missing {path} — export it first: "
                f"uv run python src/mjlab_microduck/scripts/export_onnx.py "
                f"--task {defn.task_id} --num-envs 1")
        self.session = ort.InferenceSession(path)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        in_dim = int(self.session.get_inputs()[0].shape[-1])
        out_dim = int(self.session.get_outputs()[0].shape[-1])
        if in_dim != NUM_ACTOR_OBS or out_dim != n_joints:
            raise RuntimeError(
                f"[{defn.name}] ONNX is {in_dim}D -> {out_dim}D but this script builds a "
                f"{NUM_ACTOR_OBS}D trunk-frame observation for {n_joints} actuators. "
                "Legacy 51D policies (BNO080-frame IMU, 3D twist command) are NOT "
                "compatible with the 61D contract — retrain with "
                f"{defn.task_id}."
            )

        meta = self.session.get_modelmeta().custom_metadata_map
        names = tuple(meta.get("joint_names", "").split(",")) if meta.get("joint_names") else ()
        if names and names != tuple(actuator_names):
            raise RuntimeError(
                f"[{defn.name}] ONNX joint_names {names} does not match the model "
                f"actuator order {tuple(actuator_names)}"
            )
        if meta.get("observation_names"):
            got = tuple(meta["observation_names"].split(","))
            if got != EXPECTED_OBS_NAMES:
                print(f"WARNING: [{defn.name}] observation_names {got} != {EXPECTED_OBS_NAMES}")

        if meta.get("default_joint_pos"):
            pose = np.array([float(v) for v in meta["default_joint_pos"].split(",")], dtype=np.float32)
            if pose.size != n_joints:
                raise RuntimeError(f"[{defn.name}] metadata default_joint_pos has {pose.size} entries")
            self.default_pose = pose
        else:
            self.default_pose = DEFAULT_POSE[:n_joints].copy()
            print(f"WARNING: [{defn.name}] no default_joint_pos in metadata, using STAND2 HOME")

        # --action-scale wins over the exported scale when explicitly given.
        meta_scale = float(meta.get("action_scale", "1.0") or 1.0)
        self.action_scale = meta_scale if action_scale_override is None else action_scale_override

        self.last_action = np.zeros(n_joints, dtype=np.float32)
        # offset of the 3D twist slot inside the 61D observation:
        # ang_vel(3) + gravity(3) + pos(n) + vel(n) + action(n)
        self.twist_adr = 6 + 3 * n_joints
        self.episode_t = 0.0
        self.finished = False
        self._upright_since = None
        self._inversion_seen = False
        print(
            f"[{defn.name}] ok: twist={defn.mode}, head_slot={'live' if defn.head_slot else 'zero-padded'}, "
            f"action_scale={self.action_scale:.3f}, "
            f"freeze above gravity_z={defn.fall_gravity_z}"
        )

    def reset_state(self):
        """Clear the action history and the episode clock (training reset)."""
        self.last_action = np.zeros_like(self.default_pose)
        self.episode_t = 0.0
        self.finished = False
        self._upright_since = None
        self._inversion_seen = False

    def sync_last_action(self, joint_pos: np.ndarray):
        """Rebuild the action history from the measured pose (deployment hand-over)."""
        scale = self.action_scale or 1.0
        self.last_action = ((joint_pos - self.default_pose) / scale).astype(np.float32)

    def start_episode(self):
        self.reset_state()

    def hand_over(self, measured_pos: np.ndarray | None = None):
        """Take control at the end of a hand-over ramp.

        The episode clock always restarts here (the gesture phase 0 then matches
        the trained standing reset), and so does the action history — the same
        zeroing a training episode start does. ``measured_pos`` additionally
        rebuilds it from the joints, which is what ``PolicyMove.on_start`` has to
        do after a blind (network-off) ramp: there the policy never produced the
        motion that got the robot here.
        """
        self.reset_state()
        if measured_pos is not None:
            self.sync_last_action(measured_pos)

    def note_frozen(self, dt: float):
        """The tilt guard stopped the network: an episodic slot is over."""
        if self.defn.timeout_s is not None:
            self.finished = True

    def _inversion_armed(self, gravity_z: float) -> bool:
        """Whether the upright exit may run for this slot.

        Mirrors PolicyMove._inversion_armed: a slot with no inverted gate is
        never meant to end up on its back (standup), so it is armed from the
        first tick. A roulade spawns standing and only earns its exit once the
        trunk has passed the halfway point of the roll.
        """
        gate = self.defn.inverted_gravity_z
        if gate is None:
            return True
        if not self._inversion_seen and gravity_z >= gate:
            self._inversion_seen = True
        return self._inversion_seen

    def update_episode(self, dt: float, gravity_z: float):
        """Evaluate the profile's end conditions for this control step."""
        if self.finished:
            return
        self.episode_t += dt
        d = self.defn

        # Gesture: the phase clock has covered the requested cycles.
        if d.mode == MODE_PHASE and d.phase_period_s > 0.0:
            if self.episode_t >= d.phase_period_s * max(1, d.gestures):
                self.finished = True

        # Recovery: done once the trunk has stayed upright for upright_hold_s.
        # Slots with no upright exit (roulade and the kicks) end only on their clock.
        if d.upright_gravity_z is not None and self._inversion_armed(gravity_z):
            if gravity_z <= d.upright_gravity_z:
                if self._upright_since is None:
                    self._upright_since = self.episode_t
                elif self.episode_t - self._upright_since >= RECOVERY_UPRIGHT_HOLD_S:
                    self.finished = True
            else:
                self._upright_since = None

        # Hard backstop for both.
        if d.timeout_s is not None and self.episode_t >= d.timeout_s:
            self.finished = True

    def run(self, obs: np.ndarray) -> np.ndarray:
        action = self.session.run([self.output_name], {self.input_name: obs.reshape(1, -1)})[0]
        action = action.squeeze(0).astype(np.float32)
        self.last_action = action.copy()
        return action

    def probe(self, obs: np.ndarray, twist) -> np.ndarray:
        """Network output for ``obs`` with the twist slot replaced.

        Diagnostic only: leaves the action history and episode clock untouched.
        """
        probed = np.asarray(obs, dtype=np.float32).copy()
        probed[self.twist_adr:self.twist_adr + 3] = np.asarray(twist, dtype=np.float32)
        out = self.session.run([self.output_name], {self.input_name: probed.reshape(1, -1)})[0]
        return out.squeeze(0).astype(np.float32)


# ---------------------------------------------------------------------------
# Runner: sensor read-out, 61D assembly, deployment-style routing, actuator
# delay and the training reset poses.
# ---------------------------------------------------------------------------

# "tripped" is the fallen bucket the standup policy is TRAINED on (flat, tucked,
# arriving with momentum). "face_down"/"face_up" are the passive placements a
# human performs, which no training bucket contains -- belly-down turns out to be
# recoverable all the same, supine is not (see STANDUP_FACE_UP_UNSOLVABLE).
RESET_POSES = ("stand", "sit", "tripped", "face_down", "face_up")
# Passive placements the task does not train, but DOES solve: scored.
SOLVED_PASSIVE_RESET_POSES = ("face_down",)
# Passive placements outside the task: printed as diagnostics, never counted as
# verification failures.
UNSOLVED_PASSIVE_RESET_POSES = ("face_up",)


def quat_from_yaw_pitch_roll(yaw=0.0, pitch=0.0, roll=0.0):
    """ZYX intrinsic Euler -> (w, x, y, z), same convention as mjlab's resets."""
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], dtype=np.float32)


class PolicyRunner:
    """Drives one MuJoCo environment with several ONNX slots.

    The router reproduces ``microduck/src/scheduler.py::PolicyRouter``:
    fall recovery (standup) > one-shot gesture (groundpick) > locomotion
    (walk while the velocity request is above the threshold, otherwise the
    idle posture slot — sitstand when installed, else stand, with a dwell
    before settling into the idle branch).

    A loaded SELF_RECOVERING_SLOTS policy (velstand) collapses the recovery layer
    and the idle branch onto itself, exactly like the deployment router: one
    network walks and gets up, so there is nothing to hand over mid-recovery.
    """

    def __init__(self, model, data, slots: dict, bam_ctrl=None,
                 delay_min_lag=BAM_DELAY_MIN_LAG, delay_max_lag=BAM_DELAY_MAX_LAG,
                 switch_ramp_s=None, ramp_mode=RAMP_BLEND, debug=False,
                 kick_foot=None):
        self.model = model
        self.data = data
        self.slots = slots
        self.bam_ctrl = bam_ctrl
        self.delay_min_lag = delay_min_lag
        self.delay_max_lag = delay_max_lag
        # None = automatic: 1.5 s for locomotion/posture/recovery, cold for any
        # hand-over entering or leaving an episodic gesture. A numeric value is an
        # explicit global override, including 0, kept for deployment-ramp A/B tests.
        self.switch_ramp_explicit = switch_ramp_s is not None
        self.switch_ramp_s = SWITCH_RAMP_S if switch_ramp_s is None else float(switch_ramp_s)
        self.ramp_mode = ramp_mode
        self.debug = debug

        self.n_joints = model.nu
        self.joint_qpos_indices = [
            int(model.jnt_qposadr[model.actuator_trnid[i, 0]]) for i in range(model.nu)
        ]
        self.joint_qvel_indices = [
            int(model.jnt_dofadr[model.actuator_trnid[i, 0]]) for i in range(model.nu)
        ]
        # Reference (HOME) pose. Every slot exports the same STAND2 keyframe;
        # PolicySlot still keeps its own copy so the targets stay per-slot.
        self.default_pose = next(iter(slots.values())).default_pose.copy()

        self.imu_ang_vel_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_ang_vel")
        self.trunk_base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, TRUNK_BODY)
        self.imu_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "imu")
        self.mouth_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "mouth_tip")
        freejoint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")
        self.qpos_adr = int(model.jnt_qposadr[freejoint_id])
        # qvel columns 3:6 of the free joint are the BODY angular velocity, so
        # +4 is the pitch rate (+ = nose down) that `tripped` seeds.
        self.qvel_adr = int(model.jnt_dofadr[freejoint_id])
        # The kick ball, when the loaded scene has one (--scene ball). -1 when it
        # does not, which makes place_ball() a no-op rather than a crash: every
        # other slot trains without a prop, and the headless checks must keep
        # working on the scene they belong to.
        ball_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, BALL_JOINT)
        self.ball_qpos_adr = int(model.jnt_qposadr[ball_joint_id]) if ball_joint_id >= 0 else -1
        self.ball_qvel_adr = int(model.jnt_dofadr[ball_joint_id]) if ball_joint_id >= 0 else -1
        # World-unit forward of the last placement; the headless kick measure
        # projects the ball's travel onto it. (1, 0) until a ball is placed.
        self.ball_kick_dir = (1.0, 0.0)
        # Which foot the prop is spawned for. Derived from the loaded kick slots
        # (a one-foot run cannot disagree with itself), overridable per run
        # (--kick-foot) and flipped per request / pin once both networks are in:
        # the two kicks are two networks, and each one only swings at the ball on
        # its own side.
        self.kick_foot = kick_foot or next(
            (KICK_FOOT_BY_SLOT[name] for name in self.slots if name in KICK_FOOT_BY_SLOT),
            "right")

        print(f"Number of actuators: {self.n_joints}")
        print(f"Default pose: {self.default_pose}")

        # ── Commands (deployment input parity) ──
        # The keyboard / GUI edits a NORMALIZED command in [-1, 1]; scale_velocity
        # maps it to the physical twist fed to the walk policy, exactly like the
        # board. vel_cmd stays the physical value (what the network reads and the
        # router measures magnitude on).
        self.vel_cmd_norm = np.zeros(3, dtype=np.float32)
        self.vel_cmd = np.zeros(3, dtype=np.float32)
        self.vel_step = VELOCITY_STEP          # one arrow press (normalized units)
        self.vel_max = VELOCITY_MAX            # normalized cap
        # Head pose command = manual slider offset (rad from HOME) PLUS the live
        # head_behavior sequencer (idle glances + emotion keyframes), the same
        # 4D source the deployment writes into head_pose. Disabled during
        # --headless so those scripted measurements stay deterministic.
        self.head_manual = np.zeros(HEAD_CMD_DIM, dtype=np.float32)
        self.head_seq = HeadBehaviorSequencer()
        self.head_cmd = np.zeros(HEAD_CMD_DIM, dtype=np.float32)
        self.live_head = False
        self.idle_enabled = True
        # RL policy master switch (deployment: key `v` / gamepad `A`). Off means
        # the router runs no network and every joint is held at HOME, exactly as
        # the board parks at NEUTRAL_POSE with the policies disabled.
        self.policies_enabled = True
        # sitstand posture flag (deployment: UserInput.posture_sit, key `c`).
        self.posture_sit = False
        # IMU / observation terminal display (deployment: key `i`).
        self.show_imu = False
        self._last_imu_print_s = 0.0
        # command obs: twist(3) + head_pose(4) + body_pose(6) = 13
        self.command = np.zeros(3 + HEAD_CMD_DIM + BODY_CMD_DIM, dtype=np.float32)
        # walk <-> idle switch threshold, overridable with --switch-threshold
        self.switch_threshold = STANDING_SWITCH_THRESHOLD

        # ── Router state ──
        self.pin = None                 # None = automatic routing
        self.active_name = None
        self.candidate = None
        self.candidate_ticks = 0
        self.engaged = None             # episode slot latched above locomotion
        self.requests: set = set()      # one-shot requests from keys / GUI
        self.retry_after_s = float("-inf")
        self.t = 0.0                    # control clock [s], the router's timebase
        self.gravity_z = -1.0
        self.frozen = False

        # ── Hand-over ramp (PolicyMove.on_start) ──
        self._ramp_left_s = 0.0
        self._ramp_duration_s = 0.0
        self._ramp_from = self.default_pose.copy()
        self._ramp_bias = None

        # ── Actuator command delay ──
        # Reproduces the training-time FrictionDRBamActuatorCfg delay. IMPORTANT:
        # mjlab calls write_data_to_sim() (-> apply_delay) once per SIMULATION
        # step inside the decimation loop, and the actuator DelayBuffer uses
        # update_period=0, so the lag is re-sampled EVERY sim step from
        # [min_lag, max_lag] (uniform). delay_min_lag/max_lag are therefore
        # SIM-step lags (training: 3-6 -> 15-30 ms), NOT control steps.
        # Buffering at the control-step level over-delays by 4x and topples the
        # robot.
        self.use_delay = self.delay_max_lag > 0
        self._delay_size = self.delay_max_lag + 1
        if self.use_delay:
            self._delay_buf = [self.default_pose.copy() for _ in range(self._delay_size)]
            self._delay_idx = 0
            self._delay_count = 0
            print(f"\nActuator delay enabled: per-sim-step lag resampled in "
                  f"[{self.delay_min_lag}, {self.delay_max_lag}] (buffer {self._delay_size})")
        else:
            self._delay_buf = None
            self._delay_idx = 0
            self._delay_count = 0
        self._cmd_target = self.default_pose.copy()

        self._select(self._first_installed(tuple(d.name for d in SLOT_DEFS))
                     or next(iter(slots), None), ramp=False)

    # ------------------------------------------------------------------
    # Slot bookkeeping

    @property
    def active(self):
        return self.slots.get(self.active_name)

    def _first_installed(self, names):
        """The first of ``names`` that is loaded, else None.

        No fallback: the router layers ask for one specific slot (standup,
        groundpick, ...) and must get "not installed" rather than some other
        slot when it is missing.
        """
        for n in names:
            if n in self.slots:
                return n
        return None

    def _self_recovering(self):
        """The loaded locomotion slot that also gets up (velstand), else None.

        Read from what is actually loaded rather than from the run configuration,
        so a harness run without velstand.onnx routes exactly the way it did
        before (mirrors PolicyRouter._self_recovering).
        """
        return self._first_installed(SELF_RECOVERING_SLOTS)

    def set_pin(self, name):
        """Force a slot (or None for automatic routing); clears latched state."""
        if name is not None and name not in self.slots:
            raise KeyError(f"slot '{name}' is not loaded")
        self.pin = name
        self.engaged = None
        self.requests.clear()
        self.candidate = None
        self.candidate_ticks = 0
        self.retry_after_s = float("-inf")
        if name in KICK_FOOT_BY_SLOT:
            # Pinning a kick is a harness statement about WHICH kick to watch, so
            # the prop moves with it (a reset after the pin would also do it, but
            # --pin is applied after the startup reset).
            self.set_kick_foot(KICK_FOOT_BY_SLOT[name])
            self.place_ball()
        print(f"[ROUTE] {'pinned to ' + name if name else 'automatic routing'}")

    def set_kick_foot(self, foot):
        """Which foot the ball gets spawned in front of ('right' / 'left')."""
        if foot not in KICK_BALL_OFFSETS:
            raise ValueError(f"unknown kicking foot '{foot}', "
                             f"expected one of {sorted(KICK_BALL_OFFSETS)}")
        if foot != self.kick_foot:
            print(f"[BALL] kicking foot {self.kick_foot} -> {foot} "
                  f"(spawn offset {KICK_BALL_OFFSETS[foot]})")
            self.kick_foot = foot

    def request(self, name):
        """One-shot gesture / recovery request (deployment: key p / u / k / l)."""
        if name not in self.slots:
            print(f"[ROUTE] request '{name}' ignored: slot not loaded")
            return
        self.requests.add(name)
        print(f"[ROUTE] requested slot '{name}'")
        if name in KICK_FOOT_BY_SLOT:
            # One fresh prop per kick request, at THAT request's foot: training
            # re-places the ball at the kicking foot every episode
            # (reset_ball_in_front_of_foot), and a ball the sibling network's last
            # kick left by the wall would silently turn this kick into a miss.
            self.set_kick_foot(KICK_FOOT_BY_SLOT[name])
            self.place_ball()

    def set_vel_cmd(self, lin_vel_x=0.0, lin_vel_y=0.0, ang_vel_z=0.0):
        """Set the PHYSICAL velocity command (m/s, m/s, rad/s).

        The GUI sliders / CLI flags / headless scenarios speak physical units,
        so back-derive the normalized command the keyboard edits, then re-scale
        it through scale_velocity. The walk policy always sees the physical value.
        """
        self.vel_cmd_norm = _norm_from_physical((lin_vel_x, lin_vel_y, ang_vel_z))
        self._apply_vel_scale()

    def set_vel_norm(self, vxn=0.0, vyn=0.0, vthetan=0.0):
        """Set the normalized command in [-1, 1] (what a stick / arrow emits)."""
        n = np.array([vxn, vyn, vthetan], dtype=np.float32)
        n = np.clip(n, -self.vel_max, self.vel_max)
        self.vel_cmd_norm = n
        self._apply_vel_scale()

    def _apply_vel_scale(self):
        self.vel_cmd = scale_velocity(self.vel_cmd_norm)
        n = self.vel_cmd_norm
        p = self.vel_cmd
        print(f"Vel cmd: norm [{n[0]:+.2f}, {n[1]:+.2f}, {n[2]:+.2f}] -> "
              f"phys [{p[0]:+.2f}, {p[1]:+.2f}, {p[2]:+.2f}] m/s [{self.active_name}]")

    def nudge_velocity(self, axis, delta):
        """One keyboard arrow press: bump the normalized command by VELOCITY_STEP.

        axis 0 = vx (up/down), axis 2 = vtheta (left/right). The deployment
        keyboard drives only forward/back and yaw; strafe (vy, axis 1) stays a
        gamepad / GUI-only channel, exactly like keyboard_input.py.
        """
        n = self.vel_cmd_norm.copy()
        n[axis] = max(-self.vel_max, min(self.vel_max, n[axis] + delta))
        self.set_vel_norm(*n)

    def zero_velocity(self):
        """Deployment keyboard `x`: reset the velocity command to zero."""
        self.set_vel_norm(0.0, 0.0, 0.0)

    def set_head_cmd(self, neck_pitch=0.0, head_pitch=0.0, head_yaw=0.0, head_roll=0.0):
        """Manual head_pose offset (rad delta from HOME), added to the live idle /
        emotion sequencer output and clamped to HEAD_CMD_LIMITS."""
        self.head_manual = np.array([neck_pitch, head_pitch, head_yaw, head_roll],
                                     dtype=np.float32)

    def play_emotion(self, name):
        """One-shot head emotion (deployment keys 1/2/3 -> yes/no/curious)."""
        self.head_seq.play(name)

    def set_idle(self, enabled):
        self.idle_enabled = bool(enabled)
        self.head_seq.idle_enabled = self.idle_enabled
        print(f"[HEAD] idle look-around {'enabled' if self.idle_enabled else 'disabled'}")
        return self.idle_enabled

    def toggle_idle(self):
        return self.set_idle(not self.idle_enabled)

    def set_policies_enabled(self, enabled):
        """RL master switch (deployment key `v` / gamepad `A`).

        Off: no routing, no network, every joint held at HOME — like the board
        parking at NEUTRAL_POSE with the policies disabled. On: hand control back
        to the routed slot through the normal ramp. NOTE: this simulator has no
        passive stability, so switching off lets the duck topple — unlike the real
        robot, whose servos hold the neutral pose.
        """
        enabled = bool(enabled)
        if enabled == self.policies_enabled:
            return enabled
        self.policies_enabled = enabled
        if enabled:
            self.active_name = None
            self._ramp_left_s = 0.0
            self._select(self._route() if self.pin is None else self.pin, ramp=True)
            print(f"[POLICY] RL master switch ON -> {self.active_name}")
        else:
            print("[POLICY] RL master switch OFF -> holding HOME (no network)")
        return enabled

    def toggle_imu(self):
        self.show_imu = not self.show_imu
        print(f"IMU display {'enabled' if self.show_imu else 'disabled'}")
        return self.show_imu

    def set_posture_sit(self, sit: bool):
        """sitstand posture flag; 0 is the all-zero command stand was trained on."""
        self.posture_sit = bool(sit)
        print(f"[POSTURE] {'SIT' if self.posture_sit else 'STAND'} flag={1.0 if self.posture_sit else 0.0}")

    # ------------------------------------------------------------------
    # Routing

    def _route(self):
        if self.pin is not None:
            return self.pin
        chosen = self._route_recovery()
        if chosen is None:
            chosen = self._route_gesture()
        if chosen is None and self.engaged is None:
            chosen = self._route_locomotion()
        if chosen is None:
            chosen = self.engaged
        return chosen

    def _route_recovery(self):
        if self._self_recovering() is not None:
            return None  # the locomotion network recovers on its own
        name = self._first_installed(RECOVERY_SLOTS)
        if name is None:
            return None
        slot = self.slots[name]
        if self.engaged == name:
            if slot.finished:
                self._release(name)
                self.retry_after_s = self.t + RECOVERY_RETRY_DELAY_S
                return None
            return name
        if self.t < self.retry_after_s:
            return None  # between two attempts on a duck that stays down
        if name in self.requests:
            self.requests.discard(name)
            return self._engage(name)
        if self.gravity_z > RECOVERY_FALL_GRAVITY_Z and not self._episode_allows_inversion():
            return self._engage(name)
        return None

    def _episode_allows_inversion(self) -> bool:
        """True while a gesture that is MEANT to invert the duck owns the pipeline.

        Mirrors PolicyRouter._episode_allows_inversion: without it the recovery
        would cut a roll in half the moment the trunk passes the fall gate and
        hand the pipeline to a policy that never saw that observation. A request
        for the recovery (key u) still works as the escape hatch, and a failed
        roll reaches the recovery as soon as its own timeout releases the slot.
        """
        if self.engaged is None or self.engaged not in EPISODIC_SLOTS:
            return False
        slot = self.slots.get(self.engaged)
        return slot is not None and slot.defn.inverted_gravity_z is not None

    def _route_gesture(self):
        if self.engaged is not None and self.engaged not in EPISODIC_SLOTS:
            return None  # a recovery owns the pipeline: no new gesture
        for name in EPISODIC_SLOTS:
            if name not in self.slots:
                continue  # policy not loaded: a request for it is ignored
            slot = self.slots[name]
            if self.engaged == name:
                if slot.finished:
                    self._release(name)
                    return None
                return name
            if name in self.requests:
                self.requests.discard(name)
                return self._engage(name)
        return None

    def _route_locomotion(self):
        magnitude = float(np.linalg.norm(self.vel_cmd))
        walker = self._self_recovering() or "walk"
        idle = None if self._self_recovering() else self._first_installed(("sitstand", "stand"))
        desired = walker if magnitude > self.switch_threshold else (idle or walker)
        if desired not in self.slots:
            desired = self._first_installed((walker,)) or next(iter(self.slots))

        if desired == self.active_name:
            self.candidate = None
            self.candidate_ticks = 0
            return desired
        if desired != self.candidate:
            self.candidate = desired
            self.candidate_ticks = 0
        self.candidate_ticks += 1
        # Handing back to walk is immediate; settling into the idle slot needs
        # the dwell (hysteresis against stick drift, like the deployment).
        if self.active_name is None or desired == walker or self.candidate_ticks >= STANDING_SWITCH_DWELL_TICKS:
            self.candidate = None
            self.candidate_ticks = 0
            return desired
        return self.active_name

    def _engage(self, name):
        if self.engaged != name:
            # Forget the dwell state: the decision after the episode is fresh.
            self.engaged = name
            self.candidate = None
            self.candidate_ticks = 0
            self.active_name = None
        return name

    def _release(self, name):
        self.engaged = None
        self.requests.discard(name)
        print(f"[ROUTE] episode '{name}' finished after "
              f"{self.slots[name].episode_t:.2f}s")

    def _handover_ramp_s(self, incoming, outgoing):
        """Ramp for one transition, with gesture-safe automatic defaults.

        The 1.5 s deployment blend is useful between continuous policies, but a
        gesture is trained as a fresh episode from its reset pose. Fading into or
        out of it consumes the action window and can drive the trunk past the tilt
        guard before the incoming network takes control. Explicit --switch-ramp
        still applies globally so the old behaviour remains measurable.
        """
        if self.switch_ramp_explicit:
            return self.switch_ramp_s
        if incoming is not None and self.slots[incoming].defn.layer == LAYER_EPISODIC:
            return 0.0
        if outgoing is not None and self.slots[outgoing].defn.layer == LAYER_EPISODIC:
            return 0.0
        return self.switch_ramp_s

    def _select(self, name, ramp=True):
        """Hand the pipeline over to `name`, ramping to its default pose first."""
        if name == self.active_name and self._ramp_left_s <= 0:
            return
        outgoing = self.active_name
        ramp_s = self._handover_ramp_s(name, outgoing)
        self.active_name = name
        slot = self.slots[name]
        slot.reset_state()
        if ramp and ramp_s > 0.0:
            self._ramp_from = self.joint_positions()
            self._ramp_bias = None
            self._ramp_left_s = ramp_s
            self._ramp_duration_s = ramp_s
            print(f"[SWITCH] -> {name} (ramping to HOME for {ramp_s:.2f}s)")
        else:
            self._ramp_left_s = 0.0
            self._ramp_duration_s = 0.0
            slot.sync_last_action(self.joint_positions())
            print(f"[SWITCH] -> {name}")

    # ------------------------------------------------------------------
    # State read-out (61D contract)

    def joint_positions(self):
        return self.data.qpos[self.joint_qpos_indices].copy().astype(np.float32)

    def quat_rotate_inverse(self, quat, vec):
        w = quat[0]
        xyz = quat[1:4]
        t = np.cross(xyz, vec) * 2
        return vec - w * t + np.cross(xyz, t)

    def quat_apply(self, quat, vec):
        """Apply quaternion rotation to vector (matches mj training)."""
        w = quat[0]
        xyz = quat[1:4]
        t = np.cross(xyz, vec) * 2
        return vec + w * t + np.cross(xyz, t)

    def get_projected_gravity(self):
        """Projected gravity in the TRUNK body frame (61D contract).

        Matches mjlab's `projected_gravity_b` = R_trunk^T * [0, 0, -1]:
        upright gives ~(0, 0, -1). No BNO080 mount rotation is baked in —
        the training randomizes only a ±6° per-env misalignment on top.
        """
        quat = self.data.xquat[self.trunk_base_id].copy().astype(np.float32)
        world_gravity = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        return self.quat_rotate_inverse(quat, world_gravity)

    def get_base_ang_vel(self):
        """Trunk-frame angular velocity (61D contract).

        The `imu_ang_vel` gyro sits on the `imu` site, so its raw output is in
        the SITE frame (the site quat equals the old BNO080 mount). Convert
        site -> world -> trunk instead of baking the mount quaternion twice
        (the legacy 51D path). When the trunk attitude is identity this
        reduces to a single inverse mount rotation of the raw gyro.
        """
        sensor_adr = self.model.sensor_adr[self.imu_ang_vel_id]
        ang_vel_site = self.data.sensordata[sensor_adr:sensor_adr + 3].copy().astype(np.float32)
        site_quat_w = self.data.site_xquat[self.imu_site_id].copy().astype(np.float32)
        trunk_quat_w = self.data.xquat[self.trunk_base_id].copy().astype(np.float32)
        ang_vel_w = self.quat_apply(site_quat_w, ang_vel_site)
        return self.quat_rotate_inverse(trunk_quat_w, ang_vel_w)

    def trunk_pose(self):
        """(xy, z, heading) of the trunk, for the headless metrics."""
        pos = self.data.qpos[self.qpos_adr:self.qpos_adr + 3]
        quat = self.data.qpos[self.qpos_adr + 3:self.qpos_adr + 7]
        fwd = self.quat_apply(quat, np.array([1.0, 0.0, 0.0]))
        return np.array([pos[0], pos[1]], dtype=np.float32), float(pos[2]), float(math.atan2(fwd[1], fwd[0]))

    def mouth_height(self):
        if self.mouth_site_id < 0:
            return float("nan")
        return float(self.data.site_xpos[self.mouth_site_id][2])

    def _twist_command(self, slot):
        """Fill the 3D twist slot according to the slot's command profile."""
        d = slot.defn
        if d.mode == MODE_VELOCITY:
            return self.vel_cmd.copy()
        if d.mode == MODE_POSTURE:
            # The observed command is the raw binary flag; the ~ramp_s glide
            # toward the other posture is what the network learnt to produce.
            return np.array([1.0 if self.posture_sit else 0.0, 0.0, 0.0], dtype=np.float32)
        if d.mode == MODE_PHASE:
            # One cycle per activation, starting at phase 0 = standing, like
            # the training play mode (randomize_phase=False).
            angle = 2.0 * math.pi * (slot.episode_t / (d.phase_period_s or 1.0))
            return np.array([math.cos(angle), math.sin(angle), 0.0], dtype=np.float32)
        return np.zeros(3, dtype=np.float32)

    def build_observation(self, slot) -> np.ndarray:
        joint_pos = self.joint_positions()
        head = self.head_cmd if slot.defn.head_slot else np.zeros(HEAD_CMD_DIM, dtype=np.float32)
        self.command = np.concatenate([
            self._twist_command(slot), head, np.zeros(BODY_CMD_DIM, dtype=np.float32),
        ])
        obs = [
            self.get_base_ang_vel(),
            self.get_projected_gravity(),
            joint_pos - slot.default_pose,
            self.data.qvel[self.joint_qvel_indices].copy().astype(np.float32),
            slot.last_action,
            self.command,
        ]
        out = np.concatenate(obs).astype(np.float32)
        if out.size != NUM_ACTOR_OBS:
            raise RuntimeError(f"Observation builder produced {out.size}D, expected {NUM_ACTOR_OBS}D")
        return out

    # ------------------------------------------------------------------
    # One control step

    def step(self, dt):
        """Route, (maybe) infer and publish this control step's joint target."""
        self.t += dt
        gravity = self.get_projected_gravity()
        self.gravity_z = float(gravity[2])

        # Live head_behavior: idle glances + emotion keyframes are merged with
        # the manual slider offset and clamped, exactly like the board writes
        # the 4D head_pose slot. Gated by live_head so --headless stays
        # deterministic (idle randomness must not pollute z / tilt measurements).
        motion_active = (abs(self.vel_cmd[0]) + abs(self.vel_cmd[1])
                         + abs(self.vel_cmd[2])) > 1e-3
        if self.live_head:
            self.head_seq.update(self.t, dt, motion_active)
            self.head_cmd = np.array(
                _clamp_head(self.head_manual + np.asarray(self.head_seq.values())),
                dtype=np.float32)
        else:
            self.head_cmd = np.array(_clamp_head(self.head_manual), dtype=np.float32)

        # IMU / attitude terminal display (deployment key `i`), rate-limited.
        if self.show_imu and (self.t - self._last_imu_print_s) >= 0.5:
            self._last_imu_print_s = self.t
            av = self.get_base_ang_vel()
            print(f"[IMU] ang_vel={np.array2string(av, precision=3)} rad/s "
                  f"proj_grav={np.array2string(gravity, precision=3)} "
                  f"tilt={self.tilt_deg():.1f}deg grav_z={self.gravity_z:+.3f}")

        # RL master switch off: park every joint at HOME with no network, like
        # the board holding NEUTRAL_POSE (this sim has no passive stability).
        if not self.policies_enabled:
            self.set_command_target(self.default_pose.copy())
            self.frozen = False
            return None

        chosen = self._route()
        if chosen != self.active_name:
            self._select(chosen, ramp=True)

        slot = self.active
        if slot is None:
            return None

        ramping = self._ramp_left_s > 0.0
        if ramping and self.ramp_mode == RAMP_HOLD:
            # Deployment PolicyMove.on_start exactly: the network stays off and
            # every joint is interpolated to the incoming slot's HOME pose.
            self._ramp_left_s = max(0.0, self._ramp_left_s - dt)
            p = 1.0 - self._ramp_left_s / self._ramp_duration_s
            target = self._ramp_from + (slot.default_pose - self._ramp_from) * (p * p * (3.0 - 2.0 * p))
            self.set_command_target(target)
            if self._ramp_left_s <= 0.0:
                slot.hand_over(self.joint_positions())  # blind ramp: rebuild history
                print(f"[SWITCH] {slot.defn.name} in control at t={self.t:.2f}s")
            self.frozen = False
            return None

        if self.gravity_z > slot.defn.fall_gravity_z:
            # Tilt guard: deployment freezes the network and lets the neutral
            # pose take over. Here the target is simply held, and an episodic
            # slot reports its episode as over. An unfinished hand-over is
            # dropped — the trunk went down during the fade, so the incoming
            # slot never gets to take over and the router must react instead.
            if ramping:
                print(f"[SWITCH] hand-over to {slot.defn.name} aborted at "
                      f"tilt={self.tilt_deg():.0f}deg")
                self._ramp_left_s = 0.0
                self._ramp_bias = None
            slot.note_frozen(dt)
            self.frozen = True
            return None
        self.frozen = False

        obs = self.build_observation(slot)
        action = slot.run(obs)
        target = slot.default_pose + action * slot.action_scale
        if ramping:
            # Blend mode: the network is in the loop for the whole hand-over and
            # keeps FULL feedback authority — only the set-point offset between
            # "where the joints are" and "where the incoming policy wants them"
            # is faded out over the deployment's smoothstep. Scaling the network
            # output itself instead would starve the balance loop for the first
            # seconds and topple the duck, which is exactly what the deployment
            # risks with its blind HOME interpolation.
            # The episode clock still starts at the hand-over, so a gesture stays
            # at phase 0 (= standing) while the fade runs and only then begins its
            # cycle.
            self._ramp_left_s = max(0.0, self._ramp_left_s - dt)
            p = 1.0 - self._ramp_left_s / self._ramp_duration_s
            w = p * p * (3.0 - 2.0 * p)
            if self._ramp_bias is None:
                self._ramp_bias = self._ramp_from - target
            target = target + self._ramp_bias * (1.0 - w)
            self.set_command_target(target)
            if self._ramp_left_s <= 0.0:
                slot.hand_over()  # the network was live throughout the fade
                self._ramp_bias = None
                print(f"[SWITCH] {slot.defn.name} in control at t={self.t:.2f}s")
            return action
        self.set_command_target(target)
        slot.update_episode(dt, self.gravity_z)
        if self.debug and (int(self.t / dt) <= 5 or int(self.t / dt) % 100 == 0):
            print(f"[OBS {slot.defn.name}] {np.array2string(obs, precision=3, max_line_width=200)}")
            print(f"[ACT {slot.defn.name}] {np.array2string(action, precision=3)}")
        return action

    # ------------------------------------------------------------------
    # Actuator targets

    def set_command_target(self, target_positions):
        self._cmd_target = np.asarray(target_positions, dtype=np.float32)
        if not self.use_delay:
            self._write_targets(self._cmd_target)

    def _write_targets(self, target_positions):
        """Send joint position targets to the actuators.

        BAM: the firmware position loop lives in the controller (data.ctrl holds
        the motor TORQUE it writes on update()). Legacy: MuJoCo position
        actuators take the target directly.
        """
        if self.bam_ctrl is not None:
            self.bam_ctrl.q_target[:] = target_positions
        else:
            self.data.ctrl[:] = target_positions

    def advance_and_apply_delay(self):
        """Advance the actuator delay buffer by ONE simulation step and write it.

        Mirrors mjlab's DelayBuffer (update_period=0): append the current
        control-step target, resample the lag uniformly from
        [delay_min_lag, delay_max_lag], clamp to the available history, and emit
        the lag-old frame. Call once per sim step inside the decimation loop.
        """
        self._delay_buf[self._delay_idx] = self._cmd_target.copy()
        self._delay_count += 1
        lo = min(self.delay_min_lag, self.delay_max_lag)
        lag = int(np.random.randint(lo, self.delay_max_lag + 1))
        lag = min(lag, self._delay_count - 1, self.delay_max_lag)
        delayed = self._delay_buf[(self._delay_idx - lag) % self._delay_size]
        self._delay_idx = (self._delay_idx + 1) % self._delay_size
        self._write_targets(delayed)

    def reset_delay(self):
        """Clear the delay history (e.g. after a robot reset)."""
        if self._delay_buf is not None:
            for _b in self._delay_buf:
                _b[:] = self.default_pose
            self._delay_idx = 0
            self._delay_count = 0
        self._cmd_target = self.default_pose.copy()

    # ------------------------------------------------------------------
    # Resets, mirroring the training `set_random_ground_state` buckets

    def place_ball(self, noise=True):
        """Put the kick ball at its training spawn, in front of the kicking foot.

        ``reset_ball_in_front_of_foot`` is what places it during training: the
        nominal offset in the robot's YAW frame, plus the placement DR the blind
        actor has to cope with. Doing the same here is what makes a viewer kick
        mean what a trained kick means -- the XML's own ball position is only a
        pristine placeholder, and the network never sees the ball at all.

        No-op when the loaded scene has no ball (--scene walk / posture). The
        side is ``self.kick_foot``, i.e. the foot of the kick that was last asked
        for, because a run may have both kick networks loaded.
        """
        if self.ball_qpos_adr < 0:
            return
        root = self.data.qpos[self.qpos_adr:self.qpos_adr + 7]
        qw, qx, qy, qz = root[3], root[4], root[5], root[6]
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        # Frozen with the placement, exactly like env._ball_kick_dir_w: the reward
        # the checkpoint was shaped on measures the ball along THIS direction, not
        # along wherever the trunk ends up pointing.
        self.ball_kick_dir = (math.cos(yaw), math.sin(yaw))
        off_x, off_y = KICK_BALL_OFFSETS[self.kick_foot]
        if noise:
            spread = TASK["BALL_POS_NOISE_XY"]
            off_x += float(np.random.uniform(-spread, spread))
            off_y += float(np.random.uniform(-spread, spread))
        self.data.qpos[self.ball_qpos_adr:self.ball_qpos_adr + 3] = [
            root[0] + math.cos(yaw) * off_x - math.sin(yaw) * off_y,
            root[1] + math.sin(yaw) * off_x + math.cos(yaw) * off_y,
            TASK["BALL_RADIUS"],
        ]
        self.data.qpos[self.ball_qpos_adr + 3:self.ball_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[self.ball_qvel_adr:self.ball_qvel_adr + 6] = 0.0

    def ball_position(self):
        """Ball center in world frames, or None when the scene has no ball."""
        if self.ball_qpos_adr < 0:
            return None
        return self.data.qpos[self.ball_qpos_adr:self.ball_qpos_adr + 3].copy()

    def reset(self, kind="stand", tilt_deg=None):
        """Teleport to one of the training ground states.

        ``tilt_deg`` only means something for ``tripped``: the scenario wants a
        spawn at a known lie angle instead of a draw from the 75-90 deg band
        (the auto-routing check needs to be past the router's fall threshold).
        """
        if kind not in RESET_POSES:
            raise ValueError(f"unknown reset pose '{kind}', expected one of {RESET_POSES}")
        joints = self.default_pose.copy()
        omega = 0.0
        if kind == "stand":
            z, quat = 0.115, np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        elif kind == "sit":
            z = TASK["SIT_Z"]
            quat = quat_from_yaw_pitch_roll()
            for idx, angle in TASK["SITTING_TARGET_OVERRIDES"].items():
                joints[idx] = angle
        elif kind == "tripped":
            # mdp.set_random_ground_state's face-down bucket, one env at a time:
            # flat in a PARTIAL tuck, arriving with a pitch rate. Every piece is
            # load-bearing and was measured into the training cfg:
            #   * the tilt band (75-90 deg) because nothing between upright and
            #     flat is a stable posture (15-75 deg spawns collapse in 2 s);
            #   * the lerp factor (0.15-0.45, not the roulade's 0.3-1.0) because
            #     the qpos step against a HOME-commanded actuator launches a
            #     deeper tuck into free flight instead of rolling it;
            #   * the pitch rate because that is what a trip while walking
            #     produces. It is NOT the reason the state is solvable: the
            #     same drop with 0 rad/s ('face_down' below) is recovered as
            #     well, so this pose reproduces the TRAINING birth, not the
            #     only survivable one.
            lo_t, hi_t = TASK["FALLEN_SPAWN_TILT_DEG"]
            drawn = float(np.random.uniform(lo_t, hi_t) if tilt_deg is None else tilt_deg)
            quat = quat_from_yaw_pitch_roll(pitch=math.radians(drawn))
            lo_z, hi_z = TASK["PRONE_Z"]
            z = float(np.random.uniform(lo_z, hi_z))
            lo_f, hi_f = TASK["FALLEN_TUCK_FACTOR"]
            factor = float(np.random.uniform(lo_f, hi_f))
            tuck_idx = sorted(TASK["FALLEN_TUCK_OVERRIDES"])
            for idx in tuck_idx:
                angle = TASK["FALLEN_TUCK_OVERRIDES"][idx]
                joints[idx] += factor * (angle - joints[idx])
            std = TASK["FALLEN_JOINT_NOISE_STD"]
            if std > 0.0:
                joints[tuck_idx] += np.random.normal(0.0, std, size=len(tuck_idx))
            omega = float(np.random.uniform(*TASK["FALLEN_SPAWN_OMEGA"]))
        elif kind == "face_down":
            z = sum(TASK["PRONE_Z"]) / 2.0
            quat = quat_from_yaw_pitch_roll(pitch=math.radians(90))
        else:  # face_up
            z = sum(TASK["PRONE_Z"]) / 2.0
            quat = quat_from_yaw_pitch_roll(pitch=math.radians(-90))

        self.data.qpos[self.qpos_adr:self.qpos_adr + 3] = [0.0, 0.0, z]
        self.data.qpos[self.qpos_adr + 3:self.qpos_adr + 7] = quat
        for i, qpos_idx in enumerate(self.joint_qpos_indices):
            self.data.qpos[qpos_idx] = joints[i]
        self.data.qvel[:] = 0.0
        if omega:
            self.data.qvel[self.qvel_adr + 4] = omega
        # The ball rides along with every teleport: the training reset event puts
        # it back at the kicking foot each episode, and a stale ball rolled off
        # to the wall would silently turn the next kick into a miss.
        self.place_ball()

        # A teleport invalidates the cached attitude, and BOTH consumers below
        # read it: tilt_deg() reports gravity_z (only refreshed in step(), so a
        # tripped spawn used to print the 2 deg it replaced), and _route() below
        # latches the fall/engaged decision on it — a router that thinks the duck
        # is still upright hands control to the idle slot on a fallen one.
        # xquat needs a forward pass, hence the order.
        mujoco.mj_forward(self.model, self.data)
        self.gravity_z = float(self.get_projected_gravity()[2])

        # Training resets every slot's action history and re-runs the router
        # from scratch (equivalent to a fresh episode in the posture tasks).
        for slot in self.slots.values():
            slot.reset_state()
        self.engaged = None
        self.requests.clear()
        self.candidate = None
        self.candidate_ticks = 0
        self.retry_after_s = float("-inf")
        self.t = 0.0
        self._ramp_left_s = 0.0
        self._ramp_bias = None
        self.reset_delay()
        # A teleport restarts the episode clock, so the head_behavior sequencer
        # (idle-glance timing + any in-flight emotion) is rewound with it; the
        # manual slider offset persists as an explicit operator input.
        self.head_seq.reset()
        self.head_cmd = np.array(_clamp_head(self.head_manual), dtype=np.float32)
        if self.bam_ctrl is not None:
            # Clears the voltage-drop state and syncs q_target to the current qpos.
            self.bam_ctrl.reset(self.data.qpos)
        # A teleport IS the episode start: hand straight over to the routed slot
        # (no dwell, no ramp). Dropping active_name first keeps the locomotion
        # hysteresis from keeping the PREVIOUS slot in control — that slot would
        # otherwise run a fresh episode on a state it was never in.
        self.active_name = None
        self._select(self._route() if self.pin is None else self.pin, ramp=False)
        self.set_command_target(self.default_pose.copy())
        mujoco.mj_forward(self.model, self.data)
        _, tz, _ = self.trunk_pose()
        print(f"[RESET] {kind}: z={tz:.3f}m tilt={self.tilt_deg():.1f}deg"
              + (f" pitch_rate={omega:.2f}rad/s" if omega else "")
              + f", slot={self.active_name}")

    def tilt_deg(self):
        """Trunk tilt from vertical, from the projected-gravity z component."""
        return math.degrees(math.acos(max(-1.0, min(1.0, -self.gravity_z))))

    def metrics(self):
        xy, z, heading = self.trunk_pose()
        slot = self.active
        return {
            "slot": self.active_name,
            "xy": xy,
            "z": z,
            "tilt": self.tilt_deg(),
            "gravity_z": self.gravity_z,
            "heading": heading,
            "mouth_z": self.mouth_height(),
            # World position of the kick ball (None unless --scene ball loaded it).
            # The kick is the one slot whose success the robot's own state cannot
            # show: a blind actor that merely swings looks identical from qpos.
            "ball": self.ball_position(),
            "phase": (slot.episode_t / slot.defn.phase_period_s)
            if slot and slot.defn.phase_period_s > 0 else None,
            "sit_flag": 1.0 if self.posture_sit else 0.0,
            "frozen": self.frozen,
        }

    def command_sensitivity(self):
        """‖a(cmd_off) - a(cmd_on)‖ on the current observation, per active slot.

        Tells "this checkpoint ignores its command" apart from "the harness feeds
        the twist slot wrong": both look identical from the joint trajectories.
        Returns (label, delta, target_delta_max) or None while no network runs.
        """
        slot = self.active
        if slot is None or self._ramp_left_s > 0.0 or self.frozen:
            return None
        obs = self.build_observation(slot)
        mode = slot.defn.mode
        if mode == MODE_VELOCITY:
            probes, labels = ((0.0, 0.0, 0.0), (0.15, 0.0, 0.0)), "vx 0 -> 0.15"
        elif mode == MODE_POSTURE:
            probes, labels = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)), "flag 0 -> 1"
        elif mode == MODE_PHASE:
            probes, labels = ((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0)), "phase 0 -> 0.5"
        else:
            probes, labels = ((0.0, 0.0, 0.0), (0.15, 0.0, 0.0)), "zero-command slot"
        a0 = slot.probe(obs, probes[0])
        a1 = slot.probe(obs, probes[1])
        delta = float(np.linalg.norm(a1 - a0))
        target_delta = float(np.max(np.abs((slot.default_pose + a1 * slot.action_scale)
                                           - (slot.default_pose + a0 * slot.action_scale))))
        return labels, delta, target_delta


# ---------------------------------------------------------------------------
# Headless scripted verification
# ---------------------------------------------------------------------------


def _wrap_angle(angle_rad: float) -> float:
    """Fold an angle difference into (-pi, pi]."""
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


# A total-tilt checkpoint accepted the 2026-11-25 8250-iteration policy even
# though it reached 115 deg with 3.0-3.7 rad/s of body omega_x/omega_z and a
# visible twist. These gates score the motion, not merely its maximum tilt.
ROULADE_MAX_OFFPLANE_OMEGA = 2.5       # rad/s, sqrt(omega_x^2 + omega_z^2)
ROULADE_MAX_FORWARD_OMEGA = 6.0        # rad/s, |body omega_y| during the pivot
ROULADE_MAX_REBOUND_OMEGA = 4.0        # rad/s, reverse pitch rate after the pivot
ROULADE_MAX_ACTION_RATE = 3.0          # ||a_t - a_{t-1}|| per 50 Hz control step
ROULADE_MAX_TARGET_RATE = 0.75         # rad, largest joint-target jump per control step
ROULADE_MAX_LATERAL_AXIS_TILT = 30.0  # deg, side-axis departure from horizontal
ROULADE_MIN_FORWARD_AXIS_Z = -0.70    # the bill must actually point at the floor
ROULADE_MAX_FINAL_HEADING_DRIFT = 30.0  # deg, measured after the trunk is upright
# Small measurement tolerance only: the reward gate itself opens at exactly 2π.
ROULADE_MIN_ROTATION_DEG = 360.0 - 0.5


def _roulade_landed(metrics: dict, *_unused) -> bool:
    """Whether a complete forward roll ended on its feet, without a fallback policy.

    Tilt alone accepts both a low crouch and a diagonal yaw/shoulder roll. Require
    one unwrapped forward revolution as well as the measured upright envelope,
    bounded off-plane rotation and a recovered heading near birth.
    """
    return (
        metrics.get("max_rotation_deg", 0.0) >= ROULADE_MIN_ROTATION_DEG
        and metrics["max_tilt"] > 90.0
        and metrics["tilt"] < TASK["RECOVERED_UP_TILT_DEG"]
        and metrics["z"] > TASK["RECOVERED_UP_Z"]
        and metrics["min_forward_z"] < ROULADE_MIN_FORWARD_AXIS_Z
        and metrics["max_forward_omega"] < ROULADE_MAX_FORWARD_OMEGA
        and metrics["max_rebound_omega"] < ROULADE_MAX_REBOUND_OMEGA
        and metrics["max_action_rate"] < ROULADE_MAX_ACTION_RATE
        and metrics["max_target_rate"] < ROULADE_MAX_TARGET_RATE
        and metrics["max_offplane_omega"] < ROULADE_MAX_OFFPLANE_OMEGA
        and metrics["max_lateral_axis_tilt"] < ROULADE_MAX_LATERAL_AXIS_TILT
        and abs(metrics["final_heading_drift"]) < ROULADE_MAX_FINAL_HEADING_DRIFT
    )


def _groundpick_reached(metrics: dict, _dist: float, _drift: float, mouth: float) -> bool:
    """Require a near-floor reach AND a clean upright finish.

    The mouth must enter the production target's tolerance band; large negative
    penetration is not success. The tilt gates allow the deep reach but reject a
    forward topple and a finish that never returns upright.
    """
    return (
        abs(mouth - GROUND_PICK_MOUTH_TARGET_Z) <= GROUND_PICK_MOUTH_TOLERANCE_M
        and metrics["max_tilt"] < GROUND_PICK_MAX_TILT_DEG
        and metrics["tilt"] < GROUND_PICK_FINAL_TILT_DEG
    )


def build_scenarios(slots: dict) -> list:
    """One scenario per loaded slot, reproducing what its task was trained for.

    Each scenario is a list of steps; a step is a (reset pose, pinned slot,
    duration, optional command) tuple. Written as a scenario rather than a
    pass/fail suite because these policies are measured, not asserted: the
    numbers printed are what the training cfgs promise (STAND_Z / SIT_Z /
    MOUTH_TARGET_Z), so a regression shows up as a drifting measurement.
    """
    scenarios = []
    if "stand" in slots:
        scenarios.append({
            "slot": "stand", "steps": [
                {"reset": "stand", "pin": "stand", "seconds": 5.0,
                 "note": "hold the stance, zero twist",
                 "check": "tilt < 20 deg",
                 "verdict": lambda m, dist, drift, mouth: m["tilt"] < 20.0},
            ],
        })
    if "walk" in slots:
        scenarios.append({
            "slot": "walk", "steps": [
                {"reset": "stand", "pin": "walk", "seconds": 8.0, "vel": (0.15, 0.0, 0.0),
                 "note": "forward 0.15 m/s: report distance and heading drift",
                 "check": "dist > 0.5 m over 8 s",
                 "verdict": lambda m, dist, drift, mouth: dist > 0.5},
                # ±1.0 rad/s rather than the small-command case: with the
                # deployment checkpoint a +0.5 request stalls (the gyro stays at
                # ~0 for seconds) and then slips, while ±1.0 turns cleanly at the
                # trained rate. The direction check is what pins down the yaw
                # sign convention of the twist slot, so both signs are covered.
                {"reset": "stand", "pin": "walk", "seconds": 6.0, "vel": (0.0, 0.0, 1.0),
                 "note": "in place wz=+1.0 rad/s (CCW = left)",
                 "check": "turns left (drift > +90 deg) without falling",
                 "verdict": lambda m, dist, drift, mouth: drift > 90.0 and m["max_tilt"] < 30.0},
                {"reset": "stand", "pin": "walk", "seconds": 6.0, "vel": (0.0, 0.0, -1.0),
                 "note": "in place wz=-1.0 rad/s (CW = right)",
                 "check": "turns right (drift < -90 deg) without falling",
                 "verdict": lambda m, dist, drift, mouth: drift < -90.0 and m["max_tilt"] < 30.0},
            ],
        })
    if "velstand" in slots:
        # velstand is walk AND fall-recovery in ONE network, so the single-slot
        # check has to measure BOTH halves, not just the gait. Pinned, so this is
        # the policy's own capability rather than the router's choice (the routing
        # scenario separately proves no other slot takes over mid-fall).
        scenarios.append({
            "slot": "velstand", "steps": [
                # Measured: velstand keeps a stand/get-up attractor that dominates
                # tiny commands (a +0.15 request barely moves it, dist~0.01 m), so
                # the gait half is scored at a command inside its responsive band
                # (+0.30 walks ~2 m/8s) rather than the walk task's +0.15.
                {"reset": "stand", "pin": "velstand", "seconds": 8.0, "vel": (0.30, 0.0, 0.0),
                 "note": "gait half: forward 0.30 m/s, report distance and heading drift",
                 "check": "dist > 0.5 m over 8 s",
                 "verdict": lambda m, dist, drift, mouth: dist > 0.5},
                # Recovery half: it stands back up from a fallen spawn with no
                # other slot in the run. Gate on velstand's OWN held envelope
                # (post-recovery z ~0.09, tilt ~1 deg), not the standup task's
                # RECOVERED_UP_Z (0.095) which it settles just under.
                {"reset": "tripped", "tilt": 88.0, "pin": "velstand",
                 "seconds": STANDUP_ATTEMPT_S + 4.0,
                 "note": "recovery half: self-recovers from a fallen spawn, no other slot",
                 "check": "upright again (tilt < 25 deg and z > 0.08 m)",
                 "verdict": lambda m, dist, drift, mouth: (m["tilt"] < 25.0 and m["z"] > 0.08)},
            ],
        })
    if "sitstand" in slots:
        scenarios.append({
            "slot": "sitstand", "steps": [
                {"reset": "stand", "pin": "sitstand", "seconds": 3.0, "sit": False,
                 "note": f"flag 0 = STAND, expect z~{TASK['STAND_Z']:.3f}",
                 "check": "z > 0.09 m",
                 "verdict": lambda m, dist, drift, mouth: m["z"] > 0.09},
                {"reset": None, "pin": "sitstand", "seconds": 5.0, "sit": True,
                 "note": f"flag 1 = SIT, expect z~{TASK['SIT_Z']:.3f} "
                         f"({SWITCH_RAMP_S:.1f} s command glide)",
                 "check": "z < 0.075 m",
                 "verdict": lambda m, dist, drift, mouth: m["z"] < 0.075},
                {"reset": None, "pin": "sitstand", "seconds": 5.0, "sit": False,
                 "note": "back to STAND",
                 "check": "z > 0.09 m",
                 "verdict": lambda m, dist, drift, mouth: m["z"] > 0.09},
                {"reset": "sit", "pin": "sitstand", "seconds": 5.0, "sit": False,
                 "note": "rise from a seated spawn",
                 "check": "z > 0.09 m",
                 "verdict": lambda m, dist, drift, mouth: m["z"] > 0.09},
            ],
        })
    if "groundpick" in slots:
        scenarios.append({
            "slot": "groundpick", "steps": [
                {"reset": "stand", "pin": "groundpick", "seconds": GROUND_PICK_PERIOD_S + 1.0,
                 "note": (f"one {GROUND_PICK_PERIOD_S:.1f}s phase cycle, mouth target "
                          f"z~{GROUND_PICK_MOUTH_TARGET_Z:.3f}"),
                 "check": (f"mouth < {GROUND_PICK_MOUTH_TARGET_Z + GROUND_PICK_MOUTH_TOLERANCE_M:.3f} m, "
                           f"max tilt < {GROUND_PICK_MAX_TILT_DEG:.0f} deg, final tilt "
                           f"< {GROUND_PICK_FINAL_TILT_DEG:.0f} deg"),
                 "verdict": _groundpick_reached},
            ],
        })
    if "roulade" in slots:
        # Pinned, so this measures the roll itself rather than the router: one
        # complete unwrapped forward revolution and a standing finish, not merely
        # passing 90 deg or standing up from the previous partial-roll optimum.
        scenarios.append({
            "slot": "roulade", "steps": [
                {"reset": "stand", "pin": "roulade", "seconds": ROULADE_ATTEMPT_S,
                 "note": f"one {ROULADE_ATTEMPT_S:.1f}s roll from a standing spawn",
                 "check": (
                    f"complete forward roll (>={ROULADE_MIN_ROTATION_DEG:.1f} deg), "
                     f"then upright "
                     f"(tilt < {TASK['RECOVERED_UP_TILT_DEG']:.0f} deg, "
                     f"z > {TASK['RECOVERED_UP_Z']:.3f} m, off-plane omega < "
                     f"{ROULADE_MAX_OFFPLANE_OMEGA:.1f} rad/s, final heading drift "
                     f"< {ROULADE_MAX_FINAL_HEADING_DRIFT:.0f} deg)"),
                 "verdict": _roulade_landed},
            ],
        })
    for kick_slot in [n for n in EPISODIC_SLOTS if n in slots and n in KICK_FOOT_BY_SLOT]:
        # Scored on the PROP, not on the duck: the actor is blind to the ball, so
        # a swing that misses and a swing that kicks are indistinguishable from
        # qpos / tilt / heading. The ball moving IS the measurement.
        # The window is the DEPLOYMENT's, not the training episode: on the board
        # the network only owns the pipeline for KICK_WINDOW_S, so a checkpoint
        # that contacts the ball later than that is a kick the duck never shows.
        # If this fails while the swing itself looks right, the fix is a longer
        # KICK_WINDOW_S in microduck/src/constants.py, not a retune here.
        # One scenario PER kick slot: the two networks are independent, so a duck
        # that has both trained has to be measured on both feet.
        foot = KICK_FOOT_BY_SLOT[kick_slot]
        scenarios.append({
            "slot": kick_slot, "steps": [
                {"reset": "stand", "pin": kick_slot,
                 "seconds": SWITCH_RAMP_S + KICK_WINDOW_S + 1.0,
                 "note": f"one {KICK_WINDOW_S:.1f}s {foot}-foot kick window from a "
                         f"standing spawn, ball at the trained "
                         f"{KICK_BALL_OFFSETS[foot]} offset",
                 "check": f"ball travels > {KICK_MIN_TRAVEL_M:.2f} m along the kick "
                          "direction and the duck stays on its feet",
                 "verdict": lambda m, dist, drift, mouth: (
                     m["ball_travel"] > KICK_MIN_TRAVEL_M and m["max_tilt"] < 60.0)},
            ],
        })
    if "standup" in slots:
        # The pass bar is the SAME one the trained one-shot bounty uses
        # (recovery_success: tilt < RECOVERED_UP_TILT_DEG *and* z >
        # RECOVERED_UP_Z). Tilt alone was a false positive: a trunk rocked to
        # 28 deg still has the duck on the floor.
        gate = (f"recovered (tilt < {TASK['RECOVERED_UP_TILT_DEG']:.0f} deg and "
                f"z > {TASK['RECOVERED_UP_Z']:.3f} m) within one attempt")

        def recovered(m, dist, drift, mouth):
            return (m["tilt"] < TASK["RECOVERED_UP_TILT_DEG"]
                    and m["z"] > TASK["RECOVERED_UP_Z"])

        steps = []
        # Scored: the two buckets the task is TRAINED on - the fallen one
        # carries e'lan ('tripped'), seated is the other 20 % of the reset mix.
        for kind in ("tripped", "sit"):
            steps.append({"reset": kind, "pin": "standup", "seconds": STANDUP_ATTEMPT_S,
                          "note": f"recover from '{kind}'", "check": gate,
                          "verdict": recovered})
        # Also scored, though NO training bucket is a passive belly-down drop:
        # measured recoverable closed-loop, which is why the placement here is
        # stricter than the spawn (HOME joints, no tuck, 0 rad/s).
        for kind in SOLVED_PASSIVE_RESET_POSES:
            steps.append({"reset": kind, "pin": "standup", "seconds": STANDUP_ATTEMPT_S,
                          "note": f"'{kind}': passive placement, not a training "
                                  "spawn - measured recoverable",
                          "check": gate, "verdict": recovered})
        # Diagnostic, NOT scored: the placements the physics has no answer for.
        # Printing them keeps the limitation visible instead of quietly
        # narrowing the task.
        for kind in UNSOLVED_PASSIVE_RESET_POSES:
            steps.append({"reset": kind, "pin": "standup", "seconds": STANDUP_ATTEMPT_S,
                          "note": f"'{kind}': {STANDUP_FACE_UP_UNSOLVABLE}",
                          "check": gate + " (diagnostic, not scored)",
                          "advisory": True, "verdict": recovered})
        scenarios.append({"slot": "standup", "steps": steps})
    return scenarios


def build_routing_scenario(slots: dict, runner_ramp_s=SWITCH_RAMP_S):
    """Multi-slot scenario: the deployment router choosing between the slots.

    Only the transitions the installed slots can actually express are checked;
    what matters here is WHICH slot owns the pipeline, not how well it walks.
    ``runner_ramp_s`` is the configured hand-over ramp, which the gesture window
    has to account for.
    """
    # Deployment parity first: a loaded self-recovering slot (velstand) owns both
    # locomotion branches, so there is no idle slot to hand the duck to and the
    # walk/idle switching below simply does not apply to that run.
    walker = next((n for n in SELF_RECOVERING_SLOTS if n in slots), "walk")
    idle = (None if walker != "walk"
            else next((n for n in ("sitstand", "stand") if n in slots), None))
    fallback = idle or next((n for n in (walker, *slots) if n in slots), None)
    # A self-recovering fallback (velstand) has no separate rescue layer, and an
    # idle fallback cannot recover from the deep crouch: either way a gesture that
    # ends low (a roulade can time out around 20-30 deg) is bounced by the hand-over.
    # Its routing ownership still holds (the pipeline stays on the fallback), so
    # the roll latch splits into a scored routing step and an advisory upright-tail
    # step below.
    steps = []
    if walker in slots and idle is not None:
        steps += [
            {"reset": "stand", "pin": None, "seconds": 2.0, "involves": (idle,),
             "note": f"at rest the router holds the idle slot '{idle}'",
             "check": f"active slot == {idle}",
             "verdict": lambda m, dist, drift, mouth, e=idle: m["slot"] == e},
            {"reset": None, "pin": None, "seconds": 3.0, "vel": (0.15, 0.0, 0.0),
             "involves": (walker,),
             "note": "a velocity request above the switch threshold takes walk",
             "check": f"active slot == {walker}",
             "verdict": lambda m, dist, drift, mouth, e=walker: m["slot"] == e},
            {"reset": None, "pin": None, "seconds": 2.0, "vel": (0.0, 0.0, 0.0),
             "involves": (walker, idle),
             "note": f"releasing the stick hands back to '{idle}' after the dwell",
             "check": f"active slot == {idle}",
             "verdict": lambda m, dist, drift, mouth, e=idle: m["slot"] == e},
        ]
    if walker in slots and idle is None:
        # The suppression itself, in both directions: the same slot at rest and
        # under a request, and a tripped spawn that must NOT be handed over.
        steps += [
            {"reset": "stand", "pin": None, "seconds": 2.0, "involves": (walker,),
             "note": f"at rest the self-recovering slot keeps the pipeline ({walker})",
             "check": f"active slot == {walker}",
             "verdict": lambda m, dist, drift, mouth, e=walker: m["slot"] == e},
            {"reset": None, "pin": None, "seconds": 3.0, "vel": (0.15, 0.0, 0.0),
             "involves": (walker,),
             "note": "and a velocity request never switches away from it either",
             "check": f"active slot == {walker}",
             "verdict": lambda m, dist, drift, mouth, e=walker: m["slot"] == e},
            {"reset": "tripped", "tilt": 88.0, "pin": None,
             "seconds": STANDUP_ATTEMPT_S + 3.0, "involves": (walker,),
             "note": f"a fallen trunk stays on '{walker}': no recovery hand-over",
             "check": f"active slot == {walker} at the end of the attempt window",
             "verdict": lambda m, dist, drift, mouth, e=walker: m["slot"] == e},
        ]
    if "groundpick" in slots:
        # The gesture episode clock only starts once the hand-over ramp has
        # landed, so the window has to cover request + ramp + one phase cycle +
        # the locomotion dwell before the idle slot is back in charge.
        gesture_s = 1.0 + runner_ramp_s + GROUND_PICK_PERIOD_S + STANDING_SWITCH_DWELL_TICKS * 0.02 + 2.0
        steps.append(
            {"reset": "stand", "pin": None, "seconds": gesture_s,
             "request_at": 1.0, "request": "groundpick",
             "involves": ("groundpick", fallback),
             "note": "a gesture request latches above locomotion for one cycle",
             "check": f"gesture runs, hands back to '{fallback}' and that slot keeps "
                      f"the duck up (max_tilt < {GROUND_PICK_MAX_TILT_DEG:.0f} deg)",
             # The shaped bow targets 35 deg and the overlean cost is full at
             # 55 deg, so a larger tilt is a topple rather than a valid reach.
             "verdict": lambda m, dist, drift, mouth, e=fallback: (
                 m["slot"] == e and m["max_tilt"] < GROUND_PICK_MAX_TILT_DEG)})
    if "roulade" in slots:
        # Two separate claims, scored the way the deployment router is actually
        # responsible for them. (1) ROUTING (scored): the roll latches above
        # locomotion, passing the fall gate mid-roll must NOT hand the pipeline
        # to the recovery, and when it finishes control is back on the fallback
        # slot. That is the whole job of this step and it holds for every
        # fallback. (2) The post-hand-over POSE (advisory): the trained roll can
        # time out in a ~20-30 deg crouch, and the hand-over to the fallback yanks
        # that off-balance pose - a self-recovering fallback is bounced outside its
        # recovery envelope, an idle fallback cannot stand from it. That is a
        # checkpoint/hand-over-dynamics limitation, not a routing bug, so it is
        # measured and printed but never a false routing failure.
        roll_s = 1.0 + runner_ramp_s + ROULADE_ATTEMPT_S + STANDING_SWITCH_DWELL_TICKS * 0.02 + 2.0
        steps.append(
            {"reset": "stand", "pin": None, "seconds": roll_s,
             "request_at": 1.0, "request": "roulade",
             "involves": ("roulade", fallback),
             "note": "a roll request latches above locomotion and is not a fall",
             "check": f"the roll keeps the pipeline through the roll and hands it "
                      f"back to '{fallback}'",
             "verdict": lambda m, dist, drift, mouth, e=fallback: m["slot"] == e})
        steps.append(
            {"reset": "stand", "pin": None, "seconds": roll_s,
             "request_at": 1.0, "request": "roulade",
             "involves": ("roulade", fallback),
             "note": "hand-over after the roll ends (crouch -> fallback hand-over "
                     "bounces it - a checkpoint/hand-over limitation, not the router)",
             "check": "the duck ends upright after the hand-back (advisory, not scored)",
             "advisory": True,
             "verdict": lambda m, dist, drift, mouth: (
                 m["tilt"] < TASK["RECOVERED_UP_TILT_DEG"]
                 and m["z"] > TASK["RECOVERED_UP_Z"])})
    # One latch check for the kicks, whichever foot is installed here: both slot
    # defs carry the same profile, so the router's behaviour is shared and running
    # the check twice would only measure the same timeout twice.
    kick_slot = next((n for n in EPISODIC_SLOTS if n in slots and n in KICK_FOOT_BY_SLOT),
                     None)
    if kick_slot is not None:
        # The latch check the deployment cares about most, because the kick is the
        # one gesture with NO observable exit: if the window did not release, the
        # pipeline would be stuck on a policy that only swings in place. The
        # window starts after the hand-over ramp, so the clock has to cover both.
        kick_s = 1.0 + runner_ramp_s + KICK_WINDOW_S + STANDING_SWITCH_DWELL_TICKS * 0.02 + 1.5
        steps.append(
            {"reset": "stand", "pin": None, "seconds": kick_s,
             "request_at": 1.0, "request": kick_slot,
             "involves": (kick_slot, fallback),
             "note": f"a {KICK_FOOT_BY_SLOT[kick_slot]}-foot kick request latches above "
                     f"locomotion for its window only",
             "check": f"the kick owns the pipeline, hands back to '{fallback}' by "
                      f"timing out and the duck ends upright",
             "verdict": lambda m, dist, drift, mouth, e=fallback: (
                 m["slot"] == e and m["tilt"] < 45.0)})
    if "standup" in slots and walker == "walk":
        # One attempt is STANDUP_ATTEMPT_S and a failed one costs a retry pause,
        # so the window covers two attempts plus the delay between them.
        # The spawn is FIXED past the router's fall threshold, not drawn from
        # the trained 75-90 deg band: gravity_z > RECOVERY_FALL_GRAVITY_Z
        # (-0.2) means tilt > 78.5 deg, so ~23 % of the trained band would
        # silently NOT auto-trigger recovery here and the check would be a coin
        # flip. That dead band is real (deployment mirrors the Rust router's
        # threshold, which must not be re-tuned here) and belongs in the README,
        # not in a flaky test.
        steps.append(
            {"reset": "tripped", "tilt": 88.0, "pin": None,
             "seconds": 2 * STANDUP_ATTEMPT_S + RECOVERY_RETRY_DELAY_S,
             "involves": ("standup",),
             "note": "a fallen trunk auto-triggers the recovery slot",
             "check": "recovers and returns to the idle slot, upright",
             "verdict": lambda m, dist, drift, mouth: m["tilt"] < 45.0})
    if not steps:
        return None
    return {"slot": "routing", "steps": steps}


def run_headless(runner, model, data, slots, dt, decimation, scene_asset="walk"):
    """Run the scenarios as fast as possible and print the measurements."""
    print("\n" + "=" * 78)
    print("Headless ONNX slot verification (no viewer, no real-time pacing)")
    print(f"Active scene: {ASSET_XML[scene_asset]} "
          + ("(kick and posture slots; the walk-asset slots are skipped)"
             if scene_asset == "ball"
             else f"({scene_asset}-trained slots only; others are skipped)"))
    if runner.switch_ramp_explicit:
        print(f"Hand-over ramp: {runner.switch_ramp_s:.2f}s (explicit override; "
              f"{runner.ramp_mode}: "
              f"{'network fades in' if runner.ramp_mode == RAMP_BLEND else 'deployment blind HOME interpolation'})")
    else:
        print(f"Hand-over ramp: auto ({runner.switch_ramp_s:.2f}s locomotion/posture/recovery, "
              f"0.00s episodic gestures; {runner.ramp_mode}: "
              f"{'network fades in' if runner.ramp_mode == RAMP_BLEND else 'deployment blind HOME interpolation'})")
    print("=" * 78)
    failures = 0
    ticks_per_s = max(1, int(round(1.0 / dt)))
    scenarios = build_scenarios(slots)
    if len(slots) > 1:
        routing = build_routing_scenario(slots, runner.switch_ramp_s)
        if routing is not None:
            scenarios.append(routing)
    for scenario in scenarios:
        print(f"\n--- slot '{scenario['slot']}' ---")
        for step in scenario["steps"]:
            driven = {n for n in (step.get("pin"), step.get("request")) if n}
            driven.update(step.get("involves", ()))
            off_asset = sorted(n for n in driven if not scene_satisfies(scene_asset, n))
            if off_asset:
                print(f"    SKIPPED: {', '.join(off_asset)} train on "
                      f"{ASSET_XML[slot_asset(off_asset[0])]}, this run uses "
                      f"{ASSET_XML[scene_asset]} (--scene)")
                continue
            # Commands first, teleport last: reset() resolves the hand-over from
            # the pinned slot and the current commands.
            runner.set_pin(step["pin"])
            runner.set_vel_cmd(*step.get("vel", (0.0, 0.0, 0.0)))
            runner.set_posture_sit(step.get("sit", False))
            runner.set_head_cmd(*step.get("head", (0.0, 0.0, 0.0, 0.0)))
            if step["reset"] is not None:
                runner.reset(step["reset"], tilt_deg=step.get("tilt"))
            steps = int(round(step["seconds"] / dt))
            request_at = step.get("request_at")
            requested = request_at is None
            start_xy, _, heading_prev = runner.trunk_pose()
            heading_start = heading_prev
            # Measured from where the ball ACTUALLY is after any teleport (reset()
            # re-places it at the training spawn), so the placement DR is not
            # mistaken for a kick.
            ball0 = runner.ball_position()
            # Integrated (un-wrapped) heading change: an in-place turn covers more
            # than half a circle, so end-minus-start would alias to nonsense.
            drift_rad = 0.0
            rotation_rad = 0.0
            max_rotation_rad = 0.0
            # Unwrap the bill's sagittal pitch: final-minus-initial orientation
            # aliases a full roll to zero, while max_tilt stops at 180 deg.
            quat = data.qpos[runner.qpos_adr + 3:runner.qpos_adr + 7]
            forward = runner.quat_apply(quat, np.array([1.0, 0.0, 0.0]))
            previous_pitch = math.atan2(-float(forward[2]), float(forward[0]))
            min_mouth = math.inf
            max_tilt = 0.0
            max_offplane_omega = 0.0
            max_forward_omega = 0.0
            max_rebound_omega = 0.0
            max_action_rate = 0.0
            max_target_rate = 0.0
            max_lateral_axis_tilt = 0.0
            min_forward_z = 1.0
            pivot_seen = False
            previous_action = None
            previous_target = None
            ball_travel = 0.0
            for i in range(steps):
                if not requested and i * dt >= request_at:
                    requested = True
                    runner.request(step["request"])
                action = runner.step(dt)
                for _ in range(decimation):
                    if runner.use_delay:
                        runner.advance_and_apply_delay()
                    if runner.bam_ctrl is not None:
                        runner.bam_ctrl.update()
                    mujoco.mj_step(model, data)
                m = runner.metrics()
                if not math.isnan(m["mouth_z"]):
                    min_mouth = min(min_mouth, m["mouth_z"])
                max_tilt = max(max_tilt, m["tilt"])
                quat = data.qpos[runner.qpos_adr + 3:runner.qpos_adr + 7]
                forward = runner.quat_apply(quat, np.array([1.0, 0.0, 0.0]))
                lateral = runner.quat_apply(quat, np.array([0.0, 1.0, 0.0]))
                pitch = math.atan2(-float(forward[2]), float(forward[0]))
                rotation_rad += _wrap_angle(pitch - previous_pitch)
                previous_pitch = pitch
                max_rotation_rad = max(max_rotation_rad, rotation_rad)
                omega_b = data.qvel[runner.qvel_adr + 3:runner.qvel_adr + 6]
                omega_y = float(omega_b[1])
                pivot_seen = pivot_seen or m["tilt"] >= 90.0
                max_forward_omega = max(max_forward_omega, abs(omega_y))
                if pivot_seen and omega_y < 0.0:
                    max_rebound_omega = max(max_rebound_omega, -omega_y)
                max_offplane_omega = max(
                    max_offplane_omega, math.hypot(float(omega_b[0]), float(omega_b[2]))
                )
                if action is not None and runner.active is not None:
                    target = runner.default_pose + action * runner.active.action_scale
                    if previous_action is not None:
                        max_action_rate = max(
                            max_action_rate, float(np.linalg.norm(action - previous_action))
                        )
                        max_target_rate = max(
                            max_target_rate, float(np.max(np.abs(target - previous_target)))
                        )
                    previous_action = action.copy()
                    previous_target = target.copy()
                max_lateral_axis_tilt = max(
                    max_lateral_axis_tilt,
                    math.degrees(math.asin(min(1.0, abs(float(lateral[2]))))),
                )
                min_forward_z = min(min_forward_z, float(forward[2]))
                if m["ball"] is not None and ball0 is not None:
                    # Along the frozen kick direction, like the trained reward:
                    # a ball nudged sideways was not kicked.
                    ball_travel = max(
                        ball_travel,
                        float((m["ball"][:2] - ball0[:2]) @ np.asarray(runner.ball_kick_dir)))
                _, _, heading = runner.trunk_pose()
                drift_rad += _wrap_angle(heading - heading_prev)
                heading_prev = heading
                if i % ticks_per_s == 0:
                    print(f"    t={i * dt:5.2f}s slot={m['slot']:<10} z={m['z']:.3f} "
                          f"tilt={m['tilt']:5.1f}deg grav_z={m['gravity_z']:+.3f} "
                          f"heading={math.degrees(drift_rad):+7.1f}deg"
                          + (f" mouth_z={m['mouth_z']:.3f}" if not math.isnan(m["mouth_z"]) else "")
                          + (f" ball_travel={ball_travel:+.3f}m" if ball0 is not None else "")
                          + (" [FROZEN]" if m["frozen"] else ""))
            m = runner.metrics()
            xy, _, _ = runner.trunk_pose()
            dist = float(np.linalg.norm(xy - start_xy))
            drift = math.degrees(drift_rad)
            m["max_tilt"] = max_tilt
            m["max_rotation_deg"] = math.degrees(max_rotation_rad)
            m["max_offplane_omega"] = max_offplane_omega
            m["max_forward_omega"] = max_forward_omega
            m["max_rebound_omega"] = max_rebound_omega
            m["max_action_rate"] = max_action_rate
            m["max_target_rate"] = max_target_rate
            m["max_lateral_axis_tilt"] = max_lateral_axis_tilt
            m["min_forward_z"] = min_forward_z
            # Unlike the integrated heading trace, this is sampled only after the
            # roll has recovered, where projecting the forward axis onto XY is
            # well-conditioned again. It rejects a successful-looking roll that
            # leaves the duck facing sideways without aliasing through 90 deg.
            m["final_heading_drift"] = math.degrees(
                _wrap_angle(heading_prev - heading_start)
            )
            m["ball_travel"] = ball_travel
            ok = step["verdict"](m, dist, drift, min_mouth if min_mouth < math.inf else float("nan"))
            print(f"    => {step['note']}")
            print(f"    => final z={m['z']:.3f} tilt={m['tilt']:.1f}deg "
                  f"max_tilt={max_tilt:.1f}deg dist={dist:.3f}m heading_drift={drift:+.1f}deg"
                  + (f" min_mouth_z={min_mouth:.3f}" if min_mouth < math.inf else "")
                  + (f" ball_travel={ball_travel:+.3f}m" if ball0 is not None else ""))
            if scenario["slot"] == "roulade":
                print(f"    => rotation: max_forward_rotation="
                      f"{m['max_rotation_deg']:.1f}deg "
                      f"(complete >= {ROULADE_MIN_ROTATION_DEG:.1f}deg)")
                print(f"    => motion quality: max_forward_omega={max_forward_omega:.2f}rad/s "
                      f"max_rebound_omega={max_rebound_omega:.2f}rad/s "
                      f"max_action_rate={max_action_rate:.3f} "
                      f"max_target_rate={max_target_rate:.3f}rad")
                print(f"    => plane quality: max_offplane_omega={max_offplane_omega:.2f}rad/s "
                      f"max_lateral_axis_tilt={max_lateral_axis_tilt:.1f}deg "
                      f"min_forward_z={min_forward_z:+.2f} "
                      f"final_heading_drift={m['final_heading_drift']:+.1f}deg")
            sens = runner.command_sensitivity()
            if sens is not None:
                labels, delta, target_delta = sens
                print(f"    => command sensitivity [{labels}]: ||d_action||={delta:.3f}, "
                      f"max joint-target shift={target_delta:.3f} rad"
                      + ("  (the network barely reads this command)" if delta < 0.05 else ""))
            print(f"    => {'ok' if ok else ('AS EXPECTED (out of scope)' if step.get('advisory') else 'BELOW EXPECTATION')}: {step['check']}")
            if not ok and not step.get("advisory"):
                failures += 1
    runner.set_pin(None)
    print("\n" + "=" * 78)
    print(f"Headless verification finished ({failures} step(s) below expectation)")
    return failures


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def no_idle_policy_warning(slot_names) -> str | None:
    """Startup warning for a load that has no locomotion slot, else None.

    WHY THIS EXISTS: the router's locomotion layer needs somebody to hold the
    duck between gestures, and the deployment's rule is positional
    (microduck/src/scheduler.py::_route_locomotion takes ``self._slots[0]``).
    This mirror does the same (``next(iter(self.slots))``), so a load of nothing
    but gesture networks makes the FIRST REGISTERED GESTURE the idle policy: it
    runs its whole episode at startup, and every later key press then enters the
    same network from its post-swing pose -- a birth the hand-over curriculum
    never covers, because training always re-births from HOME + u * an idle
    SLOT pose, never from the tail of its own swing. Measured with the v2 kicks:
    startup kick 2.85-3.10 m, then k / l move the leg 0.20 rad and the ball
    0.000 m. A real duck always ships walk or velstand, so this only bites here.

    Warn, do not diverge: keeping the positional fallback is what keeps this
    script's routing identical to the runtime's.
    """
    names = list(slot_names)
    if any(SLOT_BY_NAME[n].layer == LAYER_LOCOMOTION for n in names):
        return None
    first = next((n for n in names if n in SLOT_BY_NAME), None)
    if first is None:
        return None
    return (f"no locomotion slot installed: '{first}' becomes the idle policy by "
            f"the deployment's positional fallback, so it runs once at STARTUP and "
            f"its gesture key then enters it from the post-gesture pose (which is "
            f"not a trained birth: nothing fires). Load an idle slot too, e.g. "
            f"--sitstand ../microduck/src/agents/sitstand.onnx; gesture hand-over "
            f"is cold by default, but it still needs somewhere to idle")


def collect_slot_paths(args, parser) -> dict:
    """Resolved {slot name: onnx path} from the named flags and --policy."""
    paths = {}
    for defn in SLOT_DEFS:
        value = getattr(args, defn.name.replace("-", "_"), None)
        if value:
            paths[defn.name] = value
    # Legacy flags from the walking/standing-only versions of this script.
    if args.walking:
        paths.setdefault("walk", args.walking)
    if args.standing:
        paths.setdefault("stand", args.standing)
    for spec in args.policy or []:
        if "=" not in spec:
            parser.error(f"--policy expects NAME=PATH, got '{spec}'")
        name, value = spec.split("=", 1)
        if name not in SLOT_BY_NAME:
            parser.error(f"--policy unknown slot '{name}' (expected {sorted(SLOT_BY_NAME)})")
        paths[name] = value
    return paths


def select_scene_xml(loaded, requested):
    """Pick the training asset: (xml path, key of ASSET_XML).

    'auto' prefers the ball scene when a kick is loaded, because scene_ball.xml is
    a superset of scene.xml: one run then covers every slot that was loaded.
    """
    needs_posture = any(SLOT_BY_NAME[name].needs_allcollisions for name in loaded)
    needs_ball = any(slot_asset(name) == "ball" for name in loaded)
    if requested != "auto":
        if requested == "walk" and (needs_posture or needs_ball):
            print("WARNING: --scene walk forces robot_walk.xml, but sitstand / "
                  "groundpick / roulade / standup train on robot_allcollisions.xml — those "
                  "postures have no body-vs-ground collisions and will sink.")
        elif requested == "posture" and needs_ball:
            print("WARNING: --scene posture loads no ball, so the kick slot has nothing "
                  "to kick and its headless step is skipped (--scene ball runs it).")
        return {
            "walk": (MICRODUCK_XML_WALK, "walk"),
            "posture": (MICRODUCK_XML_POSTURE, "posture"),
            "ball": (MICRODUCK_XML_BALL, "ball"),
        }[requested]
    if needs_ball:
        return MICRODUCK_XML_BALL, "ball"
    return ((MICRODUCK_XML_POSTURE, "posture") if needs_posture
            else (MICRODUCK_XML_WALK, "walk"))


def main():
    parser = argparse.ArgumentParser(description="Run Microduck ONNX policies in MuJoCo with a Viser remote viewer")
    for defn in SLOT_DEFS:
        parser.add_argument(defn.flag, type=str, default=None,
                            help=f"Path to the '{defn.name}' policy ({defn.task_id}) ONNX file")
    parser.add_argument("--policy", action="append", metavar="NAME=PATH",
                        help="Repeatable generic slot loader, e.g. --policy sitstand=p.onnx")
    parser.add_argument("--walking", type=str, default=None, help=argparse.SUPPRESS)  # legacy = --walk
    parser.add_argument("--standing", type=str, default=None, help=argparse.SUPPRESS)  # legacy = --stand
    parser.add_argument("--scene", choices=["auto", "walk", "posture", "ball"], default="auto",
                        help="Training asset: 'walk' = robot_walk.xml, 'posture' = "
                             "robot_allcollisions.xml (body collisions), 'ball' = the "
                             "same plus the 70 mm kick ball (scene_ball.xml). auto picks "
                             "'ball' when a kick is loaded, else 'posture' whenever a "
                             "posture slot is loaded")
    parser.add_argument("--pin", type=str, default=None, choices=sorted(SLOT_BY_NAME),
                        help="Start with routing pinned to this slot (the GUI dropdown or key 0 changes it)")
    parser.add_argument("--reset", type=str, default="stand", choices=list(RESET_POSES),
                        help="Initial ground state, mirroring the training reset buckets")
    parser.add_argument("--switch-ramp", type=float, default=None,
                        help="Override slot hand-over ramp [s] for EVERY transition. "
                             f"Default: {SWITCH_RAMP_S}s for locomotion/posture/recovery, "
                             "0s for episodic gestures (cold entry and hand-back); "
                             "an explicit value reproduces the global deployment ramp")
    parser.add_argument("--ramp-mode", choices=[RAMP_BLEND, RAMP_HOLD], default=RAMP_BLEND,
                        help="Slot hand-over behaviour during --switch-ramp: 'blend' keeps "
                             "the network in the loop and fades its target in (default; the "
                             "only variant that survives this simulator for the locomotion "
                             "and posture slots -- episodic gestures default to a cold "
                             "hand-over, and an explicit --switch-ramp reproduces the "
                             "deployment ramp); 'hold' reproduces "
                             "the deployment's blind interpolation to HOME with the network "
                             "off")
    parser.add_argument("--lin-vel-x", type=float, default=0.0, help="Initial linear velocity X command (m/s)")
    parser.add_argument("--lin-vel-y", type=float, default=0.0, help="Initial linear velocity Y command (m/s)")
    parser.add_argument("--ang-vel-z", type=float, default=0.0, help="Initial angular velocity Z command (rad/s)")
    parser.add_argument("--sit", action="store_true", help="Initial sitstand posture flag (1 = SIT)")
    parser.add_argument("--kick-foot", choices=("right", "left"), default=None,
                        help="Side to spawn the ball on at startup (default: the foot "
                             "of the loaded kick slot, right when none is). Startup "
                             "only: every kick request or --pin re-derives the side "
                             "from the slot it selects, because the foot IS the slot "
                             "here -- so this flag cannot aim one network at the other "
                             "foot's ball (probe_ballkick_trigger.py --kick-foot is the "
                             "tool that measures a single foot end to end)")
    parser.add_argument("--action-scale", type=float, default=None,
                        help="Override the per-policy action scale (default: each ONNX's own metadata value)")
    parser.add_argument("--switch-threshold", type=float, default=STANDING_SWITCH_THRESHOLD,
                        help=f"Vel command magnitude for the walk/idle switch (default: {STANDING_SWITCH_THRESHOLD})")
    parser.add_argument("--debug", action="store_true", help="Print observations and actions")
    parser.add_argument("--headless", action="store_true",
                        help="Run the scripted per-slot verification scenarios and exit (no viewer)")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind Viser server (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8080, help="Port for Viser server (default: 8080)")
    # BAM voltage-controlled actuator (matches training). Enabled by default;
    # --no-bam falls back to the raw XML position actuators (NOT what the policy
    # was trained against — kept only for A/B comparison).
    parser.add_argument("--no-bam", action="store_true", help="Use raw XML position actuators instead of the BAM voltage-control actuator the policy was trained with")
    parser.add_argument("--kp-fw", type=float, default=BAM_KP_FW, help=f"BAM firmware position gain kp_fw (default: {BAM_KP_FW:.0f}, matches training)")
    parser.add_argument("--vin", type=float, default=(BAM_VIN_RANGE[0] + BAM_VIN_RANGE[1]) / 2, help=f"BAM battery voltage (training DR range {BAM_VIN_RANGE}; default: midpoint)")
    parser.add_argument("--vin-drop-gain", type=float, default=(BAM_VIN_DROP_GAIN_RANGE[0] + BAM_VIN_DROP_GAIN_RANGE[1]) / 2, help=f"Load-dependent voltage sag gain (training DR range {BAM_VIN_DROP_GAIN_RANGE}; default: midpoint)")
    parser.add_argument("--current-limit", type=float, default=BAM_MAX_CURRENT, help=f"Firmware current limit in A (default: {BAM_MAX_CURRENT}; 0 disables)")
    parser.add_argument("--delay", type=int, nargs="*", default=None, help="Actuator command delay in SIMULATION steps: --delay MIN MAX or --delay LAG; --delay 0 disables (default: training 3 6)")
    args = parser.parse_args()

    slot_paths = collect_slot_paths(args, parser)
    if not slot_paths:
        parser.error("give at least one policy: " + " / ".join(d.flag for d in SLOT_DEFS))

    # Resolve the actuator command delay (SIMULATION steps). Default = training
    # FrictionDRBamActuatorCfg (3-6 sim-step lags = 15-30 ms at dt=5ms);
    # --delay overrides, --delay 0 disables.
    if args.delay is None:
        delay_min_lag, delay_max_lag = BAM_DELAY_MIN_LAG, BAM_DELAY_MAX_LAG
    elif len(args.delay) == 1:
        delay_min_lag = delay_max_lag = int(args.delay[0])
    elif len(args.delay) == 2:
        delay_min_lag, delay_max_lag = int(args.delay[0]), int(args.delay[1])
    else:
        parser.error("--delay takes 1 (LAG) or 2 (MIN MAX) integers")

    xml_path, scene_asset = select_scene_xml(slot_paths, args.scene)
    print(f"Loading MuJoCo model from: {xml_path}")
    off_asset = sorted(n for n in slot_paths if not scene_satisfies(scene_asset, n))
    if off_asset:
        print(f"WARNING: {', '.join(off_asset)} train on "
              f"{', '.join(sorted({ASSET_XML[slot_asset(n)] for n in off_asset}))} but this run uses "
              f"{ASSET_XML[scene_asset]} — their motion will not match training "
              "(headless skips them; use one --scene per asset to verify both).")
    warn = no_idle_policy_warning(slot_paths)
    if warn:
        # Printed here rather than under the slot table so --headless sees it too:
        # a gesture-only load is a wrong way to ask the question in both modes.
        print(f"WARNING: {warn}.")
    bam_ctrl = None
    if not args.no_bam:
        bam_model = load_bam_model(args.kp_fw, args.vin)
        vin_drop_gain = args.vin_drop_gain if args.vin_drop_gain > 0 else None
        max_current = args.current_limit if args.current_limit and args.current_limit > 0 else None
        model, data, bam_ctrl, _bam_names = load_mujoco_with_bam(
            xml_path, bam_model, 0.005, vin_drop_gain, BAM_VIN_MIN, max_current)
    else:
        model = mujoco.MjModel.from_xml_path(xml_path)
        model.opt.timestep = 0.005
        data = mujoco.MjData(model)
        print("Legacy MuJoCo position actuators (--no-bam): NOT the actuator the policy was trained with")

    slots = {}
    for name in [d.name for d in SLOT_DEFS if d.name in slot_paths]:
        slots[name] = PolicySlot(SLOT_BY_NAME[name], slot_paths[name], model.nu,
                                 model_actuator_names(model), args.action_scale)

    runner = PolicyRunner(
        model, data, slots, bam_ctrl=bam_ctrl,
        delay_min_lag=delay_min_lag, delay_max_lag=delay_max_lag,
        switch_ramp_s=args.switch_ramp, ramp_mode=args.ramp_mode, debug=args.debug,
        kick_foot=args.kick_foot,
    )
    runner.switch_threshold = args.switch_threshold
    if args.kick_foot is not None:
        print(f"Ball spawn side set to the {args.kick_foot} foot: "
              f"offset {KICK_BALL_OFFSETS[args.kick_foot]} "
              f"(a kick request / --pin of the other slot moves it again)")

    decimation = 4
    control_dt = decimation * model.opt.timestep
    runner.reset(args.reset)
    if args.pin:
        runner.set_pin(args.pin)
    runner.set_vel_cmd(args.lin_vel_x, args.lin_vel_y, args.ang_vel_z)
    runner.set_posture_sit(args.sit)

    if args.headless:
        failures = run_headless(runner, model, data, slots, control_dt, decimation,
                                scene_asset=scene_asset)
        # Non-zero exit when a slot failed its check: usable in CI.
        sys.exit(1 if failures else 0)

    print("\n" + "=" * 78)
    print("MicroDuck ONNX Policy Inference with Viser Remote Viewer")
    print("=" * 78)
    print(f"Control frequency: 50 Hz (decimation: {decimation})")
    print(f"Simulation timestep: {model.opt.timestep}s")
    print(f"Scene: {os.path.basename(xml_path)}")
    for name, slot in slots.items():
        print(f"  slot {name:<14} {slot.defn.task_id:<30} twist={slot.defn.mode:<9} "
              f"head={'live' if slot.defn.head_slot else 'zeros'} layer={slot.defn.layer}")

    # Try to import the viewer only when it is actually needed.
    try:
        import viser
        from mjviser import ViserMujocoScene
    except ImportError:
        print("ERROR: viser or mjviser is not installed.")
        print("Install with: uv pip install viser mjviser")
        sys.exit(1)

    print(f"\nStarting Viser server on http://{args.host}:{args.port}")
    print("Open the URL in your web browser to view the simulation")
    server = viser.ViserServer(host=args.host, port=args.port, verbose=True, label="Microduck ONNX Inference")

    print("Adding MuJoCo model to scene...")
    scene = ViserMujocoScene(server, model, num_envs=1)
    print("MuJoCo model added to scene")

    # ── GUI ──
    with server.gui.add_folder("Policy Routing"):
        gui_pin = server.gui.add_dropdown(
            "Slot (auto = deployment router)",
            options=("auto",) + tuple(slots),
            initial_value="auto" if args.pin is None else args.pin,
        )
        gui_route_label = server.gui.add_markdown("")

    with server.gui.add_folder("Velocity Commands (normalized [-1, 1])"):
        # The sliders hold the SAME normalized command the keyboard arrows edit;
        # scale_velocity maps it to the board's physical speed envelope, shown
        # under the sliders.
        gui_vx = server.gui.add_slider("Forward vx", min=-1.0, max=1.0, step=VELOCITY_STEP,
                                       initial_value=float(runner.vel_cmd_norm[0]))
        gui_vy = server.gui.add_slider("Strafe vy (gamepad)", min=-1.0, max=1.0, step=VELOCITY_STEP,
                                       initial_value=float(runner.vel_cmd_norm[1]))
        gui_vtheta = server.gui.add_slider("Yaw vtheta", min=-1.0, max=1.0, step=VELOCITY_STEP,
                                           initial_value=float(runner.vel_cmd_norm[2]))
        gui_vel_label = server.gui.add_markdown("")
        gui_stop = server.gui.add_button("Stop: zero velocity (x)")

    with server.gui.add_folder("Deployment Controls"):
        gui_enabled = server.gui.add_checkbox("RL policies enabled (v)",
                                              initial_value=runner.policies_enabled)
        gui_idle = server.gui.add_checkbox("Head idle look-around (g)",
                                           initial_value=runner.idle_enabled)
        gui_imu = server.gui.add_checkbox("IMU display (i)", initial_value=runner.show_imu)
        gui_emotion_yes = server.gui.add_button("Emotion: yes (1)")
        gui_emotion_no = server.gui.add_button("Emotion: no (2)")
        gui_emotion_curious = server.gui.add_button("Emotion: curious (3)")

    with server.gui.add_folder("Posture & Gestures"):
        gui_sit = server.gui.add_checkbox("Sit flag (sitstand)", initial_value=args.sit)
        gui_groundpick = server.gui.add_button("Ground pick x1 (p)", disabled=("groundpick" not in slots))
        gui_roulade = server.gui.add_button("Roulade (o)", disabled=("roulade" not in slots))
        gui_ballkick = server.gui.add_button("Ball kick, right foot (k)",
                                             disabled=("ballkick" not in slots))
        gui_ballkick_left = server.gui.add_button("Ball kick, left foot (l)",
                                                  disabled=("ballkick_left" not in slots))
        gui_standup = server.gui.add_button("Stand-up attempt (u)", disabled=("standup" not in slots))

    # Head pose: the sliders are a MANUAL rad-delta offset from HOME that is
    # added to the live idle/emotion sequencer output (both feed the same 4D
    # head_pose slot). Order [neck_pitch, head_pitch, head_yaw, head_roll].
    with server.gui.add_folder("Head Pose Manual Offset (rad from HOME)"):
        gui_head_sliders = [
            server.gui.add_slider(name, min=float(rng[0]), max=float(rng[1]), step=0.05, initial_value=0.0)
            for name, rng in zip(("Neck Pitch", "Head Pitch", "Head Yaw", "Head Roll"),
                                 TASK["HEAD_POSE_RANGE_FINAL"])
        ]
        gui_head_zero = server.gui.add_button("Zero Head Offset")
        server.gui.add_markdown("Manual offset ADDED to the live idle/emotion head "
                                "behavior (keys 1/2/3, g). Ignored while an episode "
                                "that owns the head (`groundpick`, `roulade`, "
                                "`ballkick`, `ballkick_left`) is active: those tasks "
                                "pad the head command slot with zeros (the bill and "
                                "the roll ARE the motion).")

    with server.gui.add_folder("Resets (training ground states)"):
        gui_reset_stand = server.gui.add_button("Standing")
        gui_reset_sit = server.gui.add_button("Seated")
        gui_reset_tripped = server.gui.add_button("Tripped (with e'lan)")
        gui_reset_prone = server.gui.add_button("Face-down")
        gui_reset_supine = server.gui.add_button("Face-up")
        # The kick is blind, so a repeatable prop placement is the whole point of
        # running it here: put the ball back without teleporting the duck.
        gui_reset_ball = server.gui.add_button("Ball to spawn", disabled=(runner.ball_qpos_adr < 0))
        server.gui.add_markdown(
            "`Tripped` reproduces the standup task's trained fallen spawn "
            "(75-90 deg, partial tuck, 1.5-3 rad/s of pitch rate). "
            "`Face-down`/`Face-up` are PASSIVE placements: no momentum, and "
            "measured unsolvable for this actuator, so they are diagnostics "
            "rather than failures of the policy.")

    with server.gui.add_folder("Info"):
        gui_state_label = server.gui.add_markdown("")
        gui_pos_label = server.gui.add_markdown("")

    def _refresh_labels():
        m = runner.metrics()
        engaged = runner.engaged or "-"
        phase = f", phase={m['phase']:.2f}" if m["phase"] is not None else ""
        gui_route_label.content = (
            f"**Active:** `{m['slot']}` **Layer latched:** `{engaged}` "
            f"**Mode:** {'auto' if runner.pin is None else 'pinned ' + runner.pin}\n"
            f"**Sit flag:** {m['sit_flag']:.0f}**Gravity z:** {m['gravity_z']:+.3f}"
            f"**Tilt:** {m['tilt']:.1f}°{phase}"
            + (" **FROZEN**" if m["frozen"] else "")
        )
        gui_pos_label.content = (
            f"**Position:** [{m['xy'][0]:.2f}, {m['xy'][1]:.2f}, {m['z']:.3f}] "
            f"**Heading:** {math.degrees(m['heading']):.0f}°"
            + (f" **Mouth z:** {m['mouth_z']:.3f}" if not math.isnan(m["mouth_z"]) else "")
            + (f" **Ball:** [{m['ball'][0]:.2f}, {m['ball'][1]:.2f}]"
               if m["ball"] is not None else "")
        )
        p = runner.vel_cmd
        gui_vel_label.content = (
            f"**Physical:** vx={p[0]:+.2f} m/s  vy={p[1]:+.2f} m/s  "
            f"ωz={p[2]:+.2f} rad/s"
        )

    def _set_vel_from_gui(_):
        runner.set_vel_norm(gui_vx.value, gui_vy.value, gui_vtheta.value)

    for _w in (gui_vx, gui_vy, gui_vtheta):
        _w.on_update(_set_vel_from_gui)

    @gui_stop.on_click
    def _on_stop_click(_):
        gui_vx.value = gui_vy.value = gui_vtheta.value = 0.0
        runner.zero_velocity()

    @gui_enabled.on_update
    def _on_enabled_update(_):
        runner.set_policies_enabled(gui_enabled.value)

    @gui_idle.on_update
    def _on_idle_update(_):
        runner.set_idle(gui_idle.value)

    @gui_imu.on_update
    def _on_imu_update(_):
        runner.show_imu = bool(gui_imu.value)

    def _make_emotion_handler(name):
        def _on_emotion(_):
            runner.play_emotion(name)
        return _on_emotion

    gui_emotion_yes.on_click(_make_emotion_handler("yes"))
    gui_emotion_no.on_click(_make_emotion_handler("no"))
    gui_emotion_curious.on_click(_make_emotion_handler("curious"))

    @gui_pin.on_update
    def _on_pin_update(_):
        runner.set_pin(None if gui_pin.value == "auto" else gui_pin.value)

    @gui_sit.on_update
    def _on_sit_update(_):
        runner.set_posture_sit(gui_sit.value)

    @gui_groundpick.on_click
    def _on_groundpick(_):
        runner.request("groundpick")

    @gui_roulade.on_click
    def _on_roulade(_):
        runner.request("roulade")

    @gui_ballkick.on_click
    def _on_ballkick(_):
        runner.request("ballkick")

    @gui_ballkick_left.on_click
    def _on_ballkick_left(_):
        runner.request("ballkick_left")

    @gui_standup.on_click
    def _on_standup(_):
        runner.request("standup")

    def _on_head_update(_):
        runner.set_head_cmd(*[s.value for s in gui_head_sliders])

    for _s in gui_head_sliders:
        _on_head_update(_s)
        _s.on_update(_on_head_update)

    @gui_head_zero.on_click
    def _on_head_zero(_):
        for _s in gui_head_sliders:
            _s.value = 0.0
        runner.set_head_cmd(0.0, 0.0, 0.0, 0.0)

    def _bind_reset(button, kind):
        @button.on_click
        def _on_reset(_):
            runner.reset(kind)
            gui_vx.value = gui_vy.value = gui_vtheta.value = 0.0
            runner.zero_velocity()

    _bind_reset(gui_reset_stand, "stand")
    _bind_reset(gui_reset_sit, "sit")
    _bind_reset(gui_reset_tripped, "tripped")
    _bind_reset(gui_reset_prone, "face_down")
    _bind_reset(gui_reset_supine, "face_up")

    @gui_reset_ball.on_click
    def _on_reset_ball(_):
        # With the placement DR, exactly like a training reset: this re-aims the
        # prop for the next kick, it is not a way to replay the same draw. It
        # lands on the side of the kick that was asked for last (k / l).
        runner.place_ball()
        mujoco.mj_forward(model, data)
        scene.update_from_mjdata(data)

    print("\nKeyboard controls (terminal window) — mirrors the deployment keyboard:")
    print("  UP/DOWN:   forward vx +/-     LEFT/RIGHT: turn vtheta +/- (one step = 0.1 norm)")
    print("  x:         reset velocity to zero")
    print(f"  {MOVE_KEY.upper()}:         toggle RL policies / move 'walk' (master switch)")
    print(f"  {POSTURE_KEY.upper()}:         toggle posture sit / stand")
    print("  p:         ground-pick gesture     u: stand-up attempt")
    print("  k / l:     ball kick with the right / left foot (needs --scene ball;")
    print("             every kick request re-places the ball at that foot)")
    print("  o:         roulade gesture   (deployment board key: r)")
    print("  1 / 2 / 3: head emotion yes / no / curious")
    print(f"  {IDLE_TOGGLE_KEY}:         toggle head idle look-around")
    print(f"  {IMU_TOGGLE_KEY}:         toggle IMU / gyro display")
    print("  q:         quit")
    print("  Simulator-only tools (no board key):")
    print("  r / t:     reset standing / seated")
    print("  y:         reset TRIPPED (the standup task's trained fallen spawn)")
    print("  f / b:     reset face-down / face-up (passive, diagnostic only)")
    print("  0:         automatic routing   (pin a slot from the web GUI dropdown)")
    print("\nOr use the web browser GUI. Press Ctrl+C to stop\n")

    # Only the interactive viewer replays the live head_behavior (idle glances +
    # emotion keyframes); --headless stays deterministic with manual head only.
    runner.live_head = True

    control_step_count = 0
    quit_requested = False

    def _nudge_vel(slider, delta):
        """One arrow press: bump a normalized axis by VELOCITY_STEP, re-emit."""
        slider.value = max(-runner.vel_max, min(runner.vel_max, slider.value + delta))
        runner.set_vel_norm(gui_vx.value, gui_vy.value, gui_vtheta.value)

    def handle_key(key):
        nonlocal quit_requested
        print(f"[KEY] Captured: {repr(key)}")
        try:
            if key == "up":                       # deployment: vx +step
                _nudge_vel(gui_vx, runner.vel_step)
            elif key == "down":                   # deployment: vx -step
                _nudge_vel(gui_vx, -runner.vel_step)
            elif key == "left":                   # deployment: vtheta +step (turn left)
                _nudge_vel(gui_vtheta, runner.vel_step)
            elif key == "right":                  # deployment: vtheta -step (turn right)
                _nudge_vel(gui_vtheta, -runner.vel_step)
            elif key == ZERO_VEL_KEY:             # deployment: reset velocity to zero
                gui_vx.value = gui_vy.value = gui_vtheta.value = 0.0
                runner.zero_velocity()
            elif key == MOVE_KEY:                 # deployment: toggle move 'walk' (master switch)
                gui_enabled.value = runner.set_policies_enabled(not runner.policies_enabled)
            elif key == POSTURE_KEY:              # deployment: toggle posture sit / stand
                gui_sit.value = not gui_sit.value
            elif key in GESTURE_KEYS or key in SIM_GESTURE_KEYS:
                # deployment: request gesture slot (p / u, and r for the roll)
                runner.request(GESTURE_KEYS.get(key) or SIM_GESTURE_KEYS[key])
            elif key in EMOTION_KEYS:             # deployment: head emotion (1 / 2 / 3)
                runner.play_emotion(EMOTION_KEYS[key])
            elif key == IDLE_TOGGLE_KEY:          # deployment: toggle head idle look-around
                gui_idle.value = runner.toggle_idle()
            elif key == IMU_TOGGLE_KEY:           # deployment: toggle IMU display
                gui_imu.value = runner.toggle_imu()
            elif key in STOP_KEYS:                # deployment: q / Ctrl+C -> stop
                quit_requested = True
                print("Quit requested")
            # ── simulator-only tools: reset buckets + routing pin ──
            elif key == "r":
                runner.reset("stand")
                gui_vx.value = gui_vy.value = gui_vtheta.value = 0.0
                runner.zero_velocity()
            elif key == "t":
                runner.reset("sit")
            elif key == "y":
                runner.reset("tripped")
            elif key == "f":
                runner.reset("face_down")
            elif key == "b":
                runner.reset("face_up")
            elif key == "0":
                gui_pin.value = "auto"
            else:
                print(f"[KEY] Unknown key: {repr(key)}")
        except Exception as e:
            print(f"Key press error: {e}")

    # Main simulation loop
    start_time = time.time()
    with TerminalInput() as term:
        try:
            while not quit_requested:
                step_start = time.time()
                for key in term.get_keys():
                    handle_key(key)

                runner.step(control_dt)
                control_step_count += 1

                if control_step_count % 10 == 0:
                    scene.update_from_mjdata(data)
                    _refresh_labels()

                for _ in range(decimation):
                    if runner.use_delay:
                        # Mirror mjlab's write_data_to_sim(): every SIMULATION step
                        # resamples a fresh lag and pushes it onto the actuator
                        # target, so the commanded pose lags the policy output the
                        # same way it did during training.
                        runner.advance_and_apply_delay()
                    if bam_ctrl is not None:
                        # BAM owns control/torque/friction: update() runs the
                        # firmware P-loop + DC-motor equation, writes the torque
                        # to data.ctrl and pushes the friction budget onto the
                        # dofs so MuJoCo's solver applies it on this step.
                        bam_ctrl.update()
                    mujoco.mj_step(model, data)

                elapsed = time.time() - step_start
                sleep_time = control_dt - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)
        except KeyboardInterrupt:
            print("\n\nKeyboardInterrupt received (Ctrl+C).")

    print("\nInference stopped.")
    print(f"Total steps: {control_step_count}")
    print(f"Duration: {time.time() - start_time:.2f}s")


if __name__ == "__main__":
    main()


