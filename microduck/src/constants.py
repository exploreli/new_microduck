# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Marc Duclusaud

from dataclasses import dataclass

import numpy as np

MOTOR_TO_ID = {
    "right_hip_yaw": 5,
    "right_hip_roll": 4,
    "right_hip_pitch": 3,
    "right_knee": 2,
    "right_ankle": 1,
    "left_hip_yaw": 10,
    "left_hip_roll": 9,
    "left_hip_pitch": 8,
    "left_knee": 7,
    "left_ankle": 6,
    "neck_pitch": 12,
    "head_pitch": 11,
    "head_yaw": 13,
    "head_roll": 14,
}

ID_TO_MOTOR = {v: k for k, v in MOTOR_TO_ID.items()}

NEUTRAL_POSE = {
    "right_hip_yaw": float(np.deg2rad(0.0)),
    "right_hip_roll": 0.0873,
    "right_hip_pitch": 0.4579,
    "right_knee": 0.0049,
    "right_ankle": -0.4530,
    "left_hip_yaw": float(np.deg2rad(0.0)),
    "left_hip_roll": -0.0873,
    "left_hip_pitch": -0.4579,
    "left_knee": -0.0049,
    "left_ankle": 0.4530,
    "neck_pitch": 0.3491,
    "head_pitch": 0.3491,
    "head_yaw": float(np.deg2rad(0.0)),
    "head_roll": float(np.deg2rad(0.0)),
}

MOTOR_SIGN = {name: 1.0 for name in MOTOR_TO_ID}

# Hardware zero offsets, in radians. Hardware command = model target * sign + offset.
# These two fixed offsets are part of the user's real leg assembly and must stay.
MOTOR_OFFSET = {name: 0.0 for name in MOTOR_TO_ID}
MOTOR_OFFSET["right_knee"] = float(np.deg2rad(45.0))   # ID 2
MOTOR_OFFSET["left_knee"] = float(np.deg2rad(-45.0))   # ID 7

# Position P Gain (Dynamixel register value)
KP_DEFAULT: int = 400        # ~0.886 Nm/rad in MuJoCo
KP_RL: int = 125             # ~0.277 Nm/rad in MuJoCo
KP_GAIN_PRM: float = 0.0022  # Nm/rad per register unit (for Xl330)

# BAM motor model (bam package, XL330 m6)
BAM_VIN: float = 7.5
BAM_VIN_MIN: float = 6.0
BAM_VOLTAGE_DROP_GAIN: float = 0.2
BAM_MAX_CURRENT: float = 1.75 # XL330 firmware current limit [A]: clips motor torque to ±BAM_MAX_CURRENT * kt

# Overcurrent safety: emergency torque-off when the summed |present_current| of all
# motors stays above OVERCURRENT_CUTOFF_A for OVERCURRENT_DEBOUNCE_TICKS consecutive ticks.
# Goal: cut the robot before a current spike (e.g. all motors snapping during a fall) trips the BMS.
PRESENT_CURRENT_UNIT_A: float = 0.001   # XL330 present_current register unit (1.0 mA/LSB)
OVERCURRENT_CUTOFF_A: float = 15.0      # total pack current threshold (CALIBRATE: below BMS trip, above normal walk peak)
OVERCURRENT_DEBOUNCE_TICKS: int = 2     # consecutive over-threshold ticks before cutting

# Current proxy used when present_current is NOT read (Observer.observe_current = False), so the
# safety needs no extra bus transaction. Reproduces the bam XL330 m6 voltage-controlled model from
# data already read (present_position, present_velocity) and the command target:
#   duty = clip(PROXY_KP * PROXY_ERROR_GAIN * (target - q), ±PROXY_MAX_PWM)
#   I    = (PROXY_VIN * duty - PROXY_KT * dq) / PROXY_R      then |I| capped at BAM_MAX_CURRENT
PROXY_KT: float = 0.366                  # XL330 m6 torque constant [Nm/A]
PROXY_R: float = 2.811                   # XL330 m6 motor resistance [Ohm]
PROXY_VIN: float = BAM_VIN               # supply voltage [V]
PROXY_ERROR_GAIN: float = 0.0028773775   # duty cycle per (kp * rad), XL330 encoder/gain scaling
PROXY_MAX_PWM: float = 1.0               # max duty cycle magnitude
PROXY_KP: int = KP_RL                    # firmware P gain assumed by the proxy (walking regime)
OVERCURRENT_PROXY_DELAY_TICKS: int = 3   # number of ticks to delay the proxy current estimate

# Velocity command limits [m/s, m/s, rad/s], applied centrally to every input source.
# Input sources emit normalized commands in [-1, 1]; scale_velocity() maps them to these.
# Rotation gets a wider range when turning in place (vx = vy = 0) than while translating.
VX_MAX: float = 0.7
VX_MAX_BACKWARD: float = 0.5  # backward (vx < 0) is capped lower than forward
VY_MAX: float = 0.3
VTHETA_MAX_STATIONARY: float = 3.0
VTHETA_MAX_MOVING: float = 1.5

# IMU (GY-BNO080/BNO08x) I2C bus number on the Raspberry Pi
IMU_I2C_BUS: int = 1

# Rotation from TRUNK (body) frame to the IMU SENSOR frame, quaternion (w, x, y, z).
# Under the 61D contract the policy observes trunk-frame IMU terms, so the deployment
# side applies the INVERSE of this rotation to the raw sensor readings:
#   gyro_trunk  = quat_apply_inverse(IMU_MOUNT_QUAT, gyro_sensor)
#   gravity_trk = quat_apply_inverse(body_quat, [0, 0, -1])   (body_quat already trunk frame)
# The mjlab training env bakes no mount rotation either: it randomizes a per-episode
# +-6 deg sensor misalignment instead, whose mean is this exact mount frame.
IMU_MOUNT_QUAT: tuple[float, float, float, float] = (0.7071068, 0.0, 0.7071068, 0.0)

# Observation DoF ordering
OBSERVATION_DOF_ORDER = [
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "neck_pitch",
    "head_pitch",
    "head_yaw",
    "head_roll",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
]

# ---------------------------------------------------------------------------
# 61D policy observation contract (matches mjlab_microduck velocity / stand tasks)
#   obs = base_ang_vel(3) + projected_gravity(3) + joint_pos_rel(N)
#       + joint_vel(N) + last_action(N) + command(3 + 4 + 6)
#   command = twist(3) + head_pose(4) + body_pose(6)
# ---------------------------------------------------------------------------

# Head/neck joints, in the order of the 4D head_pose command slot.
HEAD_JOINT_ORDER = ["neck_pitch", "head_pitch", "head_yaw", "head_roll"]

HEAD_CMD_DIM: int = len(HEAD_JOINT_ORDER)
BODY_CMD_DIM: int = 6

# Limits of the 4D head_pose command, radians DELTA from HOME (= NEUTRAL_POSE).
# Same ranges as the training HEAD_POSE_RANGE_FINAL curriculum target.
HEAD_CMD_LIMITS: tuple[tuple[float, float], ...] = (
    (-1.10, 1.10),   # neck_pitch
    (-1.10, 1.10),   # head_pitch
    (-1.40, 1.40),   # head_yaw
    (-0.31, 0.31),   # head_roll
)

# Total actor observation size built by PolicyMove; loaded ONNX policies must match.
NUM_POLICY_OBS: int = 3 + 3 + 3 * len(OBSERVATION_DOF_ORDER) + 3 + HEAD_CMD_DIM + BODY_CMD_DIM

# ONNX policy files used by the RL slots (src/agents/). The posture / episodic
# ones are optional: a missing file means the slot simply is not registered, so
# a partially trained duck still walks and stands.
WALK_POLICY_NAME: str = "walk.onnx"
# Walking AND lying down are one network here, so the file is a second option
# for the locomotion branch rather than a fifth gesture.
VELSTAND_POLICY_NAME: str = "velstand.onnx"
STAND_POLICY_NAME: str = "stand.onnx"
SITSTAND_POLICY_NAME: str = "sitstand.onnx"
GROUND_PICK_POLICY_NAME: str = "groundpick.onnx"
STANDUP_POLICY_NAME: str = "standup.onnx"
ROULADE_POLICY_NAME: str = "roulade.onnx"
# One network per kicking foot: the 61D observation has no term that could say
# "kick with the other leg", so right and left are two training tasks
# (Mjlab-BallKick-Right / -Left-Microduck) and two files. The bare name is the
# right foot, the id the first kick was shipped under.
BALLKICK_POLICY_NAME: str = "ballkick.onnx"
BALLKICK_LEFT_POLICY_NAME: str = "ballkick_left.onnx"

# Walk / stand routing: the stand policy takes over once the velocity command
# magnitude stays below the threshold for STANDING_SWITCH_DWELL_TICKS ticks, and
# hands back to walk as soon as a command above the threshold appears.
STANDING_SWITCH_THRESHOLD: float = 0.05
STANDING_SWITCH_DWELL_TICKS: int = 25  # 0.5 s at 50 Hz
POLICY_SLOTS: tuple[str, str] = ("walk", "stand")

# Idle (zero-twist) slots in preference order. sitstand SUBSUMES stand: its
# posture flag 0 is the all-zero command the stand policy was trained on, so
# whenever sitstand.onnx exists it takes the idle branch and stand.onnx is the
# fallback for a duck that has only been trained to stand.
IDLE_POLICY_SLOTS: tuple[str, ...] = ("sitstand", "stand")

# One-shot gesture slots, in priority order. The router runs at most one at a
# time and never lets a gesture overlap the locomotion pair.
# the kicks come last of the four: when two presses land in the same tick, the
# gestures with an observable exit (the pick's phase clock, the roll's inversion
# gate) should win over the ones whose only end condition is their own timeout.
# The two feet are two slots because they are two networks; both keep the same
# profile, so the order between them only decides who wins a simultaneous press.
EPISODIC_POLICY_SLOTS: tuple[str, ...] = (
    "groundpick", "roulade", "ballkick", "ballkick_left")

# Fall-recovery slot: top priority, owns the command pipeline until the duck is
# upright again or the attempt times out.
RECOVERY_POLICY_SLOTS: tuple[str, ...] = ("standup",)

# Self-recovering locomotion slots, in preference order. One of these is a single
# network that walks AND gets itself up (Mjlab-VelStand-Microduck): the training
# task is the walk task plus a recovery layer, so its observation distribution
# already contains the duck lying on the ground.
#
# Installing one therefore REPLACES the recovery layer instead of joining it.
# Handing a fallen duck to a second network would interrupt a recovery the
# locomotion policy is already performing, and the 61D it feeds on -- last_action
# above all -- is that policy's own history, not the one standup was trained with.
# The idle branch goes with it: a velstand policy was trained on the walk command
# distribution INCLUDING zero commands, so parking the duck on sitstand/stand would
# take it off the one network that can also stand it back up.
SELF_RECOVERING_POLICY_SLOTS: tuple[str, ...] = ("velstand",)

# ---------------------------------------------------------------------------
# Per-slot command profiles
#   how each policy fills the 13D command vector, and when it is done.
# Deployment mirror of the twist-slot semantics registered in
# mjlab_microduck/tasks/__init__.py: every task keeps the same 61D layout but
# reuses the 3D twist for a different signal.
# ---------------------------------------------------------------------------

# twist = user request (vx, vy, vtheta)
COMMAND_VELOCITY: str = "velocity"
# twist = zeros: the slot never takes a motion request (it was trained with a
# zero or near-zero command, so a non-zero one would be out of distribution)
COMMAND_ZERO: str = "zero"
# twist = [sit_flag, 0, 0] with 0 = STAND and 1 = SIT (SitStandCommand)
COMMAND_POSTURE: str = "posture"
# twist = [cos(2*pi*phi), sin(2*pi*phi), 0]: a phase clock (GroundPickPhaseCommand)
COMMAND_PHASE: str = "phase"

# Trunk-frame projected gravity is -1 upright, 0 on its side, +1 upside down,
# so each threshold below is really a maximum tolerated tilt (-cos(tilt)):
#   -0.5  -> 60 deg of tilt: a walking duck has genuinely fallen
#   -0.26 -> 75 deg: ground pick bows to ~50 deg on purpose, so 60 deg is normal
#    2.0  -> never: fall recovery, being down IS the input
POLICY_FALL_GRAVITY_Z: float = -0.5
GROUND_PICK_FALL_GRAVITY_Z: float = -0.26
STANDUP_FALL_GRAVITY_Z: float = 2.0
# velstand is a recovery policy that also walks: lying on the ground is a state
# it must react to, never a reason to stop thinking.
VELSTAND_FALL_GRAVITY_Z: float = STANDUP_FALL_GRAVITY_Z
# The roulade is the mirror case of the ground pick: the trunk is MEANT to pass
# the fall gate, so the network must never be frozen mid-roll (a frozen policy
# would leave the duck stuck on its back and report the episode as done).
ROULADE_FALL_GRAVITY_Z: float = STANDUP_FALL_GRAVITY_Z

# Router gate for "the duck needs help": looser than every policy freeze gate
# (78 deg), so a ground-pick bow can never trigger a recovery, but reached as
# soon as the duck is on its back, chest or side.
RECOVERY_FALL_GRAVITY_Z: float = -0.2
# A recovery is done once the trunk is within ~25 deg of vertical and stays there.
RECOVERY_UPRIGHT_GRAVITY_Z: float = -0.9
RECOVERY_UPRIGHT_HOLD_S: float = 0.5
# Pause between two recovery attempts, so a duck that is still down does not
# thrash the router between standup and the locomotion layer every tick.
RECOVERY_RETRY_DELAY_S: float = 1.0

# Halfway point of a deliberate roll: trunk tilt past 90 deg. This protects the
# episode from fall recovery while it inverts on purpose. It is NOT a completion
# test: a full roll is unwrapped and only observable in closed-loop simulation.
ROULADE_INVERTED_GRAVITY_Z: float = 0.0


@dataclass(frozen=True)
class CommandProfile:
    """How one policy slot fills the 13D command vector, and when it is done.

    :param mode: how the 3D twist slot is written (COMMAND_* above).
    :param head_slot: feed the 4D head_pose slot from the head_behavior
        sequencer. False where the head IS the task (ground pick trained that
        slot as constant-zero padding), because a glance command would fight
        the gesture.
    :param fall_gravity_z: trunk projected-gravity z above which the network is
        frozen; ``2.0`` disables the freeze.
    :param phase_period_s: gesture clock period [s], training's GP_PERIOD.
    :param gestures: how many full cycles one request runs.
    :param inverted_gravity_z: trunk projected-gravity z at or above which a slot
        that inverts the duck ON PURPOSE counts its roll as having happened.
        Until that happens the ``upright_gravity_z`` exit test stays disarmed, and
        the router keeps the fall-recovery layer away from the episode: an
        untrained gesture passing the fall gate is a fall, a roulade passing it is
        the trick working. None (the default) means "never inverted", which is
        also what makes the recovery preempt the slot.
    :param timeout_s: hard cap on how long the slot may own the pipeline. None
        for a held state (walk / stand / posture), which the router releases on
        a command change rather than on a clock.
    """

    mode: str = COMMAND_VELOCITY
    head_slot: bool = True
    fall_gravity_z: float = POLICY_FALL_GRAVITY_Z
    phase_period_s: float = 0.0
    gestures: int = 1
    inverted_gravity_z: float | None = None
    upright_gravity_z: float | None = None
    upright_hold_s: float = RECOVERY_UPRIGHT_HOLD_S
    timeout_s: float | None = None


# Gesture clock of the ground-pick policy: training's GP_PERIOD. The runtime
# replays one cycle per request, starting at phase 0 = standing, exactly like
# the training play mode (randomize_phase=False).
GROUND_PICK_PERIOD_S: float = 4.0
# Backstop for a gesture that never reports done (a frozen policy mid-bow also
# stops advancing the exit test): the router drops the slot after this long.
GROUND_PICK_TIMEOUT_S: float = GROUND_PICK_PERIOD_S + 2.0
# One standup episode in training is 6 s; the attempt window leaves a little
# room for the settle and then hands the duck back to the locomotion layer.
STANDUP_ATTEMPT_S: float = 8.0
# One roulade episode in training is 5 s (EPISODE_LENGTH_S of the roulade cfg).
# The window is longer because the roll itself starts from a standing spawn here,
# and the backstop is what saves a duck that rolls into a position it cannot get
# out of: the release re-arms the recovery layer, which was held off on purpose
# while the roll was running.
ROULADE_ATTEMPT_S: float = 7.0
# How long the duck stays on the kick network. Unlike every other episodic slot
# a kick has NO observable end: the actor is trained blind to the ball (there is
# no ball sensor on the duck), so nothing in the 61D observation says "the ball
# is gone". The clock is the only exit, which makes it a tuning knob rather than
# a contract number. The reference runtime caps it at 0.5 s (`policy.kick_duration
# = 0.5`, robotd-params fallback_skills) -- against a checkpoint whose swing
# latency they had measured. Start longer here: a freshly trained checkpoint has
# no measured swing time yet, and a window shorter than the wind-up silently
# never touches the ball. It must still stay short, because after the window the
# duck walks again and can chase a ball it cannot see.
KICK_WINDOW_S: float = 2.0

# The nine slots, as mjlab_microduck trained them.
WALK_COMMAND_PROFILE = CommandProfile(mode=COMMAND_VELOCITY)
VELSTAND_COMMAND_PROFILE = CommandProfile(
    mode=COMMAND_VELOCITY,
    # The same wire as walk -- velstand IS the walk task's command distribution,
    # so a velocity request reaches the network untouched and zero commands mean
    # "stand here", which is what makes the idle branch redundant.
    fall_gravity_z=VELSTAND_FALL_GRAVITY_Z,
)
STAND_COMMAND_PROFILE = CommandProfile(mode=COMMAND_ZERO)
SITSTAND_COMMAND_PROFILE = CommandProfile(mode=COMMAND_POSTURE)
GROUND_PICK_COMMAND_PROFILE = CommandProfile(
    mode=COMMAND_PHASE,
    # The training obs pads the head slot with zeros here: the bill is part of
    # the gesture, so idle glances must not be written into it.
    head_slot=False,
    fall_gravity_z=GROUND_PICK_FALL_GRAVITY_Z,
    phase_period_s=GROUND_PICK_PERIOD_S,
    timeout_s=GROUND_PICK_TIMEOUT_S,
)
STANDUP_COMMAND_PROFILE = CommandProfile(
    mode=COMMAND_ZERO,
    # No freeze: the recovery policy is the one that runs while the duck is down.
    fall_gravity_z=STANDUP_FALL_GRAVITY_Z,
    upright_gravity_z=RECOVERY_UPRIGHT_GRAVITY_Z,
    timeout_s=STANDUP_ATTEMPT_S,
)
ROULADE_COMMAND_PROFILE = CommandProfile(
    mode=COMMAND_ZERO,
    # Training pads the 4D head slot and the 6D body slot with zeros: the roll IS
    # the gesture, an idle glance written into the head slot would fight it.
    head_slot=False,
    # No freeze: the trunk goes past every tilt gate by design.
    fall_gravity_z=ROULADE_FALL_GRAVITY_Z,
    # Done on the clock, not when the trunk first stands up: the 290-310 deg
    # partial-roll optimum used to hand control back before the final 2π.
    inverted_gravity_z=ROULADE_INVERTED_GRAVITY_Z,
    timeout_s=ROULADE_ATTEMPT_S,
)
BALLKICK_COMMAND_PROFILE = CommandProfile(
    mode=COMMAND_ZERO,
    # Padded with zeros in training, like the roll: the head takes no part in the
    # kick and the body_pose slot is keep-alive only.
    head_slot=False,
    # The ordinary walk gate: the kick task KEEPS training's fell_over height
    # termination (it never lies down), so a swing that tips the trunk past 60 deg
    # is a lost kick, and freezing the network there and handing the duck back to
    # the locomotion / recovery layers is the right response -- unlike the roll,
    # which passes the gate on purpose.
    fall_gravity_z=POLICY_FALL_GRAVITY_Z,
    # No exit test at all (see KICK_WINDOW_S): no upright gate either, because the
    # duck is upright from the first tick of a kick and would release the slot
    # before the leg ever moved.
    timeout_s=KICK_WINDOW_S,
)
# The left foot's kick: the SAME profile object, on purpose. Nothing a
# CommandProfile declares is foot-specific (command wire, head padding, tilt
# gate, window) -- the two feet differ only in the weights, so retuning the kick
# window has to change both. Kept as a separate name because POLICY_SLOT_SPECS
# maps a slot to an attribute, and the viewer mirrors that mapping one for one.
BALLKICK_LEFT_COMMAND_PROFILE: CommandProfile = BALLKICK_COMMAND_PROFILE


# ---------------------------------------------------------------------------
# Head idle look-around (head_behavior keyframe sequencer -> head_pose command)
# ---------------------------------------------------------------------------

# Seconds without a velocity command before idle glances start.
HEAD_IDLE_DELAY_S: float = 2.0
# Glance amplitude envelope, radians (deltas from HOME), per HEAD_JOINT_ORDER.
HEAD_IDLE_RANGE: tuple[tuple[float, float], ...] = (
    (-0.10, 0.20),   # neck_pitch
    (-0.15, 0.15),   # head_pitch
    (-0.50, 0.50),   # head_yaw
    (-0.10, 0.10),   # head_roll
)
# First-order smoothing time constant [s] toward the glance target (ease in/out).
HEAD_IDLE_TAU_S: float = 0.35
# Max commanded angular rate toward a glance target [rad/s].
HEAD_IDLE_MAX_RATE: float = 0.8
# Hold time once a glance target is reached, before picking a new one [s].
HEAD_IDLE_HOLD_S: tuple[float, float] = (0.4, 1.5)
# Probability that a glance goes back to the neutral (HOME) pose instead of a new offset.
HEAD_IDLE_NEUTRAL_PROB: float = 0.35