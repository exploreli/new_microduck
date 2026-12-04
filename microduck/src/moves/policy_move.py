# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Marc Duclusaud

"""Generic RL policy move for the 61D observation contract.

One class drives every RL slot (walk / velstand / stand / sitstand / groundpick /
standup / roulade / ballkick / ballkick_left); the difference is a
:class:`CommandProfile` telling it how to fill the 13D command vector and when the
episode is over. The scheduler
routes between the slots (see Scheduler / PolicyRouter). Contract built here:

    obs = base_ang_vel(3) + projected_gravity(3) + joint_pos_rel(N)
        + joint_vel(N) + last_action(N) + command(13)          -> 61D
    command = twist(3) + head_pose(4) + body_pose(6)

* both IMU terms are in the TRUNK body frame — the deployment contract matches
  mjlab's ``projected_gravity_b`` / ``base_ang_vel_b``, with no BNO080 mount
  quaternion baked in (training randomizes a +-6 deg per-env misalignment whose
  mean is this frame instead);
* the twist slot is reinterpreted per task, exactly as registered in
  mjlab_microduck/tasks: a velocity request (walk), zeros (stand / standup /
  ballkick / ballkick_left), a binary sit flag (sitstand) or a phase clock
  (ground pick);
* the head_pose slot carries 4D rad *deltas from HOME*, in HEAD_JOINT_ORDER,
  produced by the head_behavior sequencer — except on the slots that own the
  head and were trained with that slot padded with zeros;
* body_pose is a keep-alive slot fed with zeros (training ranges are ~0).

Two slots deliberately take the trunk past the fall gate: the standup recovery
(because being down is its input) and the roulade (because rolling over IS the
trick). Both run with the tilt guard disabled; only the roulade arms its upright
exit once the roll has passed its halfway point. The ball kick is the opposite
case: it never leaves the ground, never reports an exit, and ends on its clock
alone, because a blind-to-the-ball actor cannot say when the ball is gone.

The two kick slots are that same case twice: right and left foot are two trained
networks (the 61D has no term that could carry "which leg"), so they are two
slots with two files and two buttons, sharing one CommandProfile object.

velstand is a third case again: the same freeze rule as standup (never) and the
same wire as walk (the raw velocity request), because it was trained as the walk
task plus a recovery layer. One network therefore covers both jobs, and the
router stops offering the other two slots while its file is installed.
"""

import math

import onnxruntime as ort
from pathlib import Path

from constants import (
    BALLKICK_COMMAND_PROFILE,
    BALLKICK_LEFT_COMMAND_PROFILE,
    BALLKICK_LEFT_POLICY_NAME,
    BALLKICK_POLICY_NAME,
    BODY_CMD_DIM,
    COMMAND_PHASE,
    COMMAND_POSTURE,
    COMMAND_VELOCITY,
    GROUND_PICK_COMMAND_PROFILE,
    GROUND_PICK_POLICY_NAME,
    HEAD_CMD_DIM,
    HEAD_JOINT_ORDER,
    IMU_MOUNT_QUAT,
    KP_DEFAULT,
    KP_RL,
    MOTOR_TO_ID,
    NEUTRAL_POSE,
    NUM_POLICY_OBS,
    OBSERVATION_DOF_ORDER,
    ROULADE_COMMAND_PROFILE,
    ROULADE_POLICY_NAME,
    SITSTAND_COMMAND_PROFILE,
    SITSTAND_POLICY_NAME,
    STANDUP_COMMAND_PROFILE,
    STANDUP_POLICY_NAME,
    STAND_COMMAND_PROFILE,
    STAND_POLICY_NAME,
    VELSTAND_COMMAND_PROFILE,
    VELSTAND_POLICY_NAME,
    WALK_COMMAND_PROFILE,
    WALK_POLICY_NAME,
    CommandProfile,
)
from controller import ControllerProtocol
from imu_reader import imu_quat_to_body, quat_apply_inverse
from observer import Observation
from moves.head_behavior import get_head_command
from moves.move import MotorCommand, Move, MoveState


# Set to True to log motor positions and voltages during the policy move
# Note: requires to set observe_voltage = True in the Observer to log voltages
LOGGING = False

# Task ids the nine slots come from, for the contract error messages.
TASK_IDS = (
    "Mjlab-Velocity-Microduck",
    # The walk task with the recovery layer built in: same observation contract,
    # same command wire, one more place the duck can be born.
    "Mjlab-VelStand-Microduck",
    "Mjlab-Stand-Microduck",
    "Mjlab-SitStand-Microduck",
    "Mjlab-GroundPick-Microduck",
    "Mjlab-StandUp-Microduck",
    "Mjlab-Roulade-Microduck",
    # One id per foot: the kick is trained twice, mirrored in the weights rather
    # than in an observation term (the actor never sees the ball).
    "Mjlab-BallKick-Right-Microduck",
    "Mjlab-BallKick-Left-Microduck",
)

# Every RL slot: (router slot name, ONNX file, command profile). Mirrors the
# registry on the training side.
POLICY_SLOT_SPECS: tuple[tuple[str, str, CommandProfile], ...] = (
    ("walk", WALK_POLICY_NAME, WALK_COMMAND_PROFILE),
    # A second locomotion candidate, not a second gesture: see
    # constants.SELF_RECOVERING_POLICY_SLOTS for what installing it switches off.
    ("velstand", VELSTAND_POLICY_NAME, VELSTAND_COMMAND_PROFILE),
    ("stand", STAND_POLICY_NAME, STAND_COMMAND_PROFILE),
    ("sitstand", SITSTAND_POLICY_NAME, SITSTAND_COMMAND_PROFILE),
    ("groundpick", GROUND_PICK_POLICY_NAME, GROUND_PICK_COMMAND_PROFILE),
    ("standup", STANDUP_POLICY_NAME, STANDUP_COMMAND_PROFILE),
    ("roulade", ROULADE_POLICY_NAME, ROULADE_COMMAND_PROFILE),
    ("ballkick", BALLKICK_POLICY_NAME, BALLKICK_COMMAND_PROFILE),
    # The other foot: own file, same profile, own button (see main.GESTURE_KEYS).
    ("ballkick_left", BALLKICK_LEFT_POLICY_NAME, BALLKICK_LEFT_COMMAND_PROFILE),
)


def trunk_projected_gravity(obs: Observation) -> list[float] | None:
    """Projected gravity in the trunk frame, or None when no attitude is known.

    Shared with the router: "is the duck down?" and "is it upright again?" are
    the same trunk-frame measurement the policies are frozen on.
    """
    if len(obs.robot_state.body_quat) == 4:
        return quat_apply_inverse(obs.robot_state.body_quat, [0.0, 0.0, -1.0])
    if len(obs.robot_state.quat) == 4:
        # No body conversion available: derive it from the sensor attitude so
        # the mount rotation is still applied exactly once.
        return quat_apply_inverse(
            imu_quat_to_body(obs.robot_state.quat), [0.0, 0.0, -1.0]
        )
    return None


class PolicyMove(Move):
    """Run an RL policy trained in simulation on the 61D observation contract.

    :param onnx_name: policy file name inside ``src/agents`` (one of the slot
        names in POLICY_SLOT_SPECS).
    :param controller: used to switch gains (KP_RL / KP_DEFAULT) when available.
    :param action_scale: multiplier applied to the raw policy action.
    :param profile: how this slot fills the 13D command vector, when it may be
        frozen, and when its episode is done. Defaults to the walk profile (the
        raw twist request is forwarded to the network).
    """

    def __init__(
        self,
        onnx_name: str = WALK_POLICY_NAME,
        controller: ControllerProtocol | None = None,
        action_scale: float = 1.0,
        profile: CommandProfile | None = None,
    ) -> None:
        super().__init__()
        self._onnx_name = onnx_name
        self._controller = controller
        self.profile = WALK_COMMAND_PROFILE if profile is None else profile
        self.action_scale = action_scale

        # Startup ramp: interpolate every joint to the policy default pose before
        # handing control to the network, then switch to the RL gains.
        self._startup_duration_s = 1.5
        self._startup_start_s: float | None = None
        self._startup_pose: dict[str, float] = {}

        self._ort_session: ort.InferenceSession | None = None

        # Loading is deferred to preload()/on_start(), so a missing or stale policy
        # file never crashes the scheduler at construction time. Until the network
        # is loaded, the pose defaults fall back to NEUTRAL_POSE.
        self._default_pose: dict[str, float] = dict(NEUTRAL_POSE)
        self._startup_joint_names = list(OBSERVATION_DOF_ORDER)
        self._last_action = [0.0] * len(OBSERVATION_DOF_ORDER)

        # Episode clock, started when the ramp hands over (phase-mode gestures
        # then begin at phase 0 from the trained standing pose, like play mode
        # with randomize_phase=False) and the upright settle timer of a recovery.
        self._run_start_s: float | None = None
        self._upright_since_s: float | None = None
        # Whether a deliberate roll has passed its halfway point (profile
        # inverted_gravity_z); gates the upright exit of the roulade slot.
        self._inversion_seen = False
        self._finished = False

        # Safety parameters come from the profile (CommandProfile.fall_gravity_z)

        # Logging
        self.position = {name: [] for name in MOTOR_TO_ID}
        self.voltage = {name: [] for name in MOTOR_TO_ID}

    @property
    def policy_name(self) -> str:
        """ONNX file name of this slot, as advertised to the router."""
        return self._onnx_name

    @property
    def ready(self) -> bool:
        """True once the ONNX policy is loaded and validated against the contract."""
        return self._ort_session is not None

    @property
    def _projected_gravity_z_threshold(self) -> float:
        """Trunk projected-gravity z above which the network is frozen."""
        return self.profile.fall_gravity_z

    @property
    def finished(self) -> bool:
        """True when the slot's episode is over and the router may hand over.

        Only meaningful for the slots that have an end condition (a gesture or a
        recovery): the held slots (walk / stand / sitstand) stay selectable as
        long as the router wants them.
        """
        return self._finished

    @property
    def episode_duration_s(self) -> float | None:
        """Planned episode length [s], None for a held slot."""
        profile = self.profile
        if profile.mode == COMMAND_PHASE and profile.phase_period_s > 0.0:
            return profile.phase_period_s * max(1, profile.gestures)
        return profile.timeout_s

    @staticmethod
    def is_installed(onnx_name: str) -> bool:
        """True if the policy file exists in ``src/agents``."""
        return Path(f"src/agents/{onnx_name}").exists()

    # ------------------------------------------------------------------
    # Policy loading and contract validation

    def preload(self) -> None:
        """Load the ONNX session before the control loop starts."""
        self._load_policy()

    def _load_policy(self) -> None:
        if self._ort_session is not None:
            return

        path = f"src/agents/{self._onnx_name}"
        self._ort_session = ort.InferenceSession(path)
        input_name = self._ort_session.get_inputs()[0].name
        input_dim = int(self._ort_session.get_inputs()[0].shape[-1])

        # Reference pose: read from ONNX metadata, and check the joint ordering.
        meta = self._ort_session.get_modelmeta().custom_metadata_map
        names = meta["joint_names"].split(",")
        positions = [float(v) for v in meta["default_joint_pos"].split(",")]
        if names != OBSERVATION_DOF_ORDER:
            raise ValueError(
                f"{path}: ONNX joint_names order does not match OBSERVATION_DOF_ORDER: "
                f"{names} != {OBSERVATION_DOF_ORDER}"
            )
        if input_dim != NUM_POLICY_OBS:
            raise ValueError(
                f"{path}: policy input is {input_dim}D but the deployment builds "
                f"{NUM_POLICY_OBS}D (trunk-frame IMU + 13D command). The legacy 51D "
                "policies are not compatible with the 61D contract: retrain with "
                f"mjlab_microduck ({', '.join(TASK_IDS)})."
            )

        self._input_name = input_name
        self._default_pose = dict(zip(names, positions))
        self._startup_joint_names = [name for name in MOTOR_TO_ID if name in self._default_pose]
        self._last_action = [0.0] * len(OBSERVATION_DOF_ORDER)

    # ------------------------------------------------------------------
    # Move lifecycle

    def on_start(self, obs: Observation, command: MotorCommand) -> None:
        self._load_policy()

        if self._startup_start_s is None:
            self._startup_start_s = obs.robot_state.time_s
            self._startup_pose = {
                name: obs.robot_state.motor_positions.get(name, command.target_angles.get(name, 0.0))
                for name in self._startup_joint_names
            }
            self._last_action = [0.0] * len(OBSERVATION_DOF_ORDER)

        elapsed_s = max(0.0, obs.robot_state.time_s - self._startup_start_s)
        progress = min(elapsed_s / self._startup_duration_s, 1.0)
        smooth_progress = progress * progress * (3.0 - 2.0 * progress)

        for name in self._startup_joint_names:
            start = self._startup_pose[name]
            target = self._default_pose[name]
            command.target_angles[name] = start + (target - start) * smooth_progress

        if progress >= 1.0:
            if self._controller is not None:
                ids = list(MOTOR_TO_ID.values())
                self._controller.sync_write_kp(ids, [KP_RL] * len(ids))
            self._startup_start_s = None
            self._startup_pose = {}
            # Rebuild the action history from the pose we just reached, so the
            # first network call after a policy switch is not fed a stale prior.
            self._sync_last_action(obs)
            # The episode clock starts with the hand-over: phase 0 then matches
            # the standing reset state the gesture tasks were trained on.
            self._run_start_s = obs.robot_state.time_s
            self._upright_since_s = None
            self._inversion_seen = False
            self._finished = False
            self.state = MoveState.ACTIVE

    def step(self, obs: Observation, command: MotorCommand) -> None:
        # Trunk-frame projected gravity: upright gives z ~ -1, a fall brings it
        # above the threshold. In that case the policy is frozen and the neutral
        # pose composed by the scheduler takes over.
        gravity_trunk = self._trunk_projected_gravity(obs)
        if gravity_trunk is None:
            return  # No fresh IMU sample: do not feed the policy garbage.
        if gravity_trunk[2] > self.profile.fall_gravity_z:
            self._note_frozen()
            return

        input_obs = self.build_observation(obs)
        ort_inputs = {self._input_name: [input_obs]}
        action = self._ort_session.run(None, ort_inputs)[0][0]
        self._last_action = action.tolist()

        # Update command
        for i, name in enumerate(OBSERVATION_DOF_ORDER):
            command.target_angles[name] = self._default_pose[name] + action[i] * self.action_scale

        self._update_episode(obs, gravity_trunk[2])

        # Log positions and voltages
        if LOGGING:
            for name in MOTOR_TO_ID.keys():
                self.position[name].append(obs.robot_state.motor_positions[name])
                self.voltage[name].append(obs.robot_state.motor_voltages[name])

    def on_stop(self, obs: Observation, command: MotorCommand) -> None:
        self._startup_start_s = None
        self._startup_pose = {}
        self._run_start_s = None
        self._upright_since_s = None
        self._inversion_seen = False
        self._finished = False
        self._last_action = [0.0] * len(OBSERVATION_DOF_ORDER)
        if self._controller is not None:
            ids = list(MOTOR_TO_ID.values())
            self._controller.sync_write_kp(ids, [KP_DEFAULT] * len(ids))
        self.state = MoveState.INACTIVE

        # Save json logs
        if LOGGING:
            import json
            with open("walk_log.json", "w") as f:
                json.dump({
                    "position": self.position,
                    "voltage": self.voltage,
                }, f, indent=4)

    # ------------------------------------------------------------------
    # Observation

    def build_observation(self, obs: Observation) -> list[float]:
        """Build the 61D policy observation from the robot state."""
        input_obs: list[float] = []

        # IMU data in the TRUNK frame. The gyro comes from the sensor frame, so it
        # is un-rotated by the mount quaternion exactly once (the "double rotation"
        # trap: doing it again through body_quat would flip the sign of the yaw).
        gravity_trunk = self._trunk_projected_gravity(obs)
        if gravity_trunk is None:
            raise RuntimeError("Cannot build the policy observation: no IMU attitude available.")
        input_obs.extend(quat_apply_inverse(IMU_MOUNT_QUAT, obs.robot_state.gyro))
        input_obs.extend(gravity_trunk)

        # Motor positions relative to the policy default pose
        for name in OBSERVATION_DOF_ORDER:
            input_obs.append(obs.robot_state.motor_positions[name] - self._default_pose[name])

        # Motor velocities
        for name in OBSERVATION_DOF_ORDER:
            input_obs.append(obs.robot_state.motor_velocities[name])

        # Last action
        input_obs.extend(self._last_action)

        # 13D command: twist(3) + head_pose(4) + body_pose(6)
        input_obs.extend(self._twist_command(obs))
        head_cmd = self._head_command(obs)
        input_obs.extend(head_cmd)
        input_obs.extend([0.0] * BODY_CMD_DIM)

        if len(input_obs) != NUM_POLICY_OBS:
            raise RuntimeError(
                f"Built observation has {len(input_obs)} entries, expected {NUM_POLICY_OBS}"
            )
        return input_obs

    def _twist_command(self, obs: Observation) -> list[float]:
        """Fill the 3D twist slot according to the slot's command profile."""
        profile = self.profile

        if profile.mode == COMMAND_VELOCITY:
            velocity = obs.user_input.velocity
            return [
                velocity.get("vx", 0.0),
                velocity.get("vy", 0.0),
                velocity.get("vtheta", 0.0),
            ]

        if profile.mode == COMMAND_POSTURE:
            # SitStandCommand: the observed command is the raw binary flag, the
            # ~ramp_s glide toward the other posture is what the network learnt
            # to produce by itself when the flag flips.
            return [1.0 if getattr(obs.user_input, "posture_sit", False) else 0.0, 0.0, 0.0]

        if profile.mode == COMMAND_PHASE:
            # GroundPickPhaseCommand: one cycle per activation, starting at phase
            # 0 = standing (the training play-mode convention).
            period = profile.phase_period_s or 1.0
            phase = (self._elapsed_s(obs) / period) % 1.0
            angle = 2.0 * math.pi * phase
            return [math.cos(angle), math.sin(angle), 0.0]

        # COMMAND_ZERO: this slot never takes a motion request. It was trained
        # with a zero (or near-zero) command, so anything else is out of
        # distribution; requests are handled by the router switching slots.
        return [0.0, 0.0, 0.0]

    def _head_command(self, obs: Observation) -> list[float]:
        """4D head_pose command (rad delta from HOME) published by head_behavior.

        Slots that own the head were trained with this term replaced by zero
        padding, so they must keep it at zero: an idle glance written there would
        fight the gesture.

        Otherwise, falls back to the measured neck offsets when the sequencer has
        not been updated this tick (e.g. a scheduler built without the head
        behavior hook), so the slot always carries HEAD_CMD_DIM values and never
        contradicts the pose the servos are actually holding.
        """
        if not self.profile.head_slot:
            return [0.0] * HEAD_CMD_DIM
        try:
            head_cmd = get_head_command()
        except Exception as exc:  # pragma: no cover - defensive
            print(f"Warning: head command slot unreadable ({exc}), using measured pose", flush=True)
            head_cmd = None
        if head_cmd is not None and len(head_cmd) == HEAD_CMD_DIM:
            return head_cmd
        return [
            obs.robot_state.motor_positions.get(name, NEUTRAL_POSE[name]) - NEUTRAL_POSE[name]
            for name in HEAD_JOINT_ORDER
        ]

    # ------------------------------------------------------------------
    # Episode bookkeeping (gestures and fall recovery)

    def _elapsed_s(self, obs: Observation) -> float:
        """Seconds since the network took over, 0.0 before the hand-over."""
        if self._run_start_s is None:
            return 0.0
        return max(0.0, obs.robot_state.time_s - self._run_start_s)

    def _note_frozen(self) -> None:
        """The tilt guard stopped the network: an episodic slot is over.

        Held slots keep their state (the router releases them on a command
        change), so only slots with a timeout report completion here.
        """
        if self.profile.timeout_s is not None:
            self._finished = True

    def _update_episode(self, obs: Observation, gravity_z: float) -> None:
        """Evaluate the profile's end conditions for this tick."""
        profile = self.profile
        if self._run_start_s is None:
            return
        elapsed_s = self._elapsed_s(obs)

        # Gesture: the phase clock has covered the requested number of cycles.
        if profile.mode == COMMAND_PHASE and profile.phase_period_s > 0.0:
            if elapsed_s >= profile.phase_period_s * max(1, profile.gestures):
                self._finished = True

        # Recovery: done once the trunk has been upright, and stayed upright,
        # for upright_hold_s. A slot that inverts the duck on purpose first has
        # to prove the roll happened, or its standing spawn would already pass.
        if profile.upright_gravity_z is not None and self._inversion_armed(gravity_z):
            if gravity_z <= profile.upright_gravity_z:
                if self._upright_since_s is None:
                    self._upright_since_s = obs.robot_state.time_s
                elif obs.robot_state.time_s - self._upright_since_s >= profile.upright_hold_s:
                    self._finished = True
            else:
                self._upright_since_s = None

        # Hard backstop for both: a gesture that never completes (a policy
        # stuck mid-bow, a duck that cannot get up) must not own the pipeline.
        if profile.timeout_s is not None and elapsed_s >= profile.timeout_s:
            self._finished = True

    def _inversion_armed(self, gravity_z: float) -> bool:
        """Whether the upright exit test may run for this slot.

        A profile with no inverted gate is never meant to end up on its back, so
        it is armed from the first tick (this is the standup recovery). A roulade
        spawns standing and only earns its exit once the trunk has passed the
        halfway point of the roll, otherwise the episode would be over before the
        duck ever left the ground.
        """
        gate = self.profile.inverted_gravity_z
        if gate is None:
            return True
        if not self._inversion_seen and gravity_z >= gate:
            self._inversion_seen = True
        return self._inversion_seen

    def _trunk_projected_gravity(self, obs: Observation) -> list[float] | None:
        """Projected gravity in the trunk frame (see trunk_projected_gravity)."""
        return trunk_projected_gravity(obs)

    def _sync_last_action(self, obs: Observation) -> None:
        """Rebuild the action history from the measured pose: (q - q_default) / scale."""
        scale = self.action_scale or 1.0
        self._last_action = [
            (obs.robot_state.motor_positions.get(name, self._default_pose[name])
             - self._default_pose[name]) / scale
            for name in OBSERVATION_DOF_ORDER
        ]


def build_policy_moves(controller: ControllerProtocol | None = None) -> dict[str, PolicyMove]:
    """Instantiate the RL slots whose policy file is installed.

    A duck that has only been trained to walk therefore only registers walk:
    PolicyRouter falls back to the slots that exist.
    """
    moves: dict[str, PolicyMove] = {}
    for slot, name, profile in POLICY_SLOT_SPECS:
        if PolicyMove.is_installed(name):
            moves[slot] = PolicyMove(name, controller=controller, profile=profile)
    return moves
