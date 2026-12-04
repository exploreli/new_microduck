# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Marc Duclusaud

import time
import math
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Optional


from constants import (
    MOTOR_TO_ID,
    BAM_MAX_CURRENT,
    OVERCURRENT_CUTOFF_A,
    OVERCURRENT_DEBOUNCE_TICKS,
    OVERCURRENT_PROXY_DELAY_TICKS,
    PROXY_KT,
    PROXY_R,
    PROXY_VIN,
    PROXY_ERROR_GAIN,
    PROXY_MAX_PWM,
    PROXY_KP,
    EPISODIC_POLICY_SLOTS,
    IDLE_POLICY_SLOTS,
    RECOVERY_FALL_GRAVITY_Z,
    RECOVERY_POLICY_SLOTS,
    RECOVERY_RETRY_DELAY_S,
    SELF_RECOVERING_POLICY_SLOTS,
    STANDING_SWITCH_DWELL_TICKS,
    STANDING_SWITCH_THRESHOLD,
    POLICY_SLOTS,
)
from controller import ControllerProtocol
from imu_reader import imu_quat_to_body
from observer import Observer, Observation
from input.input_source import InputSource, UserInput, scale_velocity
from moves.head_behavior import get_sequencer
from moves.move import MotorCommand, Move, MoveState
from moves.policy_move import PolicyMove, build_policy_moves, trunk_projected_gravity
from moves.rotate_head import RotateHeadMove
from moves.squat import SquatMove

if TYPE_CHECKING:
    from moves.head_behavior import HeadBehaviorSequencer


class PolicyRouter:
    """Pick which RL policy slot owns the command pipeline, one layer at a time.

    Three layers, highest priority first:

    1. *fall recovery* (standup): engages on its own as soon as the trunk passes
       the fall gate (or on an explicit request) and keeps the pipeline until the
       duck has been upright for a moment or the attempt times out. A duck that
       is still down gets another attempt, spaced by RECOVERY_RETRY_DELAY_S.
       The automatic half of that rule is held off while an episode that is
       *meant* to invert the duck (a roulade) is running, see
       ``_episode_allows_inversion``;
    2. *gestures* (ground pick, roulade, ball kick): one request latches one full
       episode, so a single press survives the walk/idle switching underneath it;
    3. *locomotion* (walk versus the idle posture slot): routing on velocity
       command magnitude, described below.

    A SELF_RECOVERING_POLICY_SLOTS file (velstand) collapses layers 1 and 3 onto
    itself: that one network was trained to walk AND to get up, so it takes both
    locomotion branches (there is no idle posture to switch to) and standup stops
    being routed. Two networks cannot trade a half-finished recovery: the 61D each
    one feeds on carries its own last_action, and the duck is lying in the middle
    of the observation the locomotion policy was trained on.

    The locomotion layer mirrors robotd's DEFAULT_STANDING_THRESHOLD behaviour:
    an idle command keeps the robot standing through the idle slot (sitstand when
    it is installed, otherwise stand), any command above the threshold hands
    control back to the walk policy immediately. Switching *into* standing
    requires the request to persist for `dwell_ticks` (hysteresis against stick
    drift), while switching back to walking is instantaneous.

    The user's own toggle stays authoritative: the router only runs when the raw
    input asks for at least one policy slot, and clears every slot otherwise. It
    only ever edits the policy slots, and never activates two of them at once —
    the incoming move waits for the outgoing one to finish its STOPPING
    transition.
    """

    def __init__(
        self,
        moves: dict[str, Move],
        slots: tuple[str, ...] | None = None,
        threshold: float = STANDING_SWITCH_THRESHOLD,
        dwell_ticks: int = STANDING_SWITCH_DWELL_TICKS,
        idle_slots: tuple[str, ...] = IDLE_POLICY_SLOTS,
        episodic_slots: tuple[str, ...] = EPISODIC_POLICY_SLOTS,
        recovery_slots: tuple[str, ...] = RECOVERY_POLICY_SLOTS,
        self_recovering_slots: tuple[str, ...] = SELF_RECOVERING_POLICY_SLOTS,
        fall_gravity_z: float = RECOVERY_FALL_GRAVITY_Z,
    ) -> None:
        self._moves = moves
        configured = tuple(slots if slots is not None else POLICY_SLOTS)
        self._slots = tuple(slot for slot in configured if slot in moves)
        self._idle_slots = tuple(slot for slot in idle_slots if slot in moves)
        self._episodic_slots = tuple(slot for slot in episodic_slots if slot in moves)
        self._recovery_slots = tuple(slot for slot in recovery_slots if slot in moves)
        # Filled by the install check below, so it has to exist first.
        self._installed: dict[str, bool] = {}
        # "RL locomotion on" is the user's walk toggle (main.MOVE_KEYS), and that
        # key names a slot which may not even be installed: a duck trained with
        # velstand.onnx only has no walk.onnx to press. The switch is therefore
        # read off the CONFIGURED pair plus every self-recovering candidate, while
        # the slots _publish may edit stay the ones that actually exist.
        self._enable_slots = tuple(dict.fromkeys(
            configured + tuple(slot for slot in self_recovering_slots if slot in moves)
        ))
        self._self_recovering = self._first_installed(
            tuple(slot for slot in self_recovering_slots if slot in moves)
        )
        # One network for every locomotion job: the pair collapses onto it and the
        # two layers it replaces (idle posture, standup) stop being routed.
        if self._self_recovering is not None:
            self._slots = (self._self_recovering,)
            self._idle_slots = ()
            self._recovery_slots = ()
        # Everything the router may name, highest layer last. The configured pair
        # is included even when a file is missing: pressing 'v' on a duck that has
        # no walk.onnx must not leave that name in active_moves next to the slot
        # the router picked instead (velstand). Only registered moves are checked
        # for the mutual exclusion below.
        self._all_slots = tuple(dict.fromkeys(
            self._enable_slots + self._slots
            + self._idle_slots + self._episodic_slots + self._recovery_slots
        ))
        self._threshold = threshold
        self._dwell_ticks = max(1, dwell_ticks)
        self._fall_gravity_z = fall_gravity_z
        self._selected: str | None = None
        self._candidate: str | None = None
        self._candidate_ticks = 0
        # Slot latched by an episode (gesture or recovery), and the request
        # counters already consumed for each one-shot slot.
        self._engaged: str | None = None
        self._seen_requests: dict[str, int] = {}
        self._retry_after_s = float("-inf")

    @property
    def selected(self) -> str | None:
        return self._selected

    @property
    def engaged(self) -> str | None:
        """Slot currently running an episode above the locomotion layer."""
        return self._engaged

    def route(self, obs: Observation) -> None:
        if not self._all_slots:
            return

        active = obs.user_input.active_moves
        if not (active & set(self._enable_slots)):
            # Policies switched off by the user: nothing automatic, and pending
            # gesture requests are dropped instead of banked for later.
            active.difference_update(self._all_slots)
            self._selected = None
            self._candidate = None
            self._candidate_ticks = 0
            self._engaged = None
            self._retry_after_s = float("-inf")
            self._sync_requests(obs)
            return

        chosen = self._route_recovery(obs)
        if chosen is None:
            chosen = self._route_gesture(obs)
        if chosen is None and self._engaged is None:
            chosen = self._route_locomotion(obs)

        self._publish(active, chosen)

    # ------------------------------------------------------------------
    # Layer 1: fall recovery
    #
    # Empty `self._recovery_slots` switches this layer off, which is exactly what
    # a self-recovering locomotion slot asks for: its own policy keeps running
    # through a fall, so there is no episode to hand over.

    def _route_recovery(self, obs: Observation) -> str | None:
        slot = self._first_installed(self._recovery_slots)
        if slot is None:
            return None

        if self._engaged == slot:
            if getattr(self._moves[slot], "finished", False):
                self._release(slot, obs)
                self._retry_after_s = obs.robot_state.time_s + RECOVERY_RETRY_DELAY_S
                return None
            return slot

        if obs.robot_state.time_s < self._retry_after_s:
            return None  # between two attempts on a duck that stays down
        if self._take_request(obs, slot):
            return self._engage(slot)
        if self._is_fallen(obs) and not self._episode_allows_inversion():
            return self._engage(slot)
        return None

    # ------------------------------------------------------------------
    # Layer 2: one-shot gestures

    def _route_gesture(self, obs: Observation) -> str | None:
        if self._engaged is not None and self._engaged not in self._episodic_slots:
            return None  # a recovery owns the pipeline: no new gesture
        for slot in self._episodic_slots:
            if not self._is_installed(slot):
                continue
            if self._engaged == slot:
                if getattr(self._moves[slot], "finished", False):
                    self._release(slot, obs)
                    return None
                return slot
            if self._take_request(obs, slot):
                return self._engage(slot)
        return None

    # ------------------------------------------------------------------
    # Layer 3: locomotion (walk / idle posture)

    def _route_locomotion(self, obs: Observation) -> str | None:
        if not self._slots:
            return None

        velocity = obs.user_input.velocity
        magnitude = math.sqrt(
            velocity.get("vx", 0.0) ** 2
            + velocity.get("vy", 0.0) ** 2
            + velocity.get("vtheta", 0.0) ** 2
        )

        walking = self._slots[0]
        standing = self._first_installed(self._idle_slots)
        if standing is None:
            standing = self._slots[1] if len(self._slots) > 1 else walking
        desired = standing if magnitude <= self._threshold else walking
        if not self._is_installed(desired):
            desired = walking  # policy file missing: keep the slot that can run

        if desired == self._selected:
            self._candidate = None
            self._candidate_ticks = 0
        else:
            if desired != self._candidate:
                self._candidate = desired
                self._candidate_ticks = 0
            self._candidate_ticks += 1
            # Handing back to walk is immediate; settling into stand needs the dwell.
            to_walk = desired == walking
            if self._selected is None or to_walk or self._candidate_ticks >= self._dwell_ticks:
                self._selected = desired
                self._candidate = None
                self._candidate_ticks = 0
        return self._selected

    # ------------------------------------------------------------------
    # Helpers

    def _publish(self, active: set[str], chosen: str | None) -> None:
        """Rewrite the policy part of active_moves for this tick."""
        active.difference_update(self._all_slots)
        if chosen is None:
            return
        # Mutual exclusion: a slot only starts once every other policy slot has
        # released the command pipeline, and never on top of its own still
        # unwinding STOPPING transition.
        for slot in self._all_slots:
            if slot not in self._moves:
                continue  # a configured slot that was never trained cannot run
            state = self._moves[slot].state
            if slot == chosen:
                if state == MoveState.STOPPING:
                    return
            elif state != MoveState.INACTIVE:
                return
        active.add(chosen)

    def _engage(self, slot: str) -> str:
        """Latch an episode above the locomotion layer."""
        if self._engaged != slot:
            # Forget the dwell state: the decision after the episode is fresh.
            self._selected = None
            self._candidate = None
            self._candidate_ticks = 0
        self._engaged = slot
        return slot

    def _release(self, slot: str, obs: Observation) -> None:
        self._engaged = None
        # Requests accumulated during the episode are dropped: one press, one
        # gesture, and a recovery never replays because the duck was down twice.
        self._seen_requests[slot] = int(obs.user_input.gesture_requests.get(slot, 0))

    def _take_request(self, obs: Observation, slot: str) -> bool:
        """True once per gesture request (a monotonic counter from the input)."""
        count = int(obs.user_input.gesture_requests.get(slot, 0))
        seen = self._seen_requests.get(slot, 0)
        self._seen_requests[slot] = count
        return count > seen

    def _sync_requests(self, obs: Observation) -> None:
        for slot in self._episodic_slots + self._recovery_slots:
            self._seen_requests[slot] = int(obs.user_input.gesture_requests.get(slot, 0))

    def _is_fallen(self, obs: Observation) -> bool:
        """Trunk past the recovery gate: on the back, chest or side.

        Deliberately tighter than the walk policy's own freeze, so a deliberate
        ground-pick bow never triggers a recovery.
        """
        gravity = trunk_projected_gravity(obs)
        return gravity is not None and gravity[2] > self._fall_gravity_z

    def _episode_allows_inversion(self) -> bool:
        """True while an engaged gesture is expected to pass the fall gate.

        A roulade tips the trunk upside down on purpose; preempting it with the
        recovery would cut the roll in half and hand the pipeline to a policy
        that never saw that observation. The gate lives in the slot's command
        profile (CommandProfile.inverted_gravity_z), so a gesture that only ever
        bows stays preemptible, and the explicit standup request stays available
        as the escape hatch. A failed roll still reaches the recovery as soon as
        its own timeout releases the slot.
        """
        if self._engaged is None or self._engaged not in self._episodic_slots:
            return False
        profile = getattr(self._moves[self._engaged], "profile", None)
        return getattr(profile, "inverted_gravity_z", None) is not None

    def _first_installed(self, slots: tuple[str, ...]) -> str | None:
        for slot in slots:
            if self._is_installed(slot):
                return slot
        return None

    def _is_installed(self, slot: str) -> bool:
        cached = self._installed.get(slot)
        if cached is None:
            move = self._moves[slot]
            name = getattr(move, "policy_name", None)
            cached = name is None or PolicyMove.is_installed(name)
            self._installed[slot] = cached
        return cached


class Scheduler:
    def __init__(
        self,
        frequency_hz: float = 50.0,
        controller: ControllerProtocol = None,
        stop_flag_path: str = "/tmp/microduck_scheduler.stop",
        input_source: Optional[InputSource] = None,
        moves: Optional[dict[str, Move]] = None,
        policy_slots: tuple[str, ...] = POLICY_SLOTS,
        head_sequencer: "HeadBehaviorSequencer | None" = None,
    ):
        self.dt = 1.0 / frequency_hz
        self.controller = controller
        self.stop_flag_path = Path(stop_flag_path)
        self._cleanup_done = False
        self.input_source = input_source

        self.observer = Observer(self.controller)

        # All moves are registered here. They only run when activated via user_input.active_moves.
        # Every RL slot shares one PolicyMove class and differs only by policy file and command
        # profile; PolicyRouter picks which one is active (and only registers the slots whose
        # policy file was trained and installed).
        self.registered_moves: dict[str, Move] = moves if moves is not None else {
            "head": RotateHeadMove(),
            "squat": SquatMove(),
            **build_policy_moves(controller),
        }

        # Head idle glances / emotion keyframes: produces the 4D head_pose command
        # slot read by the policies, and emits no motor targets, so it always runs.
        self.head_behavior = head_sequencer if head_sequencer is not None else get_sequencer()
        self.policy_router = PolicyRouter(self.registered_moves, slots=policy_slots)

        self.loop_start_time = time.perf_counter()
        self._serial_errors = 0
        self._last_imu_print_s: float = 0.0
        self._last_imu_stale_warn_s: float = 0.0
        self._overcurrent_ticks = 0
        # History of sent target_angles, to align the current proxy with the delayed feedback:
        # the oldest entry is the command issued OVERCURRENT_PROXY_DELAY_TICKS ticks ago.
        self._cmd_history: deque[dict[str, float]] = deque(maxlen=OVERCURRENT_PROXY_DELAY_TICKS + 1)

    def run(self):
        print(f"Starting control loop at {1 / self.dt:.1f} Hz", end="\r\n", flush=True)
        if self.stop_flag_path.exists():
            self.stop_flag_path.unlink()

        if self.input_source:
            self.input_source.start()

        try:
            while True:
                if self.stop_flag_path.exists():
                    print("Stop requested through stop flag", end="\r\n", flush=True)
                    break

                start_time = time.perf_counter()

                # Read robot observations and user input
                try:
                    robot_state = self.observer.read_state(self.dt)
                except RuntimeError as e:
                    self._serial_errors += 1
                    if self._serial_errors >= 3:
                        print(f"Serial communication error: {e}", end="\r\n", flush=True)
                        break
                    print(f"Warning: serial read error (attempt {self._serial_errors}/3): {e}", end="\r\n", flush=True)
                    continue
                self._serial_errors = 0

                robot_state.time_s = start_time - self.loop_start_time
                user_input = self.input_source.read() if self.input_source else UserInput()
                user_input.velocity = scale_velocity(user_input.velocity)
                obs = Observation(robot_state=robot_state, user_input=user_input)

                # Advance the head command slot before any move reads it, then let
                # the router decide which RL policy slot owns the command pipeline.
                self.head_behavior.update(obs)
                self.policy_router.route(obs)

                imu_status_getter = getattr(self.controller, "get_imu_status", None)
                if callable(imu_status_getter):
                    imu_status = imu_status_getter()
                    age_s = float(imu_status.get("age_s", 0.0))
                    if age_s > self.dt and (start_time - self._last_imu_stale_warn_s) >= 1.0:
                        print(f"Warning: stale IMU data ({age_s * 1000.0:.1f} ms old)", end="\r\n", flush=True)
                        self._last_imu_stale_warn_s = start_time

                # Update move states and dispatch one call per move per tick
                command = MotorCommand()
                for name, move in self.registered_moves.items():
                    in_active = name in obs.user_input.active_moves

                    if in_active and move.state == MoveState.INACTIVE:
                        move.state = MoveState.STARTING
                    elif not in_active and move.state in (MoveState.STARTING, MoveState.ACTIVE):
                        move.state = MoveState.STOPPING

                    if move.state == MoveState.STARTING:
                        move.on_start(obs, command)
                    elif move.state == MoveState.ACTIVE:
                        move.step(obs, command)
                    elif move.state == MoveState.STOPPING:
                        move.on_stop(obs, command)

                # Overcurrent safety: estimate the current from the command that was actually
                # active when the (delayed) position/velocity feedback was sampled — the oldest
                # buffered command (== DELAY_TICKS old once full). This reconstructs the real
                # (delayed) current instead of pairing a fresh target with stale feedback, which
                # would inflate the error term and false-trigger at gait start.
                aligned_targets = self._cmd_history[0] if self._cmd_history else command.target_angles
                if self._check_overcurrent(robot_state, aligned_targets):
                    break

                # Send command to motors
                self._cmd_history.append(dict(command.target_angles))
                self._send_to_motors(command)

                # IMU / gyro terminal display
                if obs.user_input.show_imu and (start_time - self._last_imu_print_s) >= 0.5:
                    acc = obs.robot_state.acc
                    gyro = obs.robot_state.gyro
                    quat = obs.robot_state.quat
                    print("--------------------------------------------", end="\r\n", flush=True)
                    if gyro:
                        gx, gy, gz = gyro
                        print(f"Gyro: gx={gx:+.3f}  gy={gy:+.3f}  gz={gz:+.3f} rad/s", end="\r\n", flush=True)
                    if acc:
                        ax, ay, az = acc
                        print(f"Acc:  ax={ax:+.3f}  ay={ay:+.3f}  az={az:+.3f} g", end="\r\n", flush=True)
                    if quat:
                        w, x, y, z = quat
                        roll = math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
                        pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))))
                        yaw = math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
                        print(f"IMU:  roll={roll:+.1f}°  pitch={pitch:+.1f}°  yaw={yaw:+.1f}°", end="\r\n", flush=True)
                        bw, bx, by, bz = imu_quat_to_body((w, x, y, z))
                        b_roll = math.degrees(math.atan2(2 * (bw * bx + by * bz), 1 - 2 * (bx * bx + by * by)))
                        b_pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (bw * by - bz * bx)))))
                        b_yaw = math.degrees(math.atan2(2 * (bw * bz + bx * by), 1 - 2 * (by * by + bz * bz)))
                        print(f"Body: roll={b_roll:+.1f}°  pitch={b_pitch:+.1f}°  yaw={b_yaw:+.1f}°", end="\r\n", flush=True)
                    self._last_imu_print_s = start_time

                # Sleep to keep a fixed control frequency
                elapsed_time = time.perf_counter() - start_time
                sleep_time = self.dt - elapsed_time

                if sleep_time > 0:
                    time.sleep(sleep_time)
                else:
                    ms_late = -sleep_time * 1000
                    print(f"Warning: control loop overrun by {ms_late:.2f} ms", end="\r\n", flush=True)

        except KeyboardInterrupt:
            print("Control loop interrupted by user", end="\r\n", flush=True)
        finally:
            self._cleanup()

    def _cleanup(self) -> None:
        """Disable torque, stop input source, and clear stop artifacts."""
        if self._cleanup_done:
            return

        self._cleanup_done = True

        if self.input_source:
            self.input_source.stop()

        shutdown = getattr(self.controller, "shutdown", None)
        if callable(shutdown):
            shutdown()

        motor_ids = list(MOTOR_TO_ID.values())
        self.controller.sync_write_torque_enable(motor_ids, [False] * len(motor_ids))
        print("Torque disabled on all motors", end="\r\n", flush=True)

        if self.stop_flag_path.exists():
            self.stop_flag_path.unlink()

    def _estimate_total_current(self, robot_state, target_angles: dict[str, float]) -> float:
        """Estimate the total pack current [A] from whichever signal is available.

        - If present_current was read (Observer.observe_current = True), use the measured
          sum of |current| over all motors.
        - Otherwise, fall back to the bam XL330 m6 current proxy (no extra bus read), from
          the (delay-aligned) command target, present_position and present_velocity:
            duty = clip(PROXY_KP * PROXY_ERROR_GAIN * (target - q), ±PROXY_MAX_PWM)
            I    = (PROXY_VIN * duty - PROXY_KT * dq) / PROXY_R, |I| capped at BAM_MAX_CURRENT
          The back-EMF term (PROXY_KT * dq) keeps the estimate low when the motor is moving
          toward an overshot RL target, while still flagging stalled motors (low dq, high error).
        """
        currents = robot_state.motor_currents
        if currents:
            return sum(abs(c) for c in currents.values())

        positions = robot_state.motor_positions
        velocities = robot_state.motor_velocities
        total = 0.0
        for name, target in target_angles.items():
            pos = positions.get(name)
            if pos is None:
                continue
            dq = velocities.get(name, 0.0)
            duty = PROXY_KP * PROXY_ERROR_GAIN * (target - pos)
            duty = max(-PROXY_MAX_PWM, min(PROXY_MAX_PWM, duty))
            current = (PROXY_VIN * duty - PROXY_KT * dq) / PROXY_R
            total += min(abs(current), BAM_MAX_CURRENT)
        return total

    def _check_overcurrent(self, robot_state, target_angles: dict[str, float]) -> bool:
        """Report when the estimated total pack current stays above OVERCURRENT_CUTOFF_A
        for OVERCURRENT_DEBOUNCE_TICKS consecutive ticks.

        When True, the run loop breaks and _cleanup() disables torque on every motor,
        leaving the robot compliant so the BMS does not trip on the current spike.
        """
        total_current = self._estimate_total_current(robot_state, target_angles)
        if total_current >= OVERCURRENT_CUTOFF_A:
            self._overcurrent_ticks += 1
        else:
            self._overcurrent_ticks = 0

        if self._overcurrent_ticks >= OVERCURRENT_DEBOUNCE_TICKS:
            print(
                f"Overcurrent safety triggered: {total_current:.2f} A (threshold "
                f"{OVERCURRENT_CUTOFF_A:.2f} A) — disabling torque",
                end="\r\n",
                flush=True,
            )
            return True
        return False

    def _send_to_motors(self, command: MotorCommand):
        """Send one batched goal position command from the composed command dict."""
        if not command.target_angles:
            return

        motor_ids = [MOTOR_TO_ID[name] for name in command.target_angles]
        target_positions = list(command.target_angles.values())

        self.controller.sync_write_goal_position(motor_ids, target_positions)