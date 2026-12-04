# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2026 Marc Duclusaud

"""Locks the 61D observation contract on the deployment side.

Run with: make test (or PYTHONPATH=src uv run --group dev pytest tests -q)
"""

import math

import numpy as np
import pytest

import constants
from imu_reader import quat_apply_inverse
from observer import Observation, RobotState
from input.input_source import UserInput
from moves import head_behavior, policy_move
from moves.policy_move import PolicyMove
from moves.move import MotorCommand, MoveState
from scheduler import PolicyRouter


TRUNK_SLICE = slice(0, 3)
GRAVITY_SLICE = slice(3, 6)
POS_SLICE = slice(6, 20)
VEL_SLICE = slice(20, 34)
ACTION_SLICE = slice(34, 48)
TWIST_SLICE = slice(48, 51)
HEAD_SLICE = slice(51, 55)
BODY_SLICE = slice(55, 61)


def make_observation(
    *,
    gyro=(0.0, 0.0, 0.0),
    quat=None,
    velocity=(0.0, 0.0, 0.0),
    positions=None,
    active_moves=None,
    posture_sit=False,
    gestures=None,
    time_s=0.0,
) -> Observation:
    """Minimal Observation carrying everything the policy contract reads."""
    from constants import IMU_MOUNT_QUAT, MOTOR_TO_ID, NEUTRAL_POSE

    quat = list(quat) if quat is not None else [1.0, 0.0, 0.0, 0.0]
    state = RobotState(
        time_s=time_s,
        acc=[0.0, 0.0, 1.0],
        gyro=list(gyro),
        quat=quat,
        body_quat=quat,
        projected_gravity=quat_apply_inverse(quat, [0.0, 0.0, -1.0]),
        motor_positions={name: (positions or {}).get(name, NEUTRAL_POSE[name]) for name in MOTOR_TO_ID},
        motor_velocities={name: 0.0 for name in MOTOR_TO_ID},
    )
    vx, vy, vtheta = velocity
    user_input = UserInput(
        active_moves=set(active_moves) if active_moves is not None else set(),
        velocity={"vx": vx, "vy": vy, "vtheta": vtheta},
        posture_sit=posture_sit,
        gesture_requests=dict(gestures or {}),
    )
    return Observation(robot_state=state, user_input=user_input)


class _FakeOrtSession:
    """ONNX runtime stub: 61D input, zero action, records the observation."""

    def __init__(self) -> None:
        self.last_obs: list[float] | None = None

    def get_inputs(self):
        return [type("I", (), {"name": "obs", "shape": [1, constants.NUM_POLICY_OBS]})()]

    def get_modelmeta(self):
        meta = {
            "joint_names": ",".join(constants.OBSERVATION_DOF_ORDER),
            "default_joint_pos": ",".join("0.0" for _ in constants.OBSERVATION_DOF_ORDER),
        }
        return type("M", (), {"custom_metadata_map": meta})()

    def run(self, _output_names, inputs):
        self.last_obs = list(inputs["obs"][0])
        return [np.zeros((1, len(constants.OBSERVATION_DOF_ORDER)), dtype=np.float32)]


def _activate(move: PolicyMove, *, ramp_s: float = 1.5, dt: float = 0.02, **kwargs) -> float:
    """Drive the STARTING ramp until the move is ACTIVE; return the hand-over time."""
    move.state = MoveState.STARTING
    command = MotorCommand()
    step_i = 0
    while move.state != MoveState.ACTIVE:
        if step_i * dt > ramp_s + 5.0:
            raise AssertionError("policy never reached ACTIVE")
        move.on_start(make_observation(time_s=step_i * dt, **kwargs), command)
        step_i += 1
    return (step_i - 1) * dt


def setup_function(_function) -> None:
    head_behavior.get_sequencer().reset()


# ---------------------------------------------------------------------------
# Contract dimensions

def test_contract_constants_match_the_training_layout():
    assert constants.NUM_POLICY_OBS == 61
    assert constants.HEAD_CMD_DIM == 4
    assert constants.BODY_CMD_DIM == 6
    # trunk IMU (3) + gravity (3) + pos/vel/action (3 * 14) + twist (3)
    assert (
        3 + 3 + 3 * len(constants.OBSERVATION_DOF_ORDER) + 3
        + constants.HEAD_CMD_DIM + constants.BODY_CMD_DIM
        == constants.NUM_POLICY_OBS
    )
    assert constants.HEAD_JOINT_ORDER == ["neck_pitch", "head_pitch", "head_yaw", "head_roll"]


# ---------------------------------------------------------------------------
# Observation layout

def test_observation_layout_and_trunk_frame():
    move = PolicyMove()
    # ~30 deg trunk pitch (Ry) and a sensor-frame gyro sample.
    quat = (0.9659258, 0.0, 0.2588190, 0.0)
    obs = make_observation(gyro=(1.0, 0.2, -0.3), quat=quat, velocity=(0.3, 0.1, 0.4))

    values = move.build_observation(obs)

    assert len(values) == constants.NUM_POLICY_OBS
    # gyro: mount quaternion (Ry 90 deg, trunk -> sensor) un-rotated exactly once:
    # (1.0, 0.2, -0.3)_sensor -> (0.3, 0.2, 1.0)_trunk. Rotating twice would give
    # the old 51D values, rotating none the raw sensor frame.
    assert values[TRUNK_SLICE] == pytest.approx([0.3, 0.2, 1.0], abs=1e-5)
    # gravity: R_trunk^T * [0, 0, -1] for a 30 deg pitched trunk
    assert values[GRAVITY_SLICE] == pytest.approx([0.5, 0.0, -0.8660254], abs=1e-5)
    assert values[POS_SLICE] == pytest.approx([0.0] * 14)
    assert values[VEL_SLICE] == pytest.approx([0.0] * 14)
    assert values[ACTION_SLICE] == pytest.approx([0.0] * 14)
    assert values[TWIST_SLICE] == pytest.approx([0.3, 0.1, 0.4])
    assert values[HEAD_SLICE] == pytest.approx([0.0] * 4)
    assert values[BODY_SLICE] == pytest.approx([0.0] * 6)


def test_trunk_frame_gravity_is_upright_minus_one_z():
    move = PolicyMove()
    values = move.build_observation(make_observation(quat=(1.0, 0.0, 0.0, 0.0)))
    assert values[GRAVITY_SLICE] == pytest.approx([0.0, 0.0, -1.0], abs=1e-9)
    # Upright, a pure sensor-frame roll rate is a trunk-frame yaw rate.
    values = move.build_observation(make_observation(gyro=(1.0, 0.0, 0.0)))
    assert values[TRUNK_SLICE] == pytest.approx([0.0, 0.0, 1.0], abs=1e-6)


def test_head_command_from_sequencer_reaches_the_command_slot():
    head_behavior.set_head_command([0.1, -0.2, 0.3, 0.05])
    move = PolicyMove()
    values = move.build_observation(make_observation())
    assert values[HEAD_SLICE] == pytest.approx([0.1, -0.2, 0.3, 0.05])


def test_head_command_is_clamped_to_the_training_range():
    lo, hi = constants.HEAD_CMD_LIMITS[2]  # head_yaw
    head_behavior.set_head_command([0.0, 0.0, hi * 10.0, 0.0])
    assert head_behavior.get_head_command()[2] == pytest.approx(hi)
    head_behavior.set_head_command([0.0, 0.0, lo * 10.0, 0.0])
    assert head_behavior.get_head_command()[2] == pytest.approx(lo)


def test_stand_slot_feeds_a_zero_twist_command():
    move = PolicyMove(profile=constants.STAND_COMMAND_PROFILE)
    values = move.build_observation(make_observation(velocity=(0.6, 0.2, 1.0)))
    assert values[TWIST_SLICE] == pytest.approx([0.0, 0.0, 0.0])
    # the head slot still tracks commands in the stand policy
    head_behavior.set_head_command([0.0, 0.0, 0.4, 0.0])
    values = move.build_observation(make_observation())
    assert values[HEAD_SLICE] == pytest.approx([0.0, 0.0, 0.4, 0.0])


def test_sitstand_slot_feeds_the_binary_posture_flag():
    move = PolicyMove(profile=constants.SITSTAND_COMMAND_PROFILE)
    # Flag 0 is the all-zero command the stand policy was trained on: the
    # posture slot subsumes stand when the duck is asked to stand.
    assert move.build_observation(make_observation(velocity=(0.6, 0.0, 0.0)))[TWIST_SLICE] == \
        pytest.approx([0.0, 0.0, 0.0])
    values = move.build_observation(make_observation(posture_sit=True, velocity=(0.6, 0.0, 0.0)))
    assert values[TWIST_SLICE] == pytest.approx([1.0, 0.0, 0.0])


def test_standup_slot_feeds_a_zero_twist_and_never_freezes():
    move = PolicyMove(profile=constants.STANDUP_COMMAND_PROFILE)
    values = move.build_observation(make_observation(velocity=(0.6, 0.2, 1.0)))
    assert values[TWIST_SLICE] == pytest.approx([0.0, 0.0, 0.0])
    # Being down IS the input of a recovery: the tilt guard must stay off.
    assert move._projected_gravity_z_threshold > 1.0


def test_ground_pick_pads_the_head_slot_with_zeros():
    head_behavior.set_head_command([0.1, -0.2, 0.3, 0.05])
    move = PolicyMove(profile=constants.GROUND_PICK_COMMAND_PROFILE)
    values = move.build_observation(make_observation())
    # The bill is part of the gesture: an idle glance written into the command
    # would fight the trained behaviour (training pads this term with zeros).
    assert values[HEAD_SLICE] == pytest.approx([0.0] * 4)
    assert values[BODY_SLICE] == pytest.approx([0.0] * 6)


def test_roulade_pads_every_command_slot_with_zeros_and_never_freezes():
    head_behavior.set_head_command([0.1, -0.2, 0.3, 0.05])
    move = PolicyMove(profile=constants.ROULADE_COMMAND_PROFILE)
    values = move.build_observation(make_observation(velocity=(0.6, 0.2, 1.0)))
    # The roll was trained with the whole 13D command inert: twist, head and body
    # are all zero padding there, so nothing the user asks for may leak in.
    assert values[TWIST_SLICE] == pytest.approx([0.0, 0.0, 0.0])
    assert values[HEAD_SLICE] == pytest.approx([0.0] * 4)
    assert values[BODY_SLICE] == pytest.approx([0.0] * 6)
    # The trunk ends up upside down on purpose: the tilt guard must stay off, or
    # the roll would freeze mid-way and be reported done by the freeze shortcut.
    assert move._projected_gravity_z_threshold > 1.0


def test_ballkick_pads_the_command_slots_and_keeps_the_walk_tilt_gate():
    head_behavior.set_head_command([0.1, -0.2, 0.3, 0.05])
    move = PolicyMove(profile=constants.BALLKICK_COMMAND_PROFILE)
    values = move.build_observation(make_observation(velocity=(0.6, 0.2, 1.0)))
    # Trained with an inert 13D command, like the roll: the kick is not
    # commandable, so a stick request must not leak into the twist slot.
    assert values[TWIST_SLICE] == pytest.approx([0.0, 0.0, 0.0])
    assert values[HEAD_SLICE] == pytest.approx([0.0] * 4)
    assert values[BODY_SLICE] == pytest.approx([0.0] * 6)
    # Unlike the roll, the kick never leaves the ground by design: training kept
    # the fell_over termination, so a trunk past the walk gate is a lost kick and
    # the freeze guard must stay on.
    assert move._projected_gravity_z_threshold == pytest.approx(constants.POLICY_FALL_GRAVITY_Z)
    assert move._projected_gravity_z_threshold < 1.0


def test_velstand_slot_forwards_the_walk_wire_and_never_freezes():
    """velstand: the velocity request reaches it untouched, the tilt guard is off.

    Two halves of one contract. The twist must be filled exactly like walk's,
    because the training task IS the walk task plus a recovery layer -- so a zero
    command already means "stand here" and the network needs no idle partner.
    The freeze gate must be disabled like standup's, because a fallen trunk is
    the observation the recovery half was trained on, not a reason to stop.
    """
    move = PolicyMove(profile=constants.VELSTAND_COMMAND_PROFILE)
    values = move.build_observation(make_observation(velocity=(0.6, 0.2, 1.0)))
    walk = PolicyMove(profile=constants.WALK_COMMAND_PROFILE)
    assert values[TWIST_SLICE] == pytest.approx(
        walk.build_observation(make_observation(velocity=(0.6, 0.2, 1.0)))[TWIST_SLICE])
    assert values[TWIST_SLICE] == pytest.approx([0.6, 0.2, 1.0])
    # The neck is not part of the recovery: idle glances stay wired in, like walk.
    head_behavior.set_head_command([0.1, -0.2, 0.3, 0.05])
    assert move.build_observation(make_observation())[HEAD_SLICE] == pytest.approx(
        [0.1, -0.2, 0.3, 0.05])
    assert move._projected_gravity_z_threshold > 1.0


def test_velstand_slot_never_reports_an_episode_end():
    """A held slot, twice over: no window, no upright exit, no inverted gate.

    The recovery inside velstand is a behaviour, not an episode. Any end condition
    here would hand a lying-down duck to another network in the middle of getting
    up, which is the one thing this slot exists to avoid.
    """
    profile = constants.VELSTAND_COMMAND_PROFILE
    assert profile.timeout_s is None
    assert profile.upright_gravity_z is None
    assert profile.inverted_gravity_z is None
    assert profile.mode == constants.COMMAND_VELOCITY


def test_joint_position_is_relative_to_the_policy_default_pose():
    move = PolicyMove()
    offset = 0.1
    obs = make_observation(positions={"left_knee": constants.NEUTRAL_POSE["left_knee"] + offset})
    values = move.build_observation(obs)
    index = constants.OBSERVATION_DOF_ORDER.index("left_knee")
    assert values[POS_SLICE][index] == pytest.approx(offset)


# ---------------------------------------------------------------------------
# Legacy policy rejection

def test_legacy_51d_policy_is_rejected(monkeypatch):
    class FakeSession:
        def get_inputs(self):
            return [type("I", (), {"name": "obs", "shape": [1, 51]})()]

        def get_modelmeta(self):
            meta = {
                "joint_names": ",".join(constants.OBSERVATION_DOF_ORDER),
                "default_joint_pos": ",".join("0.0" for _ in constants.OBSERVATION_DOF_ORDER),
            }
            return type("M", (), {"custom_metadata_map": meta})()

    monkeypatch.setattr(policy_move.ort, "InferenceSession", lambda path: FakeSession())

    move = PolicyMove()
    with pytest.raises(ValueError, match="51D"):
        move._load_policy()


def test_joint_order_mismatch_is_rejected(monkeypatch):
    class FakeSession:
        def get_inputs(self):
            return [type("I", (), {"name": "obs", "shape": [1, constants.NUM_POLICY_OBS]})()]

        def get_modelmeta(self):
            shuffled = list(reversed(constants.OBSERVATION_DOF_ORDER))
            meta = {
                "joint_names": ",".join(shuffled),
                "default_joint_pos": ",".join("0.0" for _ in shuffled),
            }
            return type("M", (), {"custom_metadata_map": meta})()

    monkeypatch.setattr(policy_move.ort, "InferenceSession", lambda path: FakeSession())

    move = PolicyMove()
    with pytest.raises(ValueError, match="joint_names"):
        move._load_policy()


# ---------------------------------------------------------------------------
# Episode clocks (gesture phase, recovery exit)

def test_ground_pick_phase_clock_runs_one_cycle_from_the_handover(monkeypatch):
    session = _FakeOrtSession()
    monkeypatch.setattr(policy_move.ort, "InferenceSession", lambda path: session)
    move = PolicyMove(profile=constants.GROUND_PICK_COMMAND_PROFILE)
    move.preload()
    headover_s = _activate(move)
    period = constants.GROUND_PICK_PERIOD_S

    def twist_at(elapsed: float) -> list[float]:
        move.step(make_observation(time_s=headover_s + elapsed), MotorCommand())
        return list(session.last_obs[TWIST_SLICE])

    # Phase 0 = standing, exactly like the training play mode.
    assert twist_at(0.0) == pytest.approx([1.0, 0.0, 0.0], abs=1e-6)
    # Quarter cycle: the descent has started.
    assert twist_at(period / 4.0) == pytest.approx([0.0, 1.0, 0.0], abs=1e-3)
    # Half cycle: the low hold / start of the rise.
    assert twist_at(period / 2.0) == pytest.approx([-1.0, 0.0, 0.0], abs=1e-3)
    assert not move.finished

    for step in range(int(period / 0.02) + 2):
        move.step(make_observation(time_s=headover_s + step * 0.02), MotorCommand())
    assert move.finished, "gesture never reported done"
    # The command stays on the unit circle all along.
    assert abs(math.hypot(*session.last_obs[TWIST_SLICE][:2]) - 1.0) < 1e-3


def test_gesture_is_cut_short_when_the_policy_freezes(monkeypatch):
    session = _FakeOrtSession()
    monkeypatch.setattr(policy_move.ort, "InferenceSession", lambda path: session)
    move = PolicyMove(profile=constants.GROUND_PICK_COMMAND_PROFILE)
    move.preload()
    headover_s = _activate(move)

    # Pitched past the gesture's own gate: frozen, and the episode is over so
    # the router can hand the duck to the recovery layer.
    fallen = (math.cos(math.radians(120) / 2), math.sin(math.radians(120) / 2), 0.0, 0.0)
    move.step(make_observation(time_s=headover_s + 0.5, quat=fallen), MotorCommand())
    assert session.last_obs is None  # the network never ran
    assert move.finished


def test_recovery_ends_once_the_duck_is_upright_and_settled(monkeypatch):
    session = _FakeOrtSession()
    monkeypatch.setattr(policy_move.ort, "InferenceSession", lambda path: session)
    move = PolicyMove(profile=constants.STANDUP_COMMAND_PROFILE)
    move.preload()
    headover_s = _activate(move)

    # Down: the recovery policy keeps running (no freeze while fallen).
    down = (math.cos(math.radians(90) / 2), math.sin(math.radians(90) / 2), 0.0, 0.0)
    move.step(make_observation(time_s=headover_s + 0.1, quat=down), MotorCommand())
    assert session.last_obs is not None
    assert not move.finished

    # Upright, but the settle timer has not elapsed yet.
    move.step(make_observation(time_s=headover_s + 0.2), MotorCommand())
    assert not move.finished
    for step in range(int(constants.RECOVERY_UPRIGHT_HOLD_S / 0.02) + 2):
        move.step(make_observation(time_s=headover_s + 0.2 + step * 0.02), MotorCommand())
    assert move.finished


def test_recovery_times_out_when_the_duck_stays_down(monkeypatch):
    session = _FakeOrtSession()
    monkeypatch.setattr(policy_move.ort, "InferenceSession", lambda path: session)
    move = PolicyMove(profile=constants.STANDUP_COMMAND_PROFILE)
    move.preload()
    headover_s = _activate(move)
    down = (math.cos(math.radians(90) / 2), math.sin(math.radians(90) / 2), 0.0, 0.0)

    move.step(make_observation(time_s=headover_s + 1.0, quat=down), MotorCommand())
    assert not move.finished
    move.step(make_observation(time_s=headover_s + move.episode_duration_s, quat=down),
              MotorCommand())
    assert move.finished, "recovery attempt never timed out"


# Trunk rotated 180 deg about x: projected gravity z = +1, dead upside down.
UPSIDE_DOWN_QUAT = (0.0, 1.0, 0.0, 0.0)


def _roulade_move(monkeypatch):
    session = _FakeOrtSession()
    monkeypatch.setattr(policy_move.ort, "InferenceSession", lambda path: session)
    move = PolicyMove(profile=constants.ROULADE_COMMAND_PROFILE)
    move.preload()
    return move, session


def test_roulade_exit_waits_for_the_roll_to_happen(monkeypatch):
    move, session = _roulade_move(monkeypatch)
    headover_s = _activate(move)

    # Standing spawn: the upright test that ends a recovery would already pass
    # here, so it has to stay disarmed until the roll is past its halfway point.
    settle = int(constants.RECOVERY_UPRIGHT_HOLD_S / 0.02) + 3
    for step in range(settle):
        move.step(make_observation(time_s=headover_s + step * 0.02), MotorCommand())
        assert session.last_obs is not None  # never frozen
    assert not move.finished, "roll reported done before the duck left the ground"

    # Upside down: the roll happened, and the exit is now armed. It still needs
    # the trunk upright and settled, so one inverted tick is not enough.
    move.step(make_observation(time_s=headover_s + 1.0, quat=UPSIDE_DOWN_QUAT), MotorCommand())
    assert not move.finished
    move.step(make_observation(time_s=headover_s + 1.2), MotorCommand())
    assert not move.finished
    for step in range(settle):
        move.step(make_observation(time_s=headover_s + 1.2 + step * 0.02), MotorCommand())
    assert move.finished


def test_roulade_times_out_when_the_roll_never_comes_back(monkeypatch):
    move, _session = _roulade_move(monkeypatch)
    headover_s = _activate(move)
    assert move.episode_duration_s == constants.ROULADE_ATTEMPT_S

    # Stays inverted, so the upright exit can never fire: the episode must still
    # hand the pipeline back, and the recovery layer picks the duck up there.
    for step in range(int(constants.ROULADE_ATTEMPT_S / 0.02) + 2):
        move.step(make_observation(time_s=headover_s + step * 0.02, quat=UPSIDE_DOWN_QUAT),
                  MotorCommand())
    assert move.finished, "roll never timed out"


def _ballkick_move(monkeypatch, profile=None):
    session = _FakeOrtSession()
    monkeypatch.setattr(policy_move.ort, "InferenceSession", lambda path: session)
    move = PolicyMove(profile=profile or constants.BALLKICK_COMMAND_PROFILE)
    move.preload()
    return move, session


def test_ballkick_window_is_the_only_end_of_a_kick(monkeypatch):
    move, _session = _ballkick_move(monkeypatch)
    headover_s = _activate(move)
    assert move.episode_duration_s == constants.KICK_WINDOW_S

    # An upright, settled trunk is the NORMAL state of a kick: an upright exit
    # test would release the slot before the leg ever moved, and the actor cannot
    # see the ball to say anything better. So a settled kick must still run.
    settle = int(constants.RECOVERY_UPRIGHT_HOLD_S / 0.02) + 3
    for step in range(settle):
        move.step(make_observation(time_s=headover_s + step * 0.02), MotorCommand())
    assert not move.finished, "kick released itself before the swing"

    move.step(make_observation(time_s=headover_s + constants.KICK_WINDOW_S), MotorCommand())
    assert move.finished, "kick never handed the pipeline back"


def test_a_kick_that_falls_is_cut_short(monkeypatch):
    move, session = _ballkick_move(monkeypatch)
    headover_s = _activate(move)

    # Past the walk gate mid-swing: the network freezes and the timeout-bearing
    # profile reports the episode over, so the router may pick the duck up.
    pitched = (math.cos(math.radians(120) / 2), math.sin(math.radians(120) / 2), 0.0, 0.0)
    move.step(make_observation(time_s=headover_s + 0.1, quat=pitched), MotorCommand())
    assert session.last_obs is None  # the network never ran
    assert move.finished


def test_the_two_feet_are_two_slots_sharing_one_kick_contract():
    """ballkick_left is the sibling slot of ballkick, not a mode of the same one.

    The foot lives in the weights -- the 61D has no term that could carry "which
    leg" -- so the runtime needs one file and one router lane per foot.
    Everything a CommandProfile can express is foot-independent and therefore
    SHARED: a window retune that moved one leg and not the other would make the
    two kicks differ on something neither the operator nor the network can see.
    """
    specs = {slot: (name, profile) for slot, name, profile in policy_move.POLICY_SLOT_SPECS}
    assert (specs["ballkick"][0], specs["ballkick_left"][0]) == (
        "ballkick.onnx", "ballkick_left.onnx")
    assert specs["ballkick_left"][1] is specs["ballkick"][1]
    assert specs["ballkick"][1] is constants.BALLKICK_COMMAND_PROFILE
    assert constants.BALLKICK_LEFT_COMMAND_PROFILE.timeout_s == constants.KICK_WINDOW_S

    # One request key and one pad trigger per foot, spelled out because the
    # upstream viewer picked the OTHER letters (there K is the left foot): on this
    # robot k is the foot ballkick.onnx was trained for, and l joined it later.
    import main

    assert main.GESTURE_KEYS["k"] == "ballkick"
    assert main.GESTURE_KEYS["l"] == "ballkick_left"
    assert main.GAMEPAD_GESTURE_BUTTONS["RT"] == "ballkick"
    assert main.GAMEPAD_GESTURE_BUTTONS["LT"] == "ballkick_left"


def test_only_the_roll_declares_an_inverted_gate():
    # The gate is what both arms the upright exit and holds the recovery off, so
    # it must stay None everywhere the duck is never meant to be upside down.
    assert constants.ROULADE_COMMAND_PROFILE.inverted_gravity_z is not None
    for profile in (
        constants.WALK_COMMAND_PROFILE, constants.STAND_COMMAND_PROFILE,
        constants.SITSTAND_COMMAND_PROFILE, constants.GROUND_PICK_COMMAND_PROFILE,
        constants.STANDUP_COMMAND_PROFILE, constants.BALLKICK_COMMAND_PROFILE,
        constants.VELSTAND_COMMAND_PROFILE,
    ):
        assert profile.inverted_gravity_z is None


# ---------------------------------------------------------------------------
# Slot registry and input wiring

def test_policy_slot_specs_cover_every_routed_slot():
    slots = {slot for slot, _, _ in policy_move.POLICY_SLOT_SPECS}
    routed = (
        set(constants.POLICY_SLOTS)
        | set(constants.IDLE_POLICY_SLOTS)
        | set(constants.EPISODIC_POLICY_SLOTS)
        | set(constants.RECOVERY_POLICY_SLOTS)
        | set(constants.SELF_RECOVERING_POLICY_SLOTS)
    )
    assert slots == routed
    names = {slot: name for slot, name, _ in policy_move.POLICY_SLOT_SPECS}
    assert names["walk"].startswith("walk") and names["sitstand"].startswith("sitstand")
    modes = {
        constants.COMMAND_VELOCITY, constants.COMMAND_ZERO,
        constants.COMMAND_POSTURE, constants.COMMAND_PHASE,
    }
    assert {profile.mode for _, _, profile in policy_move.POLICY_SLOT_SPECS} <= modes


def test_keyboard_input_carries_posture_and_gesture_requests():
    from input.keyboard_input import KeyboardInputSource

    source = KeyboardInputSource(
        move_keys={"v": "walk"}, posture_key="c", gesture_keys={"p": "groundpick"}
    )
    source._handle_key("v")
    source._handle_key("c")
    source._handle_key("p")
    state = source.read()
    assert state.active_moves == {"walk"}
    assert state.posture_sit is True
    assert state.gesture_requests == {"groundpick": 1}

    # Pressing again requests one more episode; the posture is a toggle.
    source._handle_key("p")
    source._handle_key("c")
    state = source.read()
    assert state.gesture_requests == {"groundpick": 2}
    assert state.posture_sit is False


def test_gamepad_input_carries_posture_and_gesture_requests():
    from input.gamepad_input import XBOX_BUTTONS, GamepadInputSource

    source = GamepadInputSource(
        button_moves={"A": "walk"},
        posture_button="L3",
        gesture_buttons={"R3": "groundpick", "GUIDE": "standup"},
    )
    source._handle_button(XBOX_BUTTONS["A"])
    source._handle_button(XBOX_BUTTONS["L3"])
    source._handle_button(XBOX_BUTTONS["R3"])
    source._handle_button(XBOX_BUTTONS["GUIDE"])
    state = source.read()
    assert state.active_moves == {"walk"}
    assert state.posture_sit is True
    assert state.gesture_requests == {"groundpick": 1, "standup": 1}


def test_trigger_gesture_requests_one_episode_per_press():
    """A trigger name in gesture_buttons is a rising-edge gesture request.

    Every XBOX_BUTTONS entry is claimed once the four gestures, the stop flag and
    the IMU toggle are bound, so the kick lives on an axis -- and an axis is held,
    not pressed, which is exactly the bug this test pins.
    """
    from input.gamepad_input import TRIGGER_AXES, XBOX_BUTTONS, GamepadInputSource

    source = GamepadInputSource(gesture_buttons={"RT": "ballkick", "R3": "groundpick"})
    axis = TRIGGER_AXES["RT"]

    source._handle_axis(axis, 0)
    source._handle_axis(axis, 20000)
    source._handle_axis(axis, 32767)  # the driver re-emits the held value
    assert source.read().gesture_requests == {"ballkick": 1}

    # Released and pressed again: one more episode, still no repeat.
    source._handle_axis(axis, 0)
    source._handle_axis(axis, 20000)
    assert source.read().gesture_requests == {"ballkick": 2}

    # A button gesture keeps working next to a trigger one.
    source._handle_button(XBOX_BUTTONS["R3"])
    assert source.read().gesture_requests == {"ballkick": 2, "groundpick": 1}

    # A bound trigger is an axis, but not a velocity axis: the sticks keep their
    # meaning and the trigger never drives the duck forward.
    assert source.read().velocity == {"vx": 0.0, "vy": 0.0, "vtheta": 0.0}


def test_gesture_bindings_reach_every_automatic_slot():
    """main.py's key maps must cover exactly the slots the router can latch.

    The recovery slot is only reachable through an explicit request, the
    episodic ones through a press: a slot missing from both maps is dead code on
    the robot, a stray name would be silently dropped by the input source.
    """
    import main
    import inspect
    from input.gamepad_input import XBOX_BUTTONS, TRIGGER_AXES, GamepadInputSource

    names = {slot: name for slot, name, _ in policy_move.POLICY_SLOT_SPECS}
    reachable = set(constants.EPISODIC_POLICY_SLOTS) | set(constants.RECOVERY_POLICY_SLOTS)
    assert set(main.GESTURE_KEYS.values()) == reachable
    assert set(main.GAMEPAD_GESTURE_BUTTONS.values()) == reachable
    assert all(names[slot].endswith(".onnx") for slot in reachable)

    # A key or button claimed twice would silently steal one of the gestures.
    keys = (
        list(main.MOVE_KEYS) + list(main.EMOTION_KEYS)
        + [main.POSTURE_KEY, main.IDLE_TOGGLE_KEY] + list(main.GESTURE_KEYS)
    )
    assert len(set(keys)) == len(keys), f"duplicate keyboard binding in {keys}"

    buttons = (
        list(main.GAMEPAD_BUTTON_MOVES) + list(main.GAMEPAD_EMOTION_BUTTONS)
        + [main.GAMEPAD_POSTURE_BUTTON, main.GAMEPAD_IDLE_BUTTON]
        + list(main.GAMEPAD_GESTURE_BUTTONS)
    )
    assert len(set(buttons)) == len(buttons), f"duplicate gamepad binding in {buttons}"
    # Names resolve up front in GamepadInputSource; check them before the pad
    # does. Gestures may also name a trigger (main.py binds the kick to RT),
    # because no button is left over once everything else above is bound.
    assert set(buttons) <= set(XBOX_BUTTONS) | set(TRIGGER_AXES)
    # ... but a gesture must never steal a safety binding: those are the
    # defaults of the input source itself, so read them from its signature.
    safety = {
        param.default
        for name, param in inspect.signature(GamepadInputSource.__init__).parameters.items()
        if name in ("stop_button", "imu_button")
    } - {None}
    assert not safety & set(buttons), f"a gesture stole the safety button {safety & set(buttons)}"


def test_keyboard_input_routes_the_roll_request_to_its_own_counter():
    from input.keyboard_input import KeyboardInputSource

    source = KeyboardInputSource(
        move_keys={"v": "walk"},
        gesture_keys={"p": "groundpick", "r": "roulade"},
    )
    source._handle_key("r")
    source._handle_key("r")
    source._handle_key("p")
    assert source.read().gesture_requests == {"roulade": 2, "groundpick": 1}


# ---------------------------------------------------------------------------
# Walk / stand routing

class _FakePolicyMove:
    """Stand-in exposing only what PolicyRouter touches."""

    def __init__(self, installed: bool = True, finished: bool = False, profile=None) -> None:
        self.state = MoveState.INACTIVE
        self.started = 0
        self.finished = finished
        # A move without a policy file name is always considered runnable; giving
        # one that does not exist exercises the "policy not trained yet" fallback.
        self.policy_name = None if installed else "not_trained_yet.onnx"
        # The router only reads CommandProfile.inverted_gravity_z off the move.
        self.profile = profile


def _route_once(router, active_moves, velocity, time_s=0.0, **kwargs):
    obs = make_observation(
        active_moves=active_moves, velocity=velocity, time_s=time_s, **kwargs
    )
    router.route(obs)
    return obs.user_input.active_moves


@pytest.mark.parametrize("installed", [True, False])
def test_router_settles_into_stand_after_the_dwell(installed):
    walk = _FakePolicyMove()
    stand = _FakePolicyMove(installed)
    router = PolicyRouter({"walk": walk, "stand": stand}, dwell_ticks=3)

    # A motion request selects walk right away.
    assert _route_once(router, {"walk"}, (0.4, 0.0, 0.0)) == {"walk"}
    assert router.selected == "walk"

    # Released command: standing waits for the dwell (hysteresis vs stick drift).
    for _ in range(2):
        assert _route_once(router, {"walk"}, (0.0, 0.0, 0.0)) == {"walk"}

    active = _route_once(router, {"walk"}, (0.0, 0.0, 0.0))
    if installed:
        assert active == {"stand"}
    else:
        # Missing stand.onnx: the walk policy keeps the standing poses.
        assert active == {"walk"}


def test_router_starts_on_stand_when_policies_are_switched_on_while_idle():
    walk, stand = _FakePolicyMove(), _FakePolicyMove()
    router = PolicyRouter({"walk": walk, "stand": stand}, dwell_ticks=25)
    # First decision after the user enables the policies is immediate: no dwell.
    assert _route_once(router, {"walk"}, (0.0, 0.0, 0.0)) == {"stand"}


def test_router_returns_to_walk_immediately():
    walk, stand = _FakePolicyMove(), _FakePolicyMove()
    router = PolicyRouter({"walk": walk, "stand": stand}, dwell_ticks=5)

    _route_once(router, {"walk"}, (0.0, 0.0, 0.0))
    assert router.selected == "stand"

    active = _route_once(router, {"walk"}, (0.25, 0.0, 0.0))
    assert active == {"walk"}


def test_router_holds_stand_until_the_previous_slot_releases():
    walk, stand = _FakePolicyMove(), _FakePolicyMove()
    walk.state = MoveState.STOPPING
    router = PolicyRouter({"walk": walk, "stand": stand}, dwell_ticks=1)

    active = _route_once(router, {"walk"}, (0.0, 0.0, 0.0))
    assert active == set()  # never two policy moves at once

    walk.state = MoveState.INACTIVE
    active = _route_once(router, {"walk"}, (0.0, 0.0, 0.0))
    assert active == {"stand"}


def test_router_does_nothing_when_policies_are_off():
    walk, stand = _FakePolicyMove(), _FakePolicyMove()
    router = PolicyRouter({"walk": walk, "stand": stand}, dwell_ticks=1)

    for _ in range(3):
        active = _route_once(router, set(), (0.0, 0.0, 0.0))
        assert active == set()
    assert router.selected is None

    # A direct-drive move is never touched by the router.
    active = _route_once(router, {"squat"}, (0.0, 0.0, 0.0))
    assert active == {"squat"}


def test_router_keeps_the_last_policy_when_the_other_is_missing():
    # Only the walk slot is registered: routing must stay on walk, not hunt for stand.
    walk = _FakePolicyMove()
    router = PolicyRouter({"walk": walk, "squat": object()}, slots=("walk", "stand"), dwell_ticks=1)
    active = _route_once(router, {"walk"}, (0.0, 0.0, 0.0))
    assert active == {"walk"}


# ---------------------------------------------------------------------------
# Posture / gesture / recovery routing

FALLEN_QUAT = (math.cos(math.radians(100) / 2), math.sin(math.radians(100) / 2), 0.0, 0.0)
BOWED_QUAT = (math.cos(math.radians(50) / 2), 0.0, math.sin(math.radians(50) / 2), 0.0)


def test_router_prefers_the_posture_slot_for_the_idle_branch():
    walk, stand, sitstand = _FakePolicyMove(), _FakePolicyMove(), _FakePolicyMove()
    router = PolicyRouter(
        {"walk": walk, "stand": stand, "sitstand": sitstand}, dwell_ticks=1
    )

    assert _route_once(router, {"walk"}, (0.4, 0.0, 0.0)) == {"walk"}
    # Idle: sitstand owns the posture, stand.onnx stays as the unused fallback.
    assert _route_once(router, {"walk"}, (0.0, 0.0, 0.0)) == {"sitstand"}

    # An untrained posture policy falls back to the plain stand slot.
    untrained = PolicyRouter(
        {"walk": _FakePolicyMove(), "stand": _FakePolicyMove(),
         "sitstand": _FakePolicyMove(installed=False)},
        dwell_ticks=1,
    )
    assert _route_once(untrained, {"walk"}, (0.0, 0.0, 0.0)) == {"stand"}


def test_gesture_request_latches_one_full_episode():
    gesture = _FakePolicyMove()
    router = PolicyRouter(
        {"walk": _FakePolicyMove(), "stand": _FakePolicyMove(), "groundpick": gesture},
        dwell_ticks=1,
    )

    # One press: the gesture takes the pipeline and keeps it while running.
    assert _route_once(router, {"walk"}, (0.0, 0.0, 0.0), gestures={"groundpick": 1}) == {"groundpick"}
    assert router.engaged == "groundpick"
    assert _route_once(router, {"walk"}, (0.4, 0.0, 0.0)) == {"groundpick"}

    # Completion hands back to the locomotion layer; the consumed press is not
    # replayed, and a second one is needed for a second cycle.
    gesture.finished = True
    assert _route_once(router, {"walk"}, (0.0, 0.0, 0.0)) == {"stand"}
    assert router.engaged is None
    assert _route_once(router, {"walk"}, (0.0, 0.0, 0.0)) == {"stand"}
    assert _route_once(router, {"walk"}, (0.0, 0.0, 0.0), gestures={"groundpick": 2}) == {"groundpick"}


def test_untrained_gesture_slot_ignores_the_request():
    router = PolicyRouter(
        {"walk": _FakePolicyMove(), "stand": _FakePolicyMove(),
         "groundpick": _FakePolicyMove(installed=False)},
        dwell_ticks=1,
    )
    active = _route_once(router, {"walk"}, (0.0, 0.0, 0.0), gestures={"groundpick": 1})
    assert active == {"stand"}


def test_recovery_preempts_a_gesture_when_the_duck_falls():
    gesture = _FakePolicyMove()
    recovery = _FakePolicyMove()
    router = PolicyRouter(
        {"walk": _FakePolicyMove(), "stand": _FakePolicyMove(),
         "groundpick": gesture, "standup": recovery},
        dwell_ticks=1,
    )

    assert _route_once(router, {"walk"}, (0.0, 0.0, 0.0), gestures={"groundpick": 1}) == {"groundpick"}

    # Down: the recovery layer takes the pipeline away from the gesture.
    active = _route_once(router, {"walk"}, (0.0, 0.0, 0.0), quat=FALLEN_QUAT, time_s=1.0)
    assert active == {"standup"}
    assert router.engaged == "standup"

    # A finished attempt releases, then the retry cooldown keeps the duck on
    # the locomotion layer until the next attempt.
    recovery.finished = True
    assert _route_once(router, {"walk"}, (0.0, 0.0, 0.0), quat=FALLEN_QUAT, time_s=2.0) == {"stand"}
    assert _route_once(router, {"walk"}, (0.0, 0.0, 0.0), quat=FALLEN_QUAT,
                       time_s=2.0 + constants.RECOVERY_RETRY_DELAY_S) == {"standup"}

    # Upright again: no new attempt.
    recovery.finished = True
    router._retry_after_s = float("-inf")
    assert _route_once(router, {"walk"}, (0.0, 0.0, 0.0), time_s=20.0) == {"stand"}


def test_a_deliberate_bow_is_not_a_fall():
    # Ground pick bows to ~50 deg on purpose: past the walk freeze (-0.5) but
    # well inside the recovery gate (-0.2, i.e. 78 deg).
    walk = _FakePolicyMove()
    router = PolicyRouter({"walk": walk, "stand": _FakePolicyMove(),
                           "standup": _FakePolicyMove()}, dwell_ticks=1)
    active = _route_once(router, {"walk"}, (0.0, 0.0, 0.0), quat=BOWED_QUAT)
    assert active == {"stand"}
    assert router.engaged is None


def _roll_router():
    roll = _FakePolicyMove(profile=constants.ROULADE_COMMAND_PROFILE)
    recovery = _FakePolicyMove()
    router = PolicyRouter(
        {"walk": _FakePolicyMove(), "stand": _FakePolicyMove(),
         "roulade": roll, "standup": recovery},
        dwell_ticks=1,
    )
    return router, roll, recovery


def test_a_deliberate_roll_is_not_a_fall():
    # The roulade profile declares an inverted gate, so crossing the recovery
    # gate is the trick working, not an accident: no preemption while it runs.
    router, roll, _recovery = _roll_router()

    assert _route_once(router, {"walk"}, (0.0, 0.0, 0.0),
                       gestures={"roulade": 1}) == {"roulade"}
    assert router.engaged == "roulade"

    for time_s in (1.0, 2.0, 3.0):
        assert _route_once(router, {"walk"}, (0.0, 0.0, 0.0), quat=UPSIDE_DOWN_QUAT,
                           time_s=time_s) == {"roulade"}
    assert router.engaged == "roulade"

    # The explicit standup request stays as the escape hatch.
    assert _route_once(router, {"walk"}, (0.0, 0.0, 0.0), quat=UPSIDE_DOWN_QUAT,
                       time_s=4.0, gestures={"standup": 1}) == {"standup"}
    assert router.engaged == "standup"


def test_a_failed_roll_hands_the_duck_to_the_recovery():
    # Same protection, but the roll gives up with the duck still down: once the
    # episode is released there is nothing left to hold the recovery off.
    router, roll, _recovery = _roll_router()
    assert _route_once(router, {"walk"}, (0.0, 0.0, 0.0),
                       gestures={"roulade": 1}) == {"roulade"}

    roll.finished = True
    assert _route_once(router, {"walk"}, (0.0, 0.0, 0.0), quat=UPSIDE_DOWN_QUAT,
                       time_s=constants.ROULADE_ATTEMPT_S) == {"stand"}
    assert router.engaged is None
    assert _route_once(router, {"walk"}, (0.0, 0.0, 0.0), quat=UPSIDE_DOWN_QUAT,
                       time_s=constants.ROULADE_ATTEMPT_S + 1.0) == {"standup"}
    assert router.engaged == "standup"


def test_a_kick_is_preemptible_because_it_cannot_invert():
    # The mirror of the roll: the kick profile has no inverted gate, so passing
    # the recovery gate during a swing is an accident and the recovery takes the
    # pipeline on the same tick, without waiting for the window to expire.
    kick = _FakePolicyMove(profile=constants.BALLKICK_COMMAND_PROFILE)
    recovery = _FakePolicyMove()
    router = PolicyRouter(
        {"walk": _FakePolicyMove(), "stand": _FakePolicyMove(),
         "ballkick": kick, "standup": recovery},
        dwell_ticks=1,
    )

    assert _route_once(router, {"walk"}, (0.0, 0.0, 0.0),
                       gestures={"ballkick": 1}) == {"ballkick"}
    assert router.engaged == "ballkick"

    assert _route_once(router, {"walk"}, (0.0, 0.0, 0.0), quat=FALLEN_QUAT,
                       time_s=1.0) == {"standup"}
    assert router.engaged == "standup"


def test_gesture_priority_follows_the_declared_slot_order():
    # EPISODIC_POLICY_SLOTS is a priority list, and the router takes the first
    # entry with a pending request: the kicks (last, one per foot) must never win
    # a tie against the gestures that have an observable end.
    kick = _FakePolicyMove(profile=constants.BALLKICK_COMMAND_PROFILE)
    router = PolicyRouter(
        {"walk": _FakePolicyMove(), "stand": _FakePolicyMove(),
         "groundpick": _FakePolicyMove(), "roulade": _FakePolicyMove(),
         "ballkick": kick},
        dwell_ticks=1,
    )

    assert constants.EPISODIC_POLICY_SLOTS[-2:] == ("ballkick", "ballkick_left")
    assert _route_once(router, {"walk"}, (0.0, 0.0, 0.0), gestures={
        "groundpick": 1, "roulade": 1, "ballkick": 1,
    }) == {"groundpick"}

    # With the pick and the roll already consumed, the same still-pending kick
    # request lands.
    pending = {"groundpick": 1, "roulade": 1, "ballkick": 1}
    router._seen_requests.update({"groundpick": 1, "roulade": 1})
    router._engaged = None
    assert _route_once(router, {"walk"}, (0.0, 0.0, 0.0), gestures=pending) == {"ballkick"}
    assert router.engaged == "ballkick"


def test_nothing_is_routed_above_when_the_policies_are_off():
    gesture = _FakePolicyMove()
    router = PolicyRouter(
        {"walk": _FakePolicyMove(), "stand": _FakePolicyMove(), "groundpick": gesture},
        dwell_ticks=1,
    )
    # Requests made while the RL layer is off are dropped, not banked.
    for _ in range(3):
        assert _route_once(router, set(), (0.0, 0.0, 0.0), gestures={"groundpick": 1}) == set()
    assert _route_once(router, {"walk"}, (0.0, 0.0, 0.0), gestures={"groundpick": 1}) == {"stand"}


def test_router_waits_for_the_released_slot_to_stop():
    gesture = _FakePolicyMove()
    gesture.state = MoveState.STOPPING
    router = PolicyRouter(
        {"walk": _FakePolicyMove(), "stand": _FakePolicyMove(), "groundpick": gesture},
        dwell_ticks=1,
    )
    # The gesture is still unwinding its STOPPING transition: no overlap.
    assert _route_once(router, {"walk"}, (0.0, 0.0, 0.0), gestures={"groundpick": 1}) == set()
    gesture.state = MoveState.INACTIVE
    assert _route_once(router, {"walk"}, (0.0, 0.0, 0.0), gestures={"groundpick": 1}) == {"groundpick"}


# ---------------------------------------------------------------------------
# Self-recovering locomotion (velstand): one network, two jobs

def _velstand_router(*, installed=True, walk=True, standup=True):
    """A duck that has the velstand file next to the slots it takes over from."""
    velstand = _FakePolicyMove(installed)
    moves = {"velstand": velstand, "stand": _FakePolicyMove(), "sitstand": _FakePolicyMove()}
    if walk:
        moves["walk"] = _FakePolicyMove()
    if standup:
        moves["standup"] = _FakePolicyMove()
    return PolicyRouter(moves, dwell_ticks=1), velstand, moves


def test_velstand_takes_both_locomotion_branches():
    # The idle branch is the one at risk: walk hands a released stick over to an
    # idle posture slot, and velstand would lose the duck it is holding upright --
    # and every fall that follows -- to a policy that cannot get back up.
    router, velstand, moves = _velstand_router()
    assert _route_once(router, {"walk"}, (0.4, 0.0, 0.0)) == {"velstand"}
    for _ in range(3):
        assert _route_once(router, {"walk"}, (0.0, 0.0, 0.0)) == {"velstand"}
    assert router.selected == "velstand"
    assert router._idle_slots == ()
    assert moves["sitstand"].state == MoveState.INACTIVE


def test_velstand_switches_the_recovery_layer_off():
    router, _velstand, moves = _velstand_router()
    assert _route_once(router, {"walk"}, (0.0, 0.0, 0.0)) == {"velstand"}

    # Down: nothing is handed over. The locomotion policy IS the recovery policy,
    # and its own last_action history is the one the lying pose belongs to.
    assert _route_once(router, {"walk"}, (0.0, 0.0, 0.0),
                       quat=FALLEN_QUAT, time_s=1.0) == {"velstand"}
    assert router.engaged is None

    # The explicit standup request goes the same way: a second network cannot be
    # started cold in the middle of a recovery. The escape hatch for a velstand
    # that will not get up is the RL master switch, which parks the joints.
    assert _route_once(router, {"walk"}, (0.0, 0.0, 0.0), quat=FALLEN_QUAT,
                       time_s=2.0, gestures={"standup": 1}) == {"velstand"}
    assert moves["standup"].state == MoveState.INACTIVE


def test_velstand_answers_the_walk_toggle_without_a_walk_file():
    # The interesting tutorial case: velstand.onnx is the ONLY locomotion policy,
    # and the master switch is still the key that used to mean walk.
    velstand = _FakePolicyMove()
    router = PolicyRouter({"velstand": velstand}, dwell_ticks=1)
    assert _route_once(router, {"walk"}, (0.4, 0.0, 0.0)) == {"velstand"}
    # The pressed key's own name is cleared on the way: what is registered is what
    # runs, and no untrained slot name can survive into active_moves.
    assert "walk" not in _route_once(router, {"walk"}, (0.0, 0.0, 0.0))
    assert _route_once(router, set(), (0.4, 0.0, 0.0)) == set()


def test_a_finished_roll_falls_back_to_velstand_not_standup():
    # A failed roulade used to be the recovery's job the moment its window closed
    # (test_a_failed_roll_hands_the_duck_to_the_recovery). With velstand loaded,
    # the same duck on its back goes back to the one policy that also walks.
    roll = _FakePolicyMove(profile=constants.ROULADE_COMMAND_PROFILE)
    moves = {"walk": _FakePolicyMove(), "stand": _FakePolicyMove(),
             "velstand": _FakePolicyMove(), "roulade": roll, "standup": _FakePolicyMove()}
    router = PolicyRouter(moves, dwell_ticks=1)

    assert _route_once(router, {"walk"}, (0.0, 0.0, 0.0),
                       gestures={"roulade": 1}) == {"roulade"}
    roll.finished = True
    assert _route_once(router, {"walk"}, (0.0, 0.0, 0.0),
                       quat=FALLEN_QUAT, time_s=7.0) == {"velstand"}
    assert router.engaged is None
    assert _route_once(router, {"walk"}, (0.0, 0.0, 0.0),
                       quat=FALLEN_QUAT, time_s=8.0) == {"velstand"}
    assert moves["standup"].state == MoveState.INACTIVE


def test_velstand_is_not_routed_when_its_file_is_missing():
    # The suppression is a consequence of the INSTALL, never of the file existing
    # in the registry: an untrained velstand leaves walk, the idle posture slot
    # and the standup recovery exactly where they were.
    router, _velstand, _moves = _velstand_router(installed=False)
    assert router._self_recovering is None
    assert _route_once(router, {"walk"}, (0.4, 0.0, 0.0)) == {"walk"}
    assert _route_once(router, {"walk"}, (0.0, 0.0, 0.0)) == {"sitstand"}
    assert _route_once(router, {"walk"}, (0.0, 0.0, 0.0),
                       quat=FALLEN_QUAT, time_s=1.0) == {"standup"}
    assert router.engaged == "standup"


def test_velstand_is_a_locomotion_slot_in_no_episode_layer():
    # Being in POLICY_SLOT_SPECS registers the file; being in a LAYER list would
    # make it a gesture or a recovery episode, which is the design this slot
    # replaces. The router derives the override from this one list.
    assert constants.SELF_RECOVERING_POLICY_SLOTS == ("velstand",)
    for group in (constants.POLICY_SLOTS, constants.IDLE_POLICY_SLOTS,
                  constants.EPISODIC_POLICY_SLOTS, constants.RECOVERY_POLICY_SLOTS):
        assert "velstand" not in group, group
    assert ("velstand", constants.VELSTAND_POLICY_NAME, constants.VELSTAND_COMMAND_PROFILE) \
        in policy_move.POLICY_SLOT_SPECS


# ---------------------------------------------------------------------------
# Head behavior sequencer

def test_idle_glance_starts_after_the_delay():
    seq = head_behavior.HeadBehaviorSequencer()
    commands = []
    for step in range(int(6.0 / 0.02)):
        obs = make_observation(time_s=step * 0.02, velocity=(0.0, 0.0, 0.0))
        # first tick records the "last motion" reference, then idle can start
        if step == 0:
            seq.update(make_observation(time_s=0.0, velocity=(0.5, 0.0, 0.0)))
            continue
        seq.update(obs)
        commands.append(head_behavior.get_head_command())

    assert commands[0] == pytest.approx([0.0] * 4, abs=1e-6)
    assert any(any(abs(v) > 1e-3 for v in cmd) for cmd in commands), "no glance ever started"
    for cmd in commands:
        for value, (lo, hi) in zip(cmd, constants.HEAD_IDLE_RANGE):
            assert lo - 1e-6 <= value <= hi + 1e-6


def test_glance_stops_while_the_robot_is_commanded_to_move():
    seq = head_behavior.HeadBehaviorSequencer()
    for step in range(int(4.0 / 0.02)):
        seq.update(make_observation(time_s=step * 0.02, velocity=(0.0, 0.0, 0.0)))
    head_behavior.set_head_command([0.0, 0.0, 0.0, 0.0])
    seq.reset()

    for step in range(int(4.0 / 0.02)):
        seq.update(make_observation(time_s=step * 0.02, velocity=(0.4, 0.0, 0.0)))
    assert head_behavior.get_head_command() == pytest.approx([0.0] * 4, abs=1e-6)


def test_emotion_keyframes_start_and_end_neutral():
    seq = head_behavior.HeadBehaviorSequencer()
    assert seq.play("yes") is True

    seen = []
    for step in range(int(2.0 / 0.02)):
        seq.update(make_observation(time_s=step * 0.02, velocity=(0.0, 0.0, 0.0)))
        seen.append(head_behavior.get_head_command())

    assert seen[0] == pytest.approx([0.0] * 4, abs=1e-6)
    assert any(abs(v[1]) > 0.05 for v in seen), "nod never moved the head"
    assert seen[-1] == pytest.approx([0.0] * 4, abs=1e-6)
    assert seq._emotion is None  # one-shot finished


def test_unknown_emotion_is_refused():
    seq = head_behavior.HeadBehaviorSequencer()
    assert seq.play("dance") is False


def test_emotion_ranges_stay_inside_the_command_limits():
    for name, keyframes in head_behavior.EMOTION_KEYFRAMES.items():
        assert keyframes[0][1] == (0.0, 0.0, 0.0, 0.0), name
        assert keyframes[-1][1] == (0.0, 0.0, 0.0, 0.0), name
        for _, pose in keyframes:
            for value, (lo, hi) in zip(pose, constants.HEAD_CMD_LIMITS):
                assert lo <= value <= hi, f"{name}: {value} outside ({lo}, {hi})"
        assert 0.8 <= keyframes[-1][0] <= 2.5, f"{name}: unexpected duration"


def test_attitude_fallback_still_applies_the_mount_rotation_once():
    """Without body_quat, the sensor attitude is converted, not used as-is."""
    from imu_reader import imu_quat_to_body

    move = PolicyMove()
    sensor_quat = (0.9659258, 0.0, 0.2588190, 0.0)
    trunk_quat = list(imu_quat_to_body(sensor_quat))

    with_body = make_observation(quat=sensor_quat)
    with_body.robot_state.body_quat = trunk_quat
    without_body = make_observation(quat=sensor_quat)
    without_body.robot_state.body_quat = []

    expected = quat_apply_inverse(trunk_quat, [0.0, 0.0, -1.0])
    assert move._trunk_projected_gravity(with_body) == pytest.approx(expected, abs=1e-6)
    assert move._trunk_projected_gravity(without_body) == pytest.approx(expected, abs=1e-6)

    empty = make_observation()
    empty.robot_state.body_quat = []
    empty.robot_state.quat = []
    assert move._trunk_projected_gravity(empty) is None


def test_fall_detection_uses_the_trunk_frame():
    move = PolicyMove()
    # Lying on its back: trunk pitched 90 deg -> gravity z component ~ 0.
    q = (math.cos(math.radians(90) / 2), math.sin(math.radians(90) / 2), 0.0, 0.0)
    gravity = move._trunk_projected_gravity(make_observation(quat=q))
    assert gravity[2] > move._projected_gravity_z_threshold

    # Upright: z ~ -1, well below the threshold.
    gravity = move._trunk_projected_gravity(make_observation(quat=(1.0, 0.0, 0.0, 0.0)))
    assert gravity[2] == pytest.approx(-1.0, abs=1e-6)
