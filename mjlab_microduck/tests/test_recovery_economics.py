# Copyright 2026 Marc Duclusaud

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:

#     http://www.apache.org/licenses/LICENSE-2.0

"""Behaviour tests for the two recovery-economics terms the standup task runs on.

``fallen_state_penalty`` and ``recovery_success`` are stateful: both keep a
per-env buffer on the env object and move through an arm / release hysteresis.
That is precisely the part a numeric contract test on the cfg cannot see, and the
part that silently ruins a run when it is wrong -- an always-on tax makes the
attempt net-negative, a bounty that arms on a low-height gate gets farmed from
the sit, and a bounty whose gates differ from the tax's release leaves a state
that is charged forever and never rewarded.

These run against a stub env (no MuJoCo, no GPU, ~1 s) by driving a synthetic
tilt / height sequence, because what is under test is the state machine, not the
dynamics. The weights and gate values themselves are pinned in
``test_61d_obs_contract.py``; what lives here is the behaviour those pins depend
on, plus the machinery that MOVES the gate at runtime (``reward_param_curriculum``
and the tilt-band sampler).

Run with: uv run --group dev pytest tests/test_recovery_economics.py -q
"""

import math
import types

import pytest

torch = pytest.importorskip("torch")

from mjlab.managers.scene_entity_config import SceneEntityCfg  # noqa: E402

from mjlab_microduck.tasks import mdp  # noqa: E402

# Mirrors of microduck_standup_env_cfg: fall is defined by TILT only, "recovered"
# needs both gates, and the two terms have to agree on the recovery state.
FALLEN_TILT_DEG = 40.0
RECOVERED_UP_TILT_DEG = 25.0
RECOVERED_UP_Z = 0.095
MIN_FALLEN_S = 0.4

STAND_Z = 0.111
SIT_Z = 0.058
PRONE_Z = 0.06

STEP_DT_S = 0.02
FALLEN_STEPS = math.ceil(MIN_FALLEN_S / STEP_DT_S) + 1  # 21


class _Scene(dict):
    """dict with the attribute access the terms use for the terrain origins."""

    def __init__(self, num_envs, asset):
        super().__init__(robot=asset)
        self.terrain = types.SimpleNamespace(
            env_origins=torch.zeros(num_envs, 3, dtype=torch.float32)
        )


class StubEnv:
    """Just enough ManagerBasedRlEnv for the two terms: root state + clocks."""

    def __init__(self, num_envs: int = 1):
        self.num_envs = num_envs
        self.device = "cpu"
        self.step_dt = STEP_DT_S
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.int32)
        pos = torch.full((num_envs, 3), STAND_Z, dtype=torch.float32)
        quat = torch.tensor([_quat_x(0.0)] * num_envs, dtype=torch.float32)
        asset = types.SimpleNamespace(
            data=types.SimpleNamespace(
                root_link_pos_w=pos,
                root_link_quat_w=quat,
                root_link_lin_vel_w=torch.zeros(num_envs, 3, dtype=torch.float32),
            )
        )
        self.scene = _Scene(num_envs, asset)

    def set_pose(
        self, tilt_deg: float, z: float, fresh_episode: bool = False, vz: float = 0.0
    ):
        """Advance one control step with the trunk at ``tilt_deg`` / height ``z``.

        ``vz`` is the vertical trunk velocity the SUPPORTED half of the gate
        reads: a launch passes the tilt and height gates while still flying, and
        only that bound can tell it apart from standing.
        """
        data = self.scene["robot"].data
        data.root_link_quat_w = torch.tensor(
            [_quat_x(tilt_deg)] * self.num_envs, dtype=torch.float32
        )
        data.root_link_pos_w[:, 2] = z
        data.root_link_lin_vel_w[:, 2] = vz
        if fresh_episode:
            self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.int32)
        self.episode_length_buf += 1


def _quat_x(tilt_deg: float) -> list:
    """Unit quaternion for a rotation of ``tilt_deg`` about the body x axis.

    The terms read tilt as ``1 - 2*(qy^2 + qz^2)``, i.e. cos of the angle between
    body z and world z, so a pitch/roll of the same magnitude is identical here --
    which is exactly why neither of the two can be farmed by spinning in place.
    """
    half = math.radians(tilt_deg) / 2.0
    return [math.cos(half), math.sin(half), 0.0, 0.0]


@pytest.fixture()
def terms():
    """(tax, bounty) callables bound to the standup gates, over one stub env."""
    return make_gated_terms(StubEnv(), RECOVERED_UP_TILT_DEG, RECOVERED_UP_Z)


def make_gated_terms(
    env: StubEnv,
    up_tilt_deg: float,
    up_z: float,
    min_fallen_s: float = MIN_FALLEN_S,
    hold_s: float = 0.0,
    vz_abs_max: float = 0.0,
):
    """Bind the two terms to ONE gate, the way the cfg's curriculum does.

    The (tax, bounty) pair is what the recovery-gate curriculum rewrites in
    lockstep, so the behaviour tests need to be able to ask the same question at
    the START bar (40 deg / 0.070 m) as at the deployment bar. ``hold_s`` and
    ``vz_abs_max`` are handed to BOTH terms as one definition, which is the
    point: the cfg sets them from the same two constants, so a state that stops
    the tax must be a state that pays.
    """
    asset_cfg = SceneEntityCfg("robot")

    def tax():
        return float(
            mdp.fallen_state_penalty(
                env,
                asset_cfg=asset_cfg,
                gate_tilt_above_deg=FALLEN_TILT_DEG,
                release_tilt_below_deg=up_tilt_deg,
                release_z_above=up_z,
                release_vz_abs_max=vz_abs_max,
                release_hold_s=hold_s,
            )[0]
        )

    def bounty():
        return float(
            mdp.recovery_success(
                env,
                asset_cfg=asset_cfg,
                fallen_tilt_deg=FALLEN_TILT_DEG,
                min_fallen_s=min_fallen_s,
                up_tilt_deg=up_tilt_deg,
                up_z=up_z,
                up_vz_abs_max=vz_abs_max,
                up_hold_s=hold_s,
            )[0]
        )

    return env, tax, bounty


def _hold(env, tax, bounty, tilt, z, steps, fresh=False, vz=0.0, **skip):
    """Run ``steps`` steps in one pose, returning the (tax, bounty) traces."""
    taxes, bounties = [], []
    for i in range(steps):
        env.set_pose(tilt, z, fresh_episode=fresh and i == 0, vz=vz)
        taxes.append(tax())
        bounties.append(bounty())
    return taxes, bounties


def test_a_completed_recovery_fires_the_bounty_once_and_stops_the_tax(terms):
    env, tax, bounty = terms

    taxes, bounties = _hold(env, tax, bounty, 85.0, PRONE_Z, FALLEN_STEPS, fresh=True)
    assert taxes == [1.0] * FALLEN_STEPS  # charged from the first fallen step
    assert not any(bounties)

    taxes, bounties = _hold(env, tax, bounty, 10.0, STAND_Z, 5)
    # Fires on the arrival frame only, then re-arms solely by falling again --
    # otherwise standing still would be a reward farm.
    assert bounties[0] == 1.0
    assert not any(bounties[1:])
    assert taxes == [0.0] * 5


def test_a_crouch_short_of_the_stand_is_still_taxed_and_unpaid(terms):
    # Production velstand run-5 lesson: the gate that ends the tax must be the
    # gate that pays, and both must demand real height. A deep crouch is upright
    # but low; if it released the tax the recovery would learn to stop there.
    env, tax, bounty = terms

    _hold(env, tax, bounty, 85.0, PRONE_Z, FALLEN_STEPS, fresh=True)
    taxes, bounties = _hold(env, tax, bounty, 10.0, RECOVERED_UP_Z - 0.015, 6)
    assert taxes == [1.0] * 6
    assert not any(bounties)


def test_a_brief_tip_never_arms_the_bounty(terms):
    # min_fallen_s protects the endpoint from being farmed by wobbling across the
    # tilt gate, which a balancing-but-not-recovered policy does constantly.
    env, tax, bounty = terms

    _hold(env, tax, bounty, 10.0, STAND_Z, 3, fresh=True)
    _hold(env, tax, bounty, 85.0, PRONE_Z, max(2, FALLEN_STEPS // 4))
    _, bounties = _hold(env, tax, bounty, 10.0, STAND_Z, 4)
    assert not any(bounties)


def test_the_tax_never_charges_an_upright_sit(terms):
    # The gate is tilt-only BY DESIGN: the sit is at z = 0.058 with a vertical
    # trunk, and a height-sensitive gate would tax the posture the sitstand task
    # is trained to hold. Three production runs ended up sitting for exactly this
    # reason -- they paid a positive reward for a state instead of a posture.
    env, tax, bounty = terms

    taxes, bounties = _hold(env, tax, bounty, 10.0, SIT_Z, 8, fresh=True)
    assert taxes == [0.0] * 8
    assert not any(bounties)


def test_each_recovery_is_paid_once_across_two_falls(terms):
    env, tax, bounty = terms

    total = []
    _hold(env, tax, bounty, 10.0, STAND_Z, 2, fresh=True)
    for _ in range(2):
        _hold(env, tax, bounty, 85.0, PRONE_Z, FALLEN_STEPS)
        _, bounties = _hold(env, tax, bounty, 10.0, STAND_Z, 3)
        total.append(sum(bounties))
    assert total == [1.0, 1.0]


def test_a_reset_while_fallen_disarms_both_terms(terms):
    # Leftover arm state across episodes would let env 0's bounty pay for env 7's
    # recovery, and would keep taxing a freshly spawned stander.
    env, tax, bounty = terms

    _hold(env, tax, bounty, 85.0, PRONE_Z, FALLEN_STEPS, fresh=True)
    # New episode, spawned upright, never fallen: nothing charges, nothing pays.
    taxes, bounties = _hold(env, tax, bounty, 10.0, STAND_Z, 4, fresh=True)
    assert taxes == [0.0] * 4
    assert not any(bounties)


def test_an_easy_band_spawn_is_a_recovery_not_a_free_bounty():
    """Why the START gate needs its z half: the tilt halves collide at iter 0.

    The recovery-gate curriculum starts the bounty bar at the SAME 40 deg as the
    "genuinely fallen" arming gate, because 40 deg is the closest rung the
    measured policy can actually reach. That is only safe because the gate is a
    PAIR: the 75-90 deg fallen spawn arms it (and the élan rocks it past 40 deg
    again on the way up of the half-somersault) but still cannot collect, since
    the spawn heights (PRONE_Z, 0.050-0.065 m) stay under the 0.070 m bar.
    """
    env = StubEnv()
    _, tax, bounty = make_gated_terms(env, up_tilt_deg=40.0, up_z=0.070)

    taxes, bounties = _hold(env, tax, bounty, 45.0, 0.060, FALLEN_STEPS, fresh=True)
    assert taxes == [1.0] * FALLEN_STEPS, "an easy spawn must still be taxed"
    assert not any(bounties), "... and must not be 'recovered' on its own frame"

    # Leaving the floor is what collects: tilt alone would have paid at 41 deg.
    taxes, bounties = _hold(env, tax, bounty, 30.0, 0.068, 3)
    assert taxes == [1.0] * 3 and not any(bounties)
    taxes, bounties = _hold(env, tax, bounty, 30.0, 0.075, 4)
    assert bounties[0] == 1.0 and not any(bounties[1:])
    assert taxes == [0.0] * 4


# The shipped standup gate is a SUSTAINED and SUPPORTED state, not a frame, so
# the momentum birth cannot be paid out as a recovery. HOLD_STEPS is the number
# of masked control steps the cfg's 0.25 s needs at this rate.
SHIPPED_HOLD_S = 0.25
SHIPPED_VZ_ABS_MAX = 0.5
HOLD_STEPS = math.ceil(SHIPPED_HOLD_S / STEP_DT_S)


def test_a_flight_through_the_gate_is_not_a_recovery():
    """The whole reason the two extra arguments exist: the launch.

    The fallen spawn arrives with 1.5-3 rad/s of pitch rate, and the half-
    somersault that follows passes through tilt < 40 deg AND z > 0.07 m on its
    way up -- measured as 23 of 64 envs entering the START gate with no policy
    at all (/tmp/gate_dwell_probe.py). A frame-based gate pays +30 for that
    flight, which trains exactly the flip the 8000-iteration run never found.
    Rejecting moving frames and requiring the state to persist must also keep
    TAXING it, or the launch would at least buy a free rest.
    """
    env = StubEnv()
    _, tax, bounty = make_gated_terms(
        env, 40.0, 0.070, hold_s=SHIPPED_HOLD_S, vz_abs_max=SHIPPED_VZ_ABS_MAX
    )
    _hold(env, tax, bounty, 85.0, PRONE_Z, FALLEN_STEPS, fresh=True)

    # Airborne through the gate: upright, high, but climbing at 1.2 m/s.
    taxes, bounties = _hold(env, tax, bounty, 10.0, 0.111, 2 * HOLD_STEPS, vz=1.2)
    assert not any(bounties), "a launch must not be paid as a recovery"
    assert taxes == [1.0] * (2 * HOLD_STEPS), "... and must not release the tax"

    # The SAME pose, now landed: pays once, and only after the hold elapses.
    taxes, bounties = _hold(env, tax, bounty, 10.0, 0.111, HOLD_STEPS + 4, vz=0.0)
    assert sum(bounties) == 1.0, "a real stand still pays, exactly once"
    assert bounties.index(1.0) >= HOLD_STEPS - 2, "... but not before the hold"
    assert taxes[-1] == 0.0, "the release follows the same definition as the bounty"


def test_a_frame_dip_inside_the_hold_costs_time_not_the_whole_clock():
    """The persistence counter is LEAKY on purpose (-2 dt outside, + dt inside).

    A measured stand wobbles, and a strict "13 consecutive steps" counter would
    push the bounty back out of reach -- the second way the 2026-11 runs ended
    with recovery_success at 0.0. One dropped frame may not reset the clock, or
    the hold would silently become "13 consecutive steps" again.
    """
    env = StubEnv()
    _, tax, bounty = make_gated_terms(
        env, 40.0, 0.070, hold_s=SHIPPED_HOLD_S, vz_abs_max=SHIPPED_VZ_ABS_MAX
    )
    _hold(env, tax, bounty, 85.0, PRONE_Z, FALLEN_STEPS, fresh=True)

    bounties = []
    for i, tilt in enumerate([10.0] * 9 + [45.0] + [10.0] * 9):
        env.set_pose(tilt, 0.111, vz=0.0)
        tax()
        bounties.append(bounty())
    # A strict counter would restart at index 10 and need 13 more clean steps,
    # i.e. never pay inside this 19-step trace.
    assert sum(bounties) == 1.0, "one wobble inside the hold still collects"
    assert bounties.index(1.0) > 9, "... and it still cannot beat the hold"


def test_the_hold_defaults_to_off_for_every_other_task():
    """``hold_s=0`` / ``vz_abs_max=0`` must keep the historical frame semantics.

    The velstand and the older recipes call these same two terms without the new
    arguments. If the accumulator changed what a frame means there, a task whose
    policy is already published would silently get a different reward, which is
    the one edit this repository may never make by accident.
    """
    env = StubEnv()
    _, tax, bounty = make_gated_terms(env, 40.0, 0.070)

    _hold(env, tax, bounty, 85.0, PRONE_Z, FALLEN_STEPS, fresh=True)
    _, bounties = _hold(env, tax, bounty, 10.0, 0.111, 2, vz=1.2)
    assert bounties[0] == 1.0, "no hold asked for, the frame itself pays"


class _StubTermCfg:
    """Stand-in for RewardTermCfg: the managers hand back the LIVE object, and
    that is the only thing a param curriculum needs."""

    def __init__(self, params):
        self.params = params


class _StubManagers:
    def __init__(self, terms):
        self._terms = terms

    def get_term_cfg(self, name):
        return self._terms[name]


def test_reward_param_curriculum_rewrites_the_live_gate():
    """The helper has to bind the way CurriculumManager calls it.

    CurriculumManager.compute runs ``term_cfg.func(env, env_ids, **params)`` with
    env_ids POSITIONAL -- which is the entire reason this helper takes an
    env_ids argument it never reads. Without it, ``reward_name`` would receive an
    id tensor and the first env reset of the run would raise, i.e. the gate would
    silently never move. The helper must also leave the term's other params
    alone: the gate is two of five.
    """
    term = _StubTermCfg({
        "up_tilt_deg": 40.0,
        "up_z": 0.070,
        "min_fallen_s": 0.2,
        "fallen_tilt_deg": 40.0,
        "asset_cfg": SceneEntityCfg("robot"),
    })
    env = types.SimpleNamespace(
        common_step_counter=0,
        reward_manager=_StubManagers({"recovery_success": term}),
    )
    stages = [
        {"step": 0, "params": {"up_tilt_deg": 40.0, "up_z": 0.070}},
        {"step": 36_000, "params": {"up_tilt_deg": 30.0, "up_z": 0.088}},
        {"step": 108_000, "params": {"up_tilt_deg": 25.0, "up_z": 0.095}},
    ]
    env_ids = torch.zeros(4, dtype=torch.long)

    def apply(counter: int):
        env.common_step_counter = counter
        return mdp.reward_param_curriculum(env, env_ids, "recovery_success", stages)

    assert float(apply(0)) == 40.0, "the log value is the stage's first param"
    assert term.params["up_z"] == 0.070

    apply(35_999)  # one step short of the rung
    assert (term.params["up_tilt_deg"], term.params["up_z"]) == (40.0, 0.070)

    apply(36_000)
    assert (term.params["up_tilt_deg"], term.params["up_z"]) == (30.0, 0.088)
    apply(200_000)
    assert (term.params["up_tilt_deg"], term.params["up_z"]) == (25.0, 0.095)
    # The untouchables: everything the stage did not name survives the rewrite.
    assert term.params["min_fallen_s"] == 0.2
    assert term.params["fallen_tilt_deg"] == 40.0
    assert isinstance(term.params["asset_cfg"], SceneEntityCfg)


def test_lie_angle_band_samples_the_band_asked_for():
    """``_sampled_lie_angle`` is the tilt-axis curriculum, so its edges matter.

    The default (no band) must stay the historical flat 90 deg spawn or every
    other task changes start states by accident; an inverted request must
    collapse onto the ceiling instead of producing a negative-width uniform;
    and the ceiling must be unconditionally clamped to flat-prone, because
    beyond 90 deg the sampler starts spawning upside-down robots.
    """
    legacy = mdp._sampled_lie_angle(64, "cpu", 0.0)
    assert torch.equal(legacy, torch.full((64,), math.pi / 2))

    lo, hi = math.radians(45.0), math.radians(58.0)
    band = mdp._sampled_lie_angle(2048, "cpu", lo, hi)
    assert float(band.min()) >= lo and float(band.max()) <= hi
    assert float(band.max() - band.min()) > 0.5 * (hi - lo), "a band is not a spike"

    inverted = mdp._sampled_lie_angle(8, "cpu", math.radians(60.0), math.radians(45.0))
    assert torch.equal(inverted, torch.full((8,), math.radians(45.0)))

    overshot = mdp._sampled_lie_angle(8, "cpu", 0.0, math.pi)
    assert torch.equal(overshot, torch.full((8,), math.pi / 2))
