"""Each change: right size, right moment, nothing else altered, nothing at zero strength."""

import numpy as np
import pytest
import torch

from toywam.changes import (
    GUST_STEPS,
    KINDS,
    PATCH_AT,
    PATCH_RADIUS,
    VELOCITY_NOISE,
    make_draws,
    rollout_change,
    selection_tasks,
)
from toywam.data import NOMINAL
from toywam.evaluate import (
    EvalConfig,
    ModelController,
    calibration_tasks,
    evaluation_tasks,
    rollout,
)
from toywam.expert import expert_action
from toywam.model import WorldActionModel
from toywam.sim import CONFIG, GRAVITY, IcePatch, step

N = 40
CFG = EvalConfig(episodes=N)
DT = CONFIG.control_dt
CASES = [(kind, timing) for kind, info in KINDS.items() for timing in info.timings]
STRONG = {
    "gust": 6.0,
    "wind": 2.0,
    "shove": 0.8,
    "ice": 0.25,
    "motor": 0.4,
    "noise": 1.0,
    "delay": 4,
    "goal": 10.0,
}


class Expert:
    """The scripted expert, one action held per chunk. It sees what a model would see."""

    def __init__(self):
        self.seen = []

    def __call__(self, log, t, history_start, friction, mass):
        self.seen.append((t, log.states[:, t].clone(), log.goals.clone()))
        state, goal = log.states[:, t].double().numpy(), log.goals.double().numpy()
        return np.repeat(expert_action(state, goal, friction, mass)[:, None], 4, axis=1)


@pytest.fixture(scope="module")
def tasks():
    state, goal = evaluation_tasks(0, N)
    return state, goal, make_draws(0, N, CFG.steps)


@pytest.fixture(scope="module")
def runs(tasks):
    return {
        (kind, timing): rollout_change(
            Expert(), tasks[0], tasks[1], kind, STRONG[kind], timing, tasks[2], CFG
        )
        for kind, timing in CASES
    }


@pytest.fixture(scope="module")
def normal(tasks):
    return rollout(Expert(), tasks[0], tasks[1], "nominal", "none", CFG)


def replay(run, i, t, force=None, patch=None, command=None):
    """Advance task i one step from its recorded state, in double precision."""
    state = run.episodes.states[i : i + 1, t].double().numpy()
    command = run.executed[i : i + 1, t] if command is None else command
    mu, mass = np.array([NOMINAL[0]]), np.array([NOMINAL[1]])
    return step(state, command, mu, mass, force=force, patch=patch)[0]


@pytest.mark.parametrize(("kind", "timing"), CASES)
@pytest.mark.parametrize("mode", ["direct", "imagine"])
def test_zero_strength_is_bit_identical_to_the_normal_run(tasks, kind, timing, mode):
    torch.manual_seed(0)
    controller = ModelController(WorldActionModel().eval(), mode)
    state, goal, draws = tasks
    plain = rollout(controller, state, goal, "nominal", "none", CFG)
    zero = rollout_change(controller, state, goal, kind, 0, timing, draws, CFG)
    assert torch.equal(zero.episodes.states, plain.episodes.states)
    assert torch.equal(zero.seen.states, plain.episodes.states)
    assert torch.equal(zero.episodes.actions, plain.episodes.actions)
    assert torch.equal(zero.episodes.goals, plain.episodes.goals)


@pytest.mark.parametrize(("kind", "timing"), CASES)
def test_zero_strength_is_bit_identical_when_the_change_fires(tasks, normal, kind, timing):
    # An untrained model may never push the object; the expert always reaches the trigger.
    zero = rollout_change(Expert(), tasks[0], tasks[1], kind, 0, timing, tasks[2], CFG)
    assert (zero.switch < CFG.steps).mean() > 0.95
    assert torch.equal(zero.episodes.states, normal.episodes.states)
    assert torch.equal(zero.episodes.actions, normal.episodes.actions)


@pytest.mark.parametrize(("kind", "timing"), CASES)
def test_nothing_differs_before_the_change_and_something_does_after(runs, normal, kind, timing):
    run = runs[kind, timing]
    fired = run.switch < CFG.steps
    assert fired.mean() > 0.95
    for i in np.flatnonzero(fired):
        # A shove and noise act on the state of this very step, and an object that is on
        # the ice at this step slid onto it partway through the one before.
        until = run.switch[i]
        same = slice(0, until if kind in ("shove", "noise", "ice") else until + 1)
        assert torch.equal(run.seen.states[i, same], normal.episodes.states[i, same])
        assert torch.equal(run.episodes.actions[i, :until], normal.episodes.actions[i, :until])
    assert not torch.allclose(run.episodes.states, normal.episodes.states)


@pytest.mark.parametrize(("kind", "timing"), CASES)
def test_onset_is_the_same_moment_as_the_mid_trigger(runs, tasks, kind, timing):
    run = runs[kind, timing]
    if timing == "start":
        assert (run.switch == 0).all()
    elif kind != "ice":
        mid = rollout(Expert(), tasks[0], tasks[1], "friction_down", "mid", CFG)
        np.testing.assert_array_equal(run.switch, mid.switch)


@pytest.mark.parametrize("kind", ["gust", "wind"])
def test_wind_has_the_right_size_and_blows_only_when_it_should(runs, tasks, kind):
    run, draws = runs[kind, "sudden"], tasks[2]
    for i in range(8):
        for t in range(CFG.steps):
            on = run.switch[i] <= t and (kind == "wind" or t < run.switch[i] + GUST_STEPS)
            force = STRONG[kind] * draws.direction[i : i + 1] if on else None
            after = run.episodes.states[i, t + 1].double().numpy()
            np.testing.assert_allclose(replay(run, i, t, force=force), after, atol=2e-5)


def test_wind_force_accelerates_a_free_object_by_newtons_law():
    state = np.zeros((1, 8))
    state[0, 0] = -1.0  # pusher far away
    force = np.array([[5.0, 0.0]])
    end = step(state, np.zeros((1, 2)), np.array([0.3]), np.array([2.0]), force=force)
    assert end[0, 6] == 0.0  # friction (5.9 N) holds it
    force = np.array([[8.0, 0.0]])
    end = step(state, np.zeros((1, 2)), np.array([0.3]), np.array([2.0]), force=force)
    assert end[0, 6] == pytest.approx((8.0 / 2.0 - 0.3 * GRAVITY) * DT)


def test_shove_adds_the_right_velocity_once_and_in_the_right_direction(runs, normal, tasks):
    run, (_, goal, draws) = runs["shove", "sudden"], tasks
    for i in np.flatnonzero(run.switch < CFG.steps):
        t = run.switch[i]
        jump = (run.episodes.states[i, t] - normal.episodes.states[i, t]).double().numpy()
        np.testing.assert_allclose(jump[:6], 0, atol=1e-7)  # only the object's velocity
        assert np.linalg.norm(jump[6:]) == pytest.approx(STRONG["shove"], abs=1e-5)
        forward = goal[i] - normal.episodes.states[i, t, 2:4].double().numpy()
        along = jump[6:] @ forward / np.linalg.norm(forward) / STRONG["shove"]
        assert along == pytest.approx(-1.0 if draws.against[i] else 0.0, abs=1e-4)
        for later in range(t, CFG.steps):  # no second shove
            after = run.episodes.states[i, later + 1].double().numpy()
            np.testing.assert_allclose(replay(run, i, later), after, atol=2e-5)


def test_ice_changes_friction_inside_the_patch_only():
    patch = IcePatch(np.array([[1.0, 0.0]]), 0.1, 0.05)
    mu, mass, still = np.array([0.3]), np.array([1.0]), np.zeros((1, 2))
    for x, friction in ((1.0, 0.05), (0.5, 0.3), (1.5, 0.3)):
        state = np.array([[-5.0, 0, x, 0, 0, 0, 0.5, 0]])
        end = step(state, still, mu, mass, patch=patch)
        assert end[0, 6] == pytest.approx(0.5 - friction * GRAVITY * DT, abs=1e-9)


def test_ice_patch_is_where_it_should_be_and_starts_when_entered(runs, tasks):
    run, (state, goal, _) = runs["ice", "sudden"], tasks
    center = state[:, 2:4] + PATCH_AT * (goal - state[:, 2:4])
    path = run.episodes.states[:, :, 2:4].double().numpy()
    inside = np.linalg.norm(path - center[:, None], axis=2) < PATCH_RADIUS
    for i in np.flatnonzero(run.switch < CFG.steps):
        assert abs(np.linalg.norm(path[i, run.switch[i]] - center[i]) - PATCH_RADIUS) < 0.04
        assert not inside[i, : run.switch[i] - 1].any()


@pytest.mark.parametrize("timing", ["sudden", "start"])
def test_weaker_motor_loses_the_right_share_of_each_command(runs, timing):
    run = runs["motor", timing]
    commands = run.episodes.actions.double().numpy()
    active = np.arange(CFG.steps) >= run.switch[:, None]
    expected = np.where(active[..., None], 0.6, 1.0) * commands
    np.testing.assert_allclose(run.executed, expected, atol=1e-6)


@pytest.mark.parametrize("timing", ["sudden", "start"])
def test_noise_has_the_right_size_and_never_touches_the_true_state(runs, timing):
    run = runs["noise", timing]
    error = (run.seen.states - run.episodes.states).double().numpy()
    active = np.arange(CFG.steps + 1) >= run.switch[:, None]
    assert (error[~active] == 0).all()
    assert error[active][:, :4].std() == pytest.approx(0.01, rel=0.05)
    assert error[active][:, 4:].std() == pytest.approx(0.01 * VELOCITY_NOISE, rel=0.05)
    for i in range(5):
        for t in range(CFG.steps):
            after = run.episodes.states[i, t + 1].double().numpy()
            np.testing.assert_allclose(replay(run, i, t), after, atol=2e-5)


@pytest.mark.parametrize("timing", ["sudden", "start"])
def test_delay_shifts_commands_by_the_right_number_of_steps(runs, timing):
    run, d = runs["delay", timing], STRONG["delay"]
    commands = run.episodes.actions.double().numpy()
    for i in range(N):
        s = run.switch[i]
        held = commands[i, s - 1] if s > 0 else np.zeros(2)
        for t in range(CFG.steps):
            if t < s:
                expected = commands[i, t]
            elif t - d < s:
                expected = held
            else:
                expected = commands[i, t - d]
            np.testing.assert_allclose(run.executed[i, t], expected, atol=1e-6)


def test_goal_moves_once_by_the_right_distance_and_the_model_is_told(tasks):
    state, goal, draws = tasks
    controller = Expert()
    run = rollout_change(controller, state, goal, "goal", 10.0, "sudden", draws, CFG)
    for i in np.flatnonzero(run.switch < CFG.steps):
        s = run.switch[i]
        assert (run.goal_path[i, :s] == goal[i]).all()
        moved = goal[i] + 0.10 * draws.direction[i]
        np.testing.assert_allclose(run.goal_path[i, s:], np.tile(moved, (CFG.steps + 1 - s, 1)))
        for t, _, shown in controller.seen:
            expected = moved if t >= s else goal[i]
            np.testing.assert_allclose(shown[i], expected, atol=1e-6)
    np.testing.assert_allclose(run.episodes.goals, run.goal_path[:, -1], atol=1e-6)


def test_random_parts_are_fixed_per_task():
    a, b = make_draws(3, 16, 70), make_draws(3, 16, 70)
    np.testing.assert_array_equal(a.direction, b.direction)
    np.testing.assert_array_equal(a.noise, b.noise)
    assert a.against.sum() == 8
    np.testing.assert_allclose(np.linalg.norm(a.direction, axis=1), 1.0)


def test_strength_tasks_are_separate_from_all_others():
    a = selection_tasks(3, 16)[0]
    for other in (evaluation_tasks, calibration_tasks):
        assert not np.allclose(a, other(3, 16)[0])


@pytest.mark.parametrize("bad", [("gust", "start"), ("goal", "start"), ("rain", "sudden")])
def test_versions_that_make_no_sense_are_refused(tasks, bad):
    with pytest.raises(ValueError):
        rollout_change(Expert(), tasks[0], tasks[1], bad[0], 1.0, bad[1], tasks[2], CFG)
