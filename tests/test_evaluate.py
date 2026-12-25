from dataclasses import replace

import numpy as np
import pytest
import torch

from toywam.data import NOMINAL
from toywam.evaluate import (
    FRICTION_DROPS,
    SHIFTS,
    EvalConfig,
    ExpertController,
    ModelController,
    conditions,
    evaluation_tasks,
    forward_error,
    rollout,
    visible_length,
)
from toywam.model import WorldActionModel

CFG = EvalConfig(episodes=24)


class Recorder:
    """Drives with the expert, chunked by holding the action, and logs its inputs."""

    def __init__(self):
        self.calls = []

    def __call__(self, log, t, history_start, friction, mass):
        self.calls.append((t, history_start.copy(), friction.copy(), mass.copy()))
        action = ExpertController(True)(log, t, history_start, friction, mass)
        return np.repeat(action, CFG.replan_every, axis=1)


def run(timing, shift="friction_down"):
    controller = Recorder()
    state, goal = evaluation_tasks(0, CFG.episodes)
    return controller, rollout(controller, state, goal, shift, timing, CFG)


def test_conditions_are_complete():
    assert len(conditions()) == 1 + len(SHIFTS) * 3


def test_start_shift_applies_from_the_first_step():
    controller, _ = run("start")
    for _, _, friction, _ in controller.calls:
        assert (friction == SHIFTS["friction_down"][0]).all()


def test_mid_shift_switches_once_at_half_way_and_on_a_replan_step():
    controller, out = run("mid")
    assert (out.switch < CFG.steps).all() and (out.switch % CFG.replan_every == 0).all()
    for t, _, friction, _ in controller.calls:
        expected = np.where(t >= out.switch, SHIFTS["friction_down"][0], NOMINAL[0])
        np.testing.assert_array_equal(friction, expected)
    states, goals = out.episodes.states, out.episodes.goals
    rows = torch.arange(CFG.episodes)
    left = (states[rows, out.switch, 2:4] - goals).norm(dim=1)
    full = (states[:, 0, 2:4] - goals).norm(dim=1)
    before = (states[rows, out.switch - CFG.replan_every, 2:4] - goals).norm(dim=1)
    assert (left <= 0.5 * full + 1e-6).all() and (before > 0.5 * full - 1e-6).all()


def test_mid_and_mid_reset_and_nominal_agree_until_the_switch():
    _, mid = run("mid")
    _, reset = run("mid_reset")
    _, nominal = run("none", "nominal")
    np.testing.assert_array_equal(mid.switch, reset.switch)
    for i, s in enumerate(mid.switch):
        torch.testing.assert_close(
            mid.episodes.states[i, : s + 1], reset.episodes.states[i, : s + 1]
        )
        torch.testing.assert_close(
            mid.episodes.states[i, : s + 1], nominal.episodes.states[i, : s + 1]
        )


def test_only_mid_reset_wipes_the_history():
    assert (run("mid")[1].history_start == 0).all()
    reset = run("mid_reset")[1]
    np.testing.assert_array_equal(reset.history_start, reset.switch)
    np.testing.assert_array_equal(visible_length(20, np.array([0, 20, 18]), 12), [12, 1, 3])


@pytest.mark.parametrize("mode", ["direct", "imagine"])
def test_model_controller_ignores_the_true_physics(mode):
    torch.manual_seed(0)
    controller = ModelController(WorldActionModel().eval(), mode)
    _, out = run("mid")
    start = out.history_start
    a = controller(out.episodes, 12, start, np.full(24, 0.1), np.full(24, 1.0))
    b = controller(out.episodes, 12, start, np.full(24, 0.9), np.full(24, 3.0))
    np.testing.assert_array_equal(a, b)


def test_forward_error_has_one_entry_per_offset():
    torch.manual_seed(0)
    _, out = run("mid")
    errors = forward_error(WorldActionModel().eval(), out, CFG, range(-4, 9, 4))
    assert errors.shape == (4,) and np.isfinite(errors).all()


@pytest.mark.parametrize("change_at", [0.1, 0.75])
def test_change_time_follows_the_share_of_distance_covered(change_at):
    cfg = replace(CFG, change_at=change_at)
    state, goal = evaluation_tasks(0, cfg.episodes)
    out = rollout(Recorder(), state, goal, "friction_0.15", "mid", cfg)
    fired = out.switch < cfg.steps
    assert fired.mean() > 0.9
    left = (out.episodes.states[:, :-1, 2:4] - out.episodes.goals[:, None]).norm(dim=2).numpy()
    share_left = left / left[:, :1]
    for i in np.flatnonzero(fired):
        assert share_left[i, out.switch[i]] <= 1 - change_at + 1e-6
        assert share_left[i, out.switch[i] - cfg.replan_every] > 1 - change_at - 1e-6


def test_the_follow_up_contains_the_original_friction_drop():
    assert FRICTION_DROPS["friction_0.10"] == SHIFTS["friction_down"]
    assert EvalConfig().change_at == 0.5
