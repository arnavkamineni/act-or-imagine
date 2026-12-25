import numpy as np
import pytest
import torch

from toywam.evaluate import (
    EvalConfig,
    ExpertController,
    Rollout,
    ScaledController,
    calibration_tasks,
    evaluation_tasks,
    match_push_speed,
    push_speed,
    rollout,
)

CFG = EvalConfig(episodes=48, replan_every=1)
EXPERT = ExpertController(True)


def test_scaling_multiplies_every_command():
    state, goal = evaluation_tasks(0, 8)
    run = rollout(EXPERT, state, goal, "nominal", "none", CFG)
    args = (run.episodes, 5, run.history_start, np.full(8, 0.3), np.full(8, 1.0))
    np.testing.assert_allclose(ScaledController(EXPERT, 0.9)(*args), 0.9 * EXPERT(*args))


def test_match_recovers_a_known_factor():
    state, goal = calibration_tasks(0, CFG.episodes)
    slowed = ScaledController(EXPERT, 0.85)
    target = push_speed(rollout(slowed, state, goal, "nominal", "none", CFG))
    factor = match_push_speed(EXPERT, target, state, goal, "nominal", "none", CFG)
    matched = rollout(ScaledController(EXPERT, factor), state, goal, "nominal", "none", CFG)
    assert push_speed(matched) == pytest.approx(target, abs=0.5)  # 48 tasks, so a little jagged
    assert factor == pytest.approx(0.85, abs=0.02)


@pytest.mark.parametrize(("target", "bound"), [(0.0, 0.60), (1000.0, 1.10)])
def test_unreachable_targets_return_the_nearest_bound(target, bound):
    state, goal = calibration_tasks(0, 16)
    assert match_push_speed(EXPERT, target, state, goal, "nominal", "none", CFG) == bound


def test_push_speed_counts_only_contact_with_a_moving_object():
    state, goal = evaluation_tasks(0, 1)
    run = rollout(EXPERT, state, goal, "nominal", "none", CFG)
    states = torch.zeros(1, 4, 8)
    states[0, :, 2] = torch.tensor([0.07, 0.07, 0.30, 0.07])  # third step: no contact
    states[0, :, 6] = torch.tensor([0.20, 0.40, 0.90, 0.005])  # fourth: nearly at rest
    run.episodes.states = states
    fake = Rollout(run.episodes, np.array([1]), np.array([0]))
    assert push_speed(fake) == pytest.approx(30.0, abs=1e-4)
    assert push_speed(fake, after_switch=True) == pytest.approx(40.0, abs=1e-4)


def test_calibration_and_evaluation_tasks_differ():
    a, b = calibration_tasks(3, 16)[0], evaluation_tasks(3, 16)[0]
    assert not np.allclose(a, b)
