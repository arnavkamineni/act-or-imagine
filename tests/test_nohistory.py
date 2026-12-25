"""Models that see only the current observation must not be able to see anything else."""

import numpy as np
import pytest
import torch

from toywam.data import HISTORY, Episodes, collect_demos
from toywam.evaluate import EvalConfig, ModelController, evaluation_tasks, rollout
from toywam.model import WorldActionModel
from toywam.train import TrainConfig, sample_batch, train


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return WorldActionModel().eval()


@pytest.fixture(scope="module")
def demos():
    return collect_demos(8, 40, np.random.default_rng(0))


def plan(model, episodes, mode, **view):
    n = len(episodes.goals)
    ones = np.ones(n)
    controller = ModelController(model, mode, **view)
    return controller(episodes, 20, np.zeros(n, dtype=int), ones, ones)


@pytest.mark.parametrize("mode", ["direct", "imagine", "mirror"])
def test_actions_do_not_depend_on_the_past(model, demos, mode):
    changed = Episodes(demos.states.clone(), demos.actions + 1.0, demos.goals)
    changed.states[:, :20] += 0.3
    view = {"max_history": 1}
    np.testing.assert_array_equal(
        plan(model, demos, mode, **view), plan(model, changed, mode, **view)
    )
    # The same edit does change what a model with history does.
    assert not np.allclose(plan(model, demos, mode), plan(model, changed, mode))


def test_hidden_velocity_has_no_influence(model, demos):
    changed = Episodes(demos.states.clone(), demos.actions, demos.goals)
    changed.states[:, 20, 4:] += 0.3
    still = {"max_history": 1, "see_velocity": False}
    np.testing.assert_array_equal(
        plan(model, demos, "imagine", **still), plan(model, changed, "imagine", **still)
    )
    seen = {"max_history": 1}
    assert not np.allclose(
        plan(model, demos, "imagine", **seen), plan(model, changed, "imagine", **seen)
    )


def test_training_windows_hold_only_the_current_observation(demos):
    gen = torch.Generator().manual_seed(0)
    full, future, actions = sample_batch(demos, 64, gen)
    gen = torch.Generator().manual_seed(0)
    now, same_future, same_actions = sample_batch(demos, 64, gen, max_history=1)
    assert now.valid.sum(1).tolist() == [1] * 64 and now.valid[:, -1].all()
    assert (now.tokens[:, : HISTORY - 1] == 0).all()
    assert (now.tokens[:, -1, 8:] == 0).all()  # no previous action
    # Same windows and targets as with history: only the view differs.
    torch.testing.assert_close(now.tokens[:, -1, :8], full.tokens[:, -1, :8])
    torch.testing.assert_close(same_future, future)
    torch.testing.assert_close(same_actions, actions)


def test_wiping_history_changes_nothing_without_history(model):
    state, goal = evaluation_tasks(0, 24)
    cfg = EvalConfig(episodes=24)
    controller = ModelController(model, "direct", max_history=1)
    runs = [
        rollout(controller, state, goal, "friction_down", timing, cfg)
        for timing in ("mid", "mid_reset")
    ]
    torch.testing.assert_close(runs[0].episodes.states, runs[1].episodes.states)


def test_training_without_history_runs():
    cfg = TrainConfig(episodes=60, iterations=60, batch_size=64, max_history=1, see_velocity=False)
    _, log = train(3, cfg)
    assert log[-1]["act"] < 0.8 * log[0]["act"]
