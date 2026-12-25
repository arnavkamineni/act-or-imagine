import numpy as np
import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from toywam.data import (
    HISTORY,
    HORIZON,
    Episodes,
    actions_to_world,
    collect_demos,
    make_context,
    make_targets,
    mirror_context,
)
from toywam.model import WorldActionModel
from toywam.train import TrainConfig, train


@pytest.fixture(scope="module")
def demos():
    return collect_demos(6, 40, np.random.default_rng(0))


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return WorldActionModel().eval()


def context(demos, t=20, length=HISTORY):
    n = len(demos.goals)
    return make_context(demos, torch.arange(n), torch.full((n,), t), torch.full((n,), length))


def test_context_hides_everything_before_the_visible_window(demos):
    changed = Episodes(demos.states.clone(), demos.actions.clone(), demos.goals)
    changed.states[:, :18] += 1.0
    changed.actions[:, :18] -= 1.0
    a, b = context(demos, 20, 3), context(changed, 20, 3)
    torch.testing.assert_close(a.tokens, b.tokens)
    assert a.valid.sum(1).tolist() == [3] * len(demos.goals)


def test_context_never_sees_the_future(demos):
    changed = Episodes(demos.states.clone(), demos.actions.clone(), demos.goals)
    changed.states[:, 21:] += 1.0
    changed.actions[:, 20:] -= 1.0
    torch.testing.assert_close(context(demos).tokens, context(changed).tokens)


def test_goal_lies_on_the_local_x_axis(demos):
    ctx = context(demos)
    local = torch.einsum("bij,bj->bi", ctx.rotation, demos.goals - ctx.origin)
    assert (local[:, 0] > 0).all()
    torch.testing.assert_close(local[:, 1], torch.zeros(len(local)), atol=1e-6, rtol=0)


def test_actions_round_trip_through_the_local_frame(demos):
    ctx = context(demos)
    n = len(demos.goals)
    _, actions = make_targets(demos, torch.arange(n), torch.full((n,), 20), ctx)
    torch.testing.assert_close(actions_to_world(actions, ctx), demos.actions[:, 20 : 20 + HORIZON])


def test_direct_mode_never_calls_the_imagination(demos, model, monkeypatch):
    def fail(*_):
        raise AssertionError("direct mode imagined a future")

    monkeypatch.setattr(model, "imagine", fail)
    monkeypatch.setattr(model, "inverse", fail)
    assert model.policy(context(demos), "direct").shape == (len(demos.goals), HORIZON, 2)


def test_imagine_mode_is_imagine_then_inverse(demos, model):
    ctx = context(demos)
    expected = model.inverse(ctx, model.imagine(ctx))
    torch.testing.assert_close(model.policy(ctx, "imagine"), expected)
    assert not torch.allclose(model.policy(ctx, "shuffled"), expected)


def test_unknown_mode_is_rejected(demos, model):
    with pytest.raises(ValueError):
        model.policy(context(demos), "dream")


def test_short_training_reduces_all_losses_and_is_reproducible():
    cfg = TrainConfig(episodes=100, iterations=60, batch_size=64)
    model, log = train(3, cfg)
    for name in ("act", "imagine", "inverse", "forward"):
        assert log[-1][name] < 0.7 * log[0][name]
    again, _ = train(3, cfg)
    for a, b in zip(model.parameters(), again.parameters(), strict=True):
        torch.testing.assert_close(a, b)


def test_refine_mode_drafts_then_refines_without_imagining(demos, model, monkeypatch):
    def fail(*_):
        raise AssertionError("the control imagined a future")

    monkeypatch.setattr(model, "imagine", fail)
    monkeypatch.setattr(model, "inverse", fail)
    ctx = context(demos)
    torch.testing.assert_close(model.policy(ctx, "refine"), model.refine(ctx, model.act(ctx)))
    assert model.policy(ctx, "mirror").shape == (len(demos.goals), HORIZON, 2)


def test_controls_cost_the_same_as_imagining(demos, model):
    ctx = context(demos)

    def cost(mode):
        with FlopCounterMode(display=False) as counter:
            model.policy(ctx, mode)
        return counter.get_total_flops()

    assert cost("refine") == pytest.approx(cost("imagine"), rel=0.01)
    assert cost("mirror") == 2 * cost("direct")
    assert cost("mirror") == pytest.approx(cost("imagine"), rel=0.15)


def test_mirror_mode_is_exactly_reflection_equivariant(demos, model):
    ctx = context(demos)
    reflected = model.policy(mirror_context(ctx), "mirror") * torch.tensor([1.0, -1.0])
    torch.testing.assert_close(model.policy(ctx, "mirror"), reflected)


def test_refine_loss_is_only_added_on_request():
    small = {"episodes": 60, "iterations": 60, "batch_size": 64}
    _, plain = train(3, TrainConfig(**small))
    _, extra = train(3, TrainConfig(**small, refine=True))
    assert "refine" not in plain[0]
    assert extra[-1]["refine"] < 0.7 * extra[0]["refine"]
