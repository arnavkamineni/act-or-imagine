"""Demonstrations and the windows cut from them.

Everything the model sees is expressed in a local frame: origin at the current
object position, x-axis pointing at the goal. Friction and mass are never part
of the model input.
"""

from dataclasses import dataclass, replace

import numpy as np
import torch

from .expert import expert_action
from .sim import ACTION_DIM, STATE_DIM, sample_tasks, step

HISTORY = 12  # past states the model sees, including the current one
HORIZON = 8  # length of the action chunk and of the imagined future
POS_SCALE, VEL_SCALE, ACTION_SCALE = 0.1, 0.4, 0.8
STATE_SCALE = torch.tensor([POS_SCALE] * 4 + [VEL_SCALE] * 4)
TOKEN_DIM = STATE_DIM + ACTION_DIM + 1  # state, previous action, has-previous-action flag

NOMINAL = (0.30, 1.0)  # friction coefficient, mass in kg
FRICTION_RANGE = (0.08, 0.80)
MASS_RANGE = (0.30, 3.0)


@dataclass
class Episodes:
    """A batch of equally long trajectories."""

    states: torch.Tensor  # (N, T + 1, 8)
    actions: torch.Tensor  # (N, T, 2)
    goals: torch.Tensor  # (N, 2)


@dataclass
class Context:
    """Model input for a batch of decision points, plus the frame it is written in."""

    tokens: torch.Tensor  # (B, HISTORY, TOKEN_DIM), oldest first
    valid: torch.Tensor  # (B, HISTORY) bool
    goal_distance: torch.Tensor  # (B, 1), scaled
    origin: torch.Tensor  # (B, 2)
    rotation: torch.Tensor  # (B, 2, 2), world to local


def _rotate(vectors: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
    return torch.einsum("bij,btj->bti", rotation, vectors)


def _states_to_local(
    states: torch.Tensor, origin: torch.Tensor, rotation: torch.Tensor
) -> torch.Tensor:
    shift = origin[:, None]
    parts = [states[..., 0:2] - shift, states[..., 2:4] - shift, states[..., 4:6], states[..., 6:8]]
    return torch.cat([_rotate(p, rotation) for p in parts], -1) / STATE_SCALE


def mirror_context(ctx: Context) -> Context:
    """The same scene reflected about the line from object to goal."""
    flip = torch.tensor([1.0, -1.0] * (TOKEN_DIM // 2) + [1.0])
    return replace(ctx, tokens=ctx.tokens * flip)


def hide_velocity(ctx: Context) -> Context:
    """Blank the velocities, leaving positions only, as in a single still image."""
    tokens = ctx.tokens.clone()
    tokens[..., 4:STATE_DIM] = 0.0
    return replace(ctx, tokens=tokens)


def make_context(
    episodes: Episodes, index: torch.Tensor, t: torch.Tensor, length: torch.Tensor
) -> Context:
    """Build the model input at step `t` of episode `index`.

    `length` is how many past states (1..HISTORY) may be used. The oldest visible
    token never carries its previous action, because that action was taken before
    the visible window began.
    """
    now = episodes.states[index, t]
    origin = now[:, 2:4]
    to_goal = episodes.goals[index] - origin
    distance = to_goal.norm(dim=1, keepdim=True)
    x_axis = to_goal / distance.clamp_min(1e-6)
    y_axis = torch.stack([-x_axis[:, 1], x_axis[:, 0]], 1)
    rotation = torch.stack([x_axis, y_axis], 1)

    age = torch.arange(HISTORY - 1, -1, -1)
    steps = t[:, None] - age
    valid = (age < length[:, None]) & (steps >= 0)
    states = episodes.states[index[:, None], steps.clamp_min(0)]
    states = _states_to_local(states, origin, rotation)
    has_action = valid & (age < length[:, None] - 1) & (steps >= 1)
    previous = episodes.actions[index[:, None], (steps - 1).clamp_min(0)]
    previous = _rotate(previous, rotation) / ACTION_SCALE * has_action[..., None]
    tokens = torch.cat([states, previous, has_action[..., None].float()], -1)
    return Context(tokens * valid[..., None], valid, distance / POS_SCALE, origin, rotation)


def make_targets(
    episodes: Episodes, index: torch.Tensor, t: torch.Tensor, ctx: Context
) -> tuple[torch.Tensor, torch.Tensor]:
    """Next HORIZON states and actions in the local frame, scaled."""
    steps = t[:, None] + torch.arange(HORIZON)
    future = _states_to_local(episodes.states[index[:, None], steps + 1], ctx.origin, ctx.rotation)
    actions = _rotate(episodes.actions[index[:, None], steps], ctx.rotation) / ACTION_SCALE
    return future, actions


def actions_to_world(actions: torch.Tensor, ctx: Context) -> torch.Tensor:
    """Undo the scaling and rotation of a predicted action chunk."""
    return torch.einsum("bji,btj->bti", ctx.rotation, actions * ACTION_SCALE)


def sample_physics(
    n: int, rng: np.random.Generator, randomize: bool
) -> tuple[np.ndarray, np.ndarray]:
    """One friction and one mass per episode: log-uniform, or nominal everywhere."""
    if not randomize:
        return np.full(n, NOMINAL[0]), np.full(n, NOMINAL[1])
    friction = np.exp(rng.uniform(*np.log(FRICTION_RANGE), n))
    mass = np.exp(rng.uniform(*np.log(MASS_RANGE), n))
    return friction, mass


def collect_demos(
    n: int, steps: int, rng: np.random.Generator, randomize: bool = True, noise: float = 0.15
) -> Episodes:
    """Roll out the expert. Friction and mass stay constant within every episode.

    White noise on the executed action makes the expert show how to recover. The
    noise is stored with the action, so states and actions stay consistent; its mean
    is zero, so it does not bias the regression target.
    """
    state, goal = sample_tasks(n, rng)
    friction, mass = sample_physics(n, rng, randomize)
    level = noise * rng.uniform(0, 1, (n, 1))
    states, actions = [state], []
    for _ in range(steps):
        action = expert_action(state, goal, friction, mass) + level * rng.normal(size=(n, 2))
        state = step(state, action, friction, mass)
        states.append(state)
        actions.append(action)
    return Episodes(
        torch.tensor(np.stack(states, 1), dtype=torch.float32),
        torch.tensor(np.stack(actions, 1), dtype=torch.float32),
        torch.tensor(goal, dtype=torch.float32),
    )
