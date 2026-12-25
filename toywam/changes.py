"""Eight kinds of change that no model saw in training, applied at evaluation time.

Physics is nominal apart from the change. `sudden` changes begin at the first replanning
step after the object has covered half the distance to the goal, the rule used for `mid`
elsewhere. `start` changes hold from the first step. The ice patch is always on the
table; it becomes a change when the object slides onto it.

A strength of zero leaves the run bit-for-bit identical to one with no change.
"""

from dataclasses import dataclass

import numpy as np
import torch

from .data import NOMINAL, Episodes
from .evaluate import EvalConfig, Rollout
from .sim import OBJECT, OBJECT_VEL, IcePatch, sample_tasks, step

GUST_STEPS = 4  # 0.2 s
PATCH_RADIUS = 0.10  # m
PATCH_AT = 0.85  # center, as a share of the way from start to goal
VELOCITY_NOISE = 4.0  # velocity noise (m/s) per metre of position noise


@dataclass(frozen=True)
class Kind:
    title: str
    unit: str
    timings: tuple[str, ...]


KINDS = {
    "gust": Kind("Wind gust", "N for 0.2 s", ("sudden",)),
    "wind": Kind("Steady wind", "N", ("sudden", "start")),
    "shove": Kind("Shove", "m/s", ("sudden",)),
    "ice": Kind("Ice patch", "less friction inside", ("sudden",)),
    "motor": Kind("Weaker motor", "share of command lost", ("sudden", "start")),
    "noise": Kind("Sensor noise", "cm (sd)", ("sudden", "start")),
    "delay": Kind("Delayed reactions", "steps of 0.05 s", ("sudden", "start")),
    "goal": Kind("Goal moves", "cm", ("sudden",)),
}


@dataclass(frozen=True)
class Draws:
    """Everything random about the changes, fixed per task before any mode runs."""

    direction: np.ndarray  # (N, 2) unit vectors: gust, wind and goal move
    side: np.ndarray  # (N,) -1 or 1: which side a sideways shove comes from
    against: np.ndarray  # (N,) bool: shoved backwards rather than sideways
    noise: np.ndarray  # (N, steps + 1, 8) standard normal


@dataclass
class ChangedRun(Rollout):
    """`episodes` holds the true states, the commands and the final goals."""

    seen: Episodes  # what the model was shown
    executed: np.ndarray  # (N, steps, 2) commands after delay and motor loss
    goal_path: np.ndarray  # (N, steps + 1, 2)


def make_draws(seed: int, n: int, steps: int) -> Draws:
    rng = np.random.default_rng([seed, 4])
    angle = rng.uniform(-np.pi, np.pi, n)
    return Draws(
        direction=np.stack([np.cos(angle), np.sin(angle)], 1),
        side=rng.choice([-1.0, 1.0], n),
        against=np.arange(n) % 2 == 1,
        noise=rng.normal(size=(n, steps + 1, 8)),
    )


def selection_tasks(seed: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Tasks for choosing strengths; independent of training, speed matching and evaluation."""
    return sample_tasks(n, np.random.default_rng([seed, 3]))


def shove_velocity(obj: np.ndarray, goal: np.ndarray, draws: Draws, speed: float) -> np.ndarray:
    """Velocity added to the object: sideways, or straight back from the goal."""
    forward = goal - obj
    forward = forward / np.maximum(np.linalg.norm(forward, axis=1, keepdims=True), 1e-9)
    left = np.stack([-forward[:, 1], forward[:, 0]], 1)
    return speed * np.where(draws.against[:, None], -forward, draws.side[:, None] * left)


def rollout_change(
    controller,
    state: np.ndarray,
    goal: np.ndarray,
    kind: str,
    strength: float,
    timing: str,
    draws: Draws,
    cfg: EvalConfig,
) -> ChangedRun:
    """Run one change. `strength` is in the unit given by `KINDS`."""
    if kind not in KINDS or timing not in KINDS[kind].timings:
        raise ValueError(f"no {timing!r} version of {kind!r}")
    n, steps = len(state), cfg.steps
    rows = np.arange(n)
    friction, mass = np.full(n, NOMINAL[0]), np.full(n, NOMINAL[1])
    initial = np.linalg.norm(goal - state[:, OBJECT], axis=1)
    onset = np.full(n, 0 if timing == "start" else steps)
    history_start = np.zeros(n, dtype=int)
    first_goal, goal = goal, goal.copy()

    patch = None
    if kind == "ice":
        center = state[:, OBJECT] + PATCH_AT * (goal - state[:, OBJECT])
        patch = IcePatch(center, PATCH_RADIUS, NOMINAL[0] - strength)
    noise = strength / 100 * draws.noise * np.array([1.0] * 4 + [VELOCITY_NOISE] * 4)

    true = Episodes(torch.zeros(n, steps + 1, 8), torch.zeros(n, steps, 2), torch.zeros(n, 2))
    seen = Episodes(torch.zeros(n, steps + 1, 8), true.actions, torch.zeros(n, 2))
    commands, executed = np.zeros((n, steps, 2)), np.zeros((n, steps, 2))
    goal_path = np.zeros((n, steps + 1, 2))

    for t in range(steps + 1):
        fire = np.zeros(n, dtype=bool)
        if kind == "ice":
            onset[(onset == steps) & patch.contains(state[:, OBJECT])] = min(t, steps)
        elif timing == "sudden" and t % cfg.replan_every == 0 and t < steps:
            distance = np.linalg.norm(first_goal - state[:, OBJECT], axis=1)
            fire = (onset == steps) & (distance <= (1 - cfg.change_at) * initial)
            onset[fire] = t
        if kind == "shove" and fire.any():
            added = shove_velocity(state[:, OBJECT], goal, draws, strength)
            state = state.copy()
            state[fire, OBJECT_VEL] += added[fire]
        if kind == "goal":
            goal[fire] += strength / 100 * draws.direction[fire]
        active = t >= onset

        goal_path[:, t] = goal
        true.states[:, t] = torch.tensor(state)
        shown = state + noise[:, t] * active[:, None] if kind == "noise" else state
        seen.states[:, t] = torch.tensor(shown)
        seen.goals = torch.tensor(goal, dtype=torch.float32)
        if t == steps:
            break

        k = t % cfg.replan_every
        if k == 0:
            chunk = controller(seen, t, history_start, friction, mass)
        commands[:, t] = chunk[:, k]
        true.actions[:, t] = torch.tensor(chunk[:, k])

        command = commands[:, t]
        if kind == "delay":
            # Until the first late command arrives, the motor holds the last one it got.
            source = t - int(strength)
            held = np.where((onset > 0)[:, None], commands[rows, np.maximum(onset - 1, 0)], 0.0)
            late = np.where((source >= onset)[:, None], commands[:, max(source, 0)], held)
            command = np.where(active[:, None], late, command)
        if kind == "motor":
            command = np.where(active[:, None], (1 - strength) * command, command)
        executed[:, t] = command

        force = None
        if kind in ("gust", "wind"):
            blowing = active & (t < onset + GUST_STEPS) if kind == "gust" else active
            force = strength * draws.direction * blowing[:, None]
        state = step(state, command, friction, mass, force=force, patch=patch)

    true.goals = seen.goals
    return ChangedRun(true, onset, history_start, seen, executed, goal_path)
