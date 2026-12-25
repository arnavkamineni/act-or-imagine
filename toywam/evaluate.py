"""Closed-loop evaluation under friction and mass shifts.

Timings of a shift
    none      nominal physics throughout
    start     shifted physics from the first step
    mid       physics switch once the object has covered a set share of the way
              to the goal (half, unless a follow-up says otherwise)
    mid_reset as `mid`, but the model's history is wiped at the switch

`mid` and `mid_reset` are identical up to the switch and have the same state, the same
new physics and the same time left after it. They differ only in whether the model can
still see motion that was produced under the old physics.
"""

from dataclasses import dataclass

import numpy as np
import torch

from .data import (
    HISTORY,
    HORIZON,
    NOMINAL,
    POS_SCALE,
    Episodes,
    actions_to_world,
    hide_velocity,
    make_context,
    make_targets,
)
from .expert import expert_action
from .model import WorldActionModel
from .sim import CONFIG, OBJECT, OBJECT_VEL, PUSHER, sample_tasks, step

SHIFTS = {
    "friction_down": (0.10, 1.0),
    "friction_up": (0.75, 1.0),
    "mass_down": (0.30, 0.35),
    "mass_up": (0.30, 2.80),
}
TIMINGS = ("start", "mid", "mid_reset")
# Follow-up: friction after the drop, from mild to the bottom of the training range.
FRICTION_DROPS = {f"friction_{mu:.2f}": (mu, 1.0) for mu in (0.25, 0.20, 0.15, 0.10, 0.08)}
PHYSICS = {"nominal": NOMINAL, **SHIFTS, **FRICTION_DROPS}


@dataclass(frozen=True)
class EvalConfig:
    episodes: int = 256
    steps: int = 70
    replan_every: int = 4
    success_radius: float = 0.02
    rest_speed: float = 0.05
    max_history: int = HISTORY
    change_at: float = 0.5  # share of the way to the goal covered when `mid` begins


@dataclass
class Rollout:
    episodes: Episodes
    switch: np.ndarray  # step at which the physics changed; `steps` if it never did
    history_start: np.ndarray  # first step the model may look back to

    def final_distance(self) -> np.ndarray:
        final = self.episodes.states[:, -1, OBJECT]
        return (final - self.episodes.goals).norm(dim=1).numpy()

    def success(self, cfg: EvalConfig) -> np.ndarray:
        speed = self.episodes.states[:, -1, OBJECT_VEL].norm(dim=1).numpy()
        return (self.final_distance() < cfg.success_radius) & (speed < cfg.rest_speed)


def conditions() -> list[tuple[str, str]]:
    """All (shift, timing) pairs, nominal first."""
    return [("nominal", "none")] + [(s, t) for s in SHIFTS for t in TIMINGS]


def rollout(
    controller, state: np.ndarray, goal: np.ndarray, shift: str, timing: str, cfg: EvalConfig
) -> Rollout:
    """Run one condition. The controller is asked for actions every `replan_every` steps."""
    n = len(state)
    after = PHYSICS[shift]
    before = after if timing == "start" else NOMINAL
    friction, mass = np.full(n, before[0]), np.full(n, before[1])
    initial = np.linalg.norm(goal - state[:, OBJECT], axis=1)
    switch, history_start = np.full(n, cfg.steps), np.zeros(n, dtype=int)
    log = Episodes(
        torch.zeros(n, cfg.steps + 1, state.shape[1]),
        torch.zeros(n, cfg.steps, 2),
        torch.tensor(goal, dtype=torch.float32),
    )
    log.states[:, 0] = torch.tensor(state)

    for t in range(cfg.steps):
        k = t % cfg.replan_every
        if k == 0:
            # Switching only when a new chunk is due means that no condition is
            # left executing a plan that another condition gets to throw away.
            if timing in ("mid", "mid_reset"):
                distance = np.linalg.norm(goal - state[:, OBJECT], axis=1)
                fire = (switch == cfg.steps) & (distance <= (1 - cfg.change_at) * initial)
                switch[fire] = t
                friction[fire], mass[fire] = after
                if timing == "mid_reset":
                    history_start[fire] = t
            chunk = controller(log, t, history_start, friction, mass)
        action = chunk[:, k]
        state = step(state, action, friction, mass)
        log.actions[:, t] = torch.tensor(action)
        log.states[:, t + 1] = torch.tensor(state)
    return Rollout(log, switch, history_start)


def visible_length(t: int, history_start: np.ndarray, max_history: int) -> torch.Tensor:
    return torch.tensor(np.minimum(t - history_start + 1, max_history))


class ModelController:
    """Plans action chunks with the model, with or without imagining the future."""

    def __init__(
        self,
        model: WorldActionModel,
        mode: str,
        max_history: int = HISTORY,
        see_velocity: bool = True,
    ):
        self.model, self.mode = model, mode
        self.max_history, self.see_velocity = max_history, see_velocity

    @torch.no_grad()
    def __call__(self, log, t, history_start, friction, mass) -> np.ndarray:
        n = len(log.goals)
        length = visible_length(t, history_start, self.max_history)
        ctx = make_context(log, torch.arange(n), torch.full((n,), t), length)
        if not self.see_velocity:
            ctx = hide_velocity(ctx)
        return actions_to_world(self.model.policy(ctx, self.mode), ctx).double().numpy()


class ScaledController:
    """Another controller with every command multiplied by one fixed factor."""

    def __init__(self, controller, factor: float):
        self.controller, self.factor = controller, factor

    def __call__(self, log, t, history_start, friction, mass) -> np.ndarray:
        return self.factor * self.controller(log, t, history_start, friction, mass)


def push_speed(run: Rollout, after_switch: bool = False) -> float:
    """Mean object speed (cm/s) over the steps where the pusher touches a moving object.

    With `after_switch`, only steps from the change in physics onwards count.
    """
    states = run.episodes.states.numpy()
    gap = np.linalg.norm(states[..., PUSHER] - states[..., OBJECT], axis=-1)
    speed = np.linalg.norm(states[..., OBJECT_VEL], axis=-1)
    pushing = (gap < CONFIG.contact_distance + 0.003) & (speed > 0.01)
    if after_switch:
        pushing &= np.arange(states.shape[1]) >= run.switch[:, None]
    return float(100 * speed[pushing].mean())


def match_push_speed(
    controller,
    target: float,
    state: np.ndarray,
    goal: np.ndarray,
    shift: str,
    timing: str,
    cfg: EvalConfig,
    bounds: tuple[float, float] = (0.60, 1.10),
    iterations: int = 10,
) -> float:
    """Factor on the commands of `controller` that makes it push at `target` cm/s.

    Bisection, assuming that larger commands push faster. Success is never looked at. A
    target out of reach returns the nearest bound.
    """

    def speed(factor: float) -> float:
        scaled = ScaledController(controller, factor)
        return push_speed(rollout(scaled, state, goal, shift, timing, cfg))

    low, high = bounds
    if speed(low) >= target:
        return low
    if speed(high) <= target:
        return high
    for _ in range(iterations):
        middle = (low + high) / 2
        if speed(middle) < target:
            low = middle
        else:
            high = middle
    return (low + high) / 2


class ExpertController:
    """Reference controller. Replans every step, so use it with `replan_every=1`.

    If `informed` is false it keeps assuming nominal physics.
    """

    def __init__(self, informed: bool):
        self.informed = informed

    def __call__(self, log, t, history_start, friction, mass) -> np.ndarray:
        if not self.informed:
            friction = np.full_like(friction, NOMINAL[0])
            mass = np.full_like(mass, NOMINAL[1])
        state = log.states[:, t].double().numpy()
        return expert_action(state, log.goals.double().numpy(), friction, mass)[:, None]


@torch.no_grad()
def forward_error(
    model: WorldActionModel, run: Rollout, cfg: EvalConfig, offsets: range
) -> np.ndarray:
    """World-model error (cm) for the object position HORIZON steps ahead.

    The model is given the actions that were really executed, so this measures its
    knowledge of the physics and not of the policy. `offsets` are decision times
    relative to the switch; entries are the median over episodes.
    """
    index = torch.arange(len(run.switch))
    out = []
    for offset in offsets:
        t = torch.tensor(run.switch) + offset
        keep = (torch.tensor(run.switch) < cfg.steps) & (t >= 0) & (t + HORIZON <= cfg.steps)
        length = (t - torch.tensor(run.history_start) + 1).clamp(max=cfg.max_history)
        if offset < 0:  # a wiped history only exists from the switch onwards
            length = (t + 1).clamp(max=cfg.max_history)
        idx, when, length = index[keep], t[keep], length[keep]
        ctx = make_context(run.episodes, idx, when, length)
        future, actions = make_targets(run.episodes, idx, when, ctx)
        predicted = model.forward_dynamics(ctx, actions)
        miss = (predicted - future)[:, -1, OBJECT].norm(dim=1) * POS_SCALE * 100
        out.append(miss.median().item())
    return np.array(out)


def evaluation_tasks(seed: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Start states and goals for a seed; independent of the training stream."""
    return sample_tasks(n, np.random.default_rng([seed, 1]))


def calibration_tasks(seed: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Tasks for setting a speed match; independent of training and evaluation."""
    return sample_tasks(n, np.random.default_rng([seed, 2]))
