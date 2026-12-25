"""Training loop: one loss that covers all four uses of the model."""

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .data import (
    HISTORY,
    HORIZON,
    Context,
    Episodes,
    collect_demos,
    hide_velocity,
    make_context,
    make_targets,
)
from .model import WorldActionModel


@dataclass(frozen=True)
class TrainConfig:
    episodes: int = 4000
    episode_steps: int = 90
    action_noise: float = 0.15
    iterations: int = 4000
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    future_noise: float = 0.1  # added to the given future on half of the batch
    randomize_physics: bool = True
    refine: bool = False  # also learn to improve on its own draft actions
    max_history: int = HISTORY  # 1 means the current observation only
    see_velocity: bool = True


def sample_batch(
    episodes: Episodes,
    size: int,
    gen: torch.Generator,
    max_history: int = HISTORY,
    see_velocity: bool = True,
) -> tuple[Context, torch.Tensor, torch.Tensor]:
    """Random windows, with a randomly shortened history half of the time."""
    n, steps = episodes.actions.shape[:2]
    index = torch.randint(n, (size,), generator=gen)
    t = torch.randint(steps - HORIZON + 1, (size,), generator=gen)
    short = torch.randint(1, HISTORY + 1, (size,), generator=gen)
    length = torch.where(torch.rand(size, generator=gen) < 0.5, HISTORY, short)
    ctx = make_context(episodes, index, t, length.clamp(max=max_history))
    if not see_velocity:
        ctx = hide_velocity(ctx)
    future, actions = make_targets(episodes, index, t, ctx)
    # The task is mirror symmetric about the line from object to goal.
    mirror = torch.where(torch.rand(size, generator=gen) < 0.5, -1.0, 1.0)[:, None, None]
    flip_state = torch.cat([torch.ones_like(mirror), mirror], -1).repeat(1, 1, 4)
    flip_action = flip_state[..., :2]
    flag = torch.ones_like(mirror)
    ctx.tokens = ctx.tokens * torch.cat([flip_state, flip_action, flag], -1)
    return ctx, future * flip_state, actions * flip_action


def losses(
    model: WorldActionModel,
    ctx: Context,
    future: torch.Tensor,
    actions: torch.Tensor,
    noise: torch.Tensor,
    refine: bool = False,
) -> dict[str, torch.Tensor]:
    draft = model.act(ctx)
    parts = {
        "act": F.mse_loss(draft, actions),
        "imagine": F.mse_loss(model.imagine(ctx), future),
        "inverse": F.mse_loss(model.inverse(ctx, future + noise), actions),
        "forward": F.mse_loss(model.forward_dynamics(ctx, actions), future),
    }
    if refine:
        parts["refine"] = F.mse_loss(model.refine(ctx, draft.detach()), actions)
    return parts


def train(
    seed: int, cfg: TrainConfig = TrainConfig(), verbose: bool = False
) -> tuple[WorldActionModel, list[dict[str, float]]]:
    """Train one model. The seed controls the demonstrations, the init and the batches."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng([seed, 0])
    demos = collect_demos(
        cfg.episodes, cfg.episode_steps, rng, cfg.randomize_physics, cfg.action_noise
    )
    model = WorldActionModel()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    def schedule(i: int) -> float:
        warmup = min(1.0, (i + 1) / 200)
        return warmup * 0.5 * (1 + math.cos(math.pi * i / cfg.iterations))

    lr = torch.optim.lr_scheduler.LambdaLR(opt, schedule)
    log = []
    for i in range(cfg.iterations):
        ctx, future, actions = sample_batch(
            demos, cfg.batch_size, gen, cfg.max_history, cfg.see_velocity
        )
        noisy = torch.rand(cfg.batch_size, 1, 1, generator=gen) < 0.5
        noise = cfg.future_noise * noisy * torch.randn(future.shape, generator=gen)
        parts = losses(model, ctx, future, actions, noise, cfg.refine)
        opt.zero_grad(set_to_none=True)
        sum(parts.values()).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        lr.step()
        if i % 100 == 0 or i == cfg.iterations - 1:
            log.append({"iteration": i, **{k: v.item() for k, v in parts.items()}})
            if verbose and i % 1000 == 0:
                print(log[-1], flush=True)
    return model.eval(), log
