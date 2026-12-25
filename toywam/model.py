"""A small transformer that is a policy and a world model at once.

One set of weights answers four questions, depending on which tokens it is given:

    act       history            -> actions   (no imagination)
    imagine   history            -> future
    inverse   history + future   -> actions
    forward   history + actions  -> future

Acting *without* imagination is `act`. Acting *with* imagination is `imagine`
followed by `inverse`.

Models trained with `TrainConfig(refine=True)` learn a fifth use, which gives direct
action a second pass of the same size but no imagined future:

    refine    history + own draft actions -> actions
"""

import math

import torch
from torch import nn

from .data import HISTORY, HORIZON, TOKEN_DIM, Context, mirror_context
from .sim import ACTION_DIM, STATE_DIM

HISTORY_PATCH = 3
CHUNK_PATCH = 4
CHUNK_TOKENS = HORIZON // CHUNK_PATCH


class Block(nn.Module):
    """Pre-norm transformer block with full attention."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width), nn.ReLU(), nn.Linear(4 * width, width)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        # Written out because it beats torch's fused CPU kernel on sequences this short.
        weights = (q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])).softmax(-1)
        attended = weights @ v
        x = x + self.out(attended.transpose(1, 2).reshape(b, n, d))
        return x + self.mlp(self.norm2(x))


def _patch(x: torch.Tensor, size: int) -> torch.Tensor:
    """Join every `size` consecutive steps into one token."""
    return x.reshape(len(x), -1, size * x.shape[-1])


class WorldActionModel(nn.Module):
    """Tokens are short patches of steps, which keeps CPU training quick."""

    def __init__(self, width: int = 64, depth: int = 2, heads: int = 4):
        super().__init__()
        self.embed_history = nn.Linear(HISTORY_PATCH * (TOKEN_DIM + 1), width)
        self.embed_goal = nn.Linear(1, width)
        self.embed_future = nn.Linear(CHUNK_PATCH * STATE_DIM, width)
        self.embed_action = nn.Linear(CHUNK_PATCH * ACTION_DIM, width)
        self.history_pos = nn.Parameter(0.02 * torch.randn(HISTORY // HISTORY_PATCH, width))
        # One tag per slot saying "given" and one saying "please predict this".
        self.future_given, self.future_query, self.action_given, self.action_query = (
            nn.Parameter(0.02 * torch.randn(CHUNK_TOKENS, width)) for _ in range(4)
        )
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.future_head = nn.Linear(width, CHUNK_PATCH * STATE_DIM)
        self.action_head = nn.Linear(width, CHUNK_PATCH * ACTION_DIM)

    def _run(self, ctx: Context, given: list[torch.Tensor], query: torch.Tensor) -> torch.Tensor:
        """Encode the context and any given tokens; return the outputs at the query slots."""
        history = torch.cat([ctx.tokens, ctx.valid[..., None].float()], -1)
        history = self.embed_history(_patch(history, HISTORY_PATCH)) + self.history_pos
        goal = self.embed_goal(ctx.goal_distance)[:, None]
        x = torch.cat([history, goal, *given, query.expand(len(goal), -1, -1)], 1)
        for block in self.blocks:
            x = block(x)
        return self.norm(x[:, -CHUNK_TOKENS:])

    def _read_future(self, x: torch.Tensor) -> torch.Tensor:
        return self.future_head(x).reshape(len(x), HORIZON, STATE_DIM)

    def _read_actions(self, x: torch.Tensor) -> torch.Tensor:
        return self.action_head(x).reshape(len(x), HORIZON, ACTION_DIM)

    def act(self, ctx: Context) -> torch.Tensor:
        return self._read_actions(self._run(ctx, [], self.action_query))

    def imagine(self, ctx: Context) -> torch.Tensor:
        return self._read_future(self._run(ctx, [], self.future_query))

    def inverse(self, ctx: Context, future: torch.Tensor) -> torch.Tensor:
        given = self.embed_future(_patch(future, CHUNK_PATCH)) + self.future_given
        return self._read_actions(self._run(ctx, [given], self.action_query))

    def refine(self, ctx: Context, draft: torch.Tensor) -> torch.Tensor:
        given = self.embed_action(_patch(draft, CHUNK_PATCH)) + self.action_given
        return self._read_actions(self._run(ctx, [given], self.action_query))

    def forward_dynamics(self, ctx: Context, actions: torch.Tensor) -> torch.Tensor:
        given = self.embed_action(_patch(actions, CHUNK_PATCH)) + self.action_given
        return self._read_future(self._run(ctx, [given], self.future_query))

    def policy(self, ctx: Context, mode: str) -> torch.Tensor:
        """Action chunk for one of the test-time modes.

        `refine` and `mirror` are the equal-compute controls: two passes, like
        `imagine`, but without a future. `refine` needs a model trained for it.
        `mirror` works with any model and averages the actions for the scene and for
        its reflection.

        `shuffled` is a sanity check, not a contender: it acts on a future imagined
        for a different episode, so it should fail if the future is really used.
        """
        if mode == "direct":
            return self.act(ctx)
        if mode == "refine":
            return self.refine(ctx, self.act(ctx))
        if mode == "mirror":
            reflected = self.act(mirror_context(ctx)) * torch.tensor([1.0, -1.0])
            return (self.act(ctx) + reflected) / 2
        future = self.imagine(ctx)
        if mode == "imagine":
            return self.inverse(ctx, future)
        if mode == "shuffled":
            return self.inverse(ctx, future.roll(1, dims=0))
        raise ValueError(f"unknown mode {mode!r}")
