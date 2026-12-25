"""Choose two strengths per change with plain direct mode only (plans/CHANGES_PLAN.md).

Imagining and speed-matched direct are never run here. Tasks are separate from training,
speed matching and evaluation. Writes results/changes/strengths.json and strengths.md.

python scripts/choose_strengths.py
"""

import json
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from toywam.changes import KINDS, make_draws, rollout_change, selection_tasks  # noqa: E402
from toywam.evaluate import EvalConfig, ModelController  # noqa: E402
from toywam.model import WorldActionModel  # noqa: E402

OUT = ROOT / "results" / "changes"
TASKS = 64  # per seed
SEEDS = range(32)
GRIDS = {
    "gust": (5.0, 5.5, 6.0, 6.5, 7.0, 7.25, 7.5, 7.75, 8.0),
    "wind": (2.25, 2.35, 2.4, 2.45, 2.5, 2.55, 2.6, 2.65, 2.7),
    "shove": (1.1, 1.2, 1.25, 1.3, 1.35, 1.4, 1.5, 1.6, 1.8, 2.0),
    "ice": (0.10, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24, 0.26, 0.28),
    "motor": (0.50, 0.55, 0.58, 0.60, 0.62, 0.64, 0.66, 0.68, 0.70),
    "noise": (0.75, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5),
    "delay": (1, 2, 3),
    "goal": (25, 30, 35, 40, 45, 50, 55, 60, 70),
}
STRONG_TARGET, MILD_TARGET, WINDOW = 0.50, 0.70, (0.40, 0.80)


def load_model(seed: int) -> WorldActionModel:
    """Main-run settings in both batches: seeds 0-15, and seeds 16-31."""
    name = f"randomized_{seed:02d}" if seed < 16 else f"speedmatch_{seed:02d}"
    model = WorldActionModel()
    model.load_state_dict(torch.load(ROOT / "results" / "models" / f"{name}.pt"))
    return model.eval()


def run_seed(seed: int) -> dict[str, list[float]]:
    torch.set_num_threads(1)
    cfg = EvalConfig(episodes=TASKS)
    state, goal = selection_tasks(seed, TASKS)
    draws = make_draws(1000 + seed, TASKS, cfg.steps)
    direct = ModelController(load_model(seed), "direct")
    return {
        kind: [
            float(
                rollout_change(direct, state, goal, kind, s, "sudden", draws, cfg)
                .success(cfg)
                .mean()
            )
            for s in grid
        ]
        for kind, grid in GRIDS.items()
    }


def choose(grid: tuple, success: np.ndarray) -> dict:
    """The strengths whose direct success is nearest to 50% and to 70%.

    Both must differ, the stronger having the lower success. `in_range` says whether each
    lies between 40% and 80%.
    """
    strong = int(np.argmin(np.abs(success - STRONG_TARGET)))
    others = [i for i in range(len(grid)) if grid[i] < grid[strong]] or [strong]
    mild = min(others, key=lambda i: abs(success[i] - MILD_TARGET))
    low, high = WINDOW
    return {
        name: {
            "strength": grid[i],
            "direct_success": float(success[i]),
            "in_range": bool(low <= success[i] <= high),
        }
        for name, i in (("mild", mild), ("strong", strong))
    }


def main() -> None:
    with get_context("spawn").Pool(2) as pool:
        runs = pool.map(run_seed, SEEDS, chunksize=1)
    success = {kind: np.mean([r[kind] for r in runs], 0) for kind in GRIDS}
    chosen = {kind: choose(GRIDS[kind], success[kind]) for kind in GRIDS}
    OUT.mkdir(parents=True, exist_ok=True)
    result = {
        "chosen": chosen,
        "grids": {k: list(g) for k, g in GRIDS.items()},
        "direct_success": {k: v.tolist() for k, v in success.items()},
    }
    (OUT / "strengths.json").write_text(json.dumps(result, indent=1))
    lines = ["# Choice of strengths (plain direct mode only, separate tasks)", ""]
    lines += ["| Change | Unit | Strength: direct success (%) | Mild | Strong |", "|---" * 5 + "|"]
    for kind, grid in GRIDS.items():
        curve = ", ".join(f"{s:g}: {100 * v:.0f}" for s, v in zip(grid, success[kind], strict=True))
        picks = [
            f"{c['strength']:g} ({100 * c['direct_success']:.0f}%"
            f"{'' if c['in_range'] else ', out of range'})"
            for c in chosen[kind].values()
        ]
        info = KINDS[kind]
        lines.append(f"| {info.title} | {info.unit} | {curve} | {picks[0]} | {picks[1]} |")
    (OUT / "strengths.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
