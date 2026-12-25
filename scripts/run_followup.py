"""Follow-up tests (plans/FOLLOWUP_PLAN.md). Finished seeds are skipped, so it can resume.

Needs the original weights in results/models. Retrains each seed with the `refine` loss,
then evaluates the retrained and the original model in every follow-up condition.

python scripts/run_followup.py --seeds 16 --workers 2
"""

import argparse
import json
import sys
import time
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from toywam.evaluate import (  # noqa: E402
    FRICTION_DROPS,
    SHIFTS,
    EvalConfig,
    ModelController,
    evaluation_tasks,
    rollout,
)
from toywam.model import WorldActionModel  # noqa: E402
from toywam.sim import OBJECT  # noqa: E402
from toywam.train import TrainConfig, train  # noqa: E402

OUT = ROOT / "results" / "followup"
CONFIG = EvalConfig(episodes=512)
MODES = {
    "retrained": ("direct", "refine", "imagine"),
    "original": ("direct", "mirror", "imagine"),
}
CHANGE_TIMES = (0.10, 0.25, 0.50, 0.75, 0.90)


def followup_conditions() -> list[tuple[str, str, float]]:
    """(physics, timing, change_at); the change time only matters for `mid`."""
    shifts = [*SHIFTS, *(name for name in FRICTION_DROPS if name != "friction_0.10")]
    conditions = [("nominal", "none", 0.5)]
    conditions += [(shift, timing, 0.5) for shift in shifts for timing in ("start", "mid")]
    conditions += [("friction_down", "mid", at) for at in CHANGE_TIMES if at != 0.5]
    return conditions


def key(weights: str, mode: str, shift: str, timing: str, change_at: float) -> str:
    return f"{weights}/{mode}/{shift}/{timing}/{change_at:.2f}"


def evaluate(models: dict[str, WorldActionModel], seed: int) -> tuple[dict, dict]:
    state, goal = evaluation_tasks(seed, CONFIG.episodes)
    initial = np.linalg.norm(goal - state[:, OBJECT], axis=1)
    summary, episodes = {}, {}
    for weights, model in models.items():
        for mode in MODES[weights]:
            controller = ModelController(model, mode)
            for shift, timing, change_at in followup_conditions():
                cfg = replace(CONFIG, change_at=change_at)
                run = rollout(controller, state, goal, shift, timing, cfg)
                success, fired = run.success(cfg), run.switch < cfg.steps
                name = key(weights, mode, shift, timing, change_at)
                summary[name] = {
                    "success": float(success.mean()),
                    "distance_cm": float(100 * run.final_distance().mean()),
                    "switched": float(fired.mean()),
                }
                if fired.any():
                    rows = np.flatnonzero(fired)
                    at_change = run.episodes.states[rows, run.switch[rows], OBJECT].numpy()
                    left = np.linalg.norm(goal[rows] - at_change, axis=1)
                    covered = 1 - left / initial[rows]
                    summary[name]["covered_at_change"] = float(covered.mean())
                episodes[name] = success
    return summary, episodes


def run_seed(seed: int) -> str:
    torch.set_num_threads(1)
    out = OUT / f"seed_{seed:02d}.json"
    if out.exists():
        return f"{out.name} exists, skipped"
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.time()
    retrained, log = train(seed, TrainConfig(refine=True))
    trained = time.time()
    original = WorldActionModel()
    original.load_state_dict(torch.load(ROOT / "results" / "models" / f"randomized_{seed:02d}.pt"))
    summary, episodes = evaluate({"retrained": retrained, "original": original.eval()}, seed)
    torch.save(retrained.state_dict(), ROOT / "results" / "models" / f"refine_{seed:02d}.pt")
    np.savez_compressed(out.with_suffix(".npz"), **episodes)
    result = {
        "seed": seed,
        "train_seconds": trained - start,
        "training_log": log,
        "conditions": summary,
    }
    out.write_text(json.dumps(result))
    return f"{out.name}: train {trained - start:.0f}s, evaluate {time.time() - trained:.0f}s"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    with get_context("spawn").Pool(args.workers) as pool:
        for message in pool.imap_unordered(run_seed, range(args.seeds)):
            print(message, flush=True)


if __name__ == "__main__":
    main()
