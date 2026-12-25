"""Planned speed-match test on new seeds (plans/SPEEDMATCH_PLAN.md). Resumes where it stopped.

python scripts/run_speedmatch.py --workers 2
"""

import argparse
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from toywam.evaluate import (  # noqa: E402
    SHIFTS,
    EvalConfig,
    ModelController,
    ScaledController,
    calibration_tasks,
    evaluation_tasks,
    match_push_speed,
    push_speed,
    rollout,
)
from toywam.train import TrainConfig, train  # noqa: E402

OUT = ROOT / "results" / "speedmatch"
SEEDS = range(16, 32)
CONFIG = EvalConfig(episodes=512)
CONDITIONS = [("nominal", "none")] + [(s, t) for s in SHIFTS for t in ("start", "mid")]
# controller -> where its factor is set; both use the calibration tasks only
MATCHES = {"matched": ("nominal", "none"), "matched_after": ("friction_down", "mid")}


def calibrate(model, seed: int) -> dict[str, float]:
    state, goal = calibration_tasks(seed, CONFIG.episodes)
    direct, imagine = (ModelController(model, mode) for mode in ("direct", "imagine"))
    factors = {}
    for name, (shift, timing) in MATCHES.items():
        target = push_speed(rollout(imagine, state, goal, shift, timing, CONFIG))
        factors[name] = match_push_speed(direct, target, state, goal, shift, timing, CONFIG)
    return factors


def evaluate(model, seed: int, factors: dict[str, float]) -> tuple[dict, dict]:
    state, goal = evaluation_tasks(seed, CONFIG.episodes)
    direct = ModelController(model, "direct")
    controllers = {
        "imagine": ModelController(model, "imagine"),
        "direct": direct,
        "cut10": ScaledController(direct, 0.9),
        **{name: ScaledController(direct, factor) for name, factor in factors.items()},
    }
    summary, episodes = {}, {}
    for name, controller in controllers.items():
        for shift, timing in CONDITIONS:
            run = rollout(controller, state, goal, shift, timing, CONFIG)
            key = f"{name}/{shift}/{timing}"
            episodes[key] = run.success(CONFIG)
            summary[key] = {
                "success": float(episodes[key].mean()),
                "distance_cm": float(100 * run.final_distance().mean()),
                "push_speed": push_speed(run),
            }
            if timing == "mid":
                summary[key]["push_speed_after"] = push_speed(run, after_switch=True)
    return summary, episodes


def run_seed(seed: int) -> str:
    torch.set_num_threads(1)
    out = OUT / f"seed_{seed:02d}.json"
    if out.exists():
        return f"{out.name} exists, skipped"
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.time()
    model, log = train(seed, TrainConfig())
    trained = time.time()
    factors = calibrate(model, seed)
    summary, episodes = evaluate(model, seed, factors)
    torch.save(model.state_dict(), ROOT / "results" / "models" / f"speedmatch_{seed:02d}.pt")
    np.savez_compressed(out.with_suffix(".npz"), **episodes)
    result = {
        "seed": seed,
        "factors": factors,
        "train_seconds": trained - start,
        "training_log": log,
        "conditions": summary,
    }
    out.write_text(json.dumps(result))
    return f"{out.name}: train {trained - start:.0f}s, evaluate {time.time() - trained:.0f}s"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    with get_context("spawn").Pool(args.workers) as pool:
        for message in pool.imap_unordered(run_seed, SEEDS):
            print(message, flush=True)


if __name__ == "__main__":
    main()
