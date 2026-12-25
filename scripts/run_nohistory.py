"""Retrain every seed without history (plans/NOHISTORY_PLAN.md) and evaluate it.

Finished runs are skipped, so it can resume.

python scripts/run_nohistory.py --seeds 16 --workers 2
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
    evaluation_tasks,
    rollout,
)
from toywam.train import TrainConfig, train  # noqa: E402

OUT = ROOT / "results" / "nohistory"
CONFIG = EvalConfig(episodes=512, max_history=1)
ARMS = {"state": True, "positions": False}  # arm -> does the model see velocities?
MODES = ("direct", "imagine", "mirror")
CONDITIONS = [("nominal", "none")] + [(s, t) for s in SHIFTS for t in ("start", "mid")]


def run_job(job: tuple[str, int]) -> str:
    arm, seed = job
    torch.set_num_threads(1)
    out = OUT / f"{arm}_{seed:02d}.json"
    if out.exists():
        return f"{out.name} exists, skipped"
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.time()
    see_velocity = ARMS[arm]
    model, log = train(seed, TrainConfig(max_history=1, see_velocity=see_velocity))
    trained = time.time()
    state, goal = evaluation_tasks(seed, CONFIG.episodes)
    summary, episodes = {}, {}
    for mode in MODES:
        controller = ModelController(model, mode, CONFIG.max_history, see_velocity)
        for shift, timing in CONDITIONS:
            run = rollout(controller, state, goal, shift, timing, CONFIG)
            name = f"{mode}/{shift}/{timing}"
            episodes[name] = run.success(CONFIG)
            summary[name] = {
                "success": float(episodes[name].mean()),
                "distance_cm": float(100 * run.final_distance().mean()),
                "switched": float((run.switch < CONFIG.steps).mean()),
            }
    torch.save(model.state_dict(), ROOT / "results" / "models" / f"nohistory_{arm}_{seed:02d}.pt")
    np.savez_compressed(out.with_suffix(".npz"), **episodes)
    result = {
        "arm": arm,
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
    jobs = [(arm, seed) for arm in ARMS for seed in range(args.seeds)]
    with get_context("spawn").Pool(args.workers) as pool:
        for message in pool.imap_unordered(run_job, jobs):
            print(message, flush=True)


if __name__ == "__main__":
    main()
