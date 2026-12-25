"""Train and evaluate one model per seed. Finished seeds are skipped, so it can resume.

python scripts/run_experiment.py --regime randomized --seeds 16 --workers 2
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
    EvalConfig,
    ExpertController,
    ModelController,
    conditions,
    evaluation_tasks,
    forward_error,
    rollout,
)
from toywam.train import TrainConfig, train  # noqa: E402

ERROR_OFFSETS = range(-8, 25, 2)
# name -> (modes, evaluation settings)
VARIANTS = {
    "main": (("direct", "imagine"), EvalConfig(episodes=512)),
    "replan1": (("direct", "imagine"), EvalConfig(replan_every=1)),
    "replan8": (("direct", "imagine"), EvalConfig(replan_every=8)),
    "no_history": (("direct", "imagine"), EvalConfig(max_history=1)),
    "shuffled": (("shuffled",), EvalConfig()),
}


def evaluate_seed(model, seed: int) -> tuple[dict, dict]:
    """Seed-level means for every variant, and per-episode outcomes for the main one."""
    summary, episodes = {}, {}

    def record(variant, mode, shift, timing, run, cfg):
        success, distance = run.success(cfg), run.final_distance()
        key = f"{variant}/{mode}/{shift}/{timing}"
        summary[key] = {
            "success": float(success.mean()),
            "distance_cm": float(100 * distance.mean()),
            "switched": float((run.switch < cfg.steps).mean()),
        }
        if variant == "main":
            episodes[f"{key}/success"] = success
            episodes[f"{key}/distance"] = distance.astype(np.float32)
        return summary[key]

    for variant, (modes, cfg) in VARIANTS.items():
        state, goal = evaluation_tasks(seed, cfg.episodes)
        for mode in modes:
            controller = ModelController(model, mode, cfg.max_history)
            runs = {}
            for shift, timing in conditions():
                run = rollout(controller, state, goal, shift, timing, cfg)
                entry = record(variant, mode, shift, timing, run, cfg)
                if variant != "main":
                    continue
                runs[shift, timing] = run
                if timing in ("mid", "mid_reset"):
                    entry["forward_error_cm"] = forward_error(
                        model, run, cfg, ERROR_OFFSETS
                    ).tolist()
                if timing == "mid":
                    # What the error would have been at the same moments without a switch.
                    control = runs["nominal", "none"]
                    control.switch = run.switch
                    entry["forward_error_control_cm"] = forward_error(
                        model, control, cfg, ERROR_OFFSETS
                    ).tolist()

    cfg = EvalConfig(replan_every=1)
    state, goal = evaluation_tasks(seed, cfg.episodes)
    for name, informed in (("informed", True), ("uninformed", False)):
        for shift, timing in conditions():
            if timing != "mid_reset":
                run = rollout(ExpertController(informed), state, goal, shift, timing, cfg)
                record("expert", name, shift, timing, run, cfg)
    return summary, episodes


def run_seed(job: tuple[str, int]) -> str:
    regime, seed = job
    torch.set_num_threads(1)
    out = ROOT / "results" / "raw" / f"{regime}_{seed:02d}.json"
    if out.exists():
        return f"{out.name} exists, skipped"
    start = time.time()
    model, log = train(seed, TrainConfig(randomize_physics=regime == "randomized"))
    trained = time.time()
    summary, episodes = evaluate_seed(model, seed)
    models = ROOT / "results" / "models"
    models.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), models / f"{regime}_{seed:02d}.pt")
    np.savez_compressed(out.with_suffix(".npz"), **episodes)
    result = {
        "regime": regime,
        "seed": seed,
        "error_offsets": list(ERROR_OFFSETS),
        "train_seconds": trained - start,
        "training_log": log,
        "conditions": summary,
    }
    out.write_text(json.dumps(result))
    main = summary["main/direct/nominal/none"]["success"]
    return (
        f"{out.name}: trained in {trained - start:.0f}s, evaluated in "
        f"{time.time() - trained:.0f}s, nominal success {main:.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regime", choices=("randomized", "fixed"), default="randomized")
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    jobs = [(args.regime, seed) for seed in range(args.seeds)]
    with get_context("spawn").Pool(args.workers) as pool:
        for message in pool.imap_unordered(run_seed, jobs):
            print(message, flush=True)


if __name__ == "__main__":
    main()
