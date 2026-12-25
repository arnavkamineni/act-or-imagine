"""Eight unexpected changes on the existing 32 models (plans/CHANGES_PLAN.md). Resumes.

python scripts/run_changes.py --workers 2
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
sys.path.insert(0, str(ROOT / "scripts"))

from choose_strengths import OUT, SEEDS, load_model  # noqa: E402

from toywam.changes import KINDS, make_draws, rollout_change  # noqa: E402
from toywam.evaluate import (  # noqa: E402
    EvalConfig,
    ModelController,
    ScaledController,
    calibration_tasks,
    evaluation_tasks,
    match_push_speed,
    push_speed,
    rollout,
)

CONFIG = EvalConfig(episodes=512)
MODES = ("direct", "imagine", "matched")
LEVELS = ("mild", "strong")


def speed_factor(model, seed: int) -> float:
    """The stored factor, or for seeds 0-15 a new one from the same procedure."""
    stored = ROOT / "results" / "speedmatch" / f"seed_{seed:02d}.json"
    if stored.exists():
        return json.loads(stored.read_text())["factors"]["matched"]
    state, goal = calibration_tasks(seed, CONFIG.episodes)
    direct, imagine = (ModelController(model, mode) for mode in ("direct", "imagine"))
    target = push_speed(rollout(imagine, state, goal, "nominal", "none", CONFIG))
    return match_push_speed(direct, target, state, goal, "nominal", "none", CONFIG)


def controllers(model, factor: float) -> dict:
    direct = ModelController(model, "direct")
    return {
        "direct": direct,
        "imagine": ModelController(model, "imagine"),
        "matched": ScaledController(direct, factor),
    }


def load_strengths() -> dict[str, dict[str, float]]:
    chosen = json.loads((OUT / "strengths.json").read_text())["chosen"]
    return {k: {level: c[level]["strength"] for level in LEVELS} for k, c in chosen.items()}


def run_seed(seed: int) -> str:
    torch.set_num_threads(1)
    out = OUT / f"seed_{seed:02d}.json"
    if out.exists():
        return f"{out.name} exists, skipped"
    begin = time.time()
    model = load_model(seed)
    factor = speed_factor(model, seed)
    state, goal = evaluation_tasks(seed, CONFIG.episodes)
    draws = make_draws(seed, CONFIG.episodes, CONFIG.steps)
    strengths = load_strengths()
    summary, arrays = {}, {}

    def record(key, run):
        arrays[f"{key}/success"] = run.success(CONFIG)
        arrays[f"{key}/distance"] = run.final_distance().astype(np.float32)
        summary[key] = {
            "success": float(arrays[f"{key}/success"].mean()),
            "distance_cm": float(100 * arrays[f"{key}/distance"].mean()),
        }

    for mode, controller in controllers(model, factor).items():
        run = rollout(controller, state, goal, "nominal", "none", CONFIG)
        record(f"{mode}/nominal", run)
        summary[f"{mode}/nominal"]["push_speed"] = push_speed(run)
        for kind, info in KINDS.items():
            for level in LEVELS:
                for timing in info.timings:
                    run = rollout_change(
                        controller, state, goal, kind, strengths[kind][level], timing, draws, CONFIG
                    )
                    key = f"{mode}/{kind}/{level}/{timing}"
                    record(key, run)
                    summary[key]["happened"] = float((run.switch < CONFIG.steps).mean())
                    if kind == "shove":
                        for name, which in (("back", draws.against), ("side", ~draws.against)):
                            hits = arrays[f"{key}/success"][which]
                            summary[key][f"success_{name}"] = float(hits.mean())
    np.savez_compressed(out.with_suffix(".npz"), **arrays)
    result = {"seed": seed, "factor": factor, "strengths": strengths, "conditions": summary}
    out.write_text(json.dumps(result))
    return f"{out.name}: {time.time() - begin:.0f}s"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    with get_context("spawn").Pool(args.workers) as pool:
        for message in pool.imap_unordered(run_seed, SEEDS):
            print(message, flush=True)


if __name__ == "__main__":
    main()
