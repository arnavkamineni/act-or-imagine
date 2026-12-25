"""Exploratory check, designed after the no-history results were seen.

Does imagining react to a change, or does it only push more gently whatever happens? If
the second, scaling down the actions of direct mode by one fixed factor should copy both
its wins (friction down) and its losses (no change, more load).

Writes results/gentle_push.json and results/gentle_push.md.

python scripts/gentle_push.py
"""

import json
import sys
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from toywam.data import HISTORY  # noqa: E402
from toywam.evaluate import (  # noqa: E402
    EvalConfig,
    ModelController,
    ScaledController,
    evaluation_tasks,
    push_speed,
    rollout,
)
from toywam.model import WorldActionModel  # noqa: E402
from toywam.stats import mean_ci  # noqa: E402

VIEWS = {  # view -> (weights, visible steps, velocities visible)
    "history": ("randomized", HISTORY, True),
    "state": ("nohistory_state", 1, True),
    "positions": ("nohistory_positions", 1, False),
}
CASES = (
    ("nominal", "none"),
    ("friction_down", "start"),
    ("friction_down", "mid"),
    ("friction_up", "mid"),
    ("mass_down", "mid"),
    ("mass_up", "mid"),
)
SCALES = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)


def run_seed(seed: int) -> dict:
    torch.set_num_threads(1)
    cfg = EvalConfig(episodes=512)
    state, goal = evaluation_tasks(seed, cfg.episodes)
    out = {}
    for view, (weights, length, see_velocity) in VIEWS.items():
        model = WorldActionModel()
        model.load_state_dict(torch.load(ROOT / "results/models" / f"{weights}_{seed:02d}.pt"))
        model.eval()
        imagine = ModelController(model, "imagine", length, see_velocity)
        direct = ModelController(model, "direct", length, see_velocity)
        controllers = {"imagine": imagine}
        controllers |= {f"direct x {f}": ScaledController(direct, f) for f in SCALES}
        for name, controller in controllers.items():
            for shift, timing in CASES:
                run = rollout(controller, state, goal, shift, timing, cfg)
                out[f"{view}/{name}/{shift}/{timing}"] = {
                    "success": float(run.success(cfg).mean()),
                    "push_speed": push_speed(run),
                }
    return out


def main() -> None:
    saved = ROOT / "results" / "gentle_push.json"
    if saved.exists():  # delete the file to run the check again
        runs = json.loads(saved.read_text())["seeds"]
    else:
        with get_context("spawn").Pool(2) as pool:
            runs = pool.map(run_seed, range(16), chunksize=1)
    summary = {
        key: {f: asdict(mean_ci([r[key][f] for r in runs])) for f in runs[0][key]}
        for key in runs[0]
    }
    saved.write_text(json.dumps({"summary": summary, "seeds": runs}, indent=1))
    lines = ["# Gentle-push check (exploratory)", ""]
    lines += [
        "Designed after the no-history results were seen. Means over 16 seeds, 95% intervals."
    ]
    titles = " | ".join(f"{s}, {t}" for s, t in CASES)
    for field, scale, unit in (
        ("success", 100, "Success (%)"),
        ("push_speed", 1, "Push speed (cm/s)"),
    ):
        lines += ["", f"## {unit}", "", f"| View | Controller | {titles} |"]
        lines += ["|---" * (2 + len(CASES)) + "|"]
        for view in VIEWS:
            for name in ("imagine", *(f"direct x {f}" for f in SCALES)):
                cells = []
                for shift, timing in CASES:
                    e = summary[f"{view}/{name}/{shift}/{timing}"][field]
                    low, high = scale * e["low"], scale * e["high"]
                    cells.append(f"{scale * e['mean']:.1f} [{low:.1f}, {high:.1f}]")
                lines.append(f"| {view} | {name} | " + " | ".join(cells) + " |")
    lines += ["", "## Imagine minus direct with scaled commands (success, points)", ""]
    lines += [f"| View | Scale | {titles} |", "|---" * (2 + len(CASES)) + "|"]
    for view in VIEWS:
        for factor in SCALES:
            cells = []
            for shift, timing in CASES:
                names = [f"{view}/{c}/{shift}/{timing}" for c in ("imagine", f"direct x {factor}")]
                a, b = (np.array([r[n]["success"] for r in runs]) for n in names)
                e = mean_ci(100 * (a - b))
                cells.append(f"{e.mean:+.1f} [{e.low:+.1f}, {e.high:+.1f}]")
            lines.append(f"| {view} | {factor} | " + " | ".join(cells) + " |")
    (ROOT / "results" / "gentle_push.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
