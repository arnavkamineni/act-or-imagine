"""Exploratory: how do episodes fail? Prints a table and writes results/failure_modes.md.

For every failed episode of the main regime, record whether the object ended short of the
goal or beyond it (measured along the start-to-goal line), whether it was at rest, and
whether the pusher was still touching it.

python scripts/failure_modes.py
"""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from toywam.evaluate import EvalConfig, ModelController, evaluation_tasks, rollout  # noqa: E402
from toywam.model import WorldActionModel  # noqa: E402
from toywam.sim import CONFIG, OBJECT, OBJECT_VEL, PUSHER  # noqa: E402

CASES = [
    ("friction_down", "mid", 4, "direct"),
    ("friction_down", "mid", 4, "imagine"),
    ("friction_up", "mid", 1, "imagine"),
    ("mass_up", "mid", 1, "imagine"),
    ("mass_up", "mid", 4, "imagine"),
]


def main() -> None:
    torch.set_num_threads(1)
    paths = sorted((ROOT / "results" / "models").glob("randomized_*.pt"))
    columns = ("Shift", "Timing", "Replan", "Mode", "Failed %", "Short %", "Beyond %")
    header = "| " + " | ".join((*columns, "At rest %", "Touching %")) + " |"
    lines = ["# Failure modes", "", "Shares are of failed episodes, pooled over seeds.", "", header]
    lines.append("|---" * 9 + "|")
    for shift, timing, replan, mode in CASES:
        cfg = EvalConfig(replan_every=replan)
        flags, total = [], 0
        for path in paths:
            model = WorldActionModel()
            model.load_state_dict(torch.load(path))
            state, goal = evaluation_tasks(int(path.stem[-2:]), cfg.episodes)
            controller = ModelController(model.eval(), mode)
            run = rollout(controller, state, goal, shift, timing, cfg)
            failed = ~run.success(cfg)
            total += len(failed)
            end = run.episodes.states[:, -1].double().numpy()[failed]
            start, target = state[failed][:, OBJECT], goal[failed]
            line = (target - start) / np.linalg.norm(target - start, axis=1, keepdims=True)
            past = ((end[:, OBJECT] - target) * line).sum(1)
            gap = np.linalg.norm(end[:, PUSHER] - end[:, OBJECT], axis=1) - CONFIG.contact_distance
            rest = np.linalg.norm(end[:, OBJECT_VEL], axis=1) < 0.005
            flags.append(np.stack([past < 0, past > 0, rest, gap < 0.002], 1))
        shares = 100 * np.concatenate(flags).mean(0)
        failed_share = 100 * sum(map(len, flags)) / total
        cells = " | ".join(f"{x:.0f}" for x in (failed_share, *shares))
        lines.append(f"| {shift} | {timing} | {replan} | {mode} | {cells} |")
    text = "\n".join(lines) + "\n"
    (ROOT / "results" / "failure_modes.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
