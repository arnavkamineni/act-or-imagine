"""Does the browser run what the study ran? Compares docs/engine.js with Python. Needs Node.

Runs no change and every change in the demo, at the study's settings and at strengths it did
not test, in all three modes. Prints the largest differences.

python scripts/check_browser.py            # about a minute
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from choose_strengths import load_model  # noqa: E402

from toywam import evaluate  # noqa: E402
from toywam.changes import Draws, make_draws, rollout_change  # noqa: E402
from toywam.data import POS_SCALE, make_context  # noqa: E402
from toywam.evaluate import EvalConfig, ModelController, ScaledController  # noqa: E402

STUDY = json.loads((ROOT / "docs" / "data" / "study.json").read_text())
MODES = ("direct", "imagine", "matched")
UNTESTED = {
    "ice": (0.15, 0.26),
    "motor": (0.2, 0.8),
    "friction": (0.05, 0.5),
    "mass": (0.6, 4.0),
    "gust": (5.0, 10.0),
    "wind": (1.0, 3.5),
    "delay": (3, 5),
    "goal": (20, 100),
    "shove": (0.5, 2.4),
    "noise": (0.3, 2.5),
}


class Recorder(ModelController):
    """Also keeps the object path that the model imagines, in world coordinates."""

    def __init__(self, model, mode):
        super().__init__(model, mode)
        self.paths = []

    @torch.no_grad()
    def __call__(self, log, t, history_start, friction, mass):
        if self.mode == "imagine":
            n = len(log.goals)
            length = evaluate.visible_length(t, history_start, self.max_history)
            ctx = make_context(log, torch.arange(n), torch.full((n,), t), length)
            local = self.model.imagine(ctx)[..., 2:4] * POS_SCALE
            world = torch.einsum("bji,btj->bti", ctx.rotation, local) + ctx.origin[:, None]
            self.paths.append(world.double().numpy())
        return super().__call__(log, t, history_start, friction, mass)


def reference(seed: int, rows: list[int], kind: str, strength: float) -> list[dict]:
    """Python runs of the given study tasks, one record per task and mode."""
    config = EvalConfig(episodes=512)
    state, goal = evaluate.evaluation_tasks(seed, config.episodes)
    full = make_draws(seed, config.episodes, config.steps)
    draws = Draws(full.direction[rows], full.side[rows], full.against[rows], full.noise[rows])
    state, goal = state[rows], goal[rows]
    model, factor = load_model(seed), STUDY["factors"][str(seed)]
    out = []
    for mode in MODES:
        recorder = Recorder(model, "imagine" if mode == "imagine" else "direct")
        controller = ScaledController(recorder, factor) if mode == "matched" else recorder
        if kind in ("none", "friction", "mass"):
            physics = {"friction": (strength, 1.0), "mass": (0.3, strength)}
            evaluate.PHYSICS["check"] = physics.get(kind, evaluate.NOMINAL)
            run = evaluate.rollout(controller, state, goal, "check", "mid", config)
        else:
            run = rollout_change(controller, state, goal, kind, strength, "sudden", draws, config)
        success, distance = run.success(config), run.final_distance()
        for j, i in enumerate(rows):
            task = {
                "state": state[j].tolist(),
                "goal": goal[j].tolist(),
                "direction": draws.direction[j].tolist(),
                "side": float(draws.side[j]),
                "against": bool(draws.against[j]),
            }
            if kind == "noise":
                task["noise"] = draws.noise[j].tolist()
            out.append(
                {
                    "seed": seed,
                    "index": i,
                    "kind": kind,
                    "strength": strength,
                    "mode": mode,
                    "task": task,
                    "states": run.episodes.states[j].double().numpy().round(9).tolist(),
                    "commands": run.episodes.actions[j].double().numpy().round(9).tolist(),
                    "imagined": [p[j].round(9).tolist() for p in recorder.paths],
                    "onset": None if kind == "none" else int(run.switch[j]),
                    "success": bool(success[j]),
                    "distance": float(distance[j]),
                }
            )
    return out


def cases(each: int):
    """(seed, tasks, kind, strength): the shipped examples first, then random study tasks."""
    rng = np.random.default_rng(0)
    seeds = [int(s) for s in STUDY["factors"]]
    for seed in seeds:
        yield seed, sorted(rng.choice(512, each, False).tolist()), "none", 0
    for change in STUDY["changes"]:
        for s in change["settings"]:
            others = [i for i in rng.choice(512, each, False).tolist() if i != s["task_index"]]
            yield s["seed"], [s["task_index"], *others[: each - 1]], change["id"], s["strength"]
        for strength in UNTESTED[change["id"]]:
            seed = seeds[rng.integers(len(seeds))]
            yield seed, sorted(rng.choice(512, each, False).tolist()), change["id"], strength


def compare(each: int) -> dict:
    """Run both versions and return the report that Node prints."""
    torch.set_num_threads(1)
    records = [r for case in cases(each) for r in reference(*case)]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "reference.json"
        path.write_text(json.dumps(records))
        command = ["node", str(ROOT / "scripts" / "compare_engine.mjs"), str(path)]
        done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode:
        raise SystemExit(done.stderr)
    return json.loads(done.stdout)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--each", type=int, default=10, help="tasks per case")
    report = compare(parser.parse_args().each)
    print(json.dumps(report, indent=1))
    (ROOT / "results" / "browser_check.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
