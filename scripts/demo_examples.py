"""Demo file: every change's settings, success rates and one typical run per mode.

The example is picked by the rule in plans/CHANGES_PLAN.md, never by hand. Writes
results/changes/demo.json.

python scripts/demo_examples.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_changes import load  # noqa: E402
from choose_strengths import load_model  # noqa: E402
from run_changes import CONFIG, LEVELS, MODES, OUT, controllers  # noqa: E402

from toywam.changes import (  # noqa: E402
    GUST_STEPS,
    KINDS,
    PATCH_AT,
    PATCH_RADIUS,
    VELOCITY_NOISE,
    make_draws,
    rollout_change,
)
from toywam.data import NOMINAL  # noqa: E402
from toywam.evaluate import evaluation_tasks  # noqa: E402
from toywam.sim import CONFIG as SIM  # noqa: E402
from toywam.sim import OBJECT, OBJECT_VEL, PUSHER  # noqa: E402

RULE = (
    "Seed whose imagine-minus-matched success difference is nearest the median over the seeds "
    "used (lowest seed if tied). In it, the one task whose final-distance ranks are closest to "
    "the middle, summed over the three modes (lowest index if tied). Same task for every mode."
)


def pick(runs: list[dict], used: list[int], kind: str, level: str) -> tuple[int, int]:
    """Apply RULE and return (seed, task)."""
    rest = f"{kind}/{level}/sudden"
    by_seed = {r["seed"]: r["conditions"] for r in runs}
    imagine, matched = (
        np.array([by_seed[s][f"{mode}/{rest}"]["success"] for s in used])
        for mode in ("imagine", "matched")
    )
    gaps = imagine - matched
    seed = used[int(np.argmin(np.round(np.abs(gaps - np.median(gaps)), 12)))]
    arrays = np.load(OUT / f"seed_{seed:02d}.npz")
    off_middle = 0
    for mode in MODES:
        ranks = rankdata(arrays[f"{mode}/{rest}/distance"])
        off_middle = off_middle + np.abs(ranks - (len(ranks) + 1) / 2)
    return seed, int(np.argmin(off_middle))


def rounded(values, digits: int = 4) -> list:
    return np.round(np.asarray(values, dtype=float), digits).tolist()


def example(run, i: int) -> dict:
    states = run.episodes.states[i].double().numpy()
    onset = int(run.switch[i])
    return {
        "success": bool(run.success(CONFIG)[i]),
        "final_distance_cm": round(float(100 * run.final_distance()[i]), 2),
        "change_begins_at_step": onset if onset < CONFIG.steps else None,
        "pusher_xy_m": rounded(states[:, PUSHER]),
        "object_xy_m": rounded(states[:, OBJECT]),
        "object_velocity_xy_m_s": rounded(states[:, OBJECT_VEL]),
        "goal_xy_m": rounded(run.goal_path[i]),
        "command_xy_m_s": rounded(run.episodes.actions[i].double().numpy()),
        "motor_command_xy_m_s": rounded(run.executed[i]),
        "observed_object_xy_m": rounded(run.seen.states[i, :, OBJECT].double().numpy()),
    }


def details(kind: str, strength: float, i: int, state, goal, draws) -> dict:
    """The parts of the change that belong to this one task."""
    if kind == "ice":
        center = state[i, OBJECT] + PATCH_AT * (goal[i] - state[i, OBJECT])
        return {
            "patch_center_m": rounded(center),
            "patch_radius_m": PATCH_RADIUS,
            "patch_friction": round(NOMINAL[0] - strength, 4),
        }
    if kind in ("gust", "wind", "goal"):
        return {"direction_xy": rounded(draws.direction[i])}
    if kind == "shove":
        return {"direction": "back from the goal" if draws.against[i] else "sideways"}
    return {}


def main() -> None:
    torch.set_num_threads(1)
    runs, summary = load(), json.loads((OUT / "summary.json").read_text())
    strengths = summary["strengths"]
    changes = []
    for kind, info in KINDS.items():
        entry = {"id": kind, "name": info.title, "strength_unit": info.unit, "settings": {}}
        for level in LEVELS:
            strength = strengths[kind][level]
            seed, i = pick(runs, summary["seeds_used"][kind], kind, level)
            state, goal = evaluation_tasks(seed, CONFIG.episodes)
            draws = make_draws(seed, CONFIG.episodes, CONFIG.steps)
            factor = next(r["factor"] for r in runs if r["seed"] == seed)
            examples = {}
            for mode, controller in controllers(load_model(seed), factor).items():
                run = rollout_change(
                    controller, state, goal, kind, strength, "sudden", draws, CONFIG
                )
                arrays = np.load(OUT / f"seed_{seed:02d}.npz")
                saved = arrays[f"{mode}/{kind}/{level}/sudden/success"]
                if not np.array_equal(run.success(CONFIG), saved):
                    raise SystemExit(f"{kind}/{level}/{mode}: replay does not match the saved run")
                examples[mode] = example(run, i)
            rates = {
                timing: {
                    mode: {
                        k: round(100 * v, 1)
                        for k, v in summary["means"][f"{mode}/{kind}/{level}/{timing}"][
                            "success"
                        ].items()
                    }
                    for mode in MODES
                }
                for timing in info.timings
            }
            family = summary["contrasts"]["T1" if level == "strong" else "T2"][kind]
            entry["settings"][level] = {
                "strength": strength,
                "success_percent": rates,
                "imagine_minus_matched_points": {
                    k: round(100 * family[k], 1) for k in ("mean", "low", "high")
                },
                "example_seed": seed,
                "example_task": i,
                "example_details": details(kind, strength, i, state, goal, draws),
                "examples": examples,
            }
        entry["key_verdict"] = summary["verdicts"][kind]
        changes.append(entry)
    demo = {
        "note": "Toy simulation. Not evidence about real robots.",
        "modes": {
            "direct": "acts directly",
            "imagine": "imagines the future first, same weights",
            "matched": "direct, slowed to push at the speed of imagining",
        },
        "example_rule": RULE,
        "simulation": {
            "step_seconds": SIM.control_dt,
            "steps": CONFIG.steps,
            "object_radius_m": SIM.object_radius,
            "pusher_radius_m": SIM.pusher_radius,
            "friction": NOMINAL[0],
            "mass_kg": NOMINAL[1],
            "success_radius_m": CONFIG.success_radius,
            "success_speed_m_s": CONFIG.rest_speed,
            "gust_steps": GUST_STEPS,
            "velocity_noise_per_position_noise": VELOCITY_NOISE,
        },
        "no_change_success_percent": {
            m: round(100 * summary["means"][f"{m}/nominal"]["success"]["mean"], 1) for m in MODES
        },
        "changes": changes,
    }
    (OUT / "demo.json").write_text(json.dumps(demo, separators=(",", ":")))
    print(f"{len(changes)} changes, {(OUT / 'demo.json').stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
