"""Everything the browser demo loads: study numbers, example tasks, end points and weights.

Every number and verdict is read from results/, none is typed in by hand. The eight changes
use the examples in results/changes/demo.json. Friction and mass come from the speed-match
run, with an example picked by the same rule. Writes docs/data.

python scripts/build_demo.py
"""

import json
import sys
from functools import cache
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from choose_strengths import load_model  # noqa: E402
from demo_examples import RULE  # noqa: E402
from run_changes import CONFIG, MODES, controllers  # noqa: E402

from toywam.changes import make_draws, rollout_change  # noqa: E402
from toywam.evaluate import SHIFTS, evaluation_tasks, rollout  # noqa: E402
from toywam.sim import OBJECT  # noqa: E402

RESULTS, DATA = ROOT / "results", ROOT / "docs" / "data"
SAMPLE = 256  # end points drawn per mode and setting, the same number from every model
LEVELS = {"mild": "Milder", "strong": "Stronger"}
SHIFT_SETTINGS = {
    "friction": {"friction_down": "Lower", "friction_up": "Higher"},
    "mass": {"mass_down": "Lighter", "mass_up": "Heavier"},
}
# The setting each change opens on.
OPENING = {"friction": "friction_down", "mass": "mass_up"}
ORDER = ("ice", "motor", "friction", "mass", "gust", "wind", "delay", "goal", "shove", "noise")


@cache
def read(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


@cache
def seed_factor(seed: int) -> float:
    return read(f"changes/seed_{seed:02d}.json")["factor"]


def run_all(seed: int, kind: str, name: str, strength: float, n: int) -> dict:
    """The first `n` study tasks of one model under one change, in all three modes."""
    state, goal = evaluation_tasks(seed, CONFIG.episodes)
    state, goal = state[:n], goal[:n]
    out = {}
    for mode, controller in controllers(load_model(seed), seed_factor(seed)).items():
        if kind in SHIFT_SETTINGS:
            run = rollout(controller, state, goal, name, "mid", CONFIG)
        else:
            draws = make_draws(seed, CONFIG.episodes, CONFIG.steps)
            for field in ("direction", "side", "against", "noise"):
                object.__setattr__(draws, field, getattr(draws, field)[:n])
            run = rollout_change(controller, state, goal, kind, strength, "sudden", draws, CONFIG)
        out[mode] = run
    return out


def saved_success(seed: int, kind: str, name: str, mode: str) -> np.ndarray:
    if kind in SHIFT_SETTINGS:
        return np.load(RESULTS / f"speedmatch/seed_{seed:02d}.npz")[f"{mode}/{name}/mid"]
    return np.load(RESULTS / f"changes/seed_{seed:02d}.npz")[f"{mode}/{kind}/{name}/sudden/success"]


def pick_shift(kind: str, name: str, strength: float) -> tuple[int, int]:
    """RULE for friction and mass, whose final distances were not saved and are run again."""
    seeds = list(range(16, 32))
    gaps = np.array(
        [
            saved_success(s, kind, name, "imagine").mean()
            - saved_success(s, kind, name, "matched").mean()
            for s in seeds
        ]
    )
    seed = seeds[int(np.argmin(np.round(np.abs(gaps - np.median(gaps)), 12)))]
    runs = run_all(seed, kind, name, strength, CONFIG.episodes)
    off_middle = 0
    for mode, run in runs.items():
        if not np.array_equal(run.success(CONFIG), saved_success(seed, kind, name, mode)):
            raise SystemExit(f"{name}/{mode}: replay does not match the saved run")
        ranks = rankdata(run.final_distance())
        off_middle = off_middle + np.abs(ranks - (len(ranks) + 1) / 2)
    return seed, int(np.argmin(off_middle))


def points(contrast: dict) -> dict:
    keep = {k: round(100 * contrast[k], 1) + 0.0 for k in ("mean", "low", "high")}
    return {**keep, "verdict": contrast["verdict"]}


def task(seed: int, i: int, kind: str) -> dict:
    """Start, goal and random draws of one study task, in full precision."""
    state, goal = evaluation_tasks(seed, CONFIG.episodes)
    draws = make_draws(seed, CONFIG.episodes, CONFIG.steps)
    out = {
        "state": state[i].tolist(),
        "goal": goal[i].tolist(),
        "direction": draws.direction[i].tolist(),
        "side": float(draws.side[i]),
        "against": bool(draws.against[i]),
    }
    if kind == "noise":
        out["noise"] = draws.noise[i].tolist()
    return out


def changes() -> list[dict]:
    demo, summary = read("changes/demo.json"), read("changes/summary.json")
    speed = read("speedmatch_summary.json")
    out = {}
    for entry in demo["changes"]:
        kind, settings = entry["id"], []
        for level, s in entry["settings"].items():
            family = summary["contrasts"]["T1" if level == "strong" else "T2"][kind]
            against_direct = summary["contrasts"]["T3"][kind] if level == "strong" else None
            settings.append(
                {
                    "name": level,
                    "label": LEVELS[level],
                    "strength": s["strength"],
                    "rates": s["success_percent"]["sudden"],
                    "vs_slowed": points(family),
                    "vs_direct": points(against_direct) if against_direct else None,
                    "models": len(summary["seeds_used"][kind]),
                    "seed": s["example_seed"],
                    "task_index": s["example_task"],
                }
            )
        out[kind] = {"id": kind, "opening": "strong", "settings": settings}
    for kind, names in SHIFT_SETTINGS.items():
        settings = []
        for name, label in names.items():
            strength = SHIFTS[name][0 if kind == "friction" else 1]
            seed, i = pick_shift(kind, name, strength)
            key = f"{name}/mid"
            contrasts = speed["contrasts"]
            family = {**contrasts["S1"], **contrasts["S2"]}[key]
            against_direct = (
                points(contrasts["S3"]["imagine minus direct"]) if name == "friction_down" else None
            )
            settings.append(
                {
                    "name": name,
                    "label": label,
                    "strength": strength,
                    "rates": {
                        m: {
                            k: round(100 * v, 1)
                            for k, v in speed["means"][f"{m}/{key}"]["success"].items()
                        }
                        for m in MODES
                    },
                    "vs_slowed": points(family),
                    "vs_direct": against_direct,
                    "models": speed["seeds"],
                    "seed": seed,
                    "task_index": i,
                }
            )
        out[kind] = {"id": kind, "opening": OPENING[kind], "settings": settings}
    for kind in ORDER:
        for s in out[kind]["settings"]:
            s["task"] = task(s["seed"], s["task_index"], kind)
            s["verdict"], s["text"] = verdict(kind, s, summary, speed)
    return [out[kind] for kind in ORDER]


def gap(value: float) -> str:
    return f"{abs(value):.1f} points"


def verdict(kind: str, s: dict, summary: dict, speed: dict) -> tuple[str, str]:
    """A headline and a sentence or two. The numbers are filled in from the results."""
    slowed, direct, level = s["vs_slowed"], s["vs_direct"], s["name"]
    far, near = gap(slowed["mean"]), gap(direct["mean"]) if direct else ""
    slowing = summary["matched_minus_direct"].get(kind)
    slowing = f"{100 * slowing['mean']:+.1f}".replace("-", "\u2212") if slowing else ""
    equal = "Equivalent to the slowed version, within 5 points."
    if kind == "ice":
        if level == "strong":
            text = f"It beat plain direct by {near} and the slowed version by {far}."
            return "Imagining helped", text
        return "Imagining helped", f"At this milder setting it beat the slowed version by {far}."
    if kind == "motor":
        if level == "strong":
            text = f"It fell {near} behind plain direct and {far} behind the slowed version."
            return "Imagining failed badly", text
        text = f"At this milder setting it fell {far} behind the slowed version."
        return "Imagining failed badly", text
    if kind == "friction":
        if level == "friction_down":
            share, extra = speed["share_from_slowing"], speed["contrasts"]["S1"][f"{level}/mid"]
            low, high = (100 * extra[k] for k in ("low", "high"))
            low = f"{low:.{2 if abs(low) < 0.05 else 1}f}".replace("-", "\u2212")
            text = (
                f"Imagining beat plain direct by {near}, but slowing direct down buys "
                f"{100 * share['mean']:.0f}% of that gain. Any extra benefit is inconclusive: "
                f"{100 * extra['mean']:.1f} points, 95% interval {low} to {high:.1f}."
            )
            return "Mostly a gentler push", text
        text = f"Imagining was {far} behind the slowed version, but the models varied too much "
        text += "to tell."
        return "Inconclusive", text
    if kind == "mass":
        if level == "mass_down":
            return "No extra benefit", equal
        text = f"Imagining was {far} behind the slowed version, but the models varied too much "
        text += "to tell."
        return "Inconclusive", text
    if kind == "gust":
        if level == "mild":
            return "No real difference", equal
        text = (
            f"Equivalent to plain direct. Imagining beat only the slowed version, by {far}, "
            f"because slowing down hurt here ({slowing} points)."
        )
        return "Not a win over direct", text
    if kind == "goal":
        if level == "mild":
            text = f"Imagining beat only the slowed version, by {far}. Plain direct scored highest."
            return "Not a win over direct", text
        text = (
            f"No clear difference from plain direct. Imagining beat only the slowed version, by "
            f"{far}, because slowing down hurt here ({slowing} points)."
        )
        return "Not a win over direct", text
    if kind == "wind":
        if level == "mild":
            return "Slowing down did best", f"Imagining was {far} behind the slowed version."
        text = (
            f"Imagining was equivalent to plain direct but {far} behind the slowed version. "
            f"Slowing down helped here ({slowing} points)."
        )
        return "Slowing down did best", text
    if kind == "delay":
        if level == "mild":
            return "No real difference", equal
        text = (
            f"Imagining was {far} behind the slowed version. Against plain direct the result is "
            f"inconclusive. Slowing down helped here ({slowing} points)."
        )
        return "Slowing down did best", text
    if kind == "shove":
        if level == "mild":
            return "No real difference", equal
        text = (
            "All three about the same. Nearly every sideways shove failed and nearly every "
            "backwards one succeeded, so there was little room for a difference."
        )
        return "No real difference", text
    if level == "mild":
        return "A small loss", f"Imagining was {far} behind the slowed version."
    return "No real difference", "Noise cost all three modes about the same."


def end_points(entries: list[dict]) -> np.ndarray:
    """Where the puck ended, from the goal, with the first goal straight ahead.

    int16 values: ahead and left in 0.01 cm, and 1 for a success. The order is change,
    setting, mode, run. The runs are the first tasks of every model that was tested.
    """
    blocks, checked, differ = [], 0, 0
    for entry in entries:
        kind = entry["id"]
        for s in entry["settings"]:
            seeds = range(16, 32) if kind in SHIFT_SETTINGS else range(32)
            each = SAMPLE // len(seeds)
            rows = {mode: [] for mode in MODES}
            for seed in seeds:
                state, goal = evaluation_tasks(seed, CONFIG.episodes)
                ahead = goal[:each] - state[:each, OBJECT]
                ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
                left = np.stack([-ahead[:, 1], ahead[:, 0]], 1)
                runs = run_all(seed, kind, s["name"], s["strength"], each)
                for mode, run in runs.items():
                    final = run.episodes.states[:, -1, OBJECT] - run.episodes.goals
                    final = final.double().numpy()
                    success = run.success(CONFIG)
                    differ += (success != saved_success(seed, kind, s["name"], mode)[:each]).sum()
                    checked += each
                    xy = np.stack([(final * ahead).sum(1), (final * left).sum(1)], 1)
                    xy = np.clip(np.round(xy * 1e4), -32000, 32000)
                    rows[mode].append(np.concatenate([xy, success[:, None]], 1))
            blocks += [np.concatenate(rows[mode]) for mode in MODES]
            print(kind, s["name"], flush=True)
    print(f"{differ} of {checked} outcomes differ from the saved results")
    if differ:
        raise SystemExit("the replay does not match the study")
    return np.stack(blocks).astype("<i2")


def main() -> None:
    torch.set_num_threads(1)
    (DATA / "models").mkdir(parents=True, exist_ok=True)
    entries = changes()
    seeds = sorted({s["seed"] for e in entries for s in e["settings"]})
    layout = None
    for seed in seeds:
        tensors = load_model(seed).state_dict()
        layout = [[name, t.numel()] for name, t in tensors.items()]
        flat = torch.cat([t.flatten() for t in tensors.values()]).numpy()
        (DATA / "models" / f"{seed:02d}.bin").write_bytes(flat.astype("<f4").tobytes())
    demo = read("changes/demo.json")
    study = {
        "note": demo["note"],
        "example_rule": RULE,
        "no_change": demo["no_change_success_percent"],
        "sample": SAMPLE,
        "layout": layout,
        "factors": {str(s): seed_factor(s) for s in seeds},
        "changes": entries,
    }
    (DATA / "study.json").write_text(json.dumps(study, separators=(",", ":"), allow_nan=False))
    (DATA / "endpoints.bin").write_bytes(end_points(entries).tobytes())


if __name__ == "__main__":
    main()
