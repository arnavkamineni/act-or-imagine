"""Exploratory: what does imagining do differently from speed-matched direct action?

Replays the stronger sudden setting of every change and measures behaviour after the change.
Writes results/changes/behaviour.json and results/changes_behaviour.md.

python scripts/explain_changes.py
"""

import json
import sys
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze import COLORS, GRID, INK, MUTED, plt, save, set_style  # noqa: E402
from choose_strengths import load_model  # noqa: E402
from run_changes import CONFIG, OUT, SEEDS, controllers, load_strengths  # noqa: E402

from toywam.changes import KINDS, make_draws, rollout_change  # noqa: E402
from toywam.data import HISTORY, HORIZON, NOMINAL, POS_SCALE, make_context  # noqa: E402
from toywam.evaluate import evaluation_tasks  # noqa: E402
from toywam.sim import CONFIG as SIM  # noqa: E402
from toywam.sim import GRAVITY, OBJECT, OBJECT_VEL, PUSHER  # noqa: E402
from toywam.stats import mean_ci  # noqa: E402

AFTER = 48  # steps after the change kept for the traces (2.4 s)
# Steady push needed to beat nominal friction, as a command to the stronger weak motor (m/s).
STALL = NOMINAL[0] * NOMINAL[1] * GRAVITY / SIM.servo_gain / (1 - 0.66)
MEASURES = {
    "success": "success (%)",
    "past": "failed, ended past the goal (%)",
    "short": "failed, ended short of the goal (%)",
    "moving": "ended still moving (%)",
    "peak_overshoot": "furthest past the goal (cm)",
    "returned": "failed, ended short after going 2 cm or more past the goal (%)",
    "strong_push": "time touching with a command above the weak motor's stall point (%)",
    "stalled": "failed, short, at rest with the pusher touching (%)",
    "command": "commanded speed after the change (cm/s)",
    "push_command": "commanded speed while touching, after the change (cm/s)",
    "travel_command": "commanded speed while not touching, after the change (cm/s)",
    "push_speed": "object speed while pushed after the change (cm/s)",
    "contact": "time touching the object after the change (%)",
    "side_error": "final sideways error (cm)",
}


def measure(run) -> tuple[dict, dict]:
    """Per-seed means, over the tasks in which the change happened."""
    keep = np.flatnonzero(run.switch < CONFIG.steps)
    states = run.episodes.states.double().numpy()[keep]
    goal, onset = run.episodes.goals.double().numpy()[keep], run.switch[keep]
    rows = np.arange(len(keep))
    line = goal - states[rows, onset][:, OBJECT]
    line = line / np.maximum(np.linalg.norm(line, axis=1, keepdims=True), 1e-9)
    offset = states[:, :, OBJECT] - goal[:, None]
    along = (offset * line[:, None]).sum(2)  # above zero: past the goal
    across = offset[..., 0] * -line[:, None, 1] + offset[..., 1] * line[:, None, 0]
    speed = np.linalg.norm(states[:, :, OBJECT_VEL], axis=2)
    gap = np.linalg.norm(states[:, :, PUSHER] - states[:, :, OBJECT], axis=2)
    touching = gap < SIM.contact_distance + 0.003
    after = np.arange(CONFIG.steps + 1) >= onset[:, None]
    failed = ~run.success(CONFIG)[keep]
    command = np.linalg.norm(run.episodes.actions.double().numpy()[keep], axis=2)
    values = {
        "success": 100 * (~failed).mean(),
        "past": 100 * (failed & (along[:, -1] > 0)).mean(),
        "short": 100 * (failed & (along[:, -1] <= 0)).mean(),
        "moving": 100 * (speed[:, -1] >= CONFIG.rest_speed).mean(),
        "peak_overshoot": 100 * np.where(after, np.maximum(along, 0), 0).max(1).mean(),
        "returned": 100
        * (failed & (along[:, -1] <= 0) & (np.where(after, along, -1).max(1) > 0.02)).mean(),
        "strong_push": 100 * (command[(after & touching)[:, :-1]] > STALL).mean(),
        "stalled": 100
        * (failed & (along[:, -1] <= 0) & (speed[:, -1] < 0.005) & touching[:, -1]).mean(),
        "command": 100 * command[after[:, :-1]].mean(),
        "push_command": 100 * command[(after & touching)[:, :-1]].mean(),
        "travel_command": 100 * command[(after & ~touching)[:, :-1]].mean(),
        "push_speed": 100 * speed[after & touching & (speed > 0.01)].mean(),
        "contact": 100 * touching[after].mean(),
        "side_error": 100 * np.abs(across[:, -1]).mean(),
    }
    distance = np.linalg.norm(offset, axis=2)
    steps = onset[:, None] + np.arange(AFTER + 1)
    inside = steps <= CONFIG.steps
    steps = np.minimum(steps, CONFIG.steps)

    def trace(x):
        return np.nanmean(np.where(inside, x[rows[:, None], steps], np.nan), 0)

    padded = np.concatenate([command, command[:, -1:]], 1)
    traces = {
        "distance": 100 * trace(distance),
        "speed": 100 * trace(speed),
        "command": 100 * trace(padded),
        "along": 100 * trace(along),
        "solved": 100 * trace((distance < CONFIG.success_radius) & (speed < CONFIG.rest_speed)),
    }
    return {k: float(v) for k, v in values.items()}, {k: v.tolist() for k, v in traces.items()}


@torch.no_grad()
def imagined_speed(model, run) -> list[float]:
    """Object speed (cm/s) in the imagined next 0.4 s, at each replanning step after the change.

    It is what the model imagines from what it has seen, whichever mode was in control.
    """
    out = []
    for offset in range(0, AFTER + 1, CONFIG.replan_every):
        t = run.switch + offset
        keep = np.flatnonzero((run.switch < CONFIG.steps) & (t < CONFIG.steps))
        # The ice begins between replanning steps, so take the replanning step just before.
        when = t[keep] - t[keep] % CONFIG.replan_every
        length = torch.tensor(np.minimum(when + 1, HISTORY))
        ctx = make_context(run.seen, torch.tensor(keep), torch.tensor(when), length)
        end = model.imagine(ctx)[:, -1, OBJECT] * POS_SCALE
        out.append(float(100 * end.norm(dim=1).mean() / (HORIZON * SIM.control_dt)))
    return out


def run_seed(seed: int) -> dict:
    torch.set_num_threads(1)
    factor = json.loads((OUT / f"seed_{seed:02d}.json").read_text())["factor"]
    state, goal = evaluation_tasks(seed, CONFIG.episodes)
    draws = make_draws(seed, CONFIG.episodes, CONFIG.steps)
    strengths, out = load_strengths(), {}
    model = load_model(seed)
    for mode, controller in controllers(model, factor).items():
        for kind in KINDS:
            strength = strengths[kind]["strong"]
            run = rollout_change(controller, state, goal, kind, strength, "sudden", draws, CONFIG)
            values, traces = measure(run)
            traces["imagined_speed"] = imagined_speed(model, run)
            out[f"{mode}/{kind}"] = {"values": values, "traces": traces}
    return out


def plot(runs: list[dict]) -> None:
    """Key differences against both direct modes, and the two clearest results over time."""
    set_style()
    summary = json.loads((OUT / "summary.json").read_text())["contrasts"]
    fig, axes = plt.subplots(
        1, 3, figsize=(6.5, 2.35), layout="constrained", width_ratios=[1.55, 1, 1]
    )
    ax = axes[0]
    order = sorted(KINDS, key=lambda k: summary["T1"][k]["mean"])
    for family, name, color, marker, shift in (
        ("T1", "matched speed", INK, "o", 0.16),
        ("T3", "plain direct", "#8a8a8a", "D", -0.16),
    ):
        es = [summary[family][k] for k in order]
        mean, low, high = (100 * np.array([e[f] for e in es]) for f in ("mean", "low", "high"))
        ax.errorbar(
            mean,
            np.arange(len(order)) + shift,
            xerr=[mean - low, high - mean],
            fmt=marker,
            ms=3.6,
            lw=1.2,
            color=color,
            label=name,
        )
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.axvspan(-5, 5, color=GRID, alpha=0.6, lw=0)
    ax.set_yticks(range(len(order)), [KINDS[k].title for k in order])
    ax.set_ylim(-0.6, len(order) + 1.2)  # room for the legend
    ax.set_title("Imagining minus direct")
    ax.set_xlabel("Success (points)")
    ax.legend(loc="upper left", fontsize=7, handletextpad=0.1, borderaxespad=0)

    seconds = np.arange(AFTER + 1) * SIM.control_dt
    colors = {**COLORS, "matched": "#1baf7a"}
    dashes = {"direct": ":", "imagine": "-", "matched": "--"}
    names = {"direct": "direct", "imagine": "imagine", "matched": "matched"}
    for ax, kind, trace, title, label in (
        (axes[1], "ice", "solved", "Ice patch", "At rest in the goal (%)"),
        (axes[2], "motor", "command", "Weaker motor", "Commanded speed (cm/s)"),
    ):
        for mode in ("direct", "matched", "imagine"):
            values = np.array([r[f"{mode}/{kind}"]["traces"][trace] for r in runs])
            cis = [mean_ci(column) for column in values.T]
            ax.plot(
                seconds,
                [c.mean for c in cis],
                color=colors[mode],
                ls=dashes[mode],
                lw=1.6,
                label=names[mode],
            )
            ax.fill_between(
                seconds,
                [c.low for c in cis],
                [c.high for c in cis],
                color=colors[mode],
                alpha=0.18,
                lw=0,
            )
        ax.set_title(title)
        ax.set_xlabel("Time since change (s)")
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[2].axhline(100 * STALL, color=INK, lw=0.8, ls=(0, (2, 2)))
    axes[1].legend(loc="upper left", fontsize=7, handlelength=2.2, borderaxespad=0.1)
    save(fig, "changes")


def main() -> None:
    saved = OUT / "behaviour.json"
    if saved.exists():  # delete the file to replay everything
        runs = json.loads(saved.read_text())
    else:
        with get_context("spawn").Pool(2) as pool:
            runs = pool.map(run_seed, SEEDS, chunksize=1)
        saved.write_text(json.dumps(runs))
    lines = ["# Behaviour after each change (exploratory)", ""]
    lines += [
        "Stronger sudden setting, 32 seeds, 95% t intervals. Tasks in which the change happened."
    ]
    for kind, info in KINDS.items():
        lines += ["", f"## {info.title}", "", "| Measure | Direct | Imagine | Matched |"]
        lines[-1] += " Imagine minus matched |"
        lines += ["|---" * 5 + "|"]
        for name, title in MEASURES.items():
            v = {
                m: np.array([r[f"{m}/{kind}"]["values"][name] for r in runs])
                for m in ("direct", "imagine", "matched")
            }
            gap = asdict(mean_ci(v["imagine"] - v["matched"]))
            # Some seeds have no such moment, for example never losing contact.
            cells = [f"{x.mean():.1f}" if np.isfinite(x).all() else "n/a" for x in v.values()]
            missing = "n/a" in cells
            interval = f"{gap['mean']:+.1f} [{gap['low']:+.1f}, {gap['high']:+.1f}]"
            cells.append("n/a" if missing else interval)
            lines.append(f"| {title} | " + " | ".join(cells) + " |")
    (ROOT / "results" / "changes_behaviour.md").write_text("\n".join(lines) + "\n")
    key = json.loads((OUT / "summary.json").read_text())["contrasts"]["T1"]
    differences = [key[k]["mean"] for k in KINDS]
    lines = ["", "## Does the key difference follow how matched fails?", ""]
    lines += [
        "Spearman correlation over the eight changes.",
        "",
        "| Matched | rho | p |",
        "|---|---|---|",
    ]
    for name in ("past", "short"):
        shares = [np.mean([r[f"matched/{k}"]["values"][name] for r in runs]) for k in KINDS]
        rho = spearmanr(shares, differences)
        lines.append(f"| {MEASURES[name]} | {rho.statistic:+.2f} | {rho.pvalue:.2f} |")
    with (ROOT / "results" / "changes_behaviour.md").open("a") as f:
        f.write("\n".join(lines) + "\n")
    plot(runs)
    print("done")


if __name__ == "__main__":
    main()
