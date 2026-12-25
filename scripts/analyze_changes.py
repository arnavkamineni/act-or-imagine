"""Analysis of the eight unexpected changes (plans/CHANGES_PLAN.md).

Writes results/changes/summary.json, results/changes.md and report/changes_table.tex.

python scripts/analyze_changes.py
"""

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze import MARGIN, REPORT, RESULTS, p_text, percent, signed, tex_number  # noqa: E402
from run_changes import LEVELS, MODES, OUT, SEEDS  # noqa: E402

from toywam.changes import KINDS  # noqa: E402
from toywam.stats import contrast_family, holm, mean_ci  # noqa: E402

NEW = np.arange(32) >= 16
WITH_START = [k for k, info in KINDS.items() if "start" in info.timings]
FAMILIES = {
    "T1": "imagine minus matched, sudden, stronger (key tests)",
    "T2": "imagine minus matched, sudden, milder",
    "T3": "imagine minus direct, sudden, stronger",
    "T4": "imagine minus matched, from the start",
    "T5": "sudden minus start, stronger",
}
PREDICTED = {"ice": "helps", "motor": "hurts", "noise": "hurts"}  # the rest: no difference


def load() -> list[dict]:
    runs = [json.loads(p.read_text()) for p in sorted(OUT.glob("seed_*.json"))]
    if [r["seed"] for r in runs] != list(SEEDS):
        raise SystemExit(f"expected seeds {SEEDS}, found {[r['seed'] for r in runs]}")
    return runs


def verdict(contrast: dict) -> str:
    if contrast["verdict"] == "difference":
        return "helps" if contrast["mean"] > 0 else "hurts"
    return contrast["verdict"]


def prediction_outcome(kind: str, found: str) -> str:
    expected = PREDICTED.get(kind, "no difference")
    if found == "inconclusive":
        return "undecided"
    if expected == "no difference":
        return "right" if found == "equivalent" else "wrong"
    return "right" if found == expected else "wrong"


def batch_check(pairs: dict[str, np.ndarray]) -> dict:
    """Welch tests of seeds 0-15 against 16-31, Holm-corrected within the group."""
    p = np.array([stats.ttest_ind(v[~NEW], v[NEW], equal_var=False).pvalue for v in pairs.values()])
    p = np.where(np.isnan(p), 1.0, p)
    return {
        name: {
            "old": asdict(mean_ci(v[~NEW])),
            "new": asdict(mean_ci(v[NEW])),
            "p": float(raw),
            "p_holm": float(adjusted),
            "agree": bool(adjusted >= 0.05),
        }
        for (name, v), raw, adjusted in zip(pairs.items(), p, holm(p), strict=True)
    }


def summarize(runs: list[dict]) -> dict:
    def get(key, field="success"):
        return np.array([r["conditions"][key][field] for r in runs])

    def minus(a, b, rest):
        return get(f"{a}/{rest}") - get(f"{b}/{rest}")

    key = {k: minus("imagine", "matched", f"{k}/strong/sudden") for k in KINDS}
    basics = {f"no change, {m}": get(f"{m}/nominal") for m in MODES}
    basics["speed factor"] = np.array([r["factor"] for r in runs])
    batches = {"basics": batch_check(basics), "key": batch_check(key)}
    basics_agree = all(b["agree"] for b in batches["basics"].values())
    use = {
        k: np.ones(32, bool) if basics_agree and batches["key"][k]["agree"] else NEW for k in KINDS
    }

    families = {
        "T1": {k: key[k][use[k]] for k in KINDS},
        "T2": {k: minus("imagine", "matched", f"{k}/mild/sudden")[use[k]] for k in KINDS},
        "T3": {k: minus("imagine", "direct", f"{k}/strong/sudden")[use[k]] for k in KINDS},
        "T4": {
            f"{k}/{level}": minus("imagine", "matched", f"{k}/{level}/start")[use[k]]
            for k in WITH_START
            for level in LEVELS
        },
        "T5": {
            f"{k}/{m}": (get(f"{m}/{k}/strong/sudden") - get(f"{m}/{k}/strong/start"))[use[k]]
            for k in WITH_START
            for m in MODES
        },
    }
    contrasts = {
        name: {k: asdict(c) for k, c in contrast_family(f, MARGIN["success"]).items()}
        for name, f in families.items()
    }
    means = {}
    for name in runs[0]["conditions"]:
        parts = name.split("/")
        rows = use[parts[1]] if parts[1] in use else np.ones(32, bool)
        means[name] = {f: asdict(mean_ci(get(name, f)[rows])) for f in runs[0]["conditions"][name]}
    return {
        "seeds": len(runs),
        "strengths": runs[0]["strengths"],
        "batches": batches,
        "seeds_used": {k: [int(s) for s in np.flatnonzero(use[k])] for k in KINDS},
        "means": means,
        "contrasts": contrasts,
        "verdicts": {
            k: {
                "verdict": verdict(contrasts["T1"][k]),
                "predicted": PREDICTED.get(k, "no difference"),
                "prediction": prediction_outcome(k, verdict(contrasts["T1"][k])),
            }
            for k in KINDS
        },
        # Added after seeing the key results: what slowing alone does to direct mode.
        "matched_minus_direct": {
            k: asdict(mean_ci(minus("matched", "direct", f"{k}/strong/sudden")[use[k]]))
            for k in KINDS
        },
        "shove": {
            f"{level}/{way}": asdict(
                mean_ci(
                    get(f"imagine/shove/{level}/sudden", f"success_{way}")
                    - get(f"matched/shove/{level}/sudden", f"success_{way}")
                )
            )
            for level in LEVELS
            for way in ("side", "back")
        },
    }


def label(key: str) -> str:
    kind, _, rest = key.partition("/")
    return KINDS[kind].title + (f", {rest}" if rest else "")


def write_markdown(s: dict) -> None:
    lines = ["# Eight unexpected changes", ""]
    lines += ["Generated by `scripts/analyze_changes.py` under `plans/CHANGES_PLAN.md`."]
    lines += [f"Existing models, {s['seeds']} seeds, 95% t intervals. Success in %, differences"]
    lines += ["in points.", ""]
    lines += ["## Key result: sudden change, stronger setting", ""]
    lines += [
        "| Change | Strength | Direct | Imagine | Matched | Imagine minus matched | Verdict |"
    ]
    lines[-1] += " Predicted | Prediction |"
    lines += ["|---" * 9 + "|"]
    for kind, info in KINDS.items():
        cells = [percent(s["means"][f"{m}/{kind}/strong/sudden"]["success"]) for m in MODES]
        v = s["verdicts"][kind]
        strength = f"{s['strengths'][kind]['strong']:g} {info.unit}"
        cells = [info.title, strength, *cells, signed(s["contrasts"]["T1"][kind], 100)]
        cells += [v["verdict"], v["predicted"], v["prediction"]]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "## All success rates",
        "",
        "| Change | Setting | Timing | Direct | Imagine | Matched |",
    ]
    lines += ["|---" * 6 + "|"]
    cells = [percent(s["means"][f"{m}/nominal"]["success"]) for m in MODES]
    lines.append("| No change | | | " + " | ".join(cells) + " |")
    for kind, info in KINDS.items():
        for level in LEVELS:
            for timing in info.timings:
                rest = f"{kind}/{level}/{timing}"
                cells = [percent(s["means"][f"{m}/{rest}"]["success"]) for m in MODES]
                setting = f"{level}, {s['strengths'][kind][level]:g} {info.unit}"
                lines.append(f"| {info.title} | {setting} | {timing} | " + " | ".join(cells) + " |")
    for family, title in FAMILIES.items():
        lines += ["", f"## {family}. {title}", ""]
        lines += ["| Contrast | Difference | p | Holm p | Sign-flip p | TOST p | Verdict |"]
        lines += ["|---" * 7 + "|"]
        for name, c in s["contrasts"][family].items():
            ps = " | ".join(
                [
                    p_text(c["p"]),
                    p_text(c["p_holm"]),
                    p_text(c["p_flip"]),
                    p_text(c["p_equivalence"]),
                ]
            )
            lines.append(f"| {label(name)} | {signed(c, 100)} | {ps} | {c['verdict']} |")
    lines += ["", "## Matched minus direct, sudden, stronger (exploratory, added afterwards)", ""]
    lines += ["| Change | Difference |", "|---|---|"]
    for kind, c in s["matched_minus_direct"].items():
        lines.append(f"| {KINDS[kind].title} | {signed(c, 100)} |")
    lines += ["", "## Shove by direction, success", ""]
    lines += ["| Setting | Direction | Direct | Imagine | Matched |", "|---" * 5 + "|"]
    for level in LEVELS:
        for way, title in (("side", "sideways"), ("back", "backwards")):
            cells = [
                percent(s["means"][f"{m}/shove/{level}/sudden"][f"success_{way}"]) for m in MODES
            ]
            lines.append(f"| {level} | {title} | " + " | ".join(cells) + " |")
    lines += ["", "## Shove by direction, imagine minus matched (descriptive)", ""]
    lines += ["| Setting | Direction | Difference |", "|---|---|---|"]
    for name, c in s["shove"].items():
        level, way = name.split("/")
        way = "sideways" if way == "side" else "backwards"
        lines.append(f"| {level} | {way} | {signed(c, 100)} |")
    lines += ["", "## Do the two batches agree?", ""]
    lines += ["| Quantity | Seeds 0-15 | Seeds 16-31 | p | Holm p | Agree |", "|---" * 6 + "|"]
    for group, checks in s["batches"].items():
        for name, b in checks.items():
            factor = name == "speed factor"
            old, new = (
                signed(b[x], 1 if factor else 100, 3 if factor else 1) for x in ("old", "new")
            )
            title = f"{KINDS[name].title}, key difference" if group == "key" else name
            ps = f"{p_text(b['p'])} | {p_text(b['p_holm'])}"
            lines.append(f"| {title} | {old} | {new} | {ps} | {'yes' if b['agree'] else 'NO'} |")
    (RESULTS / "changes.md").write_text("\n".join(lines) + "\n")


def write_latex(s: dict) -> None:
    rows = []
    for kind, info in KINDS.items():
        means = [s["means"][f"{m}/{kind}/strong/sudden"]["success"]["mean"] for m in MODES]
        difference = tex_number(signed(s["contrasts"]["T1"][kind], 100))
        v = s["verdicts"][kind]
        mark = "" if len(s["seeds_used"][kind]) == 32 else r"\textsuperscript{\dag}"
        cells = [info.title + mark, *(f"{100 * m:.1f}" for m in means), difference, v["verdict"]]
        cells += [v["predicted"], v["prediction"]]
        rows.append(" & ".join(cells) + r" \\")
    rows.append(r"\bottomrule")
    (REPORT / "changes_table.tex").write_text("\n".join(rows) + "\n")


def main() -> None:
    summary = summarize(load())
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    write_markdown(summary)
    write_latex(summary)
    print(f"{summary['seeds']} seeds")


if __name__ == "__main__":
    main()
