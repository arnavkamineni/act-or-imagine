"""The demo and the README say what the results say, and the browser runs what Python runs."""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
STUDY = json.loads((ROOT / "docs/data/study.json").read_text())
DEMO = json.loads((ROOT / "results/changes/demo.json").read_text())
CHANGES = {c["id"]: c for c in STUDY["changes"]}
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")


def table(path: str, heading: str) -> list[list[str]]:
    """Cells of the first table after a heading in a results file."""
    text = (ROOT / path).read_text().split(heading, 1)[1]
    rows = [line for line in text.splitlines() if line.startswith("|") or not line.strip()]
    block = "\n".join(rows).strip("\n").split("\n\n")[0].splitlines()
    return [[c.strip() for c in row.strip("|").split("|")] for row in block[2:]]


def cell(rate: dict) -> str:
    return f"{rate['mean']:.1f} [{rate['low']:.1f}, {rate['high']:.1f}]"


def test_eight_changes_match_the_demo_file_and_the_results_table():
    rows = {(r[0], r[1].split(",")[0], r[2]): r for r in table("results/changes.md", "## All succ")}
    for change in DEMO["changes"]:
        for shipped in CHANGES[change["id"]]["settings"]:
            source = change["settings"][shipped["name"]]
            assert shipped["strength"] == source["strength"]
            assert shipped["rates"] == source["success_percent"]["sudden"]
            assert shipped["seed"] == source["example_seed"]
            assert shipped["task_index"] == source["example_task"]
            for key in ("mean", "low", "high"):
                assert shipped["vs_slowed"][key] == source["imagine_minus_matched_points"][key]
            row = rows[change["name"], shipped["name"], "sudden"]
            assert row[3:6] == [cell(shipped["rates"][m]) for m in ("direct", "imagine", "matched")]


def test_friction_and_mass_match_the_speed_match_table():
    rows = {(r[0], r[1]): r for r in table("results/speedmatch.md", "## Success rate")}
    for kind in ("friction", "mass"):
        for s in CHANGES[kind]["settings"]:
            name = s["name"].replace("_", " ").capitalize()
            expected = [cell(s["rates"][m]) for m in ("imagine", "direct", "matched")]
            assert rows[name, "mid"][2:5] == expected


def test_every_number_in_a_verdict_is_in_the_results():
    known = (ROOT / "results/changes.md").read_text() + (ROOT / "results/speedmatch.md").read_text()
    known = known.replace("-", "\u2212")
    for change in CHANGES.values():
        for s in change["settings"]:
            for number in re.findall(r"\d+\.\d+", s["text"]):
                exact = "\u22120.01" in s["text"] and number == "0.01"  # printed as 0.0 there
                assert exact or number in known, (change["id"], number)


def test_claims_of_a_win_or_loss_rest_on_a_planned_difference():
    for change in CHANGES.values():
        for s in change["settings"]:
            helped, failed = "helped" in s["verdict"], "failed" in s["verdict"]
            assert helped == (change["id"] == "ice") and failed == (change["id"] == "motor")
            if helped or failed:
                sign = 1 if helped else -1
                assert s["vs_slowed"]["verdict"] == "difference"
                assert sign * s["vs_slowed"]["mean"] > 0
                if s["vs_direct"]:
                    assert s["vs_direct"]["verdict"] == "difference"
                    assert sign * s["vs_direct"]["mean"] > 0


def test_end_points_agree_with_the_recorded_successes():
    ends = np.fromfile(ROOT / "docs/data/endpoints.bin", "<i2").reshape(-1, STUDY["sample"], 3)
    assert len(ends) == 3 * sum(len(c["settings"]) for c in CHANGES.values())
    distance = np.hypot(ends[..., 0], ends[..., 1]) / 100
    assert (distance[ends[..., 2] == 1] < 2.01).all()


def test_readme_table_matches_the_data():
    rows = table("README.md", "## Results")
    assert len(rows) == 12
    listed = [s for c in STUDY["changes"] for s in c["settings"] if s["name"] != "mild"]
    for row, s in zip(rows, listed, strict=True):
        cells = [c.strip("*") for c in row]
        rates = [f"{s['rates'][m]['mean']:.1f}" for m in ("direct", "imagine", "matched")]
        assert cells[2:5] == rates, row
        assert cells[5] == s["verdict"], row


@needs_node
def test_browser_engine():
    subprocess.run(["node", "--test", str(ROOT / "tests/engine.test.mjs")], check=True)


@needs_node
def test_browser_matches_python_on_over_100_tasks():
    sys.path.insert(0, str(ROOT / "scripts"))
    from check_browser import compare

    report = compare(each=3)
    assert report["tasks"] >= 100
    assert len(report["by_change"]) == 11
    assert report["different_change_times"] == 0
    # Contacts amplify rounding, so a rare run may drift. Python differs from itself as much
    # when only the batch size changes.
    assert report["median_puck_gap_cm"] < 0.001
    assert report["largest_puck_gap_cm"] < 1.5
    assert report["different_outcomes"] <= report["runs"] // 100
