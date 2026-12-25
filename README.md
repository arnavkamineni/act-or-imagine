# act-or-imagine

**When does imagining the future help a robot?** A toy study with an interactive demo.

**[Try the demo](https://arnavkamineni.github.io/act-or-imagine/)**

![Two runs side by side, acting directly and imagining first: an ice patch, then a weaker motor](docs/demo.gif)

A small network pushes a puck to a goal in a 2D simulator. The same weights can act directly, or
imagine the next 0.4 seconds first and then act. Mid-push, something suddenly changes, which
never happened in training. Imagining helped on ice and failed badly with a weaker motor. For most
other changes it was no clear improvement.

## Results

Success in %, for a sudden change at the stronger tested setting. "Slowed" is direct mode with its commands
scaled down so that it pushes at the speed of imagining.

| Change | Setting | Direct | Imagine | Slowed | Result |
|---|---|---|---|---|---|
| Ice patch | friction 0.08 on the ice | 43.8 | 77.3 | 58.4 | **Imagining helped** |
| Weaker motor | 66% of each command lost | 50.9 | 13.0 | 44.9 | **Imagining failed badly** |
| Friction drops | 0.30 to 0.10 | 61.6 | 84.3 | 78.6 | Mostly a gentler push |
| Friction rises | 0.30 to 0.75 | 99.5 | 87.4 | 99.6 | Inconclusive |
| Puck gets lighter | 1.0 to 0.35 kg | 88.9 | 93.8 | 92.5 | No extra benefit |
| Puck gets heavier | 1.0 to 2.8 kg | 99.3 | 85.2 | 99.3 | Inconclusive |
| Gust | 7.5 N for 0.2 s | 47.9 | 45.7 | 42.4 | Not a win over direct |
| Steady wind | 2.6 N | 53.7 | 53.3 | 59.9 | Slowing down did best |
| Delay | 0.10 s | 53.4 | 50.0 | 64.1 | Slowing down did best |
| Moved goal | 70 cm | 42.7 | 40.8 | 26.5 | Not a win over direct |
| Shove | 1.6 m/s | 49.3 | 50.0 | 49.4 | No real difference |
| Sensor noise | 1.2 cm | 52.1 | 50.8 | 52.3 | No real difference |

- Only ice (+33.5 points) and the weaker motor (−38.0) were clearly different from plain direct mode among
  the eight unexpected changes.
- For the gust and the moved goal, imagining beat only the slowed version. That is not a win over acting
  directly.
- After a sudden friction drop, slowing down alone buys 75% of the gain. Any extra benefit from imagining is
  inconclusive (5.7 points, 95% interval −0.01 to 11.4).

The friction and mass rows average 16 trained models, the others 32, with 512 tasks per model. With
no change, all three modes succeed at least 99% of the time.

## Limits

This is a toy: one simulator, one small network (about 109,000 weights) and exact positions instead of
images. It is not evidence about real robots. Speeds were matched with nothing changing, so the
comparison with "slowed" does not fully separate imagining from pushing gently.

## Run it

The demo is a static page in `docs/`. It runs the study's simulator and trained weights in the browser.

```bash
git clone https://github.com/arnavkamineni/act-or-imagine
cd act-or-imagine
python3 -m http.server --directory docs    # then open http://localhost:8000
```

The study needs Python 3.10 or later. The tests also use Node 20 or later, and skip the browser checks
without it.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                              # about a minute
python scripts/check_browser.py     # compares the browser version with Python
```

## What is here

| Folder | Contents |
|---|---|
| `docs/` | The demo |
| `toywam/`, `scripts/`, `tests/` | Simulator, network, experiments and tests |
| `results/` | All results and the trained weights |
| `report/` | [Eight unexpected changes](report/changes_report.pdf), [friction and mass](report/report.pdf), [models without memory](report/nohistory_report.pdf) |
| `plans/` | What was fixed before each experiment was run |

[STUDY.md](STUDY.md) has the full findings, every command and how the statistics work.

**Does the browser match the study?** On 550 tasks in all three modes, covering no change and every change
in the demo, every run ends the same way as in Python. The puck's path differs by 0.00006 cm in the median
run and 0.92 cm in the worst, where contact amplifies rounding. Python differs from itself by
0.99 cm on that run when only the batch size changes.

MIT license. The font in `docs/fonts` has its own open license.
