# The study in full

A small network that trains on a CPU, and an experiment on what happens when
friction or mass changes in the middle of a task. One set of weights can act directly or
imagine the future first and then act.

**This is a toy study.** One simulator, one small network, exact state instead of images.
It is not evidence about real robots.

The write-up is `report/report.pdf`. All results are in `results/tables.md`, apart from the
failure shares (`results/failure_modes.md`) and the world-model errors (`results/raw/*.json`). In `report/figures`, `example.pdf` shows one task,
`success.pdf` the success after each change, and `model_error.pdf` the world-model error around it.

## Findings (16 training seeds, 95% intervals over seeds)

| Change | Mid-task minus from start, direct | Same, imagining first |
|---|---|---|
| Friction down (0.30 to 0.10) | -17.7 [-21.5, -14.0] | -7.3 [-9.4, -5.1] |
| Friction up (0.30 to 0.75) | -0.4 [-1.1, +0.3] | -1.1 [-2.0, -0.3] |
| Mass down (1.0 to 0.35 kg) | -2.5 [-4.2, -0.8] | -2.8 [-3.8, -1.8] |
| Mass up (1.0 to 2.8 kg) | +1.6 [+1.0, +2.1] | -1.2 [-4.1, +1.7] |

Values are percentage points of success.

- A sudden drop in friction is clearly worse than the same drop from the start. For the
  other three changes the gaps are small, and some are nulls.
- Imagining first helps after a friction drop (+19.3 points). It makes no difference when
  friction rises. For heavier objects the result is inconclusive.
- Imagining first fails often if the model replans at every step and the load rises: the
  pusher ends up resting against an object it has stopped moving.
- Three of the four changes leave success close to 100%, so their nulls are partly a
  property of the task.

## Follow-up tests

Designed after the results above were known, under `plans/FOLLOWUP_PLAN.md`. Same 16 seeds and tasks.
All numbers are in `results/followup.md`.

- **Equal compute.** Imagining runs the network twice. Two controls give direct action a second
  pass. After a sudden friction drop, imagining still beats both: by 21.5 points [16.4, 26.6]
  over `refine` (retrained, same cost within 1%) and 20.6 [15.8, 25.4] over `mirror` (original
  weights, 13% cheaper).
- **The control is a weak rival.** `refine` scored 6.2 points below a single direct pass. A second
  pass alone does not explain the gain, but a better use of the same compute might.
- **When the load rises, imagining can lose.** Against `refine` it is 5.6 points worse when friction
  rises and 9.9 worse when mass rises. Against `mirror` the first is equivalent to zero and the
  second inconclusive.
- **Size.** Drops to 0.15 or milder show almost no effect. The gain is 21.5 points at 0.10 and 29.5
  at 0.08.
- **Time.** The sudden drop hurts direct mode at every time tested, most at half way.

## Without history

All 16 seeds were retrained without any past, under `plans/NOHISTORY_PLAN.md`. The write-up is `report/nohistory_report.pdf` and the numbers
are in `results/nohistory.md`.

- **Imagining still helps after a sudden friction drop:** +36.0 points [30.7, 41.4] with the
  full current state. With positions only it gains there too, but fails with no change at all
  (37.2% against 95.3%).
- **A gentler push may explain it (exploratory, `results/gentle_push.md`).** Imagining pushes
  more gently in general. After the sudden drop, direct mode with every command cut by 10% beats
  it by 5.3 points [1.4, 9.3] with history and 4.9 [0.1, 9.6] without. The planned test below
  checks this for the models with history.
- **Nulls.** With the full state, imagining and acting directly are equivalent after a sudden
  rise in friction or fall in mass. The loss when mass rises is large but inconclusive.

## Speed-matched test

Planned in `plans/SPEEDMATCH_PLAN.md` before training 16 new seeds (16-31). Direct mode is slowed to push
at the speed of imagining, with the factor set on separate tasks and no change in physics. Numbers
are in `results/speedmatch.md`.

- **The gain replicates:** after a sudden friction drop, imagining beats plain direct mode by 22.7
  points [18.7, 26.7].
- **Most of it is the gentler push:** slowing alone buys 75% of the gain [54, 97].
- **The key test is inconclusive:** imagining is 5.7 points ahead of the speed-matched direct mode
  [-0.01, 11.4], p = 0.0504.
- **The exploratory result is weaker on new seeds:** the 10% cut is ahead by 4.3 points, which is
  inconclusive after correction.
- **Friction low from the start:** imagining keeps a clear lead over matched speed, 7.5 points
  [4.4, 10.5].

## Eight unexpected changes

Planned in `plans/CHANGES_PLAN.md`. The 32 trained models meet eight sudden changes they never saw, with
nothing retrained. The write-up is `report/changes_report.pdf`, the numbers are in
`results/changes.md`, and `results/changes/demo.json` has the settings, success rates and one
example per mode for each change.

Success (%) at the stronger setting, and imagining minus speed-matched direct mode in points:

| Change | Direct | Imagine | Matched | Difference | Verdict |
|---|---|---|---|---|---|
| Wind gust | 47.9 | 45.7 | 42.4 | +3.3 [+1.6, +5.1] | helps |
| Steady wind | 53.7 | 53.3 | 59.9 | -6.6 [-9.0, -4.2] | hurts |
| Shove | 49.3 | 50.0 | 49.4 | +0.6 [+0.0, +1.2] | equivalent |
| Ice patch | 43.8 | 77.3 | 58.4 | +18.9 [+13.6, +24.2] | helps |
| Weaker motor | 50.9 | 13.0 | 44.9 | -31.9 [-41.6, -22.3] | hurts |
| Sensor noise | 52.1 | 50.8 | 52.3 | -1.5 [-3.2, +0.2] | equivalent |
| Delayed reactions | 53.4 | 50.0 | 64.1 | -14.0 [-18.9, -9.1] | hurts |
| Goal moves | 42.7 | 40.8 | 26.5 | +14.3 [+9.8, +18.7] | helps |

- Three of the eight predictions were right.
- Against plain direct mode only ice (+33.5) and the weaker motor (-38.0) stand out. The other
  verdicts mostly reflect that slowing direct mode helps or hurts by itself.
- The shove result says little: sideways shoves almost always fail and backwards ones almost
  always succeed, in every mode.
- What imagining does differently is exploratory (`results/changes_behaviour.md`).

## Run it

```bash
pip install -e ".[dev]"

pytest                                                      # about a minute
python scripts/run_experiment.py --regime randomized --seeds 16 --workers 2
python scripts/run_experiment.py --regime fixed --seeds 8 --workers 2
python scripts/analyze.py                                   # tables, figures, LaTeX inputs
python scripts/failure_modes.py                             # exploratory
python scripts/run_followup.py --seeds 16 --workers 2       # needs results/models
python scripts/analyze_followup.py
python scripts/run_nohistory.py --seeds 16 --workers 2      # about 3 hours
python scripts/analyze_nohistory.py
python scripts/gentle_push.py                               # exploratory
python scripts/run_speedmatch.py --workers 2                # about 1.5 hours
python scripts/analyze_speedmatch.py
python scripts/choose_strengths.py                          # direct mode only
python scripts/run_changes.py --workers 2                   # about 20 minutes, needs results/models
python scripts/analyze_changes.py
python scripts/explain_changes.py                           # exploratory
python scripts/demo_examples.py
python scripts/build_demo.py                                 # data for the browser demo
python scripts/check_browser.py                              # browser against Python, needs Node
cd report && latexmk -pdf report.tex nohistory_report.tex changes_report.tex
```

A seed took about 14 minutes with two workers on two CPU cores, so the main experiment is
about 2 hours 50 minutes. The follow-up takes about 2 hours more. Finished seeds are skipped, so a stopped run can be resumed. The raw
results and trained weights are included, so `analyze.py` works without retraining. The same
seed gives the same model on the same machine; other CPUs or library versions can differ in the
last digits, and closed-loop runs can amplify that.

Train and use one model:

```python
from toywam.evaluate import EvalConfig, ModelController, evaluation_tasks, rollout
from toywam.train import train

model, log = train(seed=0)
state, goal = evaluation_tasks(seed=0, n=256)
cfg = EvalConfig()
for mode in ("direct", "imagine"):  # same weights
    run = rollout(ModelController(model, mode), state, goal, "friction_down", "mid", cfg)
    print(mode, run.success(cfg).mean())
```

## How it works

| File | Contents |
|---|---|
| `toywam/sim.py` | Batched pushing simulator: two discs, Coulomb friction, limited servo |
| `toywam/expert.py` | Scripted demonstrator that knows the true friction and mass |
| `toywam/data.py` | Demonstrations and the object-centred windows the model sees |
| `toywam/model.py` | The transformer and its `direct` and `imagine` modes |
| `toywam/train.py` | One loss over four prediction problems |
| `toywam/evaluate.py` | Changes, timings, rollouts, world-model error |
| `toywam/changes.py` | The eight unexpected changes |
| `docs/engine.js` | The same simulator and model for the browser |
| `toywam/stats.py` | Seed-level intervals, Holm correction, equivalence tests |

The model is trained on four problems at once: history to actions, history to future,
history and future to actions, and history and actions to future. `direct` uses the first.
`imagine` chains the second and third. The follow-up models learn a fifth, history and own draft
actions to actions, which `refine` uses.

Physics is constant within every training episode, so a mid-task change is always new to
the model even though both the old and the new values are inside the training range.

| Timing | Meaning |
|---|---|
| `start` | new physics from the first step |
| `mid` | new physics at the first replanning step after the object has covered half the distance to the goal (61% on average) |
| `mid_reset` | as `mid`, with the model's history erased at the change |

## Reading the statistics

- The unit is a trained model, not an episode. The main comparison uses 512 tasks per seed;
  the expert, replanning, no-history and shuffled checks use 256.
- `plans/ANALYSIS_PLAN.md` was fixed before the reported seeds finished training. Pilot models had
  already shown the direction of some effects, and the plan says so.
- "equivalent" means an equivalence test passed at +-5 points. "inconclusive" means the data
  cannot tell. Neither is reported as the other.
- The plan did not set an equivalence margin for final distance. The tables use 0.25 cm, so
  treat those equivalence labels as descriptive.
- Sign-flip p-values were added after the plan as a check on the t-tests.
- `failure_modes.py`, the replanning variants and the `fixed` regime are exploratory.
