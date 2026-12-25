# Plan: eight unexpected changes

Existing models only, nothing is retrained. The models were trained with friction and mass
that vary between episodes and never within one. They never saw any change listed here.
All earlier plans, results and reports stay unchanged.

## Models
Seeds 0-15 (main run) and 16-31 (speed-match run). Both batches have the same settings,
network and training code; only the seed differs.

Modes, on the same weights: `direct`, `imagine`, and `matched` (direct with every command
multiplied by one factor so that it pushes at the speed of imagining). Seeds 16-31 reuse the
factor stored in `results/speedmatch`. Seeds 0-15 never had one, so theirs is set now by the
same procedure: separate tasks, no change in physics, success never looked at.

## Changes
Physics is nominal apart from the change. Random directions are drawn once per task and shared
by all modes.

| Change | What happens | Strength |
|---|---|---|
| Wind gust | force on the object for 0.2 s, random direction | N |
| Steady wind | constant force on the object, random direction, to the end | N |
| Shove | velocity added to the object at once: sideways on even tasks, straight back from the goal on odd ones | m/s |
| Ice patch | friction is lower inside a disc of radius 10 cm centered 85% of the way to the goal, so it covers the final approach; never shown to the model | drop in friction |
| Weaker motor | the motor does only part of each command; the model sees the command it gave | share lost |
| Sensor noise | independent noise on every observed position, and 4 times as much (per s) on every velocity; the goal is exact | cm |
| Delayed reactions | commands act late; until the first late one arrives the last command is held | steps of 0.05 s |
| Goal moves | the goal jumps in a random direction and the model is told | cm |

`sudden`: from the first replanning step after the object has covered half the distance (the
rule used in all earlier runs). The ice patch is on the table throughout and its change happens
when the object slides onto it.
`start`: from the first step. Run for steady wind, weaker motor, sensor noise and delay. Not run
for the gust, shove and goal move (before the task has begun these only make a different
task) or for the ice patch (it has a place, not a time).

## Choosing strengths
Plain `direct` only, `sudden`, on 64 separate tasks for each of the 32 seeds, over the grid
in `scripts/choose_strengths.py`. The stronger setting is the grid point with success nearest
50%, the milder one the weaker grid point nearest 70%. Both should lie between 40% and 80%. If
one does not, the nearest is used and reported as out of range.

**Chosen** (direct success on the separate tasks):

| Change | Unit | Milder | Stronger |
|---|---|---|---|
| Wind gust | N for 0.2 s | 7 (63%) | 7.5 (49%) |
| Steady wind | N | 2.45 (72%) | 2.6 (54%) |
| Shove | m/s | 1.35 (68%) | 1.6 (49%) |
| Ice patch | less friction inside | 0.2 (75%) | 0.22 (42%) |
| Weaker motor | share of command lost | 0.6 (73%) | 0.66 (52%) |
| Sensor noise | cm (sd) | 0.9 (70%) | 1.2 (51%) |
| Delayed reactions | steps of 0.05 s | 1 (96%) | 2 (55%) |
| Goal moves | cm | 60 (71%) | 70 (43%) |

- Out of range: the milder delay. Delay comes in whole steps; one step leaves 96% and two leave 55%.
- Two rounds were run, both with `direct` only. The first used coarser grids, and an ice patch of 8 cm
  at 70% of the way, which left direct mode at 96% even with almost no friction. The patch was
  moved and enlarged, and the grids refined, before this table was made.
- The goal has to jump 60 to 70 cm to matter, which is further than any goal seen in training.

## Outcome and tests
Success as before: within 2 cm of the (final) goal and slower than 5 cm/s after 70 steps, on the 512
evaluation tasks of each seed. The unit is the trained model. 95% t intervals over seeds.

- **T1, key tests:** `imagine` minus `matched`, `sudden`, stronger setting. Eight tests, one per
  change, Holm-corrected together.
- T2. The same at the milder setting (8 tests).
- T3. `imagine` minus `direct`, `sudden`, stronger (8 tests).
- T4. `imagine` minus `matched`, from the `start`, both settings (8 tests).
- T5. `sudden` minus `start` in each mode, stronger setting (12 tests).

T2-T5 are secondary, each Holm-corrected within itself. The two shove directions are also reported
separately, without tests.

Verdict for each T1 test:
- **helps** / **hurts**: Holm-adjusted p < 0.05, above / below zero.
- **equivalent**: neither, and two one-sided tests put it within 5 points.
- **inconclusive**: none of these. This is not evidence of no effect.

## Do the two batches agree?
Compared by Welch tests: nominal success in each mode and the speed factor (4 tests), and the
eight T1 differences (8 tests), Holm-corrected within each group. If none differs, all 32
seeds are used. If a T1 difference differs between batches, that change is judged on seeds
16-31 alone and marked. If nominal success or the factor differs, all changes are.

## Predictions, written before imagining was run on any of these changes
Known so far: imagining pushes more gently, gains when friction is low (part of it beyond speed), and
stalls when the load rises. No change here was in training, so the imagined future cannot
contain it. Nothing can foresee a gust or a shove, so any benefit there must come from how the
model recovers afterwards.

| Change | Prediction for `imagine` minus `matched` | Why |
|---|---|---|
| Ice patch | **helps** | The object slides, as with low friction, where imagining kept a lead over matched speed |
| Weaker motor | **hurts** | Like extra load: imagining already tends to stall, and a weak push confirms a slow imagined future |
| Sensor noise | **hurts** | Errors enter twice, through the imagined future and through the action |
| Wind gust | no difference | Unforeseeable; afterwards both modes replan from the same observed state |
| Shove | no difference | As for the gust |
| Steady wind | no difference | It can be felt in recent motion, but the imagined future has never contained wind |
| Delayed reactions | no difference | Neither mode knows of the delay; slower pushing would help, but speed is matched |
| Goal moves | no difference | The goal is visible to both and both replan at once |

"No difference" is right if the verdict is equivalent, wrong if it is helps or hurts, and undecided if it is
inconclusive.

## Exploratory, fixed in advance only as a rule
- The two clearest results are the two T1 tests with the smallest unadjusted p. Their runs are
  examined for what `imagine` does differently from `matched`.
- Whether the T1 differences line up with how `matched` fails (overshoot or stopping short).

## Demo examples
For each change (`sudden`, both strengths): take the seed whose `imagine` minus `matched` difference is
nearest the median over the seeds used (lowest seed if tied). In it, rank every task by final distance
to the goal within each mode. The example is the one task whose ranks lie closest to the middle,
summed over the three modes (lowest index if tied). The same task is shown for every mode. No example is
chosen or replaced by hand.

## Frozen
Fixed before `imagine` or `matched` was run on any of these changes. The comparison starts after this
line was written.
