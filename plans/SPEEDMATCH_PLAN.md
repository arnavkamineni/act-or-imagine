# Speed-match plan

Written before any of the seeds below was trained. All earlier plans and results stay
unchanged.

## Why
An exploratory check (`results/gentle_push.md`, seeds 0-15) found that direct action with
every command cut by 10% beats imagining after a sudden friction drop. The factor was
picked from a grid after the results were seen, on the same seeds. At unchanged physics the
10% cut also pushes more slowly than imagining does (25.7 against 28.1 cm/s), so it is not
a fair match for speed. This is the planned test, with a matched speed and new seeds.

## Question
After a sudden friction drop, does imagining beat a direct mode that is slowed to push
at the same speed?

## Models
Training seeds 16-31, none used before, with the settings of the main run (12 past states
and actions, varied physics). `direct` and `imagine` share each model's weights.

## Matching the speed
- Speed is the mean speed of the object over the steps where the pusher touches it and it
  moves faster than 1 cm/s, pooled over tasks.
- For each model, one factor multiplies every command of `direct`. It is found by bisection
  between 0.60 and 1.10 so that `direct` pushes at the speed of `imagine`.
- The factor is set on 512 separate tasks, with **no change in physics**. No changed
  physics, no success rate and no evaluation task is used to set it. It is then frozen.
- If a match lies outside that range, the nearest end is used and the seed is reported.
- Check: on the evaluation tasks with no change, the mean speeds must agree within
  1 cm/s. If not, the match failed and the key test is called uninformative.

## Conditions
No change, and the four original changes, each `mid` and `start`, on 512 new evaluation
tasks per seed. Controllers: `imagine`, `direct`, `matched` (as above), `cut10` (direct x
0.9 for every model), and `matched_after` (as `matched`, but the factor is set on the
separate tasks with the sudden friction drop, so it may use knowledge of the change).

Success, seed-level 95% t intervals, Holm correction within families, the +-5 point margin
and the three verdicts are as in `plans/ANALYSIS_PLAN.md`.

## Tests
- S1. **Key test:** `imagine` minus `matched`, friction down, `mid` (1 test).
- S2. `imagine` minus `matched` in the other seven changed conditions (7 tests).
- S3. Friction down, `mid` (4 tests): `imagine` minus `direct`; `imagine` minus `cut10`;
  `imagine` minus `matched_after`; `matched` minus `direct`.

Descriptive: nominal success, the factors, push speeds, push speed after the change, and
the share of the gain that slowing buys, (`matched` - `direct`) / (`imagine` - `direct`),
with a seed bootstrap interval.

## How the key test will be read
- "difference" above zero: matching speed does not account for all of the gain. The share
  above says how much it does account for.
- "equivalent", or a difference below zero: a gentler push accounts for the gain, and the
  report will say that imagining adds nothing beyond it here.
- "inconclusive": open, and reported as open.

If S3 does not show a gain of `imagine` over `direct` on the new seeds, the original gain
did not replicate, and that is reported first.

The matching code was tried on seeds 0, 5 and 11 with no change in physics only. The matched
comparison has not been run on seeds 0-15.
