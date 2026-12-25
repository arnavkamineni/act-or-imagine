# No-history plan

One section, on work outside this study, is left out of this copy.

Written after the results of `plans/ANALYSIS_PLAN.md` and `plans/FOLLOWUP_PLAN.md` were known and
before any model without history was trained. Those plans and results stay unchanged.

## Why
The toy model sees its last
12 states and actions, so it can feel a change in friction or mass in recent motion. A
model without memory cannot. Does imagining the future still help it?

## Models
All settings, seeds (0-15), demonstrations, initial weights, training windows and targets
are the same as in the main run. Only the view of the past differs.

- `history`: the main-run models and their recorded results. Not retrained.
- `state` (**main arm**): current positions and velocities. No past states, no past actions.
- `positions` (second arm): current positions only. One still image does not show speed,
  so this is closer to a policy that sees one image.

The future that the models imagine still includes velocities in every arm.

## Conditions
Nominal physics, and the four original changes, each `start` and `mid`. The 512 tasks per
seed are those of the main run. Modes: `direct`, `imagine`, and `mirror` (two direct
passes, averaged; 13% cheaper than imagining), all on the same weights.

Outcome, seed-level 95% t intervals, Holm correction within families, the +-5 point
margin and the verdicts "difference", "equivalent" and "inconclusive" are as in
`plans/ANALYSIS_PLAN.md`.

## Families, tested separately for each arm
- N1. `imagine` minus `direct`, four changes, `mid` and `start` (8 tests). **Key test:**
  friction down, `mid`.
- N2. The gain in N1 minus the same gain with history (8 tests).
- N3. `mid` minus `start`, four changes, two modes (8 tests).
- N4. No history minus history, four changes, two timings, two modes (16 tests).
- N5. `imagine` minus `mirror` under `mid`, four changes (4 tests).

Nominal success is descriptive.

## How the key test will be read
- N1 above zero ("difference") in an arm: imagining still helps that arm without history.
- "equivalent": it does not help. "inconclusive": open. Below zero: it hurts.
- If direct and imagine both succeed on under 10% or both on over 95% of tasks, the
  comparison is at the floor or ceiling and will be called uninformative.

## Pilot
Seeds 900 and 901, one per arm, used only to check that training works and that nominal
success is high enough to leave room for differences. No changed-physics result of a
pilot will be looked at.

Pilot result, nominal physics only: `state` 96% direct and 99% imagine; `positions` 98%
direct and 30% imagine. Two rules were added because of this, before any reported seed
was trained:

- If `imagine` is more than 5 points below `direct` at nominal physics in an arm, that is
  reported first: imagining then fails in general there, and N1 in that arm does not show
  how imagining responds to a change. It counts as "does not help".
- Descriptive for both arms: the gain in N1 minus the gain at nominal physics.

Settings were not changed in response to the pilot.
