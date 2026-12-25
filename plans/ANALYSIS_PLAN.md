# Analysis plan

Written after piloting on training seeds 900 and 901 and before any seed reported in
the results had finished training. The pilots were used to choose the simulator
constants, the model size and the training length, and three pilot models were
evaluated in every condition. So the directions of some effects had been seen before
this plan was fixed. Seeds 900 and 901 are not part of any reported number.

A first launch of the main run was stopped for being too slow, before any seed had
finished or been evaluated. The model was then cut from three layers to two and the
training from 6000 steps to 4000.

## Fixed settings
- Main regime (`randomized`): training seeds 0-15. Friction and mass are drawn once per
  demonstration and never change within one.
- Second regime (`fixed`): training seeds 0-7, demonstrations at nominal physics only.
  Exploratory.
- A seed sets the demonstrations, the initial weights, the batches and the 512
  evaluation tasks. All conditions of a seed share the same tasks.
- Unit of replication: the trained model. Intervals are 95% t intervals over seeds.

## Primary outcome
Success rate: object within 2 cm of the goal and slower than 5 cm/s after 70 steps.

## Primary contrasts (paired by seed, Holm-corrected within each family)
- A. `mid` minus `start`, for four shifts and two modes (8 tests).
- B. `imagine` minus `direct` under `mid`, for four shifts (4 tests).
- C. Is B different from the same gap under `start`? Four shifts (4 tests).

## Wording of results
- "difference": Holm-adjusted p < 0.05.
- "equivalent": not a difference, and two one-sided tests put it inside +-5 points.
- "inconclusive": neither. This is not evidence of no effect.

## Secondary
- D. `mid` minus `mid_reset`, four shifts and two modes (8 tests).
- Mean final distance, for A-D.

## Exploratory, no tests
- Replanning every 1 or 8 steps instead of 4, no history at all, shuffled imagination,
  world-model error around the switch, scripted experts that do and do not know the
  physics, and the whole `fixed` regime.
