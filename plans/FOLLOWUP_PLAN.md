# Follow-up plan

These tests were designed **after** the results of `plans/ANALYSIS_PLAN.md` were known. That
plan and its results are unchanged. The choices below were fixed before any follow-up
result on the reported seeds was seen. Pilot seeds 900 and 901 were used only to check
that the new training loss works and that nominal success stays high.

## Questions
1. Does imagining still help when direct action gets the same compute?
2. How do the effects depend on the size of the friction drop?
3. How do they depend on when the change happens?

## Equal-compute control
Imagining costs two passes through the network, direct action one. Two controls give
direct action a second pass and no imagined future:

- `refine` (main control): draft the actions, then predict them again with the draft as
  input. The second pass has as many tokens as the one in `imagine`, and the total cost
  is within 1%. It must be learned, so all 16 models are retrained from the same seeds,
  demonstrations, initial weights and batches, with one loss added. All other settings
  are the same. `direct`, `refine` and `imagine` then share one set of weights.
- `mirror` (second control): the original, unmodified weights. Average the actions for
  the scene and for its mirror image. This is two direct passes, 13% cheaper than
  imagining.

## Conditions
- Training seeds 0-15, and for each the same 512 tasks as in the main run.
- The four original changes, `start` and `mid`.
- Friction drops from 0.30 to 0.25, 0.20, 0.15, 0.10 and 0.08 (the bottom of the
  training range), `start` and `mid` at half way.
- The drop to 0.10 once the object has covered 10, 25, 50, 75 or 90% of the way.
  Changes can only begin when the model replans, so the share really covered is larger;
  it is reported.
- Outcome, seed-level intervals, Holm correction within families, the +-5 point margin
  and the three verdicts are as in `plans/ANALYSIS_PLAN.md`.

## Follow-up families (retrained models unless noted)
- E. `imagine` minus `refine` under `mid`, four changes (4 tests). **Key test**, read at
  the friction drop.
- F. `refine` minus `direct` under `mid`, four changes (4 tests): what compute alone buys.
- G. `imagine` minus `mirror` under `mid`, four changes, original weights (4 tests).
- H. `mid` minus `start` by size of drop, three modes (15 tests).
- I. `imagine` minus `refine` under `mid` by size of drop (5 tests).
- J. `mid` minus `start` by time of change, three modes (15 tests).
- K. `imagine` minus `refine` under `mid` by time of change (5 tests).

## How the key test will be read
If E at the friction drop is a "difference" above zero, the gain is not explained by a
second pass alone. If it is "equivalent", or below zero, the gain from imagining is
explained by compute, and the report will say so. If it is "inconclusive", the report
will say that the question is open.

## Descriptive only
The original models in all follow-up conditions, and `imagine` minus `direct` in the
retrained models, which shows whether the gain in the main run appears again.
