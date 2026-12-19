# DAiSEE behaviour model files

Behaviour branch of MHBAP: boredom, engagement, confusion and frustration, each
coarsened to low / high.

| File | What it is |
| --- | --- |
| `daisee_best_validation_not_qualified.pt` | Best validation checkpoint from the v8 training run (arm B, epoch 7). Not gate-qualified. |
| `MODEL-CARD.md` | Full card: architecture, training, validation and Test numbers, limits. |
| `test-metrics.json` | The single Test scoring pass, written by the v10 scoring run. |

**SHA-256 of the checkpoint:** `0993dacb821b8e5090cdea73a24248cbe12d7b5111f7be1647beecf3565259d1`

**Epoch:** 7, from arm `B_weaker_occupancy` (early-stopped after 12 epochs).

**Validation** (1,429 subject-disjoint clips): exact accuracy 69.7166%, balanced
accuracy 56.6856%, macro-F1 0.535661. Train-majority baseline on the same clips:
81.8404% exact, 50.0000% balanced.

**Test** (1,784 clips, one pass, coverage 100%): exact accuracy 72.6177%, balanced
accuracy 54.1572%, macro-F1 0.494078. Test majority baseline: 90.1626% exact.

**This model is not gate-qualified.** The gate required exact accuracy above the
Train-majority baseline as well as balanced accuracy of at least 55%. This
checkpoint meets the balanced bar and has no collapsed head, but it is 12.1
points below the majority baseline on Validation and 17.5 points below it on
Test. It is kept because a run that saves only gate-qualified models ends with
no artifact at all, not because it passed.

If you need a model to demo the pipeline end to end, this one runs and produces
all four heads. Do not quote its accuracy as a success: on exact accuracy it
loses to always predicting the majority class. See `docs/daisee-results.md` for
what was tried and what would come next.
