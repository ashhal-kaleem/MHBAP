# DAiSEE behaviour model — results

Behaviour branch of MHBAP: four labels (boredom, engagement, confusion,
frustration), each coarsened from the dataset's 0–3 ratings to **low (0/1)** and
**high (2/3)**.

Target set by the product owner: **0.9 accuracy**. That target was **not
reached**. This document records what was actually measured, what was tried, and
what would come next.

---

## 1. Final Test result

One scoring pass, after the checkpoint was frozen. Coverage 1,784 of 1,784 Test
clips (100%).

| Metric | Model | Majority baseline | Gap |
| --- | --- | --- | --- |
| Exact accuracy | **72.62%** | 90.16% | −17.54 pp |
| Balanced accuracy | **54.16%** | 50.00% | +4.16 pp |
| Macro-F1 | **0.494** | — | — |

Per head on Test:

| Head | Exact | Balanced | Macro-F1 | Predictions (low / high) | Majority exact |
| --- | --- | --- | --- | --- | --- |
| Boredom | 64.35% | 55.55% | 0.541 | 1221 / 563 | 78.87% |
| Engagement | 51.18% | 56.01% | 0.387 | 891 / 893 | 95.07% |
| Confusion | 85.87% | 54.27% | 0.544 | 1639 / 145 | 91.20% |
| Frustration | 89.07% | 50.80% | 0.504 | 1655 / 129 | 95.52% |

Reading it plainly: the model spreads its predictions across both classes
instead of collapsing to the majority, but on exact accuracy it is **worse than
always predicting the majority class**, and mean balanced accuracy is only 4.2
points above chance. Two heads (Frustration 50.80, Confusion 54.27) are close to
chance on balanced accuracy.

The Test split is more imbalanced than Validation (majority 90.16% versus
81.84%), which is why exact accuracy looks better than the 69.72% the same
checkpoint scored on Validation while balanced accuracy moved the other way.

---

## 2. Validation result of the saved checkpoint

| Metric | Model | Majority baseline |
| --- | --- | --- |
| Exact accuracy | 69.72% | 81.84% |
| Balanced accuracy | 56.69% | 50.00% |
| Macro-F1 | 0.5357 | 0.4464 |

Per head on Validation (exact / balanced): Boredom 52.90 / 53.89, Engagement
66.76 / 56.34, Confusion 78.03 / 58.07, Frustration 81.18 / 58.44.

---

## 3. What was tried

Earlier four-class runs (before the binary decision), Test scored once each:

| Run | Test exact | Test majority | Macro-F1 | Note |
| --- | --- | --- | --- | --- |
| v1 | 47.78% | — | 0.286 | first full pipeline |
| v2 | 61.87% | 60.16% | 0.254 | beat majority by 1.7 pp, but Frustration collapsed |
| v5 | 59.80% | 60.16% | 0.283 | better spread, still near-collapse on Frustration |

Binary runs (validation only; no arm ever cleared the gate, so Test stayed
unscored until the final checkpoint was scored deliberately):

| Run | What changed | Arm A | Arm B | Arm C | Outcome |
| --- | --- | --- | --- | --- | --- |
| v7 | binary target, plain shuffled sampling | 82.87 / 52.84 | 82.84 / 52.93 | 82.75 / 53.15 | no winner; three heads collapsed to one class |
| v8 | squared-inverse-frequency class-balanced sampling, focal loss (1−p_t)^1.5, epoch cap 14→18, always save best checkpoint | 75.35 / 54.17 | **69.72 / 56.69** | 71.47 / 54.52 | no winner; no head collapsed; arm B first to clear 55% balanced |

(Arm figures are validation exact / balanced at each arm's best full-resolution
epoch.)

What v8 fixed: the collapse. Frustration's high class went from being predicted
once in 1,429 clips to 233 times, and every head predicted both classes.

What v8 cost: exact accuracy. Balanced sampling pulls minority clips into every
batch, so the model stops defaulting to the majority answer and loses the free
accuracy that the majority baseline enjoys.

---

## 4. Why the target was not reached

1. **The labels are subjective.** DAiSEE's four indices are human ratings of
   short clips with limited inter-rater agreement. There is no deterministic
   mapping from face pixels to "engagement 2 vs 3"; the ceiling is set by how
   consistently humans agreed, not by model capacity.
2. **The binary split is still heavily imbalanced.** Frustration-high is 4.4% of
   Train, Engagement-low 4.6%. With four heads, a single clip's weight cannot
   balance all four at once; the squared-inverse-frequency sampler gets every
   head within 0.10 of 50/50 only by concentrating the draw, which lowers the
   effective sample size to about 686 clips per epoch.
3. **The two gate conditions pull against each other.** On this data, pushing
   balanced accuracy above 55% costs exact accuracy, and pushing exact accuracy
   above the 81.84% majority baseline means predicting the majority more often,
   which lowers balanced accuracy. Arm A kept exact accuracy (75.35%) but stayed
   at 54.17% balanced; arm B cleared balanced (56.69%) at 69.72% exact. No arm
   satisfied both.
4. **The feature pipeline is deliberately simple.** Haar face crop (444 Test
   clips had no detectable face and fell back to a centre crop), eight evenly
   spaced frames, mean of frame probabilities. That throws away temporal
   structure and any face that the cascade misses.
5. **0.9 was never plausible on this dataset.** The PRD itself records published
   ranges of roughly 48–64% for these labels; 0.9 would require the labels to be
   far more deterministic than they are.

---

## 5. What would come next

Ordered by expected value per unit of risk:

1. **Better temporal modelling.** Replace frame-mean pooling with attention or a
   small temporal model over the eight (or more) frames. This is the largest
   untouched modelling gap.
2. **Better faces.** A modern detector (retinaface / mediapipe) instead of Haar,
   with a measured face-detection rate, and a logged fallback policy.
3. **Per-head decision thresholds** calibrated on validation instead of a fixed
   0.5 argmax. This trades a little exact accuracy for minority recall in a
   controllable way and would let each head hit its own operating point.
4. **Reconsider the gate.** If the product needs minority recall, the honest bar
   is balanced accuracy and macro-F1, with exact accuracy reported beside the
   majority baseline rather than required to beat it. If the product needs exact
   accuracy, the model should be allowed to predict the majority and the
   minority heads should be reported as unreliable. Choosing both at once is
   what made three runs end with no winner.
5. **More data, or a different label source.** Self-supervised pretraining on
   unlabelled video, or a second behaviour dataset, would matter more than
   further tuning on 5,358 training clips.

What would not help: more epochs on the same setup. In v8 every arm early-stopped
before its cap (best epochs 7, 10 and 12), so the budget was not the constraint.

---

## 6. Reproducing

- Training and scoring live in the private Kaggle notebook
  `shaikhfardin05/daisee-scratch-cache-training`. Version 8 trained, version 10
  scored Test once.
- The checkpoint, its card and the Test metrics are in `models/daisee/`.
- Test was scored exactly once, after selection. It is a benchmark earlier
  experiments also used, not a fresh external holdout.
