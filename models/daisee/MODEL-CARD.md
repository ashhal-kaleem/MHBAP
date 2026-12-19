# DAiSEE arm B checkpoint — NOT gate-qualified

| | |
| --- | --- |
| File | `daisee_best_validation_not_qualified.pt` |
| SHA-256 | `0993dacb821b8e5090cdea73a24248cbe12d7b5111f7be1647beecf3565259d1` |
| Size | 16,366,627 bytes |
| Selected epoch | 7 (of a 12-epoch arm that early-stopped) |
| Arm | `B_weaker_occupancy` (occupancy 0.15, class-weight power 0.25) |
| Validation exact accuracy | 69.7166% |
| Validation balanced accuracy | 56.6856% |
| Validation macro-F1 | 0.535661 |
| Validation majority baseline | 81.8404% exact / 50.0000% balanced / 0.446394 macro-F1 |
| Test exact accuracy | 72.6177% |
| Test balanced accuracy | 54.1572% |
| Test macro-F1 | 0.494078 |
| Test majority baseline | 90.1626% exact / 50.0000% balanced |
| Gate status | **not gate-qualified** |

## What it is

EfficientNet-B0 with four independent binary heads, one each for Boredom,
Engagement, Confusion and Frustration. Class 0 is "low" (source rating 0 or 1)
and class 1 is "high" (source rating 2 or 3). A clip is scored from eight
face-cropped frames cached at 256 px, centre-cropped to 224 px, and the clip
prediction is the mean of the eight frame probabilities.

The checkpoint holds `model` (366 tensors, plain BatchNorm keys), `selection`
(the validation row), `label_names`, `world_size`, `gate_qualified` (false) and
`acceptance_failures` (`["accuracy not above Train-majority"]`).

Load it with:

```python
blob = torch.load("models/daisee/daisee_best_validation_not_qualified.pt",
                  map_location="cpu", weights_only=True)
net = DAiSEENet(pretrained=False)      # see the training notebook for the class
net.load_state_dict(blob["model"], strict=True)
net.eval()
```

## Why it is not gate-qualified

The project's acceptance gate required, at 224 px: no single-class head, exact
accuracy strictly above the Train-majority baseline, and mean balanced accuracy
of at least 55%, with selection by validation macro-F1 among qualifiers.

This checkpoint clears the balanced bar (56.69%) and has no collapsed head, but
its exact accuracy is 12.1 points below the majority baseline on Validation and
17.5 points below it on Test. Saving it was deliberate: the run was set to keep
the best validation checkpoint whether or not it passed, so the project would
end with a real artifact rather than nothing. **Saving does not imply passing.**

## Honest reading of the numbers

- On Test, always predicting the majority class scores 90.16% exact; this model
  scores 72.62%. It is worse than the trivial baseline on exact accuracy.
- Mean balanced accuracy is 54.16%, which is 4.2 points above chance and
  2.5 points below the same model's validation figure.
- Per head on Test (exact / balanced): Boredom 64.35 / 55.55, Engagement
  51.18 / 56.01, Confusion 85.87 / 54.27, Frustration 89.07 / 50.80. Two heads
  are close to chance on balanced accuracy.
- The model spreads its predictions across classes instead of collapsing to the
  majority, but it does not rank clips well enough to beat the majority class.

## Data and licence

Trained on DAiSEE (IIIT-H), which is released for research use and is not
redistributable. This file contains model weights derived from that data, not
any DAiSEE video, image or label row. Treat it as a research artifact: do not
use it for commercial or safety-critical decisions, and do not present it as a
validated behaviour detector.

## Limits

- Four subjective human-rated labels with limited inter-rater agreement; the
  0/1 vs 2/3 coarsening is a project decision, not part of the dataset.
- Face detection uses a Haar cascade; 444 Test clips had no detectable face and
  fell back to a centre crop.
- Frame-mean pooling dilutes short events.
- Test was scored once, after the checkpoint was frozen. It is a benchmark that
  earlier experiments in this project also used, not a fresh external holdout.
