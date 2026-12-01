# Why Some Rats Score Low

Of the six weakest rats, three (1, 4, 10) come down to a difference between the two experts’ traces, and three (15, 35, 125) to the model placing the hypothalamus about one slice off front to back. Scores are 3D IoU / Dice on the 14 traced rats, from our best 2D model, each rat scored by a model that never saw it. As of 23 November 2026.

## Per rat

On the data rats the model matches expert 2 but not expert 1; on the model rats it misses both experts while the experts agree with each other. Each model range covers two models, one trained on each expert; every rat was held out of training. Across all 14 rats the experts agree at a median 0.70 IoU / 0.82 Dice.

| Rat | Experts agree (IoU / Dice) | Model vs expert 1 (IoU / Dice) | Model vs expert 2 (IoU / Dice) | Atlas vs expert 1 (IoU / Dice) | Kind of problem |
|----|----|----|----|----|----|
| 1 | 0.65 / 0.79 | 0.52–0.57 / 0.69–0.72 | 0.66–0.67 / 0.79–0.80 | 0.62 / 0.76 | Data: experts differ at the top edge |
| 4 | 0.62 / 0.76 | 0.52–0.54 / 0.69–0.70 | 0.70–0.72 / 0.82–0.84 | 0.55 / 0.71 | Data: experts differ at the top edge |
| 10 | 0.64 / 0.78 | 0.59–0.60 / 0.74–0.75 | 0.67–0.69 / 0.80–0.82 | 0.53 / 0.69 | Data: experts differ at the top edge |
| 15 | 0.70 / 0.82 | 0.57–0.61 / 0.72–0.76 | 0.54–0.56 / 0.70–0.72 | 0.25 / 0.40 | Model: extra slice at the front |
| 35 | 0.74 / 0.85 | 0.60–0.64 / 0.75–0.78 | 0.59–0.61 / 0.74–0.75 | 0.46 / 0.63 | Model: extra slice at the back |
| 125 | 0.66 / 0.80 | 0.50 / 0.66–0.67 | 0.50 / 0.66 | 0.17 / 0.29 | Model: whole outline one slice too early |

## Rats 1, 4 and 10: the experts differ at the top edge

On these three rats expert 2’s outline is about a third larger than expert 1’s, and most of the extra sits along the top of the hypothalamus. Both experts traced the same slices; the difference is within each slice.

| Rat | Expert 1 volume (voxels) | Expert 2 volume (voxels) | Expert 2 larger by | Expert-2-only voxels above the trace’s centre |
|----|----|----|----|----|
| 1 | 1,846 | 2,437 | 32% | 78% |
| 4 | 1,849 | 2,547 | 38% | 69% |
| 10 | 2,091 | 2,873 | 37% | 77% |

- Expert 2 traces larger on most rats (by 12–23% on rats 3, 7 and 9), but these three are the largest gaps.
- Even the model trained only on expert 1 draws close to expert 2’s outline here (0.66–0.72 IoU / 0.79–0.84 Dice against expert 2). So expert 1’s traces on these three rats are smaller than expert 1’s own traces on the other rats, which is what the model learned.
- Rat 4 also differs at the back: on slice 7, expert 2 traces a large area and expert 1 a small one.

## Rat 4: are the two sides uneven?

Not measurably. In both experts’ traces the right half of rat 4’s hypothalamus reaches less than one pixel (0.1 mm) higher than the left, the same as in most other rats.

| Measure, rat 4 | Expert 1 | Expert 2 | Range over all 14 rats (expert 1 / expert 2) |
|----|----|----|----|
| Top of right half minus top of left half | 0.09 mm higher | 0.06 mm higher | 0.10 higher to 0.02 lower / 0.06 higher to 0.04 lower |
| Tilt of the line joining the two halves’ centres | 2.0° | 3.3° | up to 3.2° / up to 2.6° |

Expert 2’s 3.3° tilt on rat 4 is the largest in expert 2’s traces, but only 0.7° above the next rat, so at most a slight lean. This is measured on the traces, splitting each slice at the middle of the trace; it does not look at the anatomy directly. Left and right are as the image is stored. Rat 4’s low agreement is explained by the top-edge difference above, not by uneven sides. (The 0.64 Dice in our earlier notes came from a duplicated expert 2 file; with the corrected file the experts agree at 0.62 IoU / 0.76 Dice.)

## Rats 15, 35 and 125: the model is about one slice off

On these rats the model’s outline within a slice is mostly reasonable, but it draws the hypothalamus on a slice where neither expert traced it and misses one the experts did. The clearest case is rat 125, whose hypothalamus sits further back in its scan than in any other rat.

| Rat | Where the experts put the hypothalamus (centre slice) | Model, front-back offset (slices) | Atlas offset (slices) | What the image sheet shows |
|----|----|----|----|----|
| 125 | 5.3 (latest of all 14; others 4.1–4.9) | 0.9 too early | 0.4 too early | Full outline on slice 3, where the experts traced a speck; slice 7 missed entirely |
| 15 | 4.5 | 0.3–0.4 too early | 1.0 too early | Outline on slice 2, where neither expert traced; outline sits 0.2–0.3 mm too low on the middle slices |
| 35 | 4.5 | 0.4 too late | none | Outline on slice 7, where neither expert traced; small front slice missed |

- **Rat 125:** the model seems to place the hypothalamus where it usually is in our training scans, around slices 3–6, and rat 125’s is a slice later. It is also the only Wistar rat among the 14 traced rats (the others are 12 Sprague Dawley and 1 Long-Evans), though the earlier atlas-labelled training set has 11 Wistar rats.
- **Rats 15 and 35:** the head sits higher in the scan than in the first 9 traced rats (the hypothalamus centre is 1.5 mm higher on rat 15 and 4 mm higher on rat 35), and the atlas fails worst on rat 15. Position alone is not the cause: rats 25 and 100 sit as high and score normally.
- Offsets of 0.3–0.5 slices also occur on rats that score well (rats 6 and 7), so rat 125 is the only rat where the slice offset clearly explains the low score.

## What we checked and ruled out

None of these points to a worse scan on rats 15, 35 or 125: each value is inside the other rats’ range, except rat 15’s sharpness, which is slightly higher.

| Check | Rats 15 / 35 / 125 | Other 11 rats |
|----|----|----|
| Contrast between the traced region and a ring around it (contrast-to-noise) | 0.44 / 0.46 / 0.64 | 0.41–0.68 |
| Image sharpness (mean edge strength on traced slices) | 8.9 / 6.6 / 7.2 | 6.3–8.3 |
| Size of expert 1’s trace (voxels) | 2,249 / 2,238 / 2,258 | 1,846–3,058 |
| Number of slices traced (expert 1) | 4 / 5 / 5 | 4–6 |

We also tried to measure head tilt (nose up or down) from the scans, but with 1 mm slices the estimate was too noisy to use, so it is not reported. All checks are on the scans as stored, after each scan’s own brightness scaling.

## Open questions for NUDZ

1.  **Rats 1, 4 and 10:** which top edge is right? Expert 2 includes a band along the top that expert 1 leaves out. If one convention is preferred, it tells us which traces to train on and score against.
2.  **Rat 125:** is anything known about this scan’s positioning, or about Wistar anatomy, that would place the hypothalamus further back in the stack?
3.  **Rats 15 and 35:** were these scanned in a different session or setup from rats 1–10? Their heads sit higher in the scan.

The slice-by-slice image sheet for all six rats is delivered separately from this repository (it shows scans), in the handover's Image sheets folder (“Problem rats, slice by slice”).
