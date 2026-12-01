# Round 9 Results: 2.5D, MedSAM2 and the High-Resolution Rats

2.5D is not an improvement under our noise rule (better against one expert, worse against the other), MedSAM2 out of the box is far behind (about 0.36 IoU / 0.54 Dice), and every model drops a lot on the new high-resolution rats. Scores are 3D IoU / Dice throughout. As of 23 November 2026.

## The 14 traced rats

2.5D does not count as an improvement: it gains against expert 2 but loses against expert 1, and our noise rule needs a gain of more than 0.01 against both (rerunning the same model moves scores by up to 0.007). Each model is scored against the expert it did not learn from (the fair score), and against a reference built from both experts. The two experts agree with each other at 0.701 IoU / 0.824 Dice.

| Model | Trained on expert 1, vs expert 2 (IoU / Dice) | Trained on expert 2, vs expert 1 (IoU / Dice) | vs both experts’ agreement, E1-trained · E2-trained (IoU / Dice) | Slices found (of 69) |
|----|----|----|----|----|
| 2D (previous best) | 0.682 / 0.811 | 0.674 / 0.805 | 0.656 / 0.792 · 0.649 / 0.787 | 61–62 |
| 2.5D | 0.722 / 0.839 | 0.653 / 0.789 | 0.670 / 0.803 · 0.654 / 0.790 | 57–60 |
| Change, 2.5D minus 2D | +0.040 / +0.028 | −0.021 / −0.016 | +0.014 / +0.011 · +0.005 / +0.003 |  |
| MedSAM2, no training (4 versions) | 0.36–0.40 / 0.53–0.57 | 0.35–0.38 / 0.52–0.55 | 0.32–0.36 / 0.48–0.52 | 68–69, plus 34–64 false slices |

Each number is the mean of three training seeds, which land within 0.006 Dice of each other. Against both experts’ agreement, 2.5D is ahead in both directions but by less than the rule needs in one of them, so it still does not count.

- **Both-experts reference:** the voxels both experts traced. We also computed STAPLE, which with only two experts gives exactly the same outline. It is a consensus score, not a held-out one: it contains part of the expert each model learned from.
- **MedSAM2** stays far behind even when given a box drawn from the expert’s own trace. Its main failure: it does not stop at the ends of the hypothalamus and draws blobs on 34–64 of the 99 slices that have none. The zoomed view (Dr. Ankit’s mask-decoder concern) helps only slightly.
- **Rat 4 fix:** the expert-2 models retrained without the bad rat 4 trace moved from 0.662–0.668 / 0.797–0.801 to 0.670–0.678 / 0.802–0.808. That is within noise: the fix corrects the training data but does not change the score.

## The 5 high-resolution rats

Every model drops sharply on NUDZ’s 0.2 mm protocol: the best reaches about 0.5 IoU / 0.67 Dice where the experts agree at 0.88 / 0.94. Here the experts agree closely, so the drop is the models (never trained on this protocol), not the labels. No model trained on this protocol; these rats (50, 60, 75, 90, 110) are a test of how well the thick-scan models carry over.

The scans are stored as horizontal slices, so we re-sliced them front to back like the training scans, in two versions: 1 mm slices (each the average of five 0.2 mm slices, like a thick slice) and the native 0.2 mm slices.

| Version | Experts agree (IoU / Dice, rats 50, 60, 90, 110) | Best R-CNN vs expert 1 | Best R-CNN vs expert 2 | 2.5D trained on expert 1, vs expert 2 | Best MedSAM2 vs expert 1 |
|----|----|----|----|----|----|
| 1 mm | 0.88 / 0.94 | 0.48 / 0.65 (2D, both experts) | 0.51 / 0.67 (2D, both experts) | 0.41 / 0.59 | 0.35 / 0.52 |
| 0.2 mm | 0.85 / 0.92 | 0.42 / 0.59 (2D, expert 1) | 0.45 / 0.62 (2D, expert 1) | 0.38 / 0.55 | 0.36 / 0.53 |

- Most of the drop is the detector missing slices: it finds only 16–18 of the 26 slices with hypothalamus on the 1 mm version, mainly the small end slices.
- On these rats 2D is equal to or better than 2.5D.
- Expert 2 has traced rats 50, 60, 90 and 110 (rat 75 still to come), so scores against expert 2 cover those 4 rats. Updated 30 November 2026 when the traces for 90 and 110 arrived; scores against expert 1 did not change.
- Do not compare 1 mm and 0.2 mm scores with each other: averaging five slices smooths away some disagreement, so 1 mm scores run higher.
- The traces taper to a few voxels at the front and back (rat 90’s front slices hold 2, then 10 voxels), so near-empty tiles on the image sheets (delivered separately) are correct.

## Why 2.5D doesn’t help on our scans

With 1 mm slices, 2.5D’s neighbour slices help in the middle of the hypothalamus and mislead at its two ends, and the two roughly cancel. The hypothalamus is only about 5 mm long, so it appears on just 4–6 slices per rat.

- **Middle slices:** neighbouring traces overlap at a median 0.57 IoU / 0.73 Dice, similar enough to help. Here 2.5D and 2D do the same (0.752 / 0.856 vs 0.758 / 0.860, trained on expert 1).
- **End slices:** the neighbour on one side holds no hypothalamus at all. Ends are 28 of the 68 traced slices (about 40%), and 2.5D misses more of them entirely (10 vs 7 trained on expert 1, 9 vs 8 trained on expert 2).
- **Thinner slices would likely help 2.5D:** on the high-res scans, neighbours 0.2 mm apart overlap at 0.64 / 0.78, against 0.33 / 0.49 for slices 1 mm apart. Our 2.5D model was trained on thick slices only, so we could not test this.

The measurements are ours; that they cause the tie is our reading, not a tested result.

## Can MedSAM2’s mask decoder be replaced?

Yes, others have done it, but it is unlikely to help us: MedSAM2 already has the main fix built in, and our zoom test shows decoder resolution is not what holds it back.

- **Others have changed SAM’s decoder.** The common fix for small structures is U-Net-style skip connections that feed sharper, early encoder features into the decoder ([MA-SAM](https://arxiv.org/pdf/2309.08842), [3DSAM-adapter](https://arxiv.org/pdf/2306.13465)). [HQ-SAM](https://arxiv.org/pdf/2306.01567) keeps the decoder frozen and adds a small trained output token plus early/late feature fusion, about 0.5% extra parameters. [SAMUS](https://arxiv.org/abs/2309.06824) adds a CNN branch to the encoder for small ultrasound targets. All of these need training.
- **MedSAM2 already has the skip connections.** Its decoder (SAM 2.1) adds the encoder’s sharper stride-4 and stride-8 features while upsampling the mask; this is switched on in the configuration we ran (checked in MedSAM2’s code). The mask comes out at a quarter of the 512-pixel input, 128 × 128.
- **Our zoom test already gave the decoder more resolution.** On the whole slice, one mask pixel covers about 2 scan pixels; in the zoomed window, about 1.25. That barely moved the score (0.362 to 0.379 IoU with the expert’s box). The bigger failure on the image sheets is elsewhere: MedSAM2 keeps drawing on slices before and after the hypothalamus (34–64 of 99 empty slices). That comes from how it carries the outline from slice to slice, which a new decoder would not touch.

If someone wanted to push MedSAM2 further, fine-tuning on the hand traces is the realistic step, not a new decoder.

## Image sheets

The matching sheets are delivered separately from this repository (they show scans), in the handover's Image sheets folder, “Round 9”. Each row is one rat, every slice front to back: yellow is where the model and the expert agree, red is drawn by the model only, green is traced by the expert only (missed). “+N empty” counts slices with no hypothalamus where a model drew one.
