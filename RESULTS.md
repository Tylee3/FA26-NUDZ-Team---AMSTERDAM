> **Historical notes from October 2026.** Superseded by the [README](README.md) and [docs/](docs/); kept for the record. Numbers here are from earlier test sets.

# Results

Median Dice and IoU of every method on the 9 hand-traced test rats (1, 3–10), measured over the
whole 3D volume. No method saw these rats during training. Labeler 1 is first labeler;
labeler 2 is the second, independent set. Regenerate with `python3 make_results_table.py`.

| Method | Output | Dice (lab. 1) | IoU (lab. 1) | Dice (lab. 2) | IoU (lab. 2) | Slices found | False alarms | Notes |
|---|---|---|---|---|---|---|---|---|
| **Human vs. human** | outline | 0.82 | 0.70 | — | — | — | — | the realistic ceiling |
| **Waxholm atlas, rigid** (Charley's method) | outline | 0.75 | 0.60 | 0.79 | 0.65 | — | — | baseline; labels for training |
| Waxholm atlas, deformable | outline | 0.75 | 0.60 | 0.77 | 0.63 | — | — | best of 3 preset settings |
| SIGMA atlas | outline | 0.70 | 0.54 | 0.70 | 0.54 | — | — | best of 4 variants (waxholm_init) |
| R-CNN | box | 0.25 | 0.14 | 0.21 | 0.12 | 11/45 | 8/63 | scored as a filled box |
| Fast R-CNN | box | 0.00 | 0.00 | 0.00 | 0.00 | 5/45 | 0/63 | scored as a filled box |
| Faster R-CNN | box | 0.65 | 0.48 | 0.69 | 0.52 | 39/45 | 0/63 | scored as a filled box |
| R-FCN | box | 0.62 | 0.45 | 0.65 | 0.48 | 37/45 | 1/63 | scored as a filled box |
| Cascade R-CNN | box | 0.65 | 0.48 | 0.72 | 0.56 | 35/45 | 0/63 | scored as a filled box |
| Mask R-CNN | outline | 0.74 | 0.59 | 0.73 | 0.57 | 38/45 | 0/63 |  |
| Mask R-CNN + augmentation | outline | 0.72 | 0.56 | 0.73 | 0.58 | 44/45 | 5/63 |  |
| Mask R-CNN + neighbor slices | outline | 0.69 | 0.53 | 0.72 | 0.56 | 41/45 | 2/63 |  |
| Mask R-CNN + neighbor slices + augmentation | outline | 0.71 | 0.55 | 0.72 | 0.57 | 45/45 | 8/63 |  |
| Mask R-CNN on a zoomed view, box first (Faster R-CNN) | outline | 0.78 | 0.63 | 0.74 | 0.59 | 39/45 | 0/63 |  |
| Mask R-CNN on a zoomed view, box first + augmentation | outline | 0.75 | 0.60 | 0.75 | 0.60 | 39/45 | 0/63 |  |
| 3D U-Net | outline | 0.72 | 0.57 | 0.72 | 0.57 | 43/45 | 1/63 |  |
| 3D U-Net + augmentation | outline | 0.75 | 0.59 | 0.76 | 0.62 | 39/45 | 1/63 |  |
| Mesh R-CNN (3D shape from one slice) | 3D mesh | 0.76 | 0.62 | 0.75 | 0.60 | 45/45 | 1/63 | mesh cut back into slices |
| Zoomed Mask R-CNN + mirror pass | outline | 0.78 | 0.64 | 0.75 | 0.61 | 39/45 | 0/63 |  |
| Zoomed Mask R-CNN + augmentation + mirror pass | outline | 0.76 | 0.61 | 0.76 | 0.61 | 39/45 | 0/63 |  |
| 3D U-Net + augmentation + mirror pass | outline | 0.75 | 0.60 | 0.76 | 0.62 | 39/45 | 1/63 |  |
| Cascade Mask R-CNN | outline | 0.70 | 0.54 | 0.68 | 0.52 | 37/45 | 0/63 |  |
| Cascade Mask R-CNN + edge loss | outline | 0.70 | 0.54 | 0.73 | 0.57 | 33/45 | 0/63 |  |
| Cascade Mask R-CNN + ASPP | outline | 0.69 | 0.53 | 0.69 | 0.53 | 36/45 | 0/63 |  |
| Cascade Mask R-CNN + gated edge branch | outline | 0.72 | 0.56 | 0.72 | 0.56 | 36/45 | 0/63 |  |
| Zoomed Mask R-CNN + edge loss | outline | 0.75 | 0.60 | 0.72 | 0.57 | 39/45 | 0/63 |  |
| Zoomed Mask R-CNN + ASPP | outline | 0.76 | 0.62 | 0.75 | 0.60 | 39/45 | 0/63 |  |
| Zoomed Mask R-CNN + gated edge branch | outline | 0.76 | 0.61 | 0.75 | 0.60 | 39/45 | 0/63 |  |
| **Vote of 5** (atlas, 2 zoomed, Mesh R-CNN, 3D U-Net; 3 needed) | outline | 0.79 | 0.66 | 0.80 | 0.67 | 40/45 | 0/63 |  |
| **Vote of 5 + mirror pass** | outline | 0.80 | 0.66 | 0.79 | 0.65 | 40/45 | 0/63 |  |

**Preview: fine-tuned on hand traces** (zoomed Mask R-CNN, 3-fold cross-validation on the same 9 rats:
fine-tuned on 6, scored on the 3 held out). The fair comparison with human vs. human is the score
against the labeler the model did *not* learn from (bold). Details: `rcnn_out/finetune_cv/FINETUNE_CV.md`.

| Fine-tuned on | Dice (lab. 1) | Dice (lab. 2) |
|---|---|---|
| zoomed Mask R-CNN, labeler 1's traces | 0.81 | **0.81** |
| zoomed Mask R-CNN, labeler 2's traces | **0.81** | 0.84 |
| zoomed Mask R-CNN + aspp, labeler 1's traces | 0.81 | **0.81** |
| zoomed Mask R-CNN + aspp, labeler 2's traces | **0.81** | 0.82 |
| zoomed Mask R-CNN + neighbors, labeler 1's traces | 0.79 | **0.82** |
| zoomed Mask R-CNN + neighbors, labeler 2's traces | **0.81** | 0.83 |

**How to read it:**
- Box-only models are scored as filled rectangles, which also cover tissue around the structure.
  Their fair reference is the Waxholm atlas scored the same way: Dice 0.64 / IoU 0.48.
- With 9 test rats, differences of a few hundredths are ties.
- All learned models were trained on Waxholm atlas labels for 53 other rats, so the atlas is their
  ceiling until training moves to hand traces.

What each method does and why it scores what it does: [MODELS.md](MODELS.md) · every method in one
table: [rcnn_out/comparison.md](rcnn_out/comparison.md) (and `.csv`) · Waxholm baseline:
[auto_seg_out/WAXHOLM_BASELINE.md](auto_seg_out/WAXHOLM_BASELINE.md).
