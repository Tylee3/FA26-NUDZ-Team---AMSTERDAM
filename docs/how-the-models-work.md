# How the Models Work

This guide explains the computer-vision side of the project: what the models do, how
they were trained, and what each test changed. It assumes you know the MRI and the
anatomy; it explains the machine-learning terms. Results are in
[every-test.md](every-test.md), and how to run the model on a new scan is in the
[README](../README.md#run-the-model-on-a-new-scan).

## The pipeline in one picture

```
T2 scan (thick protocol: 12 coronal slices, 256 x 256, 0.1 x 0.1 x 1 mm)
  |  each slice scaled to 0-255 (1st-99th percentile of the brain voxels)
  v
Stage 1  Faster R-CNN, the "detector": one box around the hypothalamus per slice,
         or nothing if it is not confident (score below 0.5)
  |  cut a square window about twice the box size, scaled up to 256 x 256
  v
Stage 2  Mask R-CNN, the "outliner": draws the outline inside the window
  |  done by 3 models (one per training fold), probability maps averaged, cut at 0.5
  v
outline pasted back into the full slice; the 12 slices stacked = the 3D segmentation
```

Each slice is handled on its own (2D). The 3D result is the stack of slice outlines,
and every score in this project is computed on that 3D stack.

## The models

**A convolutional neural network (CNN)** is the basic building block: layers of small
learned filters that turn an image into a map of features (edges, textures, shapes).
All our models use the same CNN, a ResNet-50, as their "backbone".

**Pretrained, then fine-tuned.** The backbone starts from weights learned on COCO, a
large photo dataset (people, cars, animals). That sounds unrelated to MRI, but the early
filters (edges, blobs, textures) carry over, and starting from them needs far less data
than starting from random. Training on our slices then adjusts every layer. All of this
is standard PyTorch / torchvision code (`rcnn/models.py`).

**The R-CNN family** are "region-based" networks: they first propose regions of the
image that might contain an object, then classify and refine each one. We compared six
members of the family (R-CNN, Fast R-CNN, Faster R-CNN, R-FCN, Cascade R-CNN, Mask
R-CNN), which mainly differ in how they propose regions and how much they share between
steps. Two matter for the final model:

- **Faster R-CNN** outputs boxes with a confidence score. It found the most slices with
  no false alarms, so it became stage 1.
- **Mask R-CNN** is Faster R-CNN plus a small extra branch that draws an outline (a
  mask) inside each box. Its outline is drawn on a coarse 28 x 28 grid per box and
  scaled up.

**Why two stages (the zoom).** The hypothalamus covers a small part of a 256 x 256
slice, so on the whole slice Mask R-CNN's 28 x 28 outline grid is spread over a small
structure and the edges come out blocky. Cutting a window around the detector's box and
enlarging it means the outliner sees the structure in more detail. On atlas labels the
zoom was the best single model (0.63 IoU) and, with a vote of 5 models, one of only two
clear gains (see every-test.md).
The outliner is trained on windows with random shifts and sizes, so it copes with
imperfect boxes, and on windows with no hypothalamus, so it can answer "nothing here".

## The training data

**Atlas labels first.** NUDZ had hand traces for only a few rats at the start, but the
Waxholm rat atlas has a hypothalamus label (label 48). Registering the atlas rigidly to
each of 48 other thick-protocol rats gave an automatic "label" for each, which the models
trained on. These labels are approximate (the atlas's shape, carried over by
registration), which is why every model trained only on them stops around 0.53–0.63 IoU.

**Then hand traces (fine-tuning).** The atlas-trained outliner was then trained a little
further (600 steps, at a fifth of the original learning rate) on the experts' hand
traces. This is the step that took the fair score from 0.55 to 0.68 IoU.

**Folds, so every score is fair.** The 14 hand-traced rats were split into 3 groups
fixed in advance: [1, 3, 4, 15, 25], [5, 6, 7, 35, 100] and [8, 9, 10, 125]. Each fold
model was fine-tuned on two groups and scored on the third, so every rat's score comes
from a model that never saw that rat. This is "3-fold cross-validation". For a new scan
none of the 3 models has seen it, so `rcnn/predict.py` uses all three and averages them.

**Which expert.** Fine-tuning was done three ways: on expert 1's traces, on expert 2's,
and on both (each slice shown twice, once with each trace). The fair score of a model
trained on one expert is its score against the *other* expert, which is how expert 1 is
judged against expert 2 (0.70 IoU / 0.82 Dice on the 14 rats). `predict.py` uses the
"both experts" models by default.

**Augmentation.** "Augmentation" means showing the model randomly altered copies of the
training slices so it does not memorise them: left-right flips, small rotations, shifts,
zooms and brightness/contrast changes, with the trace moved identically. It gave no clear
gain on atlas labels, and a gentle elastic warp added during fine-tuning stayed within our
noise rule, so the final model uses neither.

## Things we tested that did not beat the final model

| Change | What it is | Result |
|---|---|---|
| Edge-focused heads (edge loss, gated edge, ASPP) | extra loss or layers that push the outliner to get the boundary right | within noise |
| 3D U-Net, Mesh R-CNN | models that look at the whole 3D stack at once | below the 2D zoomed model (trained on atlas labels only) |
| Ensembles, mirror passes | averaging several models, or the model and its left-right mirror | a vote of 5 atlas-trained models helped (0.66 vs 0.63 IoU); after fine-tuning, averaging and mirroring stayed within noise |
| 2.5D | each slice given to the model with the slice below and above as extra input channels; it still outlines only the middle slice | better against one expert, worse against the other: a tie |
| MedSAM2 | a large "foundation" model for medical images: given a box on one slice, it outlines it and carries the outline to the other slices; used with no training on our scans | about 0.36–0.40 IoU; keeps drawing on slices with no hypothalamus |
| Deformable atlas registration | non-rigid registration instead of rigid | never above rigid |

Why the scores stop where they do, and what would move them, is in
[plateau.md](plateau.md).

## How we score

- **IoU and Dice**, computed in 3D per rat, then the median over the test rats.
- **Fair score:** against the expert the model did not learn from.
- **Combined references:** the voxels both experts traced; STAPLE (with only two experts
  it equals the both-traced area).
- **Noise rule:** a change counts only if it gains more than 0.01 against both experts.
  Retraining the same model with another random seed moves scores by up to 0.007.

## Code map

| File | What it does |
|---|---|
| `rcnn/predict.py` | run the final model on any new scan |
| `rcnn/common.py` | paths, the rat lists, loading data, slice-to-tensor helpers |
| `rcnn/build_dataset.py` | builds the training (atlas labels) and test (hand traces) sets |
| `rcnn/models.py` | builds every network from torchvision |
| `rcnn/train.py` | trains a model on whole slices |
| `rcnn/zoom.py` | the two-stage model: trains the outliner on zoomed windows |
| `rcnn/finetune_cv.py` | fine-tunes on hand traces, 3 folds |
| `rcnn/evaluate.py` | 3D IoU / Dice against both experts and the combined references |
| `rcnn/highres.py`, `rcnn/build_highres.py` | the 0.2 mm high-resolution rats |
| `rcnn/medsam2.py` | the MedSAM2 test (own environment, see its docstring) |
| `atlas_registration_pipeline.py` | rigid atlas registration, the original baseline |

Each script's docstring (the text at its top) explains its recipe and how to run it.
