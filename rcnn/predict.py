"""Outline the hypothalamus on a new rat T2 scan with our best model.

Input: one T2-weighted rat brain scan (.nii, .nii.gz or .nrrd).
Output, in the folder given with --out (default: predictions/<scan name>/):
  hypothalamus.nrrd   the predicted outline (1 = hypothalamus). It carries the scan's
                      physical coordinates, so it lies on top of the scan in 3D Slicer.
  summary.txt         volume in mm^3, slices with hypothalamus, which models were used
  preview.png         every slice with the outline drawn in red, for a quick look

The model is the same two-stage pipeline as rcnn/zoom.py:
  1. a Faster R-CNN detector finds the hypothalamus box on each slice
  2. a Mask R-CNN outlines it inside a zoomed window around that box
The outline step uses the 3 fold models fine-tuned on hand traces (rcnn/finetune_cv.py);
their probability maps are averaged and cut at 0.5. By default these are the models
fine-tuned on both experts' traces (--experts both); --experts labeler1 / labeler2 picks
the models fine-tuned on one expert.

Scans:
  thick protocol (256 x 256 x 12, 0.1 x 0.1 x 1 mm, coronal): used as they are, exactly
    like the training scans.
  any other scan (e.g. NUDZ's 0.2 mm isotropic protocol): resampled onto the thick
    protocol's coronal grid, centred on the scan, over the central 12 mm, with each 1 mm
    slice the average of five 0.2 mm slices (as rcnn/build_highres.py). The models were
    trained on thick scans only and score lower on these (see rcnn_out_hr/HIGHRES.md).

Weights: read from rcnn_out_14/ when this repo has the trained runs; otherwise from
weights/. The weights are too big for git: download the Weights folder from the handover
Google Drive (DRIVE_URL) into weights/.

Usage (from the repo root):
  python3 -m rcnn.predict path/to/scan.nii [--out folder] [--experts both] [--device cpu]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

from .common import ROOT, image_tensor, pick_device
from .zoom import STAGE1_THRESHOLD, STAGE2_THRESHOLD, cut, paste, window

DRIVE_URL = "https://drive.google.com/drive/folders/1hvipPIjd7LTRiTFPSYZqvca_cNMBOmaY"
WEIGHTS_DIR = ROOT / "weights"
RUNS_DIR = ROOT / "rcnn_out_14"

# Orientation of the thick training scans (coronal slices); new scans are resampled to it.
THICK_DIRECTION = (-1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, -1.0, 0.0)
SIZE, PIXEL, SLICE_MM, THIN_MM, SPAN_MM = 256, 0.1, 1.0, 0.2, 12.0


def weight_files(experts):
    """[detector, fold0, fold1, fold2]: local training runs if present, else weights/."""
    local = [RUNS_DIR / "faster_rcnn/model.pt"] + [RUNS_DIR / f"finetune_cv/{experts}/fold{k}/model.pt" for k in range(3)]
    if all(p.exists() for p in local):
        return local
    files = [WEIGHTS_DIR / "faster_rcnn.pt"] + [WEIGHTS_DIR / f"finetune_{experts}_fold{k}.pt" for k in range(3)]
    missing = [p.name for p in files if not p.exists()]
    if missing:
        sys.exit(f"Model weights not found: {', '.join(missing)}\n"
                 f"Download the Weights folder from the handover Google Drive:\n  {DRIVE_URL}\n"
                 f"and put its files in {WEIGHTS_DIR}/")
    return files


def to_uint8(vol):
    """Scale to 0-255 with the 1st-99th percentile of the nonzero voxels, as for training."""
    nonzero = vol[vol > 0]
    if nonzero.size == 0:
        return np.zeros(vol.shape, np.uint8)
    lo, hi = np.percentile(nonzero, [1, 99])
    hi = max(hi, lo + 1)
    return ((np.clip(vol, lo, hi) - lo) / (hi - lo) * 255).astype(np.uint8)


def is_thick(scan):
    return scan.GetSize() == (SIZE, SIZE, 12) and np.allclose(scan.GetSpacing(), (PIXEL, PIXEL, SLICE_MM), atol=1e-3)


def slices_and_grid(scan):
    """(z, 256, 256) uint8 slices the models can read, and an image carrying their geometry."""
    if is_thick(scan):
        return to_uint8(sitk.GetArrayFromImage(scan).astype(np.float32)), scan
    n_thin = int(round(SPAN_MM / THIN_MM))
    k = int(round(SLICE_MM / THIN_MM))
    direction = np.array(THICK_DIRECTION).reshape(3, 3)
    centre = np.array(scan.TransformContinuousIndexToPhysicalPoint([(s - 1) / 2 for s in scan.GetSize()]))
    spacing = np.array([PIXEL, PIXEL, THIN_MM])
    origin = centre - direction @ ((np.array([SIZE, SIZE, n_thin]) - 1) / 2 * spacing)
    thin = sitk.Image(SIZE, SIZE, n_thin, sitk.sitkFloat32)
    thin.SetSpacing(spacing.tolist())
    thin.SetDirection(THICK_DIRECTION)
    thin.SetOrigin(origin.tolist())
    arr = sitk.GetArrayFromImage(sitk.Resample(scan, thin, sitk.Transform(), sitk.sitkLinear, 0, sitk.sitkFloat32))
    m = n_thin // k
    thick = arr[:m * k].reshape(m, k, SIZE, SIZE).mean(1)
    grid = sitk.Image(SIZE, SIZE, m, sitk.sitkUInt8)
    grid.SetSpacing([PIXEL, PIXEL, SLICE_MM])
    grid.SetDirection(THICK_DIRECTION)
    # each thick slice sits at the middle of its five thin slices
    grid.SetOrigin((origin + direction @ np.array([0, 0, (k - 1) / 2 * THIN_MM])).tolist())
    return to_uint8(thick), grid


def predict(images, files, device):
    """(z, H, W) uint8 slices -> (z, H, W) bool outline."""
    from . import models
    detector = models.build("faster_rcnn")
    detector.load_state_dict(torch.load(files[0], map_location="cpu"))
    detector.to(device).eval()
    windows = {}
    with torch.no_grad():
        for z, img in enumerate(images):
            out = detector([image_tensor(img).to(device)])[0]
            scores = out["scores"].cpu().numpy()
            if len(scores) and scores.max() >= STAGE1_THRESHOLD:
                windows[z] = window(out["boxes"].cpu().numpy()[int(np.argmax(scores))])
    probs = np.zeros(images.shape, np.float32)
    for path in files[1:]:
        model = models.build("mask_rcnn")
        model.load_state_dict(torch.load(path, map_location="cpu"))
        model.to(device).eval()
        with torch.no_grad():
            for z, win in windows.items():
                crop = cut(images[z], win, "bilinear").clip(0, 255).astype(np.uint8)
                det = model([image_tensor(crop).to(device)])[0]
                if len(det["scores"]) and det["scores"].max() >= STAGE2_THRESHOLD:
                    m = det["masks"][int(det["scores"].argmax()), 0].cpu().numpy()
                    probs[z] += paste(m, win, images[z].shape) / (len(files) - 1)
    return probs >= 0.5


def preview(images, mask, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = 6
    rows = int(np.ceil(len(images) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.2))
    for z, ax in enumerate(np.atleast_1d(axes).ravel()):
        ax.axis("off")
        if z < len(images):
            ax.imshow(images[z], cmap="gray")
            if mask[z].any():
                ax.contour(mask[z], levels=[0.5], colors="red", linewidths=0.8)
            ax.set_title(f"slice {z}", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("scan", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--experts", choices=["both", "labeler1", "labeler2"], default="both")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    name = args.scan.name.split(".")[0]
    out = args.out or ROOT / "predictions" / name
    out.mkdir(parents=True, exist_ok=True)
    scan = sitk.ReadImage(str(args.scan), sitk.sitkFloat32)
    images, grid = slices_and_grid(scan)
    files = weight_files(args.experts)
    mask = predict(images, files, pick_device(args.device))

    result = sitk.GetImageFromArray(mask.astype(np.uint8))
    result.CopyInformation(grid)
    sitk.WriteImage(result, str(out / "hypothalamus.nrrd"), True)

    voxel_mm3 = float(np.prod(grid.GetSpacing()))
    found = [z for z in range(len(mask)) if mask[z].any()]
    lines = [f"scan: {args.scan}",
             f"protocol: {'thick (used as is)' if is_thick(scan) else 'other (resampled to 1 mm coronal slices)'}",
             f"hypothalamus volume: {mask.sum() * voxel_mm3:.2f} mm^3",
             f"slices with hypothalamus: {', '.join(map(str, found)) if found else 'none found'}",
             f"models: {', '.join(str(p.relative_to(ROOT)) for p in files)}"]
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    try:
        preview(images, mask, out / "preview.png")
        print(f"wrote {out}/hypothalamus.nrrd, summary.txt, preview.png")
    except Exception as e:
        print(f"wrote {out}/hypothalamus.nrrd and summary.txt; the preview failed ({e})")


if __name__ == "__main__":
    main()
