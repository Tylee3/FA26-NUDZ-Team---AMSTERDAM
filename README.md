# Hypothalamus Segmentation in Rat Brain MRI

Automatic outlining of the hypothalamus on rat T2-weighted MRI, built for NUDZ (National
Institute of Mental Health, Czech Republic) by team Amsterdam (Karina Marquez, Tyler
Hoffman, Hōkū Dennis) in the IFSA Prague Challenge Project, Fall 2026.

## Where it stands

Our best model, a two-stage Mask R-CNN fine-tuned on the experts' hand traces, outlines
the hypothalamus about as well as the two experts agree with each other:

| On the 14 hand-traced thick-protocol rats | IoU | Dice |
|---|---|---|
| Expert 2 vs expert 1 (the realistic ceiling) | 0.70 | 0.82 |
| **Our model**, scored against the expert it did not learn from | **0.68** | **0.81** |
| Rigid atlas registration (the starting baseline), vs each expert | 0.55–0.58 | 0.71–0.74 |
| MedSAM2, no training | 0.36–0.40 | 0.53–0.57 |

Median 3D overlap over the test rats; no model was scored on a rat it trained on. On
NUDZ's 0.2 mm isotropic protocol, which no model was trained on, the best model reaches
about 0.5 IoU while the experts agree at 0.85–0.88, so that protocol needs training data
of its own.

What we found, in detail:

- [docs/every-test.md](docs/every-test.md): every test we ran, with its numbers
- [docs/how-the-models-work.md](docs/how-the-models-work.md): the computer-vision side explained
- [docs/plateau.md](docs/plateau.md): why the scores stop near expert agreement, and what better data would look like
- [docs/failing-rats.md](docs/failing-rats.md): why some rats score low (data on some, model on others)
- [docs/round9-results.md](docs/round9-results.md): 2.5D, MedSAM2 and the high-resolution rats

**Changes from the original proposal.** The proposal also listed transferring the method
to human MRI and assessing mobile deployment. NUDZ's two-week priorities moved the time
to hand-traced training, 2.5D, MedSAM2, the failing rats and the high-resolution scans
instead, so those two items were not started.

## Getting started

The code is here on GitHub; the files too big for git, or that show scans, are on the
handover Google Drive (shared with NUDZ; you need access):
**https://drive.google.com/drive/folders/1hvipPIjd7LTRiTFPSYZqvca_cNMBOmaY**

| Drive folder | What | Where it goes |
|---|---|---|
| `Weights/` | the 11 trained models (1.8 GB; its README.txt says which is which) | the repository's `weights/` folder |
| `Image sheets/` | slice-by-slice pictures of every model on every rat | anywhere; they are for viewing |
| `Documents/` | the write-ups in `docs/` as Word files | anywhere |

1. Get the code: `git clone https://github.com/Tylee3/FA26-NUDZ-Team---AMSTERDAM.git`
   (or "Code > Download ZIP" on GitHub).
2. Download the Drive's `Weights` folder and put its files in `weights/` inside the
   repository.
3. Install Python 3.10 or newer, then:
   ```
   cd FA26-NUDZ-Team---AMSTERDAM
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
4. Run the model on a scan (next section).

To retrain or re-score, you also need NUDZ's scans and hand traces (see Data below).

## Run the model on a new scan

```
python3 -m rcnn.predict "path/to/scan.nii"
```

It writes `predictions/<scan name>/`:

- `hypothalamus.nrrd`: the outline, in the scan's physical coordinates, so it lies on
  top of the scan in 3D Slicer (load both, show the outline as a segmentation or label map)
- `summary.txt`: hypothalamus volume in mm³ and the slices it was found on
- `preview.png`: every slice with the outline in red

Options: `--out folder`, `--experts both|labeler1|labeler2` (which fine-tuned models;
default both experts), `--device cpu|mps|cuda`. Thick-protocol scans (256 x 256 x 12,
0.1 x 0.1 x 1 mm) are used as they are; other scans are resampled to 1 mm coronal slices
first (see the script's docstring). It runs on a laptop CPU.

It needs 4 of the 11 weight files in `weights/` (`faster_rcnn.pt` and
`finetune_<experts>_fold0-2.pt`); if they are missing it says so and prints the Drive
link. A machine that has the original training runs in `rcnn_out_14/` uses those instead.

MedSAM2 has its own environment and weights; see the docstring of `rcnn/medsam2.py`.

## Reproducing the results

The scans and hand traces are not in this repository (see Data below). With them in
place:

```
export HYPO_TEST=14
python3 -m rcnn.build_dataset
python3 -m rcnn.train --model faster_rcnn
python3 -m rcnn.zoom
python3 -m rcnn.finetune_cv
python3 -m rcnn.finetune_cv --both
python3 -m rcnn.evaluate
python3 -m rcnn.build_highres
python3 -m rcnn.highres
```

`HYPO_TEST=14` selects the final setup: all 14 hand-traced rats are test rats, 48
atlas-labelled rats train, and everything is written to `rcnn_data_14/` and
`rcnn_out_14/`. Without it, scripts use the earlier 9-test-rat setup (`rcnn_data/`,
`rcnn_out/`). Training needs the atlas labels in `atlas_labels/`, made by
`atlas_registration_pipeline.py`. Each training step takes from minutes to a few hours
on a laptop (Apple M-series, `mps`); a GPU is faster. `rcnn/run_round*.sh` are the exact
batches we ran, in order.

Results tables: `rcnn_out_14/comparison.md` (all models, 14 rats),
`rcnn_out_14/finetune_cv/FINETUNE_CV.md` (fine-tuning), `rcnn_out_hr/HIGHRES.md`
(high-resolution rats).

## Data (not in this repository)

NUDZ's scans and hand traces stay on NUDZ's project Google Drive
(https://drive.google.com/drive/folders/1fejx9sdQYZvacrPNZYKEDUYDMc-H3p3J, access
needed) and are kept out of git by `.gitignore`, as are pictures that show scans. To
retrain or re-score, download them and place them in the repository at:

- `T2 for segmentation/sub-NNN_ses-1_acq-RARE_T2w.nii`: the T2 scans
- `Manual Segments/Segmented nrrd/Me/` and `.../Other/`: hand traces by expert 1
  (Jaison) and expert 2, named `<rat>_Segmentation*.nrrd`

**Two scan protocols.** 63 rats (including all hand-traced thick rats) are thick-slice:
256 x 256 x 12, 0.1 x 0.1 x 1 mm, coronal. The other 69 are isotropic: 144 x 144 x 64 at
0.2 mm, stored as horizontal slices. They are interleaved by rat number, so check the
scan size rather than the number. All training used the thick protocol;
`rcnn/build_highres.py` and `rcnn/predict.py` re-slice isotropic scans to match it.

**Hand-traced rats.** Thick protocol: 1, 3–10, 15, 25, 35, 100, 125 (14 rats, both
experts; rat 2's file is atlas-derived, not a hand trace). Isotropic protocol: 50, 60, 75,
90, 110 (expert 1 on all; expert 2 on 50, 60, 90, 110).

## What is in this repository

**The final pipeline**

| Path | What |
|---|---|
| `rcnn/` | all model code; each script's docstring explains its recipe and usage ([code map](docs/how-the-models-work.md#code-map)) |
| `rcnn/predict.py` | run the final model on a new scan |
| `docs/` | the write-ups linked above |
| `rcnn_out_14/` | results of the final 14-rat setup (tables, per-run configs and scores; model files are not in git) |
| `rcnn_out_hr/` | results on the high-resolution rats |
| `requirements.txt` | Python packages |

**Earlier stages, kept for reference**

| Path | What |
|---|---|
| `atlas_registration_pipeline.py`, `auto_seg_out/` | rigid Waxholm atlas registration (the baseline, and the source of the training labels), a scriptable version of Charley Batte's `autoseg` 3D Slicer module |
| `atlas_deformable.py`, `atlas_deformable_out/` | deformable registration test (never beat rigid) |
| `sigma_registration.py`, `sigma_to_waxholm.py`, `sigma_out/` | SIGMA atlas test |
| `public_atlas_test.py`, `public_atlas_test/` | public atlas comparison |
| `hypothalamus_coordinates.py`, `hypothalamus_coordinates/` | hypothalamus position per rat |
| `extract_slices_for_roboflow.py`, `generate_coco_annotations.py`, `build_roboflow_upload_bundle.py` | scans to PNG slices and COCO annotations (the early Roboflow route) |
| `rcnn_out/` | the earlier 9-test-rat results |
| `colab-output-2026-10-19/`, `rcnn/mesh_*.py` | Mesh R-CNN run on Google Colab (meshes and log; model files not in git) |
| `IoU_charley.py`, `nrrd_to_minc_andI0U.py`, `visualise_nrrd.py`, `instructions.docx` | Charley Batte's original scripts and Slicer instructions |
| `WAXHOLM_SPACE_*.nii`, `WHS_SD_rat_atlas_v4.label` | the public Waxholm rat atlas (label 48 = hypothalamus) |
| `PROJECT_SUMMARY.md`, `MODELS.md`, `RESULTS.md` | working notes from October, superseded by this README and `docs/` |
