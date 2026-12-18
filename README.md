# Galaxy Shape AI

MSc Deep Learning Applications group project, non-commercial. Author: Shubham.

- **Stage 1:** a 10-class galaxy shape classifier (EfficientNet-B0, ImageNet weights, all layers fine-tuned).
- **Stage 2:** spiral-arm and bar segmentation (U-Net with an EfficientNet-B0 encoder).
- **Stage 3:** a web app that runs the classifier on CPU.

## Setup (Windows, Anaconda)

```powershell
conda create -n galaxy python=3.11 -y
conda activate galaxy
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124
pip install -e .
python -m ipykernel install --user --name galaxy --display-name "Python (galaxy)"
```

## How to run (from the project root, in this order)

Stage 1 — classifier:

```powershell
python scripts/download_galaxy10.py
python scripts/prepare_galaxy10.py
python scripts/train_classifier.py --run-name effnet_full_seed42 --full-finetune
python scripts/evaluate_classifier.py --run-dir outputs/effnet_full_seed42 --split val
python scripts/evaluate_classifier.py --run-dir outputs/effnet_full_seed42 --split test
python scripts/analyse_failure_case.py --run-dir outputs/effnet_full_seed42
python scripts/fetch_unseen_galaxies.py
python scripts/evaluate_unseen.py --run-dir outputs/effnet_full_seed42
```

Baselines (same evaluate commands with their `--run-dir`):

```powershell
python scripts/evaluate_classifier.py --majority-baseline --split val
python scripts/train_classifier.py --run-name effnet_seed42
python scripts/train_classifier.py --run-name scratch_seed42 --from-scratch
python scripts/train_classifier.py --run-name norot_full_seed42 --full-finetune --no-rotation-aug
```

Stage 2 — segmentation:

```powershell
python scripts/download_gz3d.py
python scripts/fetch_segment_images.py
python scripts/prepare_segmentation.py
python scripts/train_segmenter.py --run-name unet_seed42
python scripts/evaluate_segmenter.py --run-dir outputs/segment/unet_seed42 --split val
python scripts/evaluate_segmenter.py --run-dir outputs/segment/unet_seed42 --split test
python scripts/evaluate_segmenter.py --mean-map-baseline --split val
python scripts/evaluate_segmenter.py --mean-map-baseline --split test
```

- **Smoke test:** add `--smoke-test` to a train command for a 1-epoch check on a tiny subset.
- **Test set once:** each evaluate script refuses to score the test set a second time.
- **One job at a time:** on 16 GB RAM, running two jobs at once crashed (Windows error 1455).
- **Settings:** `configs/classify.yaml` (Stage 1, web app) and `configs/segment.yaml` (Stage 2).
- **Results notebook:** [notebooks/galaxy_shape_ai.ipynb](notebooks/galaxy_shape_ai.ipynb) shows the charts and tables; it only reads saved results.
- **Milestone 2 notebook:** [notebooks/milestone2_galaxy_classifier.ipynb](notebooks/milestone2_galaxy_classifier.ipynb) covers data, preprocessing, split, baseline, model, training loop, fine-tuning table and validation results only (no test set).

## Web app

```powershell
python scripts/run_webapp.py
```

Open http://127.0.0.1:5000 and upload a galaxy image (or click a test galaxy) to get the top 3 classes. A warning appears when the predicted class is often wrong on the test set. Select several images at once (up to 20, set by `webapp.max_batch_images`) to see them grouped by predicted class, with a count per class; click any image for its top 3. The Model report page shows per-class scores and model comparisons.

Single image from the command line: `python scripts/predict_classifier.py --package outputs/effnet_full_seed42/export image.png`

## Data

- 17,736 images (256×256 RGB). Classes range from 334 (Cigar) to 2,645 (Round Smooth).
- 121 images dropped: 59 pairs of identical images with different labels, plus one blank image that appears three times.
- Images within 35″ of each other are the same galaxy and kept in the same split.
- Split 70/15/15: 12,334 / 2,639 / 2,642 images.

## Stage 1 results (seed 42, one run each; TTA = average over 4 rotations)

| Model | val macro-F1 TTA | test macro-F1 TTA | test accuracy TTA |
|---|---|---|---|
| Majority class | 0.026 | 0.026 | 0.150 |
| Pretrained, phased (original plan) | 0.828 | 0.830 | 0.846 |
| From scratch | 0.844 | 0.849 | 0.865 |
| Pretrained, no rotation | 0.848 | 0.867 | 0.880 |
| **Pretrained, all layers (selected)** | **0.855** | **0.867** | **0.883** |

- **Selection:** chosen on val; the test set was evaluated once per model.
- **Weakest class:** Disturbed (test F1 0.605).
- **Pixel scale:** images at 0.524″/px have more errors (19% vs 11%).
- **Failure case:** In-between Round Smooth predicted as Cigar; see notebook §6.

### Three seeds per setup (seeds 42, 0, 1; mean ± sample std; TTA)

Seeds 0 and 1 use the same split and settings as seed 42, e.g.
`python scripts/train_classifier.py --run-name effnet_full_seed0 --seed 0 --full-finetune`.

| Model | val macro-F1 | test macro-F1 | test accuracy |
|---|---|---|---|
| Pretrained, phased (original plan) | 0.830 ± 0.003 | 0.829 ± 0.002 | 0.845 ± 0.004 |
| From scratch | 0.849 ± 0.005 | 0.846 ± 0.005 | 0.861 ± 0.005 |
| Pretrained, no rotation | 0.849 ± 0.004 | 0.859 ± 0.009 | 0.873 ± 0.010 |
| **Pretrained, all layers (selected)** | **0.854 ± 0.004** | **0.865 ± 0.009** | **0.879 ± 0.009** |

- **Selected setup is best on average**, and phased fine-tuning is clearly worst.
- **Rotation augmentation:** the gap to "no rotation" is within one standard deviation, so these runs do not prove it helps.
- **ImageNet weights:** from scratch is 0.019 lower on test but only 0.005 lower on val.

## Unseen galaxies (not in Galaxy10)

- **Labels:** Galaxy Zoo DECaLS volunteer votes, turned into the 10 classes by simple rules. On the Galaxy10 galaxies themselves, the rules match the real labels 98–99% of the time.
- **Images:** 886 cutouts of galaxies more than 35″ from any Galaxy10 entry.

| Set | n | macro-F1 TTA | accuracy TTA |
|---|---|---|---|
| Galaxy10 test galaxies, original images | 300 | 0.870 | 0.873 |
| Same galaxies, downloaded again | 300 | 0.860 | 0.863 |
| **Unseen galaxies** | 886 | **0.746** | **0.768** |

Why accuracy is lower on unseen galaxies:
- **Not the images:** the downloaded copies score the same as the originals.
- **Not the model:** a nearest-neighbour classifier on the model's features also scores 0.75.
- **The galaxies are more borderline:** unseen galaxies with clear votes (0.8 or more) get 91% accuracy; borderline ones (0.6–0.7) get 70%. Weighted to Galaxy10's mix, mean recall is 0.89, the same as on the Galaxy10 test set.

Adding 3,134 extra Galaxy Zoo galaxies to training was tried and did not help, so it was removed.

## Stage 2 results: spiral-arm and bar segmentation

- **Labels:** Galaxy Zoo: 3D volunteer drawings (SDSS DR17). Each pixel's value is the share of volunteers who marked it. A task nobody was asked about is ignored in the loss.
- **Images:** DESI `ls-dr8` cutouts of the same 52″ patch at 224 × 224.
- **Data:** 7,606 galaxies, split 5,324 / 1,141 / 1,141. A pixel counts as "marked" at ≥ 20% (arms) and ≥ 50% (bars), because volunteers agree much less on arms.
- **Training:** stopped early at epoch 21 (best epoch 15).

| Model (test set evaluated once) | val mean Dice | test mean Dice | test arm Dice | test bar Dice |
|---|---|---|---|---|
| Average training map (baseline) | 0.430 | 0.430 | 0.419 | 0.440 |
| **U-Net, TTA** | **0.651** | **0.656** | **0.609** | **0.704** |

- **Bar cut-off at the grid edge:** the val-chosen bar cut-off is 0.95, the top of the search grid, so predicted bars are too wide. A finer grid or sharper targets may help.

## Changes from the approved plan

1. **Blur in every pipeline:** a fixed blur at eval/inference and a random blur in training. Without it, raw val images scored 0.43 accuracy vs 0.68 for blurred copies.
2. **All layers trained from epoch 1:** the phased schedule scored lower on val.
3. **Duplicate radius 35″** and **121 images dropped** (owner decision).
4. **`num_workers` 4.**

## Layout

```
configs/      classify.yaml (Stage 1 + web app), segment.yaml (Stage 2)
scripts/      one script per step (download, prepare, train, evaluate, predict, web app)
src/galaxy_ai/
  data/       Galaxy10, splits, transforms, unseen galaxies, GZ3D masks, segmentation data
  models/     classifier, U-Net segmenter
  training/   training loops
  metrics/    classification and segmentation scores
  webapp/     Flask app (pages, styles, prediction API)
  analysis.py, download.py, export.py, config.py
notebooks/    galaxy_shape_ai.ipynb (results)
tests/        pytest
data/, outputs/   created by the scripts (not in git)
```

## Data and citation

- Galaxy10 DECaLS (CC BY 4.0), https://zenodo.org/records/10845026 (Leung & Bovy, astroNN).
- Galaxy Zoo DECaLS: Walmsley et al. 2022, MNRAS 509, 3966; catalogue https://zenodo.org/records/4573248 (CC BY 4.0).
- DESI Legacy Imaging Surveys: Dey et al. 2019, AJ 157, 168; cutouts from https://www.legacysurvey.org/viewer.
- Galaxy Zoo: 3D: Masters et al. 2021, MNRAS 507, 3923; SDSS DR17 value-added catalogue (https://data.sdss.org/sas/dr17/manga/morphology/galaxyzoo3d/).
