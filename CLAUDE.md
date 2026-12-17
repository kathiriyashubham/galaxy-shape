# Galaxy Shape AI — project brief for Claude Code

Owner: Shubham (MSc, Deep Learning Applications group project). University project, non-commercial.
Project root: `D:\galxy` (Windows 11). All paths below are relative to this root.

## Machine
- Windows 11, Intel i7 12th gen, 16 GB RAM, ~30 GB free disk
- GPU: NVIDIA GeForce RTX 3050 Laptop, 4 GB VRAM, CUDA enabled
- Training runs LOCALLY on this GPU (owner's decision; ignore the handbook's Colab rule).
- Anaconda is installed.

## Overall roadmap
1. **Stage 1 (now): 10-class galaxy classifier** on Galaxy10 DECaLS. ← build this
2. Stage 2 (later, needs a new approved plan): galaxy segmentation (U-Net + EfficientNet-B0).
   Owner picked ZooBot:3D DESI files as the data source. Caution already raised: those masks are
   model predictions, not human labels — revisit before Stage 2.
3. Stage 3 (later): Flask web app, CPU inference (handbook requirement). Ask the owner before building.

## Rules (from the owner — follow strictly)
- No placeholder functions, unused imports/files, fake datasets, dummy loops, commented-out code,
  hardcoded paths, or unrequested features.
- All paths, hyperparameters, class names, image size, model settings live in `configs/classify.yaml`.
- Type hints + concise docstrings on public functions; explicit errors with useful messages.
- Every script runnable from the project root.
- Tests for data loading, splitting, transforms, metrics and the export round-trip; run tests + ruff
  before saying anything is done, and show the output.
- Never invent or claim metrics that were not produced by a real run. If unverified, say:
  "I cannot verify this yet because the model has not been evaluated."
- If unsure: "I don't know, and here is how we can verify it."
- Major responses use headings: What I found / What I recommend / Why / Files to create or modify /
  Commands to run / Expected output / Risks and next steps.

## Step 0 — environment (do this first)
```powershell
nvidia-smi        # confirm driver CUDA version >= 12.4; if lower, pick the matching PyTorch wheel
conda create -n galaxy python=3.11 -y
conda activate galaxy
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install timm h5py numpy pandas scikit-learn matplotlib pyyaml tqdm pytest ruff ipykernel
python -m ipykernel install --user --name galaxy --display-name "Python (galaxy)"
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
Record the final versions in `requirements.txt` (pin what was actually installed).

## Step 1 — dataset
- File: `Galaxy10_DECals.h5`, ~2.54 GB
- URL: https://zenodo.org/records/10845026/files/Galaxy10_DECals.h5
- SHA256: `19AEFC477C41BB7F77FF07599A6B82A038DC042F889A111B0D4D98BB755C1571`
- Save to `data/raw/Galaxy10_DECals.h5`; write `scripts/download_galaxy10.py` that downloads with
  resume/progress and verifies the SHA256 (fail loudly on mismatch).
- h5 keys: `images` (17736, 256, 256, 3) uint8 RGB from g/r/z bands, `ans` (labels), `ra`, `dec`,
  `redshift`, `pxscale`. Verify these on the real file — do not assume.
- Classes by index:
  0 Disturbed, 1 Merging, 2 Round Smooth, 3 In-between Round Smooth, 4 Cigar Shaped Smooth,
  5 Barred Spiral, 6 Unbarred Tight Spiral, 7 Unbarred Loose Spiral,
  8 Edge-on without Bulge, 9 Edge-on with Bulge
- Strong imbalance (documented: 334 cigar vs 2,645 round smooth) — measure on the real file.
- License: CC BY 4.0 (cite Galaxy10 DECaLS / Galaxy Zoo / DESI Legacy Surveys in README).

## Stage 1 approved plan
| Item | Decision |
|---|---|
| Task | Single-label 10-class classification |
| Validation | shapes, dtype, label range, blank/corrupt images, **duplicate galaxies via ra/dec** (report) |
| Split | 70/15/15 stratified, seed 42, duplicates kept in the same split; save CSVs to `data/splits/` |
| Storage | convert h5 once to a `.npy` memmap (~3.5 GB) so Windows DataLoader workers don't each copy data |
| Preprocess | keep native 256×256; ImageNet mean/std normalisation |
| Model | `timm` `efficientnet_b0`, ImageNet weights, new 10-class head |
| Fine-tuning | Phase 1: encoder frozen, head lr 1e-3, 3 epochs. Phase 2: unfreeze last blocks, lr 1e-4; unfreeze all only if val macro-F1 improves. Report both phases. |
| Loss | Cross-entropy, label smoothing 0.1, class weights ∝ 1/sqrt(count) (imbalance measured) |
| Augmentation | random 0–360° rotation, h/v flips, small random crop/zoom. **No colour jitter** (colour is physical information). |
| Training | AdamW, cosine LR, AMP on, batch 32 (fall back to 16 on OOM), num_workers 2, max 30 epochs, early stopping on val macro-F1 patience 5 |
| Checkpoints | `best_model.pth` by val macro-F1, `last_model.pth` separately; save config copy, seed, metric history |
| Evaluation | macro-F1, per-class precision/recall, confusion matrix, ECE, accuracy (secondary only), 4-rotation TTA. Test set evaluated once, at the end. |
| Baselines | majority class; same model from scratch; pretrained without rotation aug. Owner's slides planned 3 seeds per setup. |
| Export (handbook) | `best_model.pth`, `classes.json` (index order), `config.json` (every preprocessing/inference parameter) |
| Inference | `scripts/predict_classifier.py` — CPU, top-3 classes with probabilities, loads only the export package |
| Handbook extras | check overfitting, imbalance, leakage, dataset bias; one documented failure case (input / prediction / correct answer / mechanism / remedy); test on genuinely unseen images |
| Targets | No macro-F1 target set yet — set after baselines run |
| Estimates (unverified) | ~2–3 GB VRAM at batch 32 AMP; ~1–3 min/epoch. Smoke test must print real peak VRAM. |

Why `.py` modules instead of one notebook: on Windows, DataLoader workers (spawn) cannot import
classes defined in a notebook; Flask must import the same preprocessing; tests need importable code.
The notebook is the driver/report that imports the package.

## Approved folder structure
```
D:\galxy\
├─ CLAUDE.md
├─ configs/classify.yaml
├─ src/galaxy_ai/
│  ├─ data/galaxy10.py        # h5 → memmap conversion, validation, Dataset
│  ├─ data/splits.py          # stratified, duplicate-aware split
│  ├─ data/transforms.py
│  ├─ models/classifier.py
│  ├─ training/train_loop.py  # AMP, checkpoints, early stopping
│  ├─ metrics/classification.py
│  └─ export.py               # best_model.pth, classes.json, config.json
├─ scripts/ download_galaxy10.py · prepare_galaxy10.py · train_classifier.py ·
│           evaluate_classifier.py · predict_classifier.py
├─ notebooks/galaxy10_classifier.ipynb   # imports the package, shows curves/results (kernel "Python (galaxy)")
├─ tests/
├─ requirements.txt · README.md · pyproject.toml (install with `pip install -e .`)
└─ data/  outputs/   (git-ignored)
```

## Order of work
1. Environment (Step 0) → show the CUDA check output.
2. Download + checksum (Step 1).
3. Inspect the real h5: keys, shapes, class counts, duplicates → short report to the owner.
4. Build the package + tests; run pytest and ruff.
5. Smoke test (`--smoke-test`: tiny subset, 1 epoch, checkpoint save, print peak VRAM).
6. Full training → validation results → baselines → test evaluation once → failure case.
