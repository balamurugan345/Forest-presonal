# Forest Detective — MLP-128 Biological Category Classifier Training Guide

**OOTY HACKS 2026 · Mission 02: Beyond the Canopy (+ Ghost Population)**

## 1. Architecture & Canonical Feature Contract

The MLP-128 Biological Category Classifier predicts calibrated probabilities over the six biological/non-target categories defined in `forest_detective/taxonomy.py`:

- `Birds`
- `Mammals`
- `Reptiles`
- `Amphibians`
- `Insects`
- `Background and non-biological objects`

### Canonical 512-Dimensional BioCLIP Embedding (`forest_detective.image.extract_bioclip_embedding`)

Both offline training (`scripts/train_mlp128_fixed.py`) and live inference (`forest_detective.image.crop_features`) share the same frozen BioCLIP (`hf-hub:imageomics/bioclip`) preprocessing specification (`EMBEDDING_SPEC`):

```python
X_base = L2_normalize(0.25 * e_raw + 0.40 * e_enh + 0.35 * e_subj)
```

where:
1. `e_raw`: BioCLIP image embedding of the raw RGB image.
2. `e_enh`: BioCLIP image embedding after CLAHE/illumination enhancement (`I.enhance`).
3. `e_subj`: BioCLIP image embedding of the detector/locator subject crop (`I._subject_focus_crop`).

### Classifier & External Temperature Scaling

```text
512-dim L2-normalized BioCLIP embedding
   -> Dense(128, activation="relu", solver="adam")
   -> Raw Class Probabilities
   -> Logits / category_temp  ->  Softmax (Calibrated Category Probabilities)
```

## 2. Dataset Expansion & Leakage Prevention

Run [prepare_mlp128_dataset.py](file:///Users/balamuruganm/Downloads/HackHere/forest-detective/scripts/prepare_mlp128_dataset.py) to construct `data/wildlife_v3/` while preserving all 1,078 rows and original splits (`train`, `val`, `test`, `test_unseen`) from `data/wildlife_v2/manifest.csv`:

```bash
.venv/bin/python scripts/prepare_mlp128_dataset.py --base data/wildlife_v2 --out data/wildlife_v3
```

Leakage & integrity checks enforced by `validate_dataset`:
1. Exact image byte deduplication via SHA-256 (`exact_sha256_dups_removed`, `cross_split_sha256_blocked`).
2. Perceptual near-duplicate filtering via 64-bit `dhash` (`hamming <= 4`).
3. Group-aware `70:15:15` split (`GroupShuffleSplit` on `group_id` / observer / LILA camera site) — zero cross-split group overlap.
4. Strict `test_unseen` species isolation (`unseen_species_overlap == []`).
5. Never trains on `test`, `test_unseen`, or Ghost Population blind files.

## 3. Deterministic Resumable Embedding Cache

`extract_all_embeddings` computes a SHA-256 cache fingerprint (`compute_cache_fingerprint`) over:
- `CACHE_CODE_VERSION`
- `I.EMBEDDING_SPEC`
- `seed` and augmentation count (`aug_views=3`)
- `n_rows` and exact ordered per-row `(file_path | sha256_verified | biological_category | species_id | split)` digest.

Any change to image contents, split assignments, ordering, seed, or feature extraction automatically invalidates the cache. Partial progress checkpoints every 128 images to `outputs/trained/embeddings_cache_v3.npz`. Pass `--refresh-emb` to force recomputation.

## 4. Training-Only Augmentation & Hyperparameter Search

- Augmentations (`_aug_training_views`) are generated **only for `split == "train"`** rows (`val`, `test`, `test_unseen` remain clean):
  1. Horizontal flip + brightness/contrast jitter
  2. Infrared / low-light grayscale simulation + Gaussian sensor noise
  3. Safe center-preserving crop (`>=82%` of frame) + mild Gaussian blur + JPEG compression.
- Epoch training uses controlled class-balanced resampling (`_make_balanced_epoch_indices(..., cap_mult=3.0)`) via mini-batch `partial_fit` with **external validation** early stopping (`patience=24`) and best validation macro-F1 checkpoint restoration.
- Searches over `lr in {0.001, 0.0005, 0.0001}`, `alpha in {0.01, 0.001, 0.0001}`, `batch_size in {32, 64, 128}`.
- Fits scalar `category_temp` on **external `val` logits only** using bounded NLL minimization (`scipy.optimize.minimize_scalar`), and derives `category_min_conf` from validation precision (`>= 0.93` with `>= 70%` validation coverage).

## 5. Running Locally (macOS Offline) or on Google Colab (T4 GPU)

### Local Execution (macOS Offline)

```bash
HF_HUB_OFFLINE=1 YOLO_OFFLINE=1 MPLCONFIGDIR=/tmp/mpl \
  .venv/bin/python scripts/train_mlp128_fixed.py \
  --data data/wildlife_v3 \
  --out-reports outputs/mlp128_training \
  --candidate-out outputs/trained/models_mlp128_candidate.joblib
```

### Google Colab Execution (GPU-Accelerated Feature Extraction)

Open [Forest_Detective_MLP128_Training.ipynb](file:///Users/balamuruganm/Downloads/HackHere/forest-detective/notebooks/Forest_Detective_MLP128_Training.ipynb) in Google Colab:
1. Select **Runtime -> Change runtime type -> T4 GPU**.
2. Upload/sync `forest-detective/` to Google Drive at `/content/drive/MyDrive/forest-detective`.
3. Execute cells top-to-bottom: Drive mounts automatically, BioCLIP runs on CUDA for fast `X_base` / `X_tr_aug` extraction, scikit-learn trains CPU-portable `MLPClassifier(128)`, calibrates `category_temp`, generates all plots/metrics under `outputs/mlp128_training/`, and exports `outputs/trained/models_mlp128_candidate.joblib` without touching `models_v2.joblib`.
4. Copy `outputs/trained/models_mlp128_candidate.joblib` and `outputs/mlp128_training/` back to your local workspace and run pytest verification.
