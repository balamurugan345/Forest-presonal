# Forest Detective — MLP-128 Biological Category Integration & Rollback Guide

**OOTY HACKS 2026 · Mission 02: Beyond the Canopy (+ Ghost Population)**

## 1. Production Promotion Status

`outputs/trained/models_mlp128_candidate.joblib` has been **promoted as the active wildlife model bundle** via [active_model.json](file:///Users/balamuruganm/Downloads/HackHere/forest-detective/outputs/trained/active_model.json), while preserving the original [models_v2.joblib](file:///Users/balamuruganm/Downloads/HackHere/forest-detective/outputs/trained/models_v2.joblib) completely untouched for zero-downtime rollback.

## 2. How Bundle Selection Works (`forest_detective.pipeline.Investigator`)

`Investigator.__init__` resolves the active v2/candidate bundle in the following order:
1. Environment variable override:
   - `FD_MODEL_BUNDLE=candidate` -> loads `outputs/trained/models_mlp128_candidate.joblib`
   - `FD_MODEL_BUNDLE=v2` -> loads `outputs/trained/models_v2.joblib`
2. Pointer file `outputs/trained/active_model.json`:
   - Reads `{"active_bundle": "models_mlp128_candidate.joblib"}` when `FD_MODEL_BUNDLE` is unset.
3. Default fallback: `outputs/trained/models_v2.joblib`.

Inside live inference (`image_detections`), category probabilities are evaluated with the canonical embedding extractor (`I.extract_bioclip_embedding`) and Temperature-scaled via `I.calibrated_category_probs(cat_clf, f, temperature=cat_temp)`, plus conservative MLP-128 + `stage1_detector` secondary biological rescue (`SECONDARY_BIOLOGICAL_CHECK`) when MegaDetector misses small amphibians, reptiles, or insects.

## 3. Measured Validation & Test Benchmark Comparison

Evaluated on the untouched, leakage-isolated **283-image `wildlife_v3` test split** (`splits: train=1499, val=289, test=283, test_unseen=66`):

| Metric | Before (`models_v2.joblib`) | After (`models_mlp128_candidate.joblib`) |
| --- | ---: | ---: |
| Category Accuracy | 0.8410 | **0.9329** |
| Macro F1-Score | 0.8156 | **0.9180** |
| Balanced Accuracy | 0.8073 | **0.9237** |
| Amphibians / Reptiles / Insects Accuracy | 0.7154 | **0.9431** |
| Non-Target Rejection Rate | 0.7647 | **0.8235** |
| Non-Target False Positive Rate | 0.2353 | **0.1765** |
| Infrared Category Accuracy (whole-frame) | 0.8571 | 0.7500 |
| Unknown Species AUROC | — | 0.6347 |
| Calibrated Test NLL | — | 0.1904 |
| Calibrated Test ECE | — | 0.0113 |
| Calibrated Test Brier Score (Top-1) | — | 0.0456 |
| Fitted Validation Temperature (`category_temp`) | — | 0.9999 |
| Derived Uncertainty Cutoff (`category_min_conf`) | — | 0.350 |
| MLP-128 CPU Head Inference Latency | — | 0.071 ms |

*Note on whole-frame Infrared Accuracy*: `models_v2.joblib` had a heavy mammal class imbalance prior (`~58%` train mammals), which caused uncertain dark IR frames to default to `Mammals` (even classifying IR empty frames as `Mammals`). In full live inference, MegaDetector first crops animals out of IR frames before MLP-128 runs, and empty IR frames are rejected at the detector gate (20/20 CV regression scenarios pass, including S01–S06 IR humans, vehicles, and empty frames).

## 4. Instant Rollback Procedure

### Temporary Single-Run Rollback (Environment Variable)

```bash
FD_MODEL_BUNDLE=v2 HF_HUB_OFFLINE=1 YOLO_OFFLINE=1 .venv/bin/streamlit run app/dashboard.py
```

### Permanent Default Rollback

Edit `outputs/trained/active_model.json` to point `"active_bundle"` back to `"models_v2.joblib"`, or delete `outputs/trained/active_model.json`:

```bash
rm outputs/trained/active_model.json
```

## 5. Verification Commands

```bash
# Run full 31-test suite against active model
HF_HUB_OFFLINE=1 YOLO_OFFLINE=1 MPLCONFIGDIR=/tmp/mpl .venv/bin/python -m pytest -v tests/

# Run 20-scenario critical CV regression
HF_HUB_OFFLINE=1 YOLO_OFFLINE=1 MPLCONFIGDIR=/tmp/mpl .venv/bin/python scripts/run_cv_regression.py

# Run 9-case wildlife hierarchy benchmark
HF_HUB_OFFLINE=1 YOLO_OFFLINE=1 MPLCONFIGDIR=/tmp/mpl .venv/bin/python scripts/eval_wildlife_hierarchy.py
```
