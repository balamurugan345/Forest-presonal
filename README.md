# Forest Detective – trained cached-BioCLIP head candidate

This archive contains **actually fitted** 512-dimensional model heads, not pretrained BioCLIP weights or placeholder metrics. It uses the uploaded v3 cache, whose fingerprint matched the supplied split manifest. Original project files were not modified.

## Results (cached embedding evaluation)

- 1,472 original training images + 4,416 cached training-only augmented embeddings after excluding 27 training and 7 validation rows from groups shared with the unseen test set. Validation: 282; known-category test: 283; unseen test: 66.
- MLP-128 category accuracy: 93.29%; macro F1: 91.70%. Earlier active candidate also scored 93.29% on these same 283 vectors and had lower category ECE (1.13% vs 2.50%).
- Logistic Regression: 65 biological reference labels, top-1 accuracy 88.35% (235/266); prior 37-class model 46.24% (123/266) on this wider set. On the 140 examples in the old reference library, old accuracy 87.86%, new 82.86%. Expansion is not a universal improvement.
- Strict threshold selected using four class-held-out proxy validation folds (not tuned using test labels): novelty <= 0.75, species probability >= 0.85. Proxy unknown false acceptance 9.43%.
- Strict regression: 140/266 known cases were confirmed, all 140 correct; 3/66 unseen cases incorrectly confirmed (4.55%), no negative cases confirmed (0/17). Remaining cases are not necessarily correctly identified; abstention/noise counts toward non-confirmation. Known-case confirmation coverage is 52.63%. The second evaluation reused the test split for reporting, so it is not a fresh independent holdout.
- Purple frog: 2/2 raw species predictions correct, one confirmed; tiger: 3/3 raw and confirmed; spotted deer: 8/8 raw, 7 confirmed; sambar: 1/2 raw and confirmed correctly. These are small subsets of cached labeled samples, not a test of the user's specific CCTV crop.

## Prepare candidate without touching existing model

Extract this archive and copy `install_candidate.py`, `cached_heads_candidate.joblib` to the original forest-detective project root (where `app.py` and `forest_detective/` are located). Ensure existing `outputs/trained/embeddings_cache_v3.npz` is present.

```bash
python install_candidate.py
```

It creates `outputs/trained/models_retrained_candidate.joblib` only. It preserves the source bundle's detector, audio recognition, clustering encoders, background model and config. The installer validates class compatibility and probabilities on cached embeddings, reloads the merged file, and does not activate by default.

## Test and optional activation

Use a separate project copy for live camera-trap tests, then run `python install_candidate.py --activate` in that copy. It backs up existing `models_mlp128_candidate.joblib` and `active_model.json` and selects the new model. Restart the dashboard. If necessary set `FD_MODEL_BUNDLE=v2` for original v2 fallback or restore the timestamped candidate and active JSON backups for previous active model. Test raw CCTV crops, infrared, multiple animals and unknown species before deployment.

## Reproduce locally (recommended for library-version consistency)

The training environment used sklearn 1.8.0, while supplied baseline was serialized by sklearn 1.9.0. Baseline comparison locally needed a pandas dtype compatibility shim. In the original project environment, copy `train_cached_candidate.py` and `calibrate_unknown.py` to project root, verify the v3 cache and split manifest are in their original paths, run:

```bash
python train_cached_candidate.py
python calibrate_unknown.py
python install_candidate.py --heads candidate_output/strict_cached_heads_candidate.joblib
```

No GPU needed to fit these heads with the existing cache. The original BioCLIP backbone and MegaDetector remain frozen. No audio data or raw full-image inference was available here; audio and self-supervised encoders were not retrained. No end-to-end image, taxonomic zero-shot fallback, or Streamlit runtime test was performed, and the existing family fallback logic could still make incorrect guesses even with this stricter reference gate. Do not claim universal identification or 100% accuracy. Inspect dataset labels and per-species support before further training.
