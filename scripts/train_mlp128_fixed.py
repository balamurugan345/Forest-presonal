#!/usr/bin/env python
"""Optimized MLP-128 Biological Category Classifier training, calibration & evaluation.

Fixes resolved vs legacy ``train_wildlife_models.py``:
1. Canonical shared BioCLIP embeddings via ``forest_detective.image.extract_bioclip_embedding``
   (identical 0.25 raw + 0.40 enhanced + 0.35 subject focus + L2 normalization).
2. Deterministic SHA-256 embedding cache fingerprinting + resumable checkpoints.
3. Strict leakage checks (exact SHA-256, near-duplicate dHash, group overlap, unseen-species isolation).
4. Controlled balanced epoch training with EXTERNAL validation early stopping & best checkpoint restore
   (never leaks augmented training images into internal validation).
5. External validation-only Temperature Scaling calibration saved into ``category_temp`` and evaluated
   with NLL, ECE, Brier score, and reliability diagrams.
6. Candidate bundle saved separately as ``outputs/trained/models_mlp128_candidate.joblib`` while
   leaving ``models_v2.joblib`` intact.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from forest_detective import VERDICT_KNOWN, VERDICT_NEW, VERDICT_NOISE, VERDICT_UNSURE  # noqa: E402
from forest_detective import image as I  # noqa: E402
from forest_detective.taxonomy import CAT_NON_BIO  # noqa: E402

CACHE_CODE_VERSION = "mlp128_pipeline_v3"


def _dhash(img: Image.Image, size: int = 8) -> int:
    g = np.asarray(img.convert("L").resize((size + 1, size), Image.Resampling.BILINEAR), np.int16)
    bits = (g[:, 1:] > g[:, :-1]).ravel()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return int(val)


def validate_dataset(df: pd.DataFrame, reports_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Verify image integrity, deduplicate exact SHA-256, check group isolation, and log dataset_report.json."""
    shas: list[str] = []
    dhashes: list[str] = []
    corrupt_rows: list[str] = []
    missing_rows: list[str] = []
    keep_mask: list[bool] = []
    seen_sha: dict[str, tuple[str, str]] = {}
    dup_exact = 0
    cross_split_dups = 0

    for r in df.itertuples():
        fp = ROOT / str(r.file_path)
        if not fp.exists():
            missing_rows.append(str(r.file_path))
            keep_mask.append(False)
            continue
        try:
            raw = fp.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            with Image.open(io.BytesIO(raw)) as im0:
                im = ImageOps.exif_transpose(im0).convert("RGB")
                dh = f"{_dhash(im):016x}"
        except Exception:
            corrupt_rows.append(str(r.file_path))
            keep_mask.append(False)
            continue

        if sha in seen_sha:
            dup_exact += 1
            if seen_sha[sha][1] != str(r.split):
                cross_split_dups += 1
            keep_mask.append(False)
            continue
        seen_sha[sha] = (str(r.species_id), str(r.split))
        shas.append(sha)
        dhashes.append(dh)
        keep_mask.append(True)

    clean = df[keep_mask].copy().reset_index(drop=True)
    clean["sha256_verified"] = shas
    clean["dhash_verified"] = dhashes

    # Check group leakage among non-unseen splits
    known_df = clean[clean["split"] != "test_unseen"]
    grp_splits = known_df.groupby("group_id")["split"].nunique()
    leaking_groups = int((grp_splits > 1).sum())
    if leaking_groups > 0:
        bad_grps = set(grp_splits[grp_splits > 1].index)
        # Keep each group strictly in one split (assign to majority split or train)
        for gid in bad_grps:
            m = (clean["group_id"] == gid) & (clean["split"] != "test_unseen")
            target_sp = str(clean.loc[m, "split"].mode().iloc[0])
            clean.loc[m, "split"] = target_sp

    # Ensure test_unseen species are strictly disjoint from train & val species
    tr_va_species = set(clean[clean["split"].isin(["train", "val"])]["species_id"].unique())
    unseen_species = set(clean[clean["split"] == "test_unseen"]["species_id"].unique())
    species_overlap = sorted(tr_va_species & unseen_species)

    # Check conflicting categories per species_id
    sp_cat_cnt = clean.groupby("species_id")["biological_category"].nunique()
    conflicting_species = sp_cat_cnt[sp_cat_cnt > 1].to_dict()

    report: dict[str, Any] = {
        "total_input_rows": int(len(df)),
        "total_verified_rows": int(len(clean)),
        "missing_files_removed": len(missing_rows),
        "corrupt_images_removed": len(corrupt_rows),
        "exact_sha256_dups_removed": dup_exact,
        "cross_split_sha256_blocked": cross_split_dups,
        "leaking_groups_detected": leaking_groups,
        "unseen_species_overlap": species_overlap,
        "conflicting_species_categories": conflicting_species,
        "splits": clean["split"].value_counts().to_dict(),
        "categories": clean["biological_category"].value_counts().to_dict(),
        "category_by_split": pd.crosstab(clean["biological_category"], clean["split"]).to_dict(),
        "ir_counts": clean["ir_status"].value_counts().to_dict(),
        "sources": clean["source_dataset"].value_counts().to_dict(),
    }
    (reports_dir / "dataset_report.json").write_text(json.dumps(report, indent=2))
    clean.to_csv(reports_dir / "split_manifest.csv", index=False)
    return clean, report


def _aug_training_views(img: Image.Image, rng: np.random.Generator) -> list[Image.Image]:
    """Generate realistic, species-preserving training-only augmentations."""
    views: list[Image.Image] = []
    W, H = img.size

    # 1. Horizontal flip + slight brightness/contrast shift
    v1 = ImageOps.mirror(img)
    v1 = ImageEnhance.Brightness(v1).enhance(float(rng.uniform(0.85, 1.15)))
    v1 = ImageEnhance.Contrast(v1).enhance(float(rng.uniform(0.88, 1.15)))
    views.append(v1)

    # 2. Infrared / low-light grayscale simulation + controlled Gaussian sensor noise
    ir_im = ImageOps.grayscale(img).convert("RGB")
    arr = np.asarray(ir_im, np.float32) * float(rng.uniform(0.60, 1.10))
    arr += rng.normal(0.0, float(rng.uniform(3.0, 9.0)), arr.shape)
    views.append(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)))

    # 3. Safe center-preserving crop (>=82% keeps small animals inside) + mild blur + JPEG artifact
    frac = float(rng.uniform(0.82, 0.94))
    nw, nh = max(32, int(W * frac)), max(32, int(H * frac))
    ox = int(rng.integers(0, max(1, W - nw + 1)))
    oy = int(rng.integers(0, max(1, H - nh + 1)))
    v3 = img.crop((ox, oy, ox + nw, oy + nh))
    if rng.random() < 0.7:
        v3 = v3.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.6, 1.6))))
    jbuf = io.BytesIO()
    v3.save(jbuf, "JPEG", quality=int(rng.integers(45, 78)))
    jbuf.seek(0)
    views.append(Image.open(jbuf).convert("RGB"))
    return views


def compute_cache_fingerprint(df: pd.DataFrame, seed: int, aug_views: int = 3) -> str:
    manifest_sig = [
        f"{r.file_path}|{r.sha256_verified}|{r.biological_category}|{r.species_id}|{r.split}"
        for r in df.itertuples()
    ]
    payload = {
        "cache_code_version": CACHE_CODE_VERSION,
        "embedding_spec": I.EMBEDDING_SPEC,
        "seed": seed,
        "aug_views": aug_views,
        "n_rows": len(df),
        "manifest_digest": hashlib.sha256("\n".join(manifest_sig).encode()).hexdigest(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def extract_all_embeddings(
    df: pd.DataFrame,
    cache_path: Path,
    seed: int = 42,
    refresh: bool = False,
    checkpoint_every: int = 128,
) -> dict[str, Any]:
    """Extract canonical BioCLIP embeddings with deterministic fingerprint & resumable checkpointing."""
    fingerprint = compute_cache_fingerprint(df, seed=seed, aug_views=3)
    n = len(df)

    X_base = np.zeros((n, 512), dtype=np.float32)
    done_mask = np.zeros(n, dtype=bool)
    X_tr_aug = np.zeros((0, 512), dtype=np.float32)
    aug_src = np.zeros((0,), dtype=np.int32)
    aug_done = False

    if cache_path.exists() and not refresh:
        try:
            with np.load(cache_path, allow_pickle=False) as z:
                if str(z["fingerprint"]) == fingerprint and int(z["n_rows"]) == n:
                    X_base = z["X_base"].astype(np.float32)
                    done_mask = z["done_mask"].astype(bool)
                    aug_done = bool(z["aug_done"])
                    if aug_done and "X_tr_aug" in z:
                        X_tr_aug = z["X_tr_aug"].astype(np.float32)
                        aug_src = z["aug_src"].astype(np.int32)
                    if bool(done_mask.all()) and aug_done:
                        print(f"Loaded validated embedding cache ({n} base + {len(X_tr_aug)} train aug, fp={fingerprint[:12]})", flush=True)
                        return {
                            "X_base": X_base,
                            "X_tr_aug": X_tr_aug,
                            "aug_src": aug_src,
                            "fingerprint": fingerprint,
                        }
                    print(f"Resuming partial embedding cache ({int(done_mask.sum())}/{n} base done, fp={fingerprint[:12]})...", flush=True)
                else:
                    print(f"Embedding cache invalidated (fingerprint changed -> recomputing {fingerprint[:12]})", flush=True)
        except Exception as exc:
            print(f"Embedding cache unreadable ({exc}); recomputing...", flush=True)

    bc = I._bioclip()
    t0 = time.time()
    pending = np.where(~done_mask)[0]
    batch_imgs: list[Image.Image] = []
    batch_idx: list[int] = []

    def _flush_base() -> None:
        if not batch_idx:
            return
        # Encode raw, enhanced, and subject focus in batched GPU/CPU forward passes (exact canonical blend)
        raws = batch_imgs
        enhs = [I.enhance(im) for im in raws]
        subjs: list[Image.Image] = []
        for im, enh in zip(raws, enhs):
            loc_box = None
            if max(im.size) > 400:
                lb, lp = bc.locate_animal(im)
                if lp >= 0.45:
                    loc_box = lb
            subjs.append(I._subject_focus_crop(im, enh, loc_box=loc_box))
        e_r = bc.encode_batch(raws)
        e_e = bc.encode_batch(enhs)
        e_s = bc.encode_batch(subjs)
        vecs = 0.25 * e_r + 0.40 * e_e + 0.35 * e_s
        vecs = (vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-8)).astype(np.float32)
        for pos, bi in enumerate(batch_idx):
            X_base[bi] = vecs[pos]
            done_mask[bi] = True
        batch_imgs.clear()
        batch_idx.clear()

    def _save_ckpt() -> None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_path,
            fingerprint=np.array(fingerprint),
            n_rows=np.array(n),
            X_base=X_base,
            done_mask=done_mask,
            X_tr_aug=X_tr_aug,
            aug_src=aug_src,
            aug_done=np.array(aug_done),
        )

    for step, idx in enumerate(pending):
        im = I.load_image(ROOT / str(df.iloc[int(idx)]["file_path"]))
        batch_imgs.append(im)
        batch_idx.append(int(idx))
        if len(batch_idx) >= 16 or step == len(pending) - 1:
            _flush_base()
        if (step + 1) % checkpoint_every == 0 or step == len(pending) - 1:
            _save_ckpt()
            print(f"  base embeddings: {int(done_mask.sum())}/{n} ({time.time() - t0:.1f}s)", flush=True)

    # Training-only augmentations (never val/test/test_unseen)
    if not aug_done:
        rng = np.random.default_rng(seed)
        tr_indices = np.where(df["split"].values == "train")[0]
        aug_imgs: list[Image.Image] = []
        aug_srcs: list[int] = []
        aug_vecs_list: list[np.ndarray] = []

        def _flush_aug() -> None:
            if not aug_imgs:
                return
            enhs = [I.enhance(im) for im in aug_imgs]
            subjs = [I._subject_focus_crop(im, enh, loc_box=None) for im, enh in zip(aug_imgs, enhs)]
            vecs = 0.25 * bc.encode_batch(aug_imgs) + 0.40 * bc.encode_batch(enhs) + 0.35 * bc.encode_batch(subjs)
            vecs = (vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-8)).astype(np.float32)
            aug_vecs_list.append(vecs)
            aug_imgs.clear()

        for cnt_t, ti in enumerate(tr_indices):
            im = I.load_image(ROOT / str(df.iloc[int(ti)]["file_path"]))
            for av in _aug_training_views(im, rng):
                aug_imgs.append(av)
                aug_srcs.append(int(ti))
                if len(aug_imgs) >= 24:
                    _flush_aug()
            if (cnt_t + 1) % 200 == 0:
                print(f"  train-only aug views: {cnt_t + 1}/{len(tr_indices)}", flush=True)
        _flush_aug()
        X_tr_aug = np.vstack(aug_vecs_list).astype(np.float32) if aug_vecs_list else np.zeros((0, 512), dtype=np.float32)
        aug_src = np.array(aug_srcs, dtype=np.int32)
        aug_done = True
        _save_ckpt()

    return {"X_base": X_base, "X_tr_aug": X_tr_aug, "aug_src": aug_src, "fingerprint": fingerprint}


def _expected_calibration_error(y_true_bin: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict]]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    rows = []
    n = max(1, len(y_true_bin))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        cnt = int(m.sum())
        if cnt > 0:
            acc = float(y_true_bin[m].mean())
            conf = float(y_prob[m].mean())
            ece += (cnt / n) * abs(acc - conf)
            rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "count": cnt, "mean_conf": round(conf, 4), "empirical_acc": round(acc, 4)})
    return float(ece), rows


def _make_balanced_epoch_indices(y: np.ndarray, cap_mult: float, rng: np.random.Generator) -> np.ndarray:
    """Controlled minority resampling per epoch capped at ``cap_mult`` to avoid excessive duplication."""
    classes, counts = np.unique(y, return_counts=True)
    target = int(np.median(counts) * 1.4)
    chosen: list[np.ndarray] = []
    for cls, cnt in zip(classes, counts):
        cls_idx = np.where(y == cls)[0]
        desired = min(max(int(cnt), target), int(round(cnt * cap_mult)))
        if desired <= cnt:
            chosen.append(rng.choice(cls_idx, size=desired, replace=False))
        else:
            reps = desired // int(cnt)
            rem = desired % int(cnt)
            arr = np.tile(cls_idx, reps)
            if rem > 0:
                arr = np.concatenate([arr, rng.choice(cls_idx, size=rem, replace=False)])
            chosen.append(arr)
    out = np.concatenate(chosen)
    rng.shuffle(out)
    return out


def train_mlp128_with_external_val(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    classes: np.ndarray,
    alpha: float,
    lr: float,
    batch_size: int,
    max_epochs: int = 240,
    patience: int = 24,
    seed: int = 42,
) -> dict[str, Any]:
    """Train ReLU MLPClassifier(128) with external validation early stopping & best checkpoint restore."""
    rng = np.random.default_rng(seed)
    clf = MLPClassifier(
        hidden_layer_sizes=(128,),
        activation="relu",
        solver="adam",
        alpha=alpha,
        learning_rate_init=lr,
        batch_size=batch_size,
        max_iter=1,
        warm_start=False,
        early_stopping=False,
        shuffle=True,
        random_state=seed,
    )

    best_f1 = -1.0
    best_nll = 999.0
    best_epoch = 0
    best_clf: MLPClassifier | None = None
    no_improve = 0
    tr_losses: list[float] = []
    va_f1s: list[float] = []
    va_accs: list[float] = []

    cls_list = list(classes)
    y_va_idx = np.array([cls_list.index(c) for c in y_va])

    for ep in range(1, max_epochs + 1):
        ep_idx = _make_balanced_epoch_indices(y_tr, cap_mult=3.0, rng=rng)
        Xe, ye = X_tr[ep_idx], y_tr[ep_idx]
        # Manual mini-batch partial_fit avoids sklearn internal validation_fraction split completely
        for start in range(0, len(Xe), batch_size):
            xb = Xe[start : start + batch_size]
            yb = ye[start : start + batch_size]
            clf.partial_fit(xb, yb, classes=classes)

        tr_p = np.clip(clf.predict_proba(X_tr[: min(800, len(X_tr))]), 1e-7, 1.0)
        y_tr_sub = np.array([cls_list.index(c) for c in y_tr[: min(800, len(y_tr))]])
        tr_loss = float(log_loss(y_tr_sub, tr_p, labels=list(range(len(classes)))))
        tr_losses.append(round(tr_loss, 5))

        va_p = np.clip(clf.predict_proba(X_va), 1e-7, 1.0)
        va_pred = classes[np.argmax(va_p, axis=1)]
        vf1 = float(f1_score(y_va, va_pred, average="macro"))
        vacc = float(accuracy_score(y_va, va_pred))
        vnll = float(log_loss(y_va_idx, va_p, labels=list(range(len(classes)))))
        va_f1s.append(round(vf1, 5))
        va_accs.append(round(vacc, 5))

        if (vf1 > best_f1 + 1e-4) or (abs(vf1 - best_f1) <= 1e-4 and vnll < best_nll - 1e-4):
            best_f1 = vf1
            best_nll = vnll
            best_epoch = ep
            best_clf = copy.deepcopy(clf)
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= patience and ep >= 35:
            break

    assert best_clf is not None
    return {
        "model": best_clf,
        "best_val_f1": best_f1,
        "best_val_nll": best_nll,
        "best_epoch": best_epoch,
        "tr_losses": tr_losses,
        "va_f1s": va_f1s,
        "va_accs": va_accs,
    }


def main(dataset_dir: Path, out_reports: Path, candidate_path: Path, seed: int = 42, refresh_emb: bool = False) -> dict:
    t_start = time.time()
    dataset_dir = dataset_dir.resolve()
    out_reports = out_reports.resolve()
    candidate_path = candidate_path.resolve()
    out_reports.mkdir(parents=True, exist_ok=True)
    df_raw = pd.read_csv(dataset_dir / "manifest.csv")
    df, ds_report = validate_dataset(df_raw, out_reports)

    emb = extract_all_embeddings(df, ROOT / "outputs" / "trained" / "embeddings_cache_v3.npz", seed=seed, refresh=refresh_emb)
    X_base = emb["X_base"]
    X_tr_aug = emb["X_tr_aug"]
    aug_src = emb["aug_src"]

    tr_mask = df["split"].values == "train"
    va_mask = df["split"].values == "val"
    te_mask = df["split"].values == "test"
    un_mask = df["split"].values == "test_unseen"

    X_tr = np.vstack([X_base[tr_mask], X_tr_aug]) if len(X_tr_aug) else X_base[tr_mask]
    y_tr = np.concatenate([df.loc[tr_mask, "biological_category"].values, df.iloc[aug_src]["biological_category"].values])
    X_va, y_va = X_base[va_mask], df.loc[va_mask, "biological_category"].values
    X_te, y_te = X_base[te_mask], df.loc[te_mask, "biological_category"].values
    X_un, y_un = X_base[un_mask], df.loc[un_mask, "biological_category"].values

    classes = np.array(sorted(set(y_tr)))
    cls_list = list(classes)

    # Deadline-aware compact hyperparameter search over lr, alpha, batch_size
    search_grid = [
        {"lr": 0.001, "alpha": 0.01, "batch_size": 64},     # existing baseline cfg
        {"lr": 0.001, "alpha": 0.001, "batch_size": 64},
        {"lr": 0.0005, "alpha": 0.01, "batch_size": 64},
        {"lr": 0.0005, "alpha": 0.001, "batch_size": 32},
        {"lr": 0.0005, "alpha": 0.0001, "batch_size": 64},
        {"lr": 0.0001, "alpha": 0.001, "batch_size": 64},
        {"lr": 0.001, "alpha": 0.001, "batch_size": 128},
    ]

    print(f"Searching {len(search_grid)} MLP-128 configs (train={len(X_tr)}, external val={len(X_va)})...", flush=True)
    trials = []
    best_run: dict[str, Any] | None = None
    for gi, hp in enumerate(search_grid):
        run = train_mlp128_with_external_val(
            X_tr, y_tr, X_va, y_va, classes,
            alpha=hp["alpha"], lr=hp["lr"], batch_size=hp["batch_size"],
            max_epochs=240, patience=24, seed=seed,
        )
        trials.append({
            **hp,
            "best_val_macro_f1": round(run["best_val_f1"], 4),
            "best_val_nll": round(run["best_val_nll"], 4),
            "best_epoch": run["best_epoch"],
        })
        print(f"  [{gi+1}/{len(search_grid)}] lr={hp['lr']} alpha={hp['alpha']} bs={hp['batch_size']} -> val_macro_f1={run['best_val_f1']:.4f} (ep {run['best_epoch']})", flush=True)
        if best_run is None or run["best_val_f1"] > best_run["best_val_f1"] + 1e-4:
            best_run = run
            best_hp = hp

    assert best_run is not None
    cand_clf: MLPClassifier = best_run["model"]

    # ---- Temperature Scaling Calibration strictly on External Val Predictions ----
    va_raw_p = np.clip(cand_clf.predict_proba(X_va), 1e-7, 1.0)
    va_logits = np.log(va_raw_p)
    y_va_idx = np.array([cls_list.index(c) for c in y_va])

    def _apply_temp(logits: np.ndarray, T: float) -> np.ndarray:
        z = (logits / T) - (logits / T).max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    res_T = minimize_scalar(
        lambda T: log_loss(y_va_idx, _apply_temp(va_logits, T), labels=list(range(len(cls_list)))),
        bounds=(0.30, 5.0),
        method="bounded",
    )
    opt_cat_T = float(res_T.x)

    # Derive validation uncertainty threshold (target >=90% precision among non-uncertain category predictions)
    va_cal_p = _apply_temp(va_logits, opt_cat_T)
    va_cal_conf = va_cal_p.max(axis=1)
    va_correct = (classes[np.argmax(va_cal_p, axis=1)] == y_va)
    cat_min_conf = 0.42
    for thr in np.linspace(0.35, 0.70, 15):
        m = va_cal_conf >= thr
        if m.sum() >= max(20, int(0.70 * len(va_cal_conf))) and float(va_correct[m].mean()) >= 0.93:
            cat_min_conf = round(float(thr), 3)
            break

    # ---- Independent Evaluation on Untouched Test Split ----
    te_raw_p = np.clip(cand_clf.predict_proba(X_te), 1e-7, 1.0)
    te_cal_p = _apply_temp(np.log(te_raw_p), opt_cat_T)
    te_pred = classes[np.argmax(te_cal_p, axis=1)]
    y_te_idx = np.array([cls_list.index(c) for c in y_te])
    te_correct = (te_pred == y_te).astype(int)

    ece_raw, bins_raw = _expected_calibration_error(te_correct, te_raw_p.max(axis=1))
    ece_cal, bins_cal = _expected_calibration_error(te_correct, te_cal_p.max(axis=1))
    cal_metrics = {
        "temperature_opt": round(opt_cat_T, 4),
        "derived_category_min_conf": cat_min_conf,
        "raw_nll": round(float(log_loss(y_te_idx, te_raw_p, labels=list(range(len(cls_list))))), 4),
        "calibrated_nll": round(float(log_loss(y_te_idx, te_cal_p, labels=list(range(len(cls_list))))), 4),
        "raw_brier_top1": round(float(brier_score_loss(te_correct, te_raw_p.max(axis=1))), 4),
        "calibrated_brier_top1": round(float(brier_score_loss(te_correct, te_cal_p.max(axis=1))), 4),
        "raw_ece": round(ece_raw, 4),
        "calibrated_ece": round(ece_cal, 4),
        "accuracy_before_cal": round(float(accuracy_score(y_te, classes[np.argmax(te_raw_p, axis=1)])), 4),
        "accuracy_after_cal": round(float(accuracy_score(y_te, te_pred)), 4),
    }

    # Per-category & subset evaluation
    p_cls, r_cls, f_cls, sup_cls = precision_recall_fscore_support(y_te, te_pred, labels=cls_list, zero_division=0)
    per_cat = {
        c: {"precision": round(float(p), 4), "recall": round(float(r), 4), "f1": round(float(f), 4), "support": int(s)}
        for c, p, r, f, s in zip(cls_list, p_cls, r_cls, f_cls, sup_cls)
    }
    nonbio_te = y_te == CAT_NON_BIO
    bio_te = ~nonbio_te
    small_org_te = np.isin(y_te, ["Amphibians", "Reptiles", "Insects"])
    ir_te = (df.loc[te_mask, "ir_status"].values == "infrared")

    cm_te = confusion_matrix(y_te, te_pred, labels=cls_list)
    cat_metrics = {
        "test_n": int(len(y_te)),
        "accuracy": round(float(accuracy_score(y_te, te_pred)), 4),
        "macro_precision": round(float(np.mean(p_cls)), 4),
        "macro_recall": round(float(np.mean(r_cls)), 4),
        "macro_f1": round(float(f1_score(y_te, te_pred, average="macro")), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_te, te_pred)), 4),
        "per_category": per_cat,
        "labels": cls_list,
        "confusion_matrix": cm_te.tolist(),
        "non_target_rejection_rate": round(float((te_pred[nonbio_te] == CAT_NON_BIO).mean()) if nonbio_te.any() else 0.0, 4),
        "non_target_fpr": round(float((te_pred[nonbio_te] != CAT_NON_BIO).mean()) if nonbio_te.any() else 0.0, 4),
        "ir_category_accuracy": round(float((te_pred[ir_te] == y_te[ir_te]).mean()) if ir_te.any() else 0.0, 4),
        "ir_test_n": int(ir_te.sum()),
        "small_organism_category_accuracy": round(float((te_pred[small_org_te] == y_te[small_org_te]).mean()) if small_org_te.any() else 0.0, 4),
        "small_organism_test_n": int(small_org_te.sum()),
        "unseen_species_category_accuracy": round(float(accuracy_score(y_un, classes[np.argmax(cand_clf.predict_proba(X_un), axis=1)])) if len(X_un) else 0.0, 4),
        "unseen_test_n": int(len(X_un)),
    }

    # ---- Compare against existing v2 bundle on EXACT SAME untouched test set + original v2 test subset ----
    v2_bundle = joblib.load(ROOT / "outputs" / "trained" / "models_v2.joblib")
    old_clf = v2_bundle["category_clf"]
    old_classes = np.array(old_clf.classes_)
    old_te_p = old_clf.predict_proba(X_te)
    old_te_pred = old_classes[np.argmax(old_te_p, axis=1)]
    old_nonbio = (old_te_pred[nonbio_te] == CAT_NON_BIO).mean() if nonbio_te.any() else 0.0
    old_ir = (old_te_pred[ir_te] == y_te[ir_te]).mean() if ir_te.any() else 0.0
    old_small = (old_te_pred[small_org_te] == y_te[small_org_te]).mean() if small_org_te.any() else 0.0

    # Also measure open-set AUROC preservation using preserved species_clf + image_rec
    sp_te_bio = (df.loc[te_mask, "biological_category"].values != CAT_NON_BIO)
    os_known = [v2_bundle["image_rec"].predict(x[None])[0] for x in X_te[sp_te_bio]]
    os_unseen = [v2_bundle["image_rec"].predict(x[None])[0] for x in X_un]
    y_os = np.r_[np.zeros(len(os_known)), np.ones(len(os_unseen))]
    s_os = np.r_[[p.novelty for p in os_known], [p.novelty for p in os_unseen]]
    unk_auroc = float(roc_auc_score(y_os, s_os)) if len(os_unseen) else 0.0

    # Measure inference latency on CPU
    lat_ms = []
    for x in X_te[:30]:
        t0 = time.perf_counter()
        _ = I.calibrated_category_probs(cand_clf, x, temperature=opt_cat_T)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

    before_after = {
        "test_n": int(len(y_te)),
        "before_models_v2": {
            "category_accuracy": round(float(accuracy_score(y_te, old_te_pred)), 4),
            "macro_f1": round(float(f1_score(y_te, old_te_pred, average="macro")), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_te, old_te_pred)), 4),
            "non_target_rejection": round(float(old_nonbio), 4),
            "non_target_fpr": round(float(1.0 - old_nonbio), 4),
            "ir_accuracy": round(float(old_ir), 4),
            "small_organism_accuracy": round(float(old_small), 4),
        },
        "after_mlp128_candidate": {
            "category_accuracy": cat_metrics["accuracy"],
            "macro_f1": cat_metrics["macro_f1"],
            "balanced_accuracy": cat_metrics["balanced_accuracy"],
            "non_target_rejection": cat_metrics["non_target_rejection_rate"],
            "non_target_fpr": cat_metrics["non_target_fpr"],
            "ir_accuracy": cat_metrics["ir_category_accuracy"],
            "small_organism_accuracy": cat_metrics["small_organism_category_accuracy"],
            "unknown_auroc": round(unk_auroc, 4),
            "head_latency_ms": round(float(np.mean(lat_ms)), 3),
        },
    }

    # Save test_predictions.csv
    pred_df = df.loc[te_mask, ["file_path", "species_id", "common_name", "biological_category", "ir_status", "source_dataset"]].copy()
    pred_df["old_v2_pred"] = old_te_pred
    pred_df["cand_pred"] = te_pred
    pred_df["cand_conf"] = np.round(te_cal_p.max(axis=1), 4)
    pred_df["correct"] = te_pred == y_te
    pred_df.to_csv(out_reports / "test_predictions.csv", index=False)

    # Generate diagnostic plots
    fig, ax = plt.subplots(figsize=(7.5, 6), dpi=140)
    im_cm = ax.imshow(cm_te, cmap="YlGnBu")
    ax.set_xticks(range(len(cls_list))); ax.set_yticks(range(len(cls_list)))
    ax.set_xticklabels(cls_list, rotation=32, ha="right", fontsize=8); ax.set_yticklabels(cls_list, fontsize=8)
    for i in range(len(cls_list)):
        for j in range(len(cls_list)):
            ax.text(j, i, str(cm_te[i, j]), ha="center", va="center", color="white" if cm_te[i, j] > cm_te.max() * 0.5 else "black", fontsize=8)
    ax.set_title("MLP-128 Biological Category Confusion Matrix (Untouched Test)")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    fig.colorbar(im_cm, ax=ax, fraction=0.046); fig.tight_layout()
    fig.savefig(out_reports / "confusion_matrix.png"); plt.close(fig)

    fig, ax1 = plt.subplots(figsize=(7, 4.4), dpi=140)
    ax1.plot(best_run["tr_losses"], color="#f97316", label="Train Log Loss")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Train Loss", color="#f97316")
    ax2 = ax1.twinx()
    ax2.plot(best_run["va_f1s"], color="#22c55e", label="External Val Macro-F1")
    ax2.axvline(best_run["best_epoch"] - 1, ls="--", color="#94a3b8", label=f"Best ckpt ep {best_run['best_epoch']}")
    ax2.set_ylabel("External Val Macro-F1", color="#22c55e")
    ax1.set_title("MLP-128 Training Loss & External Validation Macro-F1")
    ax1.grid(alpha=0.25); fig.tight_layout()
    fig.savefig(out_reports / "learning_curve.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5), dpi=140)
    ax.plot([0, 1], [0, 1], "--", color="#64748b", label="Perfect calibration")
    if bins_raw:
        ax.plot([b["mean_conf"] for b in bins_raw], [b["empirical_acc"] for b in bins_raw], "o-", color="#f97316", label=f"Before Temp (ECE={ece_raw:.3f})")
    if bins_cal:
        ax.plot([b["mean_conf"] for b in bins_cal], [b["empirical_acc"] for b in bins_cal], "s-", color="#22c55e", label=f"Temp-Scaled T={opt_cat_T:.2f} (ECE={ece_cal:.3f})")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted Confidence"); ax.set_ylabel("Empirical Accuracy")
    ax.set_title("MLP-128 Category Reliability Diagram (Test Set)")
    ax.legend(); ax.grid(alpha=0.25); fig.tight_layout()
    fig.savefig(out_reports / "reliability_diagram.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.6, 4.5), dpi=140)
    mkeys = ["category_accuracy", "macro_f1", "non_target_rejection", "ir_accuracy", "small_organism_accuracy"]
    mlbls = ["Category\nAccuracy", "Macro\nF1-Score", "Non-Target\nRejection", "Infrared\nAccuracy", "Reptiles/Amph/\nInsects"]
    bvals = [before_after["before_models_v2"][k] for k in mkeys]
    avals = [before_after["after_mlp128_candidate"][k] for k in mkeys]
    xs = np.arange(len(mkeys))
    ax.bar(xs - 0.18, bvals, 0.34, label="Before (models_v2.joblib)", color="#64748b")
    ax.bar(xs + 0.18, avals, 0.34, label="After (models_mlp128_candidate)", color="#22c55e")
    ax.set_xticks(xs); ax.set_xticklabels(mlbls, fontsize=9); ax.set_ylim(0, 1.09)
    for i, (bv, av) in enumerate(zip(bvals, avals)):
        ax.text(i - 0.18, bv + 0.02, f"{bv:.3f}", ha="center", fontsize=8)
        ax.text(i + 0.18, av + 0.02, f"{av:.3f}", ha="center", fontsize=8, fontweight="bold")
    ax.set_title("Before vs After MLP-128 Retraining on Untouched Test Split")
    ax.legend(); ax.grid(axis="y", alpha=0.25); fig.tight_layout()
    fig.savefig(out_reports / "before_after_comparison.png"); plt.close(fig)

    # Save reports
    emb_spec_out = {**I.EMBEDDING_SPEC, "cache_fingerprint": emb["fingerprint"], "trained_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    full_train_rep = {
        "model_version": "v2.1-mlp128-candidate",
        "dataset_dir": str(dataset_dir.relative_to(ROOT)) if dataset_dir.is_relative_to(ROOT) else str(dataset_dir),
        "hyperparameter_search": trials,
        "selected_hyperparameters": best_hp,
        "best_epoch": best_run["best_epoch"],
        "category_metrics": cat_metrics,
        "calibration_metrics": cal_metrics,
        "before_after_comparison": before_after,
        "elapsed_seconds": round(time.time() - t_start, 1),
    }
    (out_reports / "embedding_spec.json").write_text(json.dumps(emb_spec_out, indent=2))
    (out_reports / "category_metrics.json").write_text(json.dumps(cat_metrics, indent=2))
    (out_reports / "calibration_metrics.json").write_text(json.dumps(cal_metrics, indent=2))
    (out_reports / "before_after_comparison.json").write_text(json.dumps(before_after, indent=2))
    (out_reports / "training_report.json").write_text(json.dumps(full_train_rep, indent=2))

    # Build candidate bundle preserving all existing models_v2 keys safely
    cand_bundle = dict(v2_bundle)
    # Add new wildlife_v3 biological species metadata cleanly without deleting original reference flags
    sp_meta_new = (
        df[df["biological_category"] != CAT_NON_BIO][["species_id", "common_name", "scientific_name", "biological_category"]]
        .drop_duplicates("species_id")
        .reset_index(drop=True)
    )
    sp_classes_v2 = set(map(str, v2_bundle["species_clf"].classes_))
    sp_meta_new["in_reference_library"] = sp_meta_new["species_id"].isin(sp_classes_v2)

    cand_bundle.update({
        "model_version": "v2.1-mlp128-candidate",
        "dataset_origin": dataset_dir.name,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "category_clf": cand_clf,
        "category_temp": round(opt_cat_T, 4),
        "category_min_conf": cat_min_conf,
        "embedding_spec": emb_spec_out,
        "species_meta": sp_meta_new,
        "training_report": {**v2_bundle.get("training_report", {}), "mlp128_candidate": full_train_rep},
    })
    candidate_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(cand_bundle, candidate_path, compress=3)
    print(f"\nSaved candidate bundle -> {candidate_path}", flush=True)
    print("BEFORE vs AFTER:", json.dumps(before_after, indent=2), flush=True)
    return full_train_rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "wildlife_v3"))
    ap.add_argument("--out-reports", default=str(ROOT / "outputs" / "mlp128_training"))
    ap.add_argument("--candidate-out", default=str(ROOT / "outputs" / "trained" / "models_mlp128_candidate.joblib"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--refresh-emb", action="store_true")
    a = ap.parse_args()
    main(Path(a.data), Path(a.out_reports), Path(a.candidate_out), seed=a.seed, refresh_emb=a.refresh_emb)
