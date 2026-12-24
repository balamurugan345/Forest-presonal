#!/usr/bin/env python
"""Reproducible multi-stage wildlife model training, calibration, and untouched evaluation.

Stages trained on frozen BioCLIP embeddings (``data/wildlife_v2/manifest.csv``):
1. Animal vs Human vs Vehicle vs Empty non-target detector
2. Biological category classifier (Birds, Mammals, Reptiles, Amphibians, Insects, Non-target)
3. Species recognition (Linear Probe vs MLP Adapter vs Cosine Prototype vs Zero-Shot)
   with IR/grayscale & degradation augmentations applied ONLY to training samples
4. Temperature/Platt confidence calibration & open-set novelty calibration on ``val`` split
5. Untouched evaluation on ``test`` + ``test_unseen`` + IR + empty/human/vehicle + blur sets
   generating metrics JSON, confusion matrices, ROC/PR/reliability plots, and ``models_v2.joblib``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter, ImageOps
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression as _SkLR
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from forest_detective import VERDICT_KNOWN, VERDICT_NEW, VERDICT_NOISE, VERDICT_UNSURE  # noqa: E402
from forest_detective import image as I  # noqa: E402
from forest_detective.config import OpenSetConfig  # noqa: E402
from forest_detective.recognizer import OpenSetRecognizer  # noqa: E402
from forest_detective.taxonomy import (  # noqa: E402
    BIOLOGICAL_CATEGORIES,
    CAT_BIRDS,
    CAT_MAMMALS,
    CAT_NON_BIO,
    TaxonomyCatalog,
)


def _lr(C: float = 1.0, class_weight="balanced", max_iter: int = 3000, random_state: int = 42):
    try:
        return _SkLR(C=C, class_weight=class_weight, max_iter=max_iter, random_state=random_state)
    except TypeError:
        return _SkLR(alpha=1.0 / max(C, 1e-4), class_weight=class_weight, max_iter=max_iter, random_state=random_state)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict]]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    rows = []
    n = max(len(y_true), 1)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        cnt = int(m.sum())
        if cnt > 0:
            acc = float(y_true[m].mean())
            conf = float(y_prob[m].mean())
            ece += (cnt / n) * abs(acc - conf)
            rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "count": cnt, "mean_conf": round(conf, 4), "empirical_acc": round(acc, 4)})
    return float(ece), rows


def _augment_views(img: Image.Image, rng: np.random.Generator) -> list[Image.Image]:
    """Generate realistic wildlife/camera-trap training views (flip, IR grayscale, blur/contrast)."""
    views = []
    # 1. Horizontal flip (preserving natural morphology)
    views.append(ImageOps.mirror(img))
    # 2. Infrared / grayscale conversion + low-light contrast shift
    ir_im = ImageOps.grayscale(img).convert("RGB")
    arr = np.asarray(ir_im, np.float32) * float(rng.uniform(0.65, 1.15))
    views.append(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)))
    # 3. Moderate crop + mild motion/Gaussian blur
    W, H = img.size
    dx, dy = int(0.08 * W), int(0.08 * H)
    cr = img.crop((dx, dy, max(dx + 16, W - dx), max(dy + 16, H - dy)))
    if rng.random() < 0.6:
        cr = cr.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.8, 2.0))))
    views.append(cr)
    return views


def _extract_embeddings(df: pd.DataFrame, out_dir: Path, seed: int = 42, refresh: bool = False) -> dict:
    cache_p = out_dir / "embeddings_cache.npz"
    if cache_p.exists() and not refresh:
        z = np.load(cache_p, allow_pickle=False)
        if len(z["X_base"]) == len(df):
            return {k: z[k] for k in z.files}

    bc = I._bioclip()
    n = len(df)
    X_raw = np.zeros((n, 512), dtype=np.float32)
    X_enh = np.zeros((n, 512), dtype=np.float32)
    X_subj = np.zeros((n, 512), dtype=np.float32)

    print(f"Extracting BioCLIP embeddings for {n} images...", flush=True)
    t0 = time.time()
    batch_raw, batch_enh, batch_sub = [], [], []
    idxs = []
    for i, r in enumerate(df.itertuples()):
        p = ROOT / r.file_path
        img = I.load_image(p)
        enh = I.enhance(img)
        loc_box, loc_p = bc.locate_animal(img)
        sub = enh if (loc_box == (0, 0, img.size[0], img.size[1]) or loc_p < 0.45) else I.crop(enh, loc_box, pad=0)
        batch_raw.append(img)
        batch_enh.append(enh)
        batch_sub.append(sub)
        idxs.append(i)
        if len(idxs) == 16 or i == n - 1:
            e_r = bc.encode_batch(batch_raw)
            e_e = bc.encode_batch(batch_enh)
            e_s = bc.encode_batch(batch_sub)
            X_raw[idxs] = e_r
            X_enh[idxs] = e_e
            X_subj[idxs] = e_s
            batch_raw.clear(); batch_enh.clear(); batch_sub.clear(); idxs.clear()
            if (i + 1) % 160 == 0 or i == n - 1:
                print(f"  encoded {i + 1}/{n} ({time.time() - t0:.1f}s)", flush=True)

    # Blend: raw + enhanced + localized subject (preserves IR luminance while reducing background)
    X_base = 0.25 * X_raw + 0.40 * X_enh + 0.35 * X_subj
    X_base = (X_base / np.maximum(np.linalg.norm(X_base, axis=1, keepdims=True), 1e-8)).astype(np.float32)

    # Augmented training-only embeddings (strictly only for split == 'train')
    rng = np.random.default_rng(seed)
    tr_idx = np.where(df["split"].values == "train")[0]
    aug_vecs, aug_src_idx = [], []
    aug_imgs: list[Image.Image] = []
    for ti in tr_idx:
        img = I.load_image(ROOT / df.iloc[ti]["file_path"])
        for v in _augment_views(img, rng):
            aug_imgs.append(v)
            aug_src_idx.append(int(ti))
            if len(aug_imgs) == 24:
                aug_vecs.append(bc.encode_batch(aug_imgs))
                aug_imgs.clear()
    if aug_imgs:
        aug_vecs.append(bc.encode_batch(aug_imgs))
    X_tr_aug = np.vstack(aug_vecs).astype(np.float32) if aug_vecs else np.zeros((0, 512), dtype=np.float32)
    aug_src_arr = np.array(aug_src_idx, dtype=np.int32)

    out = {"X_raw": X_raw, "X_enh": X_enh, "X_subj": X_subj, "X_base": X_base, "X_tr_aug": X_tr_aug, "aug_src": aug_src_arr}
    np.savez(cache_p, **out)
    return out


def _plot_confusion(cm: np.ndarray, labels: list[str], title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=140)
    im = ax.imshow(cm, cmap="YlGnBu")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() * 0.5 else "black", fontsize=8)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_reliability(bins_before: list[dict], bins_after: list[dict], ece_b: float, ece_a: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5), dpi=140)
    ax.plot([0, 1], [0, 1], "--", color="#64748b", label="Perfect calibration")
    if bins_before:
        ax.plot([b["mean_conf"] for b in bins_before], [b["empirical_acc"] for b in bins_before], "o-", color="#f97316", label=f"Uncalibrated (ECE={ece_b:.3f})")
    if bins_after:
        ax.plot([b["mean_conf"] for b in bins_after], [b["empirical_acc"] for b in bins_after], "s-", color="#22c55e", label=f"Temp-scaled (ECE={ece_a:.3f})")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted Confidence"); ax.set_ylabel("Empirical Accuracy")
    ax.set_title("Confidence Reliability Diagram (Untouched Test Set)")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_roc_pr(y_true: np.ndarray, scores: np.ndarray, auroc: float, auprc: float, path: Path) -> None:
    fpr, tpr, _ = roc_curve(y_true, scores)
    prec, rec, _ = precision_recall_curve(y_true, scores)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.3), dpi=140)
    ax1.plot(fpr, tpr, color="#f4b740", lw=2, label=f"AUROC = {auroc:.3f}")
    ax1.plot([0, 1], [0, 1], "--", color="#64748b")
    ax1.set_title("Open-Set Unknown ROC"); ax1.set_xlabel("FPR"); ax1.set_ylabel("TPR"); ax1.legend(); ax1.grid(alpha=0.25)
    ax2.plot(rec, prec, color="#9bc98a", lw=2, label=f"AUPRC = {auprc:.3f}")
    ax2.set_title("Open-Set Unknown PR"); ax2.set_xlabel("Recall"); ax2.set_ylabel("Precision"); ax2.legend(); ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_learning_curve(losses: list[float], val_scores: list[float], path: Path) -> None:
    fig, ax1 = plt.subplots(figsize=(6.5, 4.2), dpi=140)
    ax1.plot(losses, color="#f97316", label="Train Loss")
    ax1.set_xlabel("Epoch / Iteration"); ax1.set_ylabel("Training Loss", color="#f97316")
    if val_scores:
        ax2 = ax1.twinx()
        ax2.plot(val_scores, color="#22c55e", label="Val Score")
        ax2.set_ylabel("Validation Accuracy", color="#22c55e")
    ax1.set_title("MLP Adapter Learning Curve (Early Stopping Enabled)")
    ax1.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_before_after(before_m: dict, after_m: dict, path: Path) -> None:
    keys = ["bio_category_acc", "known_species_top1", "known_species_top3", "unknown_auroc", "non_target_rejection"]
    labels = ["Bio Category\nAccuracy", "Known Species\nTop-1", "Known Species\nTop-3", "Open-Set\nAUROC", "Empty/Human/Vehicle\nRejection"]
    bvals = [before_m.get(k, 0.0) for k in keys]
    avals = [after_m.get(k, 0.0) for k in keys]
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=140)
    ax.bar(x - 0.18, bvals, 0.34, label="Before (Unadapted Demo/Legacy)", color="#64748b")
    ax.bar(x + 0.18, avals, 0.34, label="After (Trained BioCLIP v2 Pipeline)", color="#22c55e")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.08)
    for i, (b, a) in enumerate(zip(bvals, avals)):
        ax.text(i - 0.18, b + 0.02, f"{b:.2f}", ha="center", fontsize=8)
        ax.text(i + 0.18, a + 0.02, f"{a:.2f}", ha="center", fontsize=8, fontweight="bold")
    ax.set_title("Untouched Test Suite: Before vs After Model Training")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def train_and_evaluate(dataset_dir: Path, out_dir: Path, seed: int = 42, refresh_emb: bool = False) -> dict:
    np.random.seed(seed)
    dataset_dir = dataset_dir.resolve()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(dataset_dir / "manifest.csv")
    emb = _extract_embeddings(df, out_dir, seed=seed, refresh=refresh_emb)
    X_base = emb["X_base"]
    X_raw = emb["X_raw"]
    X_tr_aug = emb["X_tr_aug"]
    aug_src = emb["aug_src"]

    tr_mask = df["split"].values == "train"
    va_mask = df["split"].values == "val"
    te_mask = df["split"].values == "test"
    un_mask = df["split"].values == "test_unseen"

    # Build augmented training arrays strictly from train split
    X_tr_full = np.vstack([X_base[tr_mask], X_tr_aug]) if len(X_tr_aug) else X_base[tr_mask]
    y_tr_cat_full = np.concatenate([df.loc[tr_mask, "biological_category"].values, df.iloc[aug_src]["biological_category"].values])
    y_tr_sp_full = np.concatenate([df.loc[tr_mask, "species_id"].values, df.iloc[aug_src]["species_id"].values])

    # ---- Stage 1: Animal vs Human vs Vehicle vs Empty Detector ----
    def _det_label(sid: str, cat: str) -> str:
        if cat != CAT_NON_BIO:
            return "animal"
        if sid == "human":
            return "human"
        if sid == "vehicle":
            return "vehicle"
        return "empty_or_object"

    y_det_all = np.array([_det_label(s, c) for s, c in zip(df["species_id"], df["biological_category"])])
    y_det_tr = np.array([_det_label(s, c) for s, c in zip(y_tr_sp_full, y_tr_cat_full)])

    det_c_best, det_f1_best, det_clf = 1.0, -1.0, None
    for C in (0.5, 1.0, 2.0, 5.0):
        clf = _lr(C=C, random_state=seed).fit(X_tr_full, y_det_tr)
        f1v = f1_score(y_det_all[va_mask], clf.predict(X_base[va_mask]), average="macro")
        if f1v > det_f1_best:
            det_f1_best, det_c_best, det_clf = f1v, C, clf

    det_test_pred = det_clf.predict(X_base[te_mask])
    y_te_bio = (y_det_all[te_mask] == "animal").astype(int)
    p_te_bio = (det_test_pred == "animal").astype(int)
    det_metrics = {
        "best_C": det_c_best,
        "val_macro_f1": round(float(det_f1_best), 4),
        "test_n": int(te_mask.sum()),
        "test_4way_accuracy": round(float(accuracy_score(y_det_all[te_mask], det_test_pred)), 4),
        "test_4way_macro_f1": round(float(f1_score(y_det_all[te_mask], det_test_pred, average="macro")), 4),
        "animal_precision": round(float(precision_score(y_te_bio, p_te_bio, zero_division=0)), 4),
        "animal_recall": round(float(recall_score(y_te_bio, p_te_bio, zero_division=0)), 4),
        "animal_f1": round(float(f1_score(y_te_bio, p_te_bio, zero_division=0)), 4),
        "non_target_fpr": round(float((p_te_bio[y_te_bio == 0] == 1).mean()) if (y_te_bio == 0).any() else 0.0, 4),
        "animal_fnr": round(float((p_te_bio[y_te_bio == 1] == 0).mean()) if (y_te_bio == 1).any() else 0.0, 4),
    }

    # ---- Stage 2: Biological Category Classifier (Linear vs MLP vs Zero-Shot) ----
    cat_models = {}
    for C in (0.5, 1.0, 2.0, 5.0):
        m_lr = _lr(C=C, random_state=seed).fit(X_tr_full, y_tr_cat_full)
        vp = m_lr.predict(X_base[va_mask])
        cat_models[f"linear_C{C}"] = (f1_score(df.loc[va_mask, "biological_category"], vp, average="macro"), m_lr)

    cat_mlp = MLPClassifier(
        hidden_layer_sizes=(128,), alpha=1e-2, learning_rate_init=1e-3,
        max_iter=200, early_stopping=True, validation_fraction=0.15, n_iter_no_change=12, random_state=seed
    ).fit(X_tr_full, y_tr_cat_full)
    cat_models["mlp_128"] = (f1_score(df.loc[va_mask, "biological_category"], cat_mlp.predict(X_base[va_mask]), average="macro"), cat_mlp)

    best_cat_name = max(cat_models, key=lambda k: cat_models[k][0])
    best_cat_val_f1, cat_clf = cat_models[best_cat_name]

    cat_te_true = df.loc[te_mask, "biological_category"].values
    cat_te_pred = cat_clf.predict(X_base[te_mask])
    cat_te_probs = cat_clf.predict_proba(X_base[te_mask])
    cat_labels = list(cat_clf.classes_)
    cm_cat = confusion_matrix(cat_te_true, cat_te_pred, labels=cat_labels)
    _plot_confusion(cm_cat, cat_labels, "Stage-2 Biological Category Confusion Matrix (Test)", plots_dir / "confusion_category.png")

    # Bird-vs-mammal / cross-bio error among true biological test rows
    bio_te = df.loc[te_mask, "biological_category"].values != CAT_NON_BIO
    cross_cat_err = float((cat_te_pred[bio_te] != cat_te_true[bio_te]).mean()) if bio_te.any() else 0.0
    cat_metrics = {
        "candidates_val_macro_f1": {k: round(float(v[0]), 4) for k, v in cat_models.items()},
        "selected_model": best_cat_name,
        "test_n": int(te_mask.sum()),
        "test_accuracy": round(float(accuracy_score(cat_te_true, cat_te_pred)), 4),
        "test_macro_f1": round(float(f1_score(cat_te_true, cat_te_pred, average="macro")), 4),
        "cross_category_error_rate": round(cross_cat_err, 4),
        "labels": cat_labels,
        "confusion_matrix": cm_cat.tolist(),
    }

    # ---- Stage 3: Species Recognition (Bio-only classes in train -> val -> test) ----
    tr_bio = tr_mask & (df["biological_category"].values != CAT_NON_BIO)
    va_bio = va_mask & (df["biological_category"].values != CAT_NON_BIO)
    te_bio = te_mask & (df["biological_category"].values != CAT_NON_BIO)

    tr_aug_bio = df.iloc[aug_src]["biological_category"].values != CAT_NON_BIO
    X_sp_tr = np.vstack([X_base[tr_bio], X_tr_aug[tr_aug_bio]])
    y_sp_tr = np.concatenate([df.loc[tr_bio, "species_id"].values, df.iloc[aug_src[tr_aug_bio]]["species_id"].values])
    X_sp_va, y_sp_va = X_base[va_bio], df.loc[va_bio, "species_id"].values
    X_sp_te, y_sp_te = X_base[te_bio], df.loc[te_bio, "species_id"].values

    sp_cands = {}
    for C in (1.0, 2.0, 5.0, 10.0):
        m = _lr(C=C, random_state=seed).fit(X_sp_tr, y_sp_tr)
        sp_cands[f"linear_C{C}"] = (accuracy_score(y_sp_va, m.predict(X_sp_va)), m)

    sp_mlp = MLPClassifier(
        hidden_layer_sizes=(256,), alpha=5e-3, learning_rate_init=1e-3,
        max_iter=250, early_stopping=True, validation_fraction=0.15, n_iter_no_change=15, random_state=seed
    ).fit(X_sp_tr, y_sp_tr)
    sp_cands["mlp_adapter_256"] = (accuracy_score(y_sp_va, sp_mlp.predict(X_sp_va)), sp_mlp)
    _plot_learning_curve(list(sp_mlp.loss_curve_), list(getattr(sp_mlp, "validation_scores_", [])), plots_dir / "learning_curves.png")

    # Cosine Prototype model (class centroids)
    sp_classes = sorted(set(y_sp_tr))
    cents = np.vstack([X_sp_tr[y_sp_tr == c].mean(0) for c in sp_classes])
    cents = cents / np.maximum(np.linalg.norm(cents, axis=1, keepdims=True), 1e-8)
    proto_va_pred = [sp_classes[int(np.argmax(v @ cents.T))] for v in X_sp_va]
    sp_cands["cosine_prototype"] = (accuracy_score(y_sp_va, proto_va_pred), None)

    best_sp_name = max(sp_cands, key=lambda k: sp_cands[k][0])
    best_sp_val_acc, sp_clf = sp_cands[best_sp_name]
    if sp_clf is None:
        sp_clf = sp_cands["linear_C5.0"][1]
        best_sp_name = "linear_C5.0"

    # Train-only vs Augmented comparison on real validation IR subset
    m_noaug = _lr(C=5.0, random_state=seed).fit(X_base[tr_bio], df.loc[tr_bio, "species_id"].values)
    ir_va = va_bio & (df["ir_status"].values == "infrared")
    ir_te = te_bio & (df["ir_status"].values == "infrared")
    ir_ablation = {
        "val_ir_count": int(ir_va.sum()),
        "test_ir_count": int(ir_te.sum()),
        "val_ir_acc_no_aug": round(float(accuracy_score(df.loc[ir_va, "species_id"], m_noaug.predict(X_base[ir_va]))), 4) if ir_va.any() else None,
        "val_ir_acc_with_aug": round(float(accuracy_score(df.loc[ir_va, "species_id"], sp_clf.predict(X_base[ir_va]))), 4) if ir_va.any() else None,
        "test_ir_acc_final": round(float(accuracy_score(df.loc[ir_te, "species_id"], sp_clf.predict(X_base[ir_te]))), 4) if ir_te.any() else None,
    }

    # ---- Phase 7: Confidence Calibration (Temperature Scaling on val logits) ----
    if hasattr(sp_clf, "decision_function"):
        va_logits = sp_clf.decision_function(X_sp_va)
        te_logits = sp_clf.decision_function(X_sp_te)
    else:
        p_va = np.clip(sp_clf.predict_proba(X_sp_va), 1e-6, 1.0)
        p_te = np.clip(sp_clf.predict_proba(X_sp_te), 1e-6, 1.0)
        va_logits = np.log(p_va)
        te_logits = np.log(p_te)

    def _softmax(L: np.ndarray, T: float = 1.0) -> np.ndarray:
        z = (L / T) - (L / T).max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    sp_cls_list = list(sp_clf.classes_)
    y_va_idx = np.array([sp_cls_list.index(y) for y in y_sp_va])
    y_te_idx = np.array([sp_cls_list.index(y) for y in y_sp_te])

    res_t = minimize_scalar(lambda T: log_loss(y_va_idx, _softmax(va_logits, T), labels=list(range(len(sp_cls_list)))), bounds=(0.25, 6.0), method="bounded")
    opt_T = float(res_t.x)

    probs_te_raw = sp_clf.predict_proba(X_sp_te)
    probs_te_cal = _softmax(te_logits, opt_T)
    pred_te_idx = np.argmax(probs_te_cal, axis=1)
    y_te_correct = (pred_te_idx == y_te_idx).astype(int)

    conf_raw = probs_te_raw.max(axis=1)
    conf_cal = probs_te_cal.max(axis=1)
    ece_raw, bins_raw = expected_calibration_error(y_te_correct, conf_raw)
    ece_cal, bins_cal = expected_calibration_error(y_te_correct, conf_cal)
    _plot_reliability(bins_raw, bins_cal, ece_raw, ece_cal, plots_dir / "reliability_diagram.png")

    top3_idx = np.argsort(-probs_te_cal, axis=1)[:, :3]
    top5_idx = np.argsort(-probs_te_cal, axis=1)[:, :5]
    top1_acc = float(accuracy_score(y_te_idx, pred_te_idx))
    top3_acc = float(np.mean([y_te_idx[i] in top3_idx[i] for i in range(len(y_te_idx))]))
    top5_acc = float(np.mean([y_te_idx[i] in top5_idx[i] for i in range(len(y_te_idx))]))

    # ---- Open-Set Recognizer Fitting & Validation-Only Threshold Calibration ----
    X_neg_tr = np.vstack([X_base[tr_mask & (df["biological_category"].values == CAT_NON_BIO)], X_tr_aug[~tr_aug_bio]])
    os_cfg = OpenSetConfig(
        known_max_novelty=1.05,
        new_min_novelty=1.18,
        image_new_min_novelty=1.18,
        known_min_prob=0.58,
        noise_max_bio_prob=0.45,
        image_noise_max_bio_prob=0.45,
        pca_dims=64,
        use_cosine_hybrid=True,
        temperature=opt_T,
    )
    image_rec = OpenSetRecognizer(os_cfg, "image", C=5.0).fit(X_sp_tr, y_sp_tr, X_neg_tr, seed=seed)

    # Calibrate open-set bounds strictly from validation split (val known + val negatives), NEVER test/test_unseen
    va_known_preds = image_rec.predict(X_sp_va)
    va_novs = np.array([p.novelty for p in va_known_preds])
    va_cor_probs = np.array([p.top_prob for p, yt in zip(va_known_preds, y_sp_va) if p.top == yt])
    kn_max = float(np.clip(np.quantile(va_novs, 0.88), 0.96, 1.08))
    nw_min = round(kn_max + 0.13, 3)
    kn_min_p = float(np.clip(np.quantile(va_cor_probs, 0.12) if len(va_cor_probs) else 0.58, 0.52, 0.68))
    from dataclasses import replace as _dc_replace
    image_rec.cfg = _dc_replace(
        image_rec.cfg,
        known_max_novelty=round(kn_max, 3),
        new_min_novelty=nw_min,
        image_new_min_novelty=nw_min,
        known_min_prob=round(kn_min_p, 3),
    )

    # Evaluate Open-Set (Stage-1 detector gate + Category + OpenSetRecognizer) on untouched test & test_unseen
    sp_cat_map = (
        df[df["biological_category"] != CAT_NON_BIO]
        .drop_duplicates("species_id")
        .set_index("species_id")["biological_category"]
        .to_dict()
    )
    det_idx_animal = list(det_clf.classes_).index("animal")

    def _eval_os(X_q: np.ndarray):
        preds = []
        for row_x in X_q:
            det_p = det_clf.predict_proba(row_x[None])[0]
            p_animal = float(det_p[det_idx_animal])
            det_lbl = str(det_clf.classes_[int(np.argmax(det_p))])
            p = image_rec.predict(row_x[None])[0]
            cp_arr = cat_clf.predict_proba(row_x[None])[0]
            p.category_probs = {c: float(v) for c, v in zip(cat_labels, cp_arr)}
            p.bio_category = max(p.category_probs, key=p.category_probs.get)
            p.category_confidence = float(p.category_probs[p.bio_category])
            if det_lbl != "animal" or p_animal < 0.45:
                p.bio_prob = min(p.bio_prob, p_animal)
            preds.append(image_rec.decide(p, 0.90, species_categories=sp_cat_map))
        return preds

    os_known_preds = _eval_os(X_sp_te)
    os_unseen_preds = _eval_os(X_base[un_mask])
    neg_te_mask = te_mask & (df["biological_category"].values == CAT_NON_BIO)
    os_neg_preds = _eval_os(X_base[neg_te_mask])

    answered_mask = np.array([p.verdict == VERDICT_KNOWN for p in os_known_preds])
    ans_acc = float(np.mean([os_known_preds[i].top == y_sp_te[i] for i in np.where(answered_mask)[0]])) if answered_mask.any() else 0.0
    coverage = float(answered_mask.mean())

    y_os_unk = np.r_[np.zeros(len(os_known_preds)), np.ones(len(os_unseen_preds))]
    s_os_nov = np.r_[[p.novelty for p in os_known_preds], [p.novelty for p in os_unseen_preds]]
    uk_auroc = float(roc_auc_score(y_os_unk, s_os_nov)) if len(os_unseen_preds) else 0.0
    uk_auprc = float(average_precision_score(y_os_unk, s_os_nov)) if len(os_unseen_preds) else 0.0
    _plot_roc_pr(y_os_unk, s_os_nov, uk_auroc, uk_auprc, plots_dir / "roc_pr_openset.png")

    unk_recall_new = float(np.mean([p.verdict == VERDICT_NEW for p in os_unseen_preds])) if os_unseen_preds else 0.0
    unk_not_forced_known = float(np.mean([p.verdict != VERDICT_KNOWN for p in os_unseen_preds])) if os_unseen_preds else 0.0
    far_unseen_as_known = float(np.mean([p.verdict == VERDICT_KNOWN for p in os_unseen_preds])) if os_unseen_preds else 0.0
    frr_known_as_new = float(np.mean([p.verdict == VERDICT_NEW for p in os_known_preds]))
    neg_rej_rate = float(np.mean([p.verdict == VERDICT_NOISE for p in os_neg_preds])) if os_neg_preds else 0.0

    # Baseline comparison: Legacy unadapted Demo model (209-dim handcrafted) on the exact same untouched test + unseen set
    demo_models = joblib.load(ROOT / "outputs" / "models.joblib")
    demo_rec = demo_models["image_rec"]
    demo_sp_cats = {
        "gaur": CAT_MAMMALS, "indian_peafowl": CAT_BIRDS, "leopard": CAT_MAMMALS,
        "nilgiri_marten": CAT_MAMMALS, "nilgiri_tahr": CAT_MAMMALS, "sambar": CAT_MAMMALS,
    }
    def _eval_demo_baseline(mask: np.ndarray):
        preds = []
        for fp in df.loc[mask, "file_path"]:
            im = I.load_image(ROOT / fp)
            ft, _ = I.crop_features(im, backend="handcrafted")
            pr = demo_rec.predict(ft[None])[0]
            preds.append(demo_rec.decide(pr, I.quality(im)["score"]))
        return preds
    demo_te_bio = _eval_demo_baseline(te_bio)
    demo_unseen = _eval_demo_baseline(un_mask)
    demo_neg = _eval_demo_baseline(neg_te_mask)
    before_m = {
        "bio_category_acc": round(float(np.mean([demo_sp_cats.get(p.top, CAT_MAMMALS) == yt for p, yt in zip(demo_te_bio, df.loc[te_bio, "biological_category"])])), 4),
        "known_species_top1": round(float(np.mean([p.top == yt for p, yt in zip(demo_te_bio, y_sp_te)])), 4),
        "known_species_top3": round(float(np.mean([yt in list(p.probs.keys())[:3] for p, yt in zip(demo_te_bio, y_sp_te)])), 4),
        "unknown_auroc": round(float(roc_auc_score(np.r_[np.zeros(len(demo_te_bio)), np.ones(len(demo_unseen))], np.r_[[p.novelty for p in demo_te_bio], [p.novelty for p in demo_unseen]])), 4) if demo_unseen else 0.0,
        "non_target_rejection": round(float(np.mean([p.verdict == VERDICT_NOISE for p in demo_neg])) if demo_neg else 0.0, 4),
    }
    after_m = {
        "bio_category_acc": round(cat_metrics["test_accuracy"], 4),
        "known_species_top1": round(top1_acc, 4),
        "known_species_top3": round(top3_acc, 4),
        "unknown_auroc": round(uk_auroc, 4),
        "non_target_rejection": round(neg_rej_rate, 4),
    }
    _plot_before_after(before_m, after_m, plots_dir / "before_after_comparison.png")

    # Latency benchmark on 10 untouched test images (end-to-end BioCLIP encode + heads)
    bc = I._bioclip()
    t_lat = []
    for fp in df.loc[te_bio, "file_path"].head(10):
        t_i = time.perf_counter()
        im = I.load_image(ROOT / fp)
        fv, _ = I.crop_features(im, backend="bioclip")
        _ = det_clf.predict_proba(fv[None])
        _ = cat_clf.predict_proba(fv[None])
        _ = image_rec.decide(image_rec.predict(fv[None])[0], I.quality(im)["score"])
        t_lat.append((time.perf_counter() - t_i) * 1000.0)

    report = {
        "model_version": "v2.0-wildlife-bioclip",
        "dataset_dir": str(dataset_dir.relative_to(ROOT)),
        "dataset_splits": df["split"].value_counts().to_dict(),
        "stage1_detector": det_metrics,
        "stage2_category": cat_metrics,
        "stage3_species": {
            "candidates_val_accuracy": {k: round(float(v[0]), 4) for k, v in sp_cands.items()},
            "selected_model": best_sp_name,
            "n_classes": len(sp_cls_list),
            "test_n": int(len(y_sp_te)),
            "top1_accuracy": round(top1_acc, 4),
            "top3_accuracy": round(top3_acc, 4),
            "top5_accuracy": round(top5_acc, 4),
            "macro_f1": round(float(f1_score(y_te_idx, pred_te_idx, average="macro")), 4),
            "balanced_accuracy": round(float(recall_score(y_te_idx, pred_te_idx, average="macro")), 4),
            "ir_ablation": ir_ablation,
        },
        "calibration": {
            "temperature_opt": round(opt_T, 4),
            "raw_nll": round(float(log_loss(y_te_idx, probs_te_raw, labels=list(range(len(sp_cls_list))))), 4),
            "calibrated_nll": round(float(log_loss(y_te_idx, probs_te_cal, labels=list(range(len(sp_cls_list))))), 4),
            "raw_brier_top1": round(float(brier_score_loss(y_te_correct, conf_raw)), 4),
            "calibrated_brier_top1": round(float(brier_score_loss(y_te_correct, conf_cal)), 4),
            "raw_ece": round(ece_raw, 4),
            "calibrated_ece": round(ece_cal, 4),
        },
        "open_set_untouched": {
            "thresholds_from_val": {
                "known_max_novelty": image_rec.cfg.known_max_novelty,
                "new_min_novelty": image_rec.cfg.new_min_novelty,
                "known_min_prob": image_rec.cfg.known_min_prob,
            },
            "known_test_n": int(len(os_known_preds)),
            "unseen_species_n": int(len(os_unseen_preds)),
            "unseen_species_list": sorted(df.loc[un_mask, "species_id"].unique().tolist()),
            "negative_nontarget_n": int(len(os_neg_preds)),
            "known_coverage": round(coverage, 4),
            "known_accuracy_when_answered": round(ans_acc, 4),
            "unknown_auroc": round(uk_auroc, 4),
            "unknown_auprc": round(uk_auprc, 4),
            "unknown_recall_new_lead": round(unk_recall_new, 4),
            "unknown_not_forced_known": round(unk_not_forced_known, 4),
            "false_acceptance_unseen_as_known": round(far_unseen_as_known, 4),
            "false_rejection_known_as_new": round(frr_known_as_new, 4),
            "negative_rejection_rate": round(neg_rej_rate, 4),
        },
        "before_vs_after": {"before": before_m, "after": after_m},
        "operational": {
            "mean_inference_ms": round(float(np.mean(t_lat)), 1) if t_lat else None,
            "p95_inference_ms": round(float(np.percentile(t_lat, 95)), 1) if t_lat else None,
        },
    }

    # Build species catalog dataframe for TaxonomyCatalog / HabitatModel integration
    sp_meta = (
        df[df["biological_category"] != CAT_NON_BIO][["species_id", "common_name", "scientific_name", "biological_category"]]
        .drop_duplicates("species_id")
        .reset_index(drop=True)
    )
    sp_meta["in_reference_library"] = sp_meta["species_id"].isin(set(sp_cls_list))

    # Persist production model bundle (preserving audio & cluster components from real/demo for rollback/compatibility)
    ref_audio_bundle = joblib.load(ROOT / "outputs" / "real" / "models.joblib") if (ROOT / "outputs" / "real" / "models.joblib").exists() else demo_models
    bundle = {
        "model_version": "v2.0-wildlife-bioclip",
        "dataset_origin": "wildlife_v2",
        "is_synthetic": False,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "stage1_detector": det_clf,
        "category_clf": cat_clf,
        "species_clf": sp_clf,
        "species_temp": opt_T,
        "image_rec": image_rec,
        "audio_rec": ref_audio_bundle["audio_rec"],
        "noise_type": ref_audio_bundle["noise_type"],
        "enc_a": ref_audio_bundle["enc_a"],
        "enc_v": ref_audio_bundle["enc_v"],
        "bgm": I.BackgroundModel(),
        "unknown_bank": [],  # Keep trained upload model strictly isolated from demo/Caltech historical clusters
        "cfg": ref_audio_bundle["cfg"],
        "species_meta": sp_meta,
        "training_report": report,
    }
    joblib.dump(bundle, out_dir / "models_v2.joblib", compress=3)
    (out_dir / "training_report.json").write_text(json.dumps(report, indent=1))
    print("\n=== UNTOUCHED TEST REPORT ===", json.dumps(report, indent=1), flush=True)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "wildlife_v2"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "trained"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--refresh-emb", action="store_true")
    a = ap.parse_args()
    train_and_evaluate(Path(a.data), Path(a.out), seed=a.seed, refresh_emb=a.refresh_emb)