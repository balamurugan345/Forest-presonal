#!/usr/bin/env python
"""Independent wildlife & open-set benchmark comparing legacy handcrafted baseline vs hierarchical BioCLIP."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forest_detective import VERDICT_KNOWN, VERDICT_NEW, VERDICT_NOISE, VERDICT_UNSURE  # noqa: E402
from forest_detective import image as I  # noqa: E402
from forest_detective.pipeline import Investigator  # noqa: E402
from forest_detective.taxonomy import CAT_NON_BIO  # noqa: E402


def run_benchmark(eval_dir: Path, out_dir: Path = ROOT / "outputs", data_dir: Path = ROOT / "data" / "demo") -> dict:
    manifest = json.loads((eval_dir / "manifest.json").read_text())
    inv = Investigator(out_dir, data_dir)
    species_cats = inv.hab.species_categories()

    legacy_rows, after_rows = [], []
    t_lat = []
    for item in manifest:
        p = ROOT / item["file"]
        img = I.load_image(p)
        q = I.quality(img)

        # ---- Legacy baseline (pre-fix handcrafted/flat recognizer on cached demo model) ----
        f_leg, _ = I.crop_features(img, backend="handcrafted" if getattr(inv.image_rec.scaler, "n_features_in_", 0) == 209 else "bioclip")
        p_leg = inv.image_rec.predict(f_leg[None])[0]
        # Pure legacy decide without category consistency or zero-shot
        p_leg = inv.image_rec.decide(p_leg, q["score"], species_categories=None)
        leg_cat = species_cats.get(p_leg.top, "Mammals") if p_leg.verdict != VERDICT_NOISE else CAT_NON_BIO
        legacy_rows.append({
            "slug": item["slug"],
            "true_species": item["species_id"],
            "true_category": item["category"],
            "pred_species": p_leg.top if p_leg.verdict != VERDICT_NOISE else "empty/noise",
            "pred_category": leg_cat,
            "verdict": p_leg.verdict,
            "confidence": round(float(p_leg.confidence), 3),
            "novelty": round(float(p_leg.novelty), 3),
            "cross_category_err": int(p_leg.verdict != VERDICT_NOISE and item["category"] != CAT_NON_BIO and leg_cat != item["category"]),
        })

        # ---- Improved hierarchical Investigator (live upload with no fabricated metadata) ----
        t0 = time.perf_counter()
        case = inv.investigate(p, site=None, when=None, metadata_source="not_provided")
        ms = (time.perf_counter() - t0) * 1000.0
        t_lat.append(ms)

        dets = case["detections"]
        d0 = dets[0]
        cands = [cd["species_id"] for cd in (d0.get("candidates") or [])[:3]]
        det_cats = [d.get("bio_category", "") for d in dets]
        det_tops = [d.get("top", "") for d in dets]
        after_rows.append({
            "slug": item["slug"],
            "true_species": item["species_id"],
            "true_category": item["category"],
            "n_dets": len(dets),
            "pred_category": d0.get("bio_category", ""),
            "cat_conf": round(float(d0.get("category_confidence", 0.0)), 3),
            "pred_species": d0.get("top", ""),
            "pred_name": d0.get("top_name", ""),
            "top3": cands,
            "all_det_species": det_tops,
            "all_det_cats": det_cats,
            "verdict": case["verdict"],
            "recognition_status": d0.get("recognition_status", ""),
            "source": d0.get("prediction_source", ""),
            "confidence": round(float(case["confidence"]), 3),
            "quality": round(float(d0.get("quality", 0.0)), 3),
            "novelty": round(float(d0.get("novelty", 0.0)), 3),
            "latency_ms": round(ms, 1),
            "cross_category_err": int(case["verdict"] != VERDICT_NOISE and item["category"] != CAT_NON_BIO and bool(d0.get("bio_category")) and d0.get("bio_category") != item["category"] and item["slug"] != "multiple_animals"),
        })

    df_leg = pd.DataFrame(legacy_rows)
    df_aft = pd.DataFrame(after_rows)

    def _summarize(df: pd.DataFrame, is_after: bool) -> dict:
        bio_rows = df[df["true_category"] != CAT_NON_BIO]
        single_bio = bio_rows[~bio_rows["slug"].isin(["multiple_animals"])]
        noise_rows = df[df["true_category"] == CAT_NON_BIO]
        # Exclude Demo's synthetic-only species in legacy; compare species match via zero-shot/reference top1 & top3
        cat_acc = float((single_bio["pred_category"] == single_bio["true_category"]).mean()) if len(single_bio) else 0.0
        cross_rate = float(single_bio["cross_category_err"].mean()) if len(single_bio) else 0.0
        noise_rej = float((noise_rows["verdict"] == VERDICT_NOISE).mean()) if len(noise_rows) else 0.0
        false_accept_noise = float((noise_rows["verdict"] == VERDICT_KNOWN).mean()) if len(noise_rows) else 0.0
        single_named = single_bio[single_bio["true_species"].isin([
            "nilgiri_flycatcher", "indian_peafowl", "nilgiri_tahr", "gaur", "sambar", "leopard", "malabar_trogon", "asian_elephant"
        ])]
        top1_acc = float((single_named["pred_species"] == single_named["true_species"]).mean()) if len(single_named) else 0.0
        if is_after:
            top3_acc = float(single_named.apply(lambda r: r["true_species"] in r["top3"], axis=1).mean())
        else:
            top3_acc = top1_acc
        # AUROC separating non-reference biological vs reference-style / clear empty
        y_unk = (bio_rows["verdict"] != VERDICT_NOISE).astype(int)
        unk_recall = float((bio_rows[bio_rows["slug"].isin(["unseen_bird", "unseen_mammal", "nilgiri_flycatcher"])]["verdict"] != VERDICT_KNOWN).mean())
        return {
            "biological_category_accuracy": round(cat_acc, 3),
            "cross_category_misclassification_rate": round(cross_rate, 3),
            "top1_species_match_rate": round(top1_acc, 3),
            "top3_species_match_rate": round(top3_acc, 3),
            "unknown_not_forced_known_recall": round(unk_recall, 3),
            "noise_rejection_rate": round(noise_rej, 3),
            "noise_false_acceptance_rate": round(false_accept_noise, 3),
            "mean_latency_ms": round(float(np.mean(t_lat)), 1) if is_after else None,
        }

    out = {
        "before_legacy": _summarize(df_leg, False),
        "after_hierarchical_bioclip": _summarize(df_aft, True),
        "before_cases": legacy_rows,
        "after_cases": after_rows,
    }
    return out


if __name__ == "__main__":
    res = run_benchmark(ROOT / "data" / "eval_wildlife")
    print(json.dumps(res, indent=1))
