"""Scoring against held-out ground truth, following the hackathon's evaluation criteria.

Hidden-species protocol: some species are deliberately absent from the reference
library. A good system must flag them as new leads (not force a known label),
reject noise, and still name the known species correctly.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, roc_auc_score

from . import VERDICT_KNOWN, VERDICT_NEW, VERDICT_NOISE, VERDICT_UNSURE


def _file_view(det: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for f, g in det.groupby("file"):
        bio = g[g.verdict != VERDICT_NOISE]
        known = g[g.verdict == VERDICT_KNOWN]
        best = known.sort_values("confidence", ascending=False).top.iloc[0] if len(known) else None
        if (g.verdict == VERDICT_NEW).any():
            v = VERDICT_NEW
        elif len(known):
            v = VERDICT_KNOWN
        elif (g.verdict == VERDICT_UNSURE).any():
            v = VERDICT_UNSURE
        else:
            v = VERDICT_NOISE
        cl = bio.cluster_id.dropna() if "cluster_id" in bio else pd.Series(dtype=object)
        rows.append({"file": f, "modality": g.modality.iloc[0], "pred_verdict": v, "pred_best": best,
                     "pred_known": set(known.top), "max_novelty": float(bio.novelty.max()) if len(bio) else 0.0,
                     "cluster": cl.mode().iloc[0] if len(cl) else None})
    return pd.DataFrame(rows)


def evaluate(det: pd.DataFrame, cases: list[dict], gt: pd.DataFrame, obs: pd.DataFrame) -> dict:
    fv = _file_view(det).merge(gt, on="file", how="inner")
    fv["true_set"] = fv.true_labels.fillna("").map(lambda s: set(x for x in s.split(";") if x))
    fv["is_known"] = fv.category.str.startswith("known")
    fv["is_unknown"] = fv.category == "unknown"
    fv["is_noise"] = fv.category.isin(["noise", "empty"])
    res = {}
    for mod in ["audio", "image"]:
        f = fv[fv.modality == mod]
        if not len(f):
            continue
        k, u, n = f[f.is_known], f[f.is_unknown], f[f.is_noise]
        single = k[k.true_set.map(len).eq(1) | (k.category == "known_multi")]
        answered = single[single.pred_verdict == VERDICT_KNOWN]
        correct = answered.apply(lambda r: r.pred_best in r.true_set, axis=1) if len(answered) else pd.Series(dtype=bool)
        m = {
            "known_files": int(len(k)),
            "known_top1_accuracy_all": round(float(single.apply(lambda r: r.pred_best in r.true_set, axis=1).mean()), 3) if len(single) else None,
            "known_coverage": round(float(len(answered) / max(1, len(single))), 3),
            "known_accuracy_when_answered": round(float(correct.mean()), 3) if len(correct) else None,
            "unknown_files": int(len(u)),
            "unknown_flagged_as_new_lead": round(float((u.pred_verdict == VERDICT_NEW).mean()), 3) if len(u) else None,
            "unknown_not_forced_known": round(float((u.pred_verdict != VERDICT_KNOWN).mean()), 3) if len(u) else None,
            "false_new_lead_rate_on_known": round(float((k.pred_verdict == VERDICT_NEW).mean()), 3) if len(k) else None,
            "noise_files": int(len(n)),
            "noise_rejection_rate": round(float((n.pred_verdict == VERDICT_NOISE).mean()), 3) if len(n) else None,
            "known_wrongly_rejected_as_noise": round(float((k.pred_verdict == VERDICT_NOISE).mean()), 3) if len(k) else None,
        }
        both = f[(f.is_known | f.is_unknown) & (f.pred_verdict != VERDICT_NOISE)]
        if both.is_unknown.nunique() == 2:
            m["unknown_detection_auroc"] = round(float(roc_auc_score(both.is_unknown, both.max_novelty)), 3)
        ov = k[k.category == "known_overlap"]
        if len(ov):
            m["overlap_species_recall"] = round(float(np.mean([len(r.pred_known & r.true_set) / len(r.true_set) for r in ov.itertuples()])), 3)
        for cat in ["known_lowsnr", "known_blur", "known_occluded"]:
            c = single[single.category == cat]
            if len(c):
                m[f"{cat}_accuracy"] = round(float(c.apply(lambda r: r.pred_best in r.true_set, axis=1).mean()), 3)
        an = k[k.category == "known_anomaly"]
        if len(an):
            flagged = set()
            for c in cases:
                if c["ecological_anomaly"]:
                    flagged |= {d["file"] for d in c["detections"]}
            m["ecological_anomalies_flagged"] = round(float(an.file.isin(flagged).mean()), 3)
        uc = u[u.cluster.notna()]
        if len(uc) >= 2:
            m["unknown_clustered_fraction"] = round(float(len(uc) / len(u)), 3)
            m["unknown_cluster_ari"] = round(float(adjusted_rand_score(uc.true_labels, uc.cluster)), 3)
            purity = uc.groupby("cluster").true_labels.agg(lambda s: s.value_counts().iloc[0] / len(s))
            m["unknown_cluster_purity"] = round(float(purity.mean()), 3)
        res[mod] = m
    headline = {}
    for mod, m in res.items():
        for key in ["known_accuracy_when_answered", "unknown_detection_auroc", "noise_rejection_rate", "unknown_cluster_purity"]:
            if m.get(key) is not None:
                headline[f"{mod}_{key}"] = m[key]
    return {"headline": headline, **res,
            "file_level": json.loads(fv.drop(columns=["true_set", "pred_known"]).to_json(orient="records"))}
