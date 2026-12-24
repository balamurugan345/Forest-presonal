"""Ecological trend classification and uncertainty propagation for Ghost Population.

Distinguishes genuine local presence losses from misleading trends caused by
changing survey effort, weather/noise degradation, or firmware F2 false-positive inflation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TREND_LOSS = "Likely genuine local loss"
TREND_MISLEADING = "Likely misleading decline / increase"
TREND_STABLE = "Likely genuine increase / stable"
TREND_UNCERTAIN = "Uncertain / investigate"

TREND_THRESHOLDS = {
    "early_high_psi": 0.45,
    "loss_delta_psi": -0.15,
    "min_valid_per_period": 4.0,
    "discrepancy_min": 0.08,
    "wide_ci_width": 0.45,
    "increase_delta_psi": 0.10,
    "stable_late_psi": 0.35,
}


def classify_trends(
    pred: pd.DataFrame,
    boot_samples: np.ndarray,
    thresholds: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Classify each (site_id, species_id) trajectory across early (W0-W1) vs late (W2-W3) waves."""
    thr = {**TREND_THRESHOLDS, **(thresholds or {})}
    pred = pred.copy().reset_index(drop=True)
    pred["_row_idx"] = np.arange(len(pred))

    early_waves = {"W0", "W1"}
    late_waves = {"W2", "W3"}

    rows = []
    for (site_id, species_id), g in pred.groupby(["site_id", "species_id"]):
        ge = g[g["wave"].isin(early_waves)]
        gl = g[g["wave"].isin(late_waves)]
        if not len(ge) or not len(gl):
            continue

        psi_early = float(ge["psi_hat"].mean())
        psi_late = float(gl["psi_hat"].mean())
        delta_psi = psi_late - psi_early

        # Propagate survey-bootstrap samples across early vs late waves
        be = boot_samples[ge["_row_idx"].to_numpy()].mean(axis=0)
        bl = boot_samples[gl["_row_idx"].to_numpy()].mean(axis=0)
        bd = bl - be
        delta_low = float(np.quantile(bd, 0.05))
        delta_high = float(np.quantile(bd, 0.95))
        delta_std = float(np.std(bd))
        prob_decline = float((bd <= -0.10).mean())
        prob_loss_strong = float((bd <= thr["loss_delta_psi"]).mean())

        raw_early = float(ge["raw_det_rate"].fillna(0.0).mean())
        raw_late = float(gl["raw_det_rate"].fillna(0.0).mean())
        delta_obs = raw_late - raw_early

        eff_early = float(ge["mean_effort"].mean())
        eff_late = float(gl["mean_effort"].mean())
        f2_early = float(ge["f2_share"].mean())
        f2_late = float(gl["f2_share"].mean())
        p1_early = float(ge["mean_p1"].fillna(0.0).mean())
        p1_late = float(gl["mean_p1"].fillna(0.0).mean())
        p0_early = float(ge["mean_p0"].fillna(0.0).mean())
        p0_late = float(gl["mean_p0"].fillna(0.0).mean())

        min_valid = float(min(ge["n_valid_surveys"].mean(), gl["n_valid_surveys"].mean()))
        mean_ci = float(g["ci_width"].mean())
        any_weak = bool(g["weak_identifiability"].any())

        # Normalized disagreement: compare raw scaled trend vs corrected occupancy trend
        # Raw detection sits on ~0-0.35 scale whereas occupancy sits on 0-1.0; compare both sign and scaled delta
        scale_factor = max(0.25, float((p1_early + p1_late) / 2.0 - (p0_early + p0_late) / 2.0))
        scaled_delta_obs = delta_obs / scale_factor
        discrepancy = abs(scaled_delta_obs - delta_psi)
        sign_flip = (delta_obs > 0.025 and delta_psi < -0.05) or (delta_obs < -0.025 and delta_psi > 0.05)
        f2_shift = f2_late - f2_early
        eff_drop = eff_early - eff_late
        rel_shift = abs((p1_late - p0_late) - (p1_early - p0_early))
        detector_explains = (f2_shift >= 0.25) or (eff_drop >= 0.08) or (rel_shift >= 0.04) or (abs(p0_late - p0_early) >= 0.03)

        reasons: list[str] = []
        if min_valid < 3.0 or any_weak or mean_ci >= thr["wide_ci_width"]:
            verdict = TREND_UNCERTAIN
            if min_valid < 3.0:
                reasons.append("SPARSE_SURVEYS")
            if any_weak:
                reasons.append("WEAK_IDENTIFIABILITY")
            if mean_ci >= thr["wide_ci_width"]:
                reasons.append("WIDE_UNCERTAINTY")
        elif (
            psi_early >= thr["early_high_psi"]
            and delta_psi <= thr["loss_delta_psi"]
            and min_valid >= thr["min_valid_per_period"]
            and prob_decline >= 0.65
        ):
            verdict = TREND_LOSS
            reasons.append("GENUINE_PRESENCE_DROP")
            if psi_late < 0.25:
                reasons.append("LOW_LATE_PRESENCE")
        elif (sign_flip or discrepancy >= thr["discrepancy_min"]) and detector_explains:
            verdict = TREND_MISLEADING
            if f2_shift >= 0.25 and delta_obs > delta_psi:
                reasons.append("F2_FALSE_POSITIVE_INFLATION")
            if eff_drop >= 0.08:
                reasons.append("EFFORT_DROP_BIAS")
            if rel_shift >= 0.04:
                reasons.append("DETECTOR_RELIABILITY_SHIFT")
        elif delta_psi >= thr["increase_delta_psi"] or (psi_late >= thr["stable_late_psi"] and delta_psi > thr["loss_delta_psi"]):
            verdict = TREND_STABLE
            reasons.append("INCREASE_SUPPORTED" if delta_psi >= thr["increase_delta_psi"] else "STABLE_PRESENCE")
        elif psi_early < 0.25 and psi_late < 0.25:
            verdict = TREND_STABLE
            reasons.append("CONSISTENTLY_ABSENT_OR_LOW")
        else:
            verdict = TREND_UNCERTAIN
            reasons.append("CONFLICTING_OR_MODERATE_SIGNAL")

        # Continuous confidence in [0, 1]
        if verdict == TREND_LOSS:
            conf = float(np.clip(0.5 + 0.5 * prob_loss_strong * min(1.0, min_valid / 8.0), 0.5, 0.98))
        elif verdict == TREND_MISLEADING:
            conf = float(np.clip(0.55 + 0.35 * min(1.0, discrepancy / 0.35), 0.5, 0.95))
        elif verdict == TREND_STABLE:
            conf = float(np.clip(0.55 + 0.35 * (1.0 - min(1.0, mean_ci / 0.5)), 0.5, 0.95))
        else:
            conf = float(np.clip(0.45 - 0.2 * min(1.0, mean_ci), 0.15, 0.55))

        first = g.iloc[0]
        summary = (
            f"Corrected psi: {psi_early:.2f} -> {psi_late:.2f} (delta {delta_psi:+.2f}, 90% CI [{delta_low:+.2f}, {delta_high:+.2f}]); "
            f"raw det: {raw_early:.3f} -> {raw_late:.3f} (delta {delta_obs:+.3f}); "
            f"F2 share {f2_early:.0%}->{f2_late:.0%}, effort {eff_early:.0%}->{eff_late:.0%}."
        )

        # CAL ground-truth trajectory for evaluation only (NaN for BLIND)
        occ_true_delta = np.nan
        if first["split"] in ("CAL_TRAIN", "CAL_VAL"):
            occ_true_delta = float(gl["occupied"].mean() - ge["occupied"].mean())

        rows.append({
            "site_id": site_id,
            "region": first["region"],
            "split": first["split"],
            "audit_cost": int(first["audit_cost"]),
            "species_id": species_id,
            "guild": first["guild"],
            "conservation_weight": int(first["conservation_weight"]),
            "psi_early": round(psi_early, 4),
            "psi_late": round(psi_late, 4),
            "delta_psi": round(delta_psi, 4),
            "delta_low": round(delta_low, 4),
            "delta_high": round(delta_high, 4),
            "delta_std": round(delta_std, 4),
            "prob_decline": round(prob_decline, 3),
            "raw_early": round(raw_early, 4),
            "raw_late": round(raw_late, 4),
            "delta_obs": round(delta_obs, 4),
            "discrepancy": round(float(discrepancy), 4),
            "effort_early": round(eff_early, 3),
            "effort_late": round(eff_late, 3),
            "f2_early": round(f2_early, 3),
            "f2_late": round(f2_late, 3),
            "min_valid_surveys": round(min_valid, 1),
            "mean_ci_width": round(mean_ci, 4),
            "verdict": verdict,
            "confidence": round(conf, 3),
            "reason_codes": ";".join(reasons),
            "evidence_summary": summary,
            "cal_true_delta": round(occ_true_delta, 4) if not np.isnan(occ_true_delta) else np.nan,
        })

    trends = pd.DataFrame(rows)

    # Evaluate trend loss recall/precision on CAL-val
    cal_v = trends[trends["split"] == "CAL_VAL"].copy()
    cal_true_loss = cal_v["cal_true_delta"] <= -0.5
    pred_loss = cal_v["verdict"] == TREND_LOSS
    tp = int((cal_true_loss & pred_loss).sum())
    fp = int((~cal_true_loss & pred_loss).sum())
    fn = int((cal_true_loss & ~pred_loss).sum())
    trend_eval = {
        "thresholds": thr,
        "cal_val_true_losses": int(cal_true_loss.sum()),
        "cal_val_pred_losses": int(pred_loss.sum()),
        "cal_val_loss_precision": round(tp / max(1, tp + fp), 4),
        "cal_val_loss_recall": round(tp / max(1, tp + fn), 4),
        "counts_all": trends["verdict"].value_counts().to_dict(),
        "counts_blind": trends[trends["split"] == "BLIND"]["verdict"].value_counts().to_dict(),
        "note": "Local absence / decline refers strictly to local survey sites, never global extinction.",
    }
    return trends, trend_eval
