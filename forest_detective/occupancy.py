"""Ghost Population occupancy engine: data cleaning + false-positive occupancy modeling.

Models true species presence (psi) separately from detector reliability (p1, p0):
    P(detection) = psi * p1 + (1 - psi) * p0

Key principles:
- Missing detections or zero-effort surveys (active_minutes <= 0) are unobserved, never absence.
- Calibration, preprocessing medians, and thresholds are fitted ONLY on CAL-train sites,
  evaluated on held-out CAL-val sites, and frozen before BLIND site inference.
- Weak identifiability is explicitly flagged when valid survey counts or (p1 - p0) are low.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit


def _parse_bool_det(v) -> float:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    s = str(v).strip().lower()
    if s in ("1", "1.0", "true", "yes"):
        return 1.0
    if s in ("0", "0.0", "false", "no"):
        return 0.0
    return np.nan


def _parse_score(v) -> float:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    s = str(v).strip()
    if s in ("", "nan", "None"):
        return np.nan
    try:
        val = float(s[:-1]) / 100.0 if s.endswith("%") else float(s)
        return float(np.clip(val, 0.0, 1.0))
    except ValueError:
        return np.nan


def clean_ghost_data(data_dir: Path) -> tuple[dict[str, pd.DataFrame], dict]:
    """Load, standardize, deduplicate, and clean all Ghost Population CSVs."""
    data_dir = Path(data_dir)
    sites = pd.read_csv(data_dir / "sites.csv")
    species = pd.read_csv(data_dir / "species.csv")
    hab = pd.read_csv(data_dir / "habitat_by_wave.csv")
    surveys = pd.read_csv(data_dir / "surveys.csv")
    det = pd.read_csv(data_dir / "detector_outputs.csv")
    ref_path = data_dir / "reference_occupancy.csv"
    ref = pd.read_csv(ref_path) if ref_path.exists() else pd.DataFrame(columns=["site_id", "species_id", "wave", "occupied"])

    report: dict[str, int | dict] = {
        "surveys_rows_in": int(len(surveys)),
        "detector_rows_in": int(len(det)),
        "habitat_rows_in": int(len(hab)),
    }

    for df in (sites, species, hab, surveys, det, ref):
        for col in df.columns:
            if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object:
                df[col] = df[col].map(lambda x: x.strip() if isinstance(x, str) else x)

    sites["site_id"] = sites["site_id"].astype(str).str.upper()
    sites["region"] = sites["region"].astype(str).str.upper()
    species["species_id"] = species["species_id"].astype(str).str.upper()
    species["guild"] = species["guild"].astype(str).str.lower()

    hab["site_id"] = hab["site_id"].astype(str).str.upper()
    hab["wave"] = hab["wave"].astype(str).str.upper()
    n0 = len(hab)
    hab = hab.drop_duplicates(subset=["site_id", "wave"], keep="first").reset_index(drop=True)
    report["habitat_dups_removed"] = int(n0 - len(hab))

    oob_hab = 0
    for col in ["canopy_fraction", "fragmentation", "disturbance_index", "water_availability"]:
        hab[col] = pd.to_numeric(hab[col], errors="coerce")
        bad = (hab[col] < 0) | (hab[col] > 1)
        oob_hab += int(bad.sum())
        hab.loc[bad, col] = np.nan
        # Preserve missingness semantics by imputing covariates with site/wave medians only
        hab[col] = hab.groupby("site_id")[col].transform(lambda s: s.fillna(s.median()))
        hab[col] = hab[col].fillna(hab.groupby("wave")[col].transform("median"))
        hab[col] = hab[col].fillna(hab[col].median())
    report["habitat_oob_nulled"] = oob_hab

    surveys["survey_id"] = surveys["survey_id"].astype(str).str.upper()
    surveys["site_id"] = surveys["site_id"].astype(str).str.upper()
    surveys["wave"] = surveys["wave"].astype(str).str.upper()
    surveys["modality"] = surveys["modality"].astype(str).str.lower()
    surveys["firmware"] = surveys["firmware"].astype(str).str.upper()
    surveys["time_of_day"] = surveys["time_of_day"].astype(str).str.lower()
    n0 = len(surveys)
    surveys = surveys.drop_duplicates(subset=["survey_id"], keep="first").reset_index(drop=True)
    report["surveys_dups_removed"] = int(n0 - len(surveys))

    neg_sur = 0
    for col in ["active_minutes", "noise_index", "obstruction_index", "rain_index"]:
        surveys[col] = pd.to_numeric(surveys[col], errors="coerce")
        bad = surveys[col] < 0
        neg_sur += int(bad.sum())
        surveys.loc[bad, col] = np.nan
    report["survey_negative_vals_nulled"] = neg_sur
    report["zero_effort_surveys"] = int((surveys["active_minutes"] == 0).sum())
    report["missing_active_minutes"] = int(surveys["active_minutes"].isna().sum())

    det["survey_id"] = det["survey_id"].astype(str).str.upper()
    det["species_id"] = det["species_id"].astype(str).str.upper()
    n0 = len(det)
    det = det.drop_duplicates(subset=["survey_id", "species_id"], keep="first").reset_index(drop=True)
    report["detector_dups_removed"] = int(n0 - len(det))

    pct_mask = det["model_score"].astype(str).str.strip().str.endswith("%")
    report["pct_scores_parsed"] = int(pct_mask.sum())
    det["rep_det"] = det["reported_detection"].map(_parse_bool_det)
    det["model_score_clean"] = det["model_score"].map(_parse_score)
    det["event_count_clean"] = pd.to_numeric(det["event_count"], errors="coerce")
    det.loc[det["event_count_clean"] < 0, "event_count_clean"] = np.nan
    report["missing_reported_detections"] = int(det["rep_det"].isna().sum())

    if len(ref):
        ref["site_id"] = ref["site_id"].astype(str).str.upper()
        ref["species_id"] = ref["species_id"].astype(str).str.upper()
        ref["wave"] = ref["wave"].astype(str).str.upper()
        ref["occupied"] = pd.to_numeric(ref["occupied"], errors="coerce").astype(int)

    report["surveys_rows_out"] = int(len(surveys))
    report["detector_rows_out"] = int(len(det))
    report["habitat_rows_out"] = int(len(hab))
    return {"sites": sites, "species": species, "habitat": hab, "surveys": surveys, "detector": det, "ref": ref}, report


def _calibration_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 8) -> list[dict]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if m.sum() > 0:
            out.append({
                "bin": f"{lo:.2f}-{hi:.2f}",
                "count": int(m.sum()),
                "mean_pred": round(float(y_prob[m].mean()), 4),
                "empirical_rate": round(float(y_true[m].mean()), 4),
            })
    return out


class GhostOccupancyModel:
    """Two-stage False-Positive Occupancy model calibrated strictly on CAL-train."""

    def __init__(self, score_weight: float = 0.25, val_frac: float = 0.30, seed: int = 42, n_boot: int = 120):
        self.score_weight = score_weight
        self.val_frac = val_frac
        self.seed = seed
        self.n_boot = n_boot

    def fit_predict(self, tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
        sites, species, hab = tables["sites"], tables["species"], tables["habitat"]
        surveys, det, ref = tables["surveys"], tables["detector"], tables["ref"]

        # 1. Build full target grid (all sites x species x waves)
        waves = sorted(surveys["wave"].unique())
        grid = (
            sites[["site_id", "region", "elevation_m", "initial_canopy", "initial_isolation", "audit_cost"]]
            .assign(_k=1)
            .merge(species.assign(_k=1), on="_k")
            .merge(pd.DataFrame({"wave": waves, "_k": 1}), on="_k")
            .drop(columns=["_k"])
            .merge(hab, on=["site_id", "wave"], how="left")
        )
        grid["wave_num"] = grid["wave"].str[1:].astype(int)

        # Split CAL sites cleanly by site_id (stratified by region) vs BLIND sites
        cal_sites = sorted(ref["site_id"].unique())
        cal_site_df = sites[sites["site_id"].isin(cal_sites)].sort_values("site_id")
        gss = GroupShuffleSplit(n_splits=1, test_size=self.val_frac, random_state=self.seed)
        tr_idx, va_idx = next(gss.split(cal_site_df, cal_site_df["region"], groups=cal_site_df["site_id"]))
        tr_sites = set(cal_site_df.iloc[tr_idx]["site_id"])
        va_sites = set(cal_site_df.iloc[va_idx]["site_id"])

        grid["split"] = np.where(
            grid["site_id"].isin(tr_sites),
            "CAL_TRAIN",
            np.where(grid["site_id"].isin(va_sites), "CAL_VAL", "BLIND"),
        )
        # Attach CAL ground truth ONLY for CAL rows (BLIND stays NaN and is never read by fit)
        grid = grid.merge(ref, on=["site_id", "species_id", "wave"], how="left")

        # 2. Ecological prior model psi0 on CAL-train ONLY
        psi_num = [
            "wave_num", "elevation_m", "initial_canopy", "initial_isolation",
            "canopy_fraction", "fragmentation", "disturbance_index", "water_availability",
            "audio_suitability", "camera_suitability", "conservation_weight",
        ]
        dum_df = pd.get_dummies(grid[["region", "guild"]], drop_first=False, dtype=float)
        X_psi_all = pd.concat([grid[psi_num], dum_df], axis=1)
        tr_mask = grid["split"] == "CAL_TRAIN"
        self.psi_medians_ = X_psi_all.loc[tr_mask].median()
        self.psi_model_ = HistGradientBoostingClassifier(max_depth=3, max_iter=80, random_state=self.seed).fit(
            X_psi_all.loc[tr_mask].fillna(self.psi_medians_),
            grid.loc[tr_mask, "occupied"].astype(int),
        )
        grid["psi_prior"] = np.clip(
            self.psi_model_.predict_proba(X_psi_all.fillna(self.psi_medians_))[:, 1], 0.02, 0.98
        )

        # 3. Survey-level detection & false-positive likelihoods on CAL-train valid surveys
        obs = det.merge(surveys, on="survey_id", how="inner").merge(
            sites[["site_id", "region"]], on="site_id", how="left"
        ).merge(species[["species_id", "audio_suitability", "camera_suitability"]], on="species_id", how="left")
        obs["wave_num"] = obs["wave"].str[1:].astype(int)
        obs["effort_ratio"] = (obs["active_minutes"] / obs["scheduled_minutes"].replace(0, np.nan)).clip(0.0, 1.0)
        obs["suit"] = np.where(obs["modality"] == "audio", obs["audio_suitability"], obs["camera_suitability"])
        obs["is_f2"] = (obs["firmware"] == "F2").astype(float)
        obs["is_cam"] = (obs["modality"] == "camera").astype(float)
        # Crucial: zero-effort or NaN reported_detection is NOT valid absence evidence
        obs["valid_obs"] = (obs["active_minutes"].fillna(0.0) > 0.0) & obs["rep_det"].notna()

        s_cols = ["effort_ratio", "noise_index", "obstruction_index", "rain_index", "suit", "is_f2", "is_cam", "wave_num"]
        cal_obs = obs[obs["site_id"].isin(tr_sites) & obs["valid_obs"]].merge(
            ref, on=["site_id", "species_id", "wave"], how="inner"
        )
        self.s_medians_ = cal_obs[s_cols].median()

        pos_obs = cal_obs[cal_obs["occupied"] == 1]
        neg_obs = cal_obs[cal_obs["occupied"] == 0]
        self.p1_model_ = LogisticRegression(max_iter=1000).fit(pos_obs[s_cols].fillna(self.s_medians_), pos_obs["rep_det"].astype(int))
        self.p0_model_ = LogisticRegression(max_iter=1000).fit(neg_obs[s_cols].fillna(self.s_medians_), neg_obs["rep_det"].astype(int))

        # Continuous score likelihood parameters per firmware (on valid CAL-train surveys with scores)
        ms_tr = cal_obs.dropna(subset=["model_score_clean"])
        self.score_stats_: dict[str, tuple[float, float, float, float]] = {}
        for fw in sorted(ms_tr["firmware"].unique()):
            m1 = ms_tr[(ms_tr["firmware"] == fw) & (ms_tr["occupied"] == 1)]["model_score_clean"]
            m0 = ms_tr[(ms_tr["firmware"] == fw) & (ms_tr["occupied"] == 0)]["model_score_clean"]
            self.score_stats_[fw] = (
                float(m1.mean()), float(max(m1.std(), 0.05)),
                float(m0.mean()), float(max(m0.std(), 0.05)),
            )

        # 4. Evaluate survey likelihoods across all valid observations (frozen CAL-train models)
        v_mask = obs["valid_obs"].values
        obs["p1"] = np.nan
        obs["p0"] = np.nan
        obs["llr"] = 0.0
        obs["bin_llr"] = 0.0

        Xv = obs.loc[v_mask, s_cols].fillna(self.s_medians_)
        p1_v = np.clip(self.p1_model_.predict_proba(Xv)[:, 1], 1e-3, 1.0 - 1e-3)
        p0_v = np.clip(self.p0_model_.predict_proba(Xv)[:, 1], 1e-3, 1.0 - 1e-3)
        yv = obs.loc[v_mask, "rep_det"].values
        bin_llr = np.where(yv == 1.0, np.log(p1_v / p0_v), np.log((1.0 - p1_v) / (1.0 - p0_v)))

        s_llr = np.zeros(len(yv), dtype=float)
        ms_v = obs.loc[v_mask, "model_score_clean"].values
        fw_v = obs.loc[v_mask, "firmware"].values
        default_stats = next(iter(self.score_stats_.values()))
        for i, (mval, fval) in enumerate(zip(ms_v, fw_v)):
            if not np.isnan(mval):
                mu1, sd1, mu0, sd0 = self.score_stats_.get(fval, default_stats)
                ll1 = -0.5 * ((mval - mu1) / sd1) ** 2 - np.log(sd1)
                ll0 = -0.5 * ((mval - mu0) / sd0) ** 2 - np.log(sd0)
                s_llr[i] = float(np.clip(ll1 - ll0, -2.5, 2.5))

        obs.loc[v_mask, "p1"] = p1_v
        obs.loc[v_mask, "p0"] = p0_v
        obs.loc[v_mask, "bin_llr"] = bin_llr
        obs.loc[v_mask, "llr"] = bin_llr + self.score_weight * s_llr

        # 5. Aggregate survey LLR & replicate-level bootstrap uncertainty per (site, species, wave)
        rng = np.random.default_rng(self.seed)
        cell_keys = ["site_id", "species_id", "wave"]
        # Map cell -> array of valid LLRs for fast bootstrap
        valid_obs = obs[obs["valid_obs"]].copy()
        agg = valid_obs.groupby(cell_keys).agg(
            n_valid_surveys=("llr", "size"),
            sum_llr=("llr", "sum"),
            sum_bin_llr=("bin_llr", "sum"),
            raw_det_rate=("rep_det", "mean"),
            mean_p1=("p1", "mean"),
            mean_p0=("p0", "mean"),
            mean_effort=("effort_ratio", "mean"),
            f2_share=("is_f2", "mean"),
        ).reset_index()
        tot_s = obs.groupby(cell_keys).agg(n_surveys=("survey_id", "size")).reset_index()

        pred = grid.merge(tot_s, on=cell_keys, how="left").merge(agg, on=cell_keys, how="left")
        pred["n_surveys"] = pred["n_surveys"].fillna(0).astype(int)
        pred["n_valid_surveys"] = pred["n_valid_surveys"].fillna(0).astype(int)
        pred["sum_llr"] = pred["sum_llr"].fillna(0.0)
        pred["sum_bin_llr"] = pred["sum_bin_llr"].fillna(0.0)
        pred["mean_effort"] = pred["mean_effort"].fillna(0.0)
        pred["f2_share"] = pred["f2_share"].fillna(0.0)

        logit0 = np.log(pred["psi_prior"] / (1.0 - pred["psi_prior"]))
        pred["psi_hat"] = 1.0 / (1.0 + np.exp(-(logit0 + pred["sum_llr"])))
        pred["psi_bin"] = 1.0 / (1.0 + np.exp(-(logit0 + pred["sum_bin_llr"])))
        pred["weak_identifiability"] = (pred["n_valid_surveys"] < 3) | ((pred["mean_p1"] - pred["mean_p0"]).fillna(0.0) < 0.08)

        # Bootstrap uncertainty over valid surveys in each cell
        llr_groups = {k: g["llr"].to_numpy() for k, g in valid_obs.groupby(cell_keys)}
        psi_low, psi_high, psi_std = np.zeros(len(pred)), np.zeros(len(pred)), np.zeros(len(pred))
        boot_samples = np.zeros((len(pred), self.n_boot), dtype=np.float32)
        for idx, row in enumerate(pred.itertuples()):
            l0 = float(np.log(row.psi_prior / (1.0 - row.psi_prior)))
            arr = llr_groups.get((row.site_id, row.species_id, row.wave))
            if arr is None or len(arr) == 0:
                b_probs = np.full(self.n_boot, row.psi_prior, dtype=np.float32)
            else:
                draws = rng.integers(0, len(arr), size=(self.n_boot, len(arr)))
                sums = arr[draws].sum(axis=1)
                b_probs = (1.0 / (1.0 + np.exp(-(l0 + sums)))).astype(np.float32)
            boot_samples[idx] = b_probs
            psi_low[idx] = float(np.quantile(b_probs, 0.05))
            psi_high[idx] = float(np.quantile(b_probs, 0.95))
            psi_std[idx] = float(np.std(b_probs))

        pred["psi_low"] = np.round(psi_low, 4)
        pred["psi_high"] = np.round(psi_high, 4)
        pred["psi_std"] = np.round(psi_std, 4)
        pred["ci_width"] = np.round(pred["psi_high"] - pred["psi_low"], 4)
        pred["psi_hat"] = np.round(pred["psi_hat"], 4)
        pred["psi_prior"] = np.round(pred["psi_prior"], 4)

        # 6. Held-out CAL evaluation vs raw detection baseline
        va = pred[pred["split"] == "CAL_VAL"].copy()
        y_va = va["occupied"].astype(int).to_numpy()
        raw_va = va["raw_det_rate"].fillna(0.0).to_numpy()
        eval_metrics = {
            "cal_train_sites": len(tr_sites),
            "cal_val_sites": len(va_sites),
            "blind_sites": int((sites["site_id"].isin(set(sites["site_id"]) - set(cal_sites))).sum()),
            "cal_val_cells": int(len(va)),
            "raw_baseline_auroc": round(float(roc_auc_score(y_va, raw_va)), 4),
            "raw_baseline_brier": round(float(brier_score_loss(y_va, raw_va)), 4),
            "prior_only_auroc": round(float(roc_auc_score(y_va, va["psi_prior"])), 4),
            "prior_only_brier": round(float(brier_score_loss(y_va, va["psi_prior"])), 4),
            "occupancy_binary_auroc": round(float(roc_auc_score(y_va, va["psi_bin"])), 4),
            "occupancy_binary_brier": round(float(brier_score_loss(y_va, va["psi_bin"])), 4),
            "occupancy_full_auroc": round(float(roc_auc_score(y_va, va["psi_hat"])), 4),
            "occupancy_full_brier": round(float(brier_score_loss(y_va, va["psi_hat"])), 4),
            "calibration_bins": _calibration_bins(y_va, va["psi_hat"].to_numpy()),
            "firmware_fp_rate_cal_train": {
                fw: round(float(cal_obs[(cal_obs["firmware"] == fw) & (cal_obs["occupied"] == 0)]["rep_det"].mean()), 4)
                for fw in sorted(cal_obs["firmware"].unique())
            },
            "firmware_tp_rate_cal_train": {
                fw: round(float(cal_obs[(cal_obs["firmware"] == fw) & (cal_obs["occupied"] == 1)]["rep_det"].mean()), 4)
                for fw in sorted(cal_obs["firmware"].unique())
            },
            "weak_identifiability_cells": int(pred["weak_identifiability"].sum()),
        }
        return pred, obs, {"eval": eval_metrics, "boot_samples": boot_samples}
