"""Tests for the Ghost Population occupancy, trend classification, and MILP audit planner."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forest_detective.field_plan import compute_site_priorities, optimize_field_plan  # noqa: E402
from forest_detective.occupancy import GhostOccupancyModel, clean_ghost_data  # noqa: E402
from forest_detective.trends import (  # noqa: E402
    TREND_LOSS,
    TREND_MISLEADING,
    TREND_STABLE,
    TREND_UNCERTAIN,
    classify_trends,
)
from scripts.run_ghost_population import run_ghost  # noqa: E402

GHOST_DATA_DIR = ROOT / "data" / "ghost"


def _write_csv(path: Path, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def test_clean_ghost_data_missing_not_zero_and_normalization(tmp_path: Path) -> None:
    """Zero/negative active_minutes & blank detections stay missing/unobserved, not zero."""
    _write_csv(
        tmp_path / "sites.csv",
        [{"site_id": "S1", "region": "NORTH", "elevation_m": 1800, "initial_canopy": 0.8, "initial_isolation": 0.2, "audit_cost": 2}],
    )
    _write_csv(
        tmp_path / "species.csv",
        [{"species_id": "SP01", "guild": "canopy_bird", "audio_suitability": 0.7, "camera_suitability": 0.6, "conservation_weight": 3}],
    )
    _write_csv(
        tmp_path / "habitat_by_wave.csv",
        [
            {"site_id": "S1", "wave": "W0", "canopy_fraction": 1.35, "fragmentation": -0.1, "disturbance_index": 0.2, "water_availability": 0.5},
            {"site_id": "S1", "wave": "W0", "canopy_fraction": 0.8, "fragmentation": 0.2, "disturbance_index": 0.2, "water_availability": 0.5},
        ],
    )
    _write_csv(
        tmp_path / "surveys.csv",
        [
            {"survey_id": "SV1", "site_id": "S1", "wave": "W0", "replicate": 1, "modality": "audio", "scheduled_minutes": 60, "active_minutes": 60, "noise_index": 0.2, "obstruction_index": 0.1, "rain_index": 0.0, "firmware": "F1", "time_of_day": "dawn"},
            {"survey_id": "SV1", "site_id": "S1", "wave": "W0", "replicate": 1, "modality": "audio", "scheduled_minutes": 60, "active_minutes": 60, "noise_index": 0.2, "obstruction_index": 0.1, "rain_index": 0.0, "firmware": "F1", "time_of_day": "dawn"},
            {"survey_id": "SV2", "site_id": "S1", "wave": "W0", "replicate": 2, "modality": "audio", "scheduled_minutes": 60, "active_minutes": 0, "noise_index": -0.5, "obstruction_index": 0.1, "rain_index": 0.0, "firmware": "F2", "time_of_day": "dawn"},
            {"survey_id": "SV3", "site_id": "S1", "wave": "W0", "replicate": 3, "modality": "audio", "scheduled_minutes": 60, "active_minutes": -10, "noise_index": 0.3, "obstruction_index": 0.1, "rain_index": 0.0, "firmware": "F2", "time_of_day": "dawn"},
        ],
    )
    _write_csv(
        tmp_path / "detector_outputs.csv",
        [
            {"survey_id": "SV1", "species_id": "SP01", "reported_detection": "true", "model_score": "87.5%", "event_count": 2},
            {"survey_id": "SV1", "species_id": "SP01", "reported_detection": "true", "model_score": "87.5%", "event_count": 2},
            {"survey_id": "SV2", "species_id": "SP01", "reported_detection": "false", "model_score": 0.0, "event_count": 0},
            {"survey_id": "SV3", "species_id": "SP01", "reported_detection": "", "model_score": np.nan, "event_count": np.nan},
        ],
    )
    _write_csv(
        tmp_path / "reference_occupancy.csv",
        [{"site_id": "S1", "species_id": "SP01", "wave": "W0", "occupied": 1}],
    )

    tables, report = clean_ghost_data(tmp_path)
    sv = tables["surveys"].set_index("survey_id")
    det = tables["detector"].set_index("survey_id")

    assert report["surveys_dups_removed"] == 1
    assert report["detector_dups_removed"] == 1
    assert report["habitat_dups_removed"] == 1
    assert report["pct_scores_parsed"] == 1
    assert report["survey_negative_vals_nulled"] >= 2
    assert report["zero_effort_surveys"] == 1
    assert report["missing_active_minutes"] == 1

    # Negative active_minutes and noise are nulled; blank reported_detection stays NaN (missing != 0)
    assert pd.isna(sv.loc["SV3", "active_minutes"])
    assert pd.isna(sv.loc["SV2", "noise_index"])
    assert np.isclose(det.loc["SV1", "model_score_clean"], 0.875)
    assert det.loc["SV1", "rep_det"] == 1.0
    assert det.loc["SV2", "rep_det"] == 0.0
    assert pd.isna(det.loc["SV3", "rep_det"])


@pytest.mark.skipif(not GHOST_DATA_DIR.exists(), reason="data/ghost dataset not present")
def test_occupancy_cal_blind_isolation_and_calibration() -> None:
    """Model beats raw baseline on held-out CAL_VAL, treats zero-effort as unobserved, and never uses BLIND during fit."""
    tables, _ = clean_ghost_data(GHOST_DATA_DIR)
    model = GhostOccupancyModel(score_weight=0.25, val_frac=0.30, seed=42, n_boot=40)
    pred, obs, extra = model.fit_predict(tables)
    eval_full = extra["eval"]
    boot = extra["boot_samples"]

    # Zero active_minutes or missing rep_det must never count as a valid observation (missing != 0)
    zero_eff = obs[obs["active_minutes"].isna() | (obs["active_minutes"] <= 0)]
    assert len(zero_eff) > 0
    assert (~zero_eff["valid_obs"]).all()

    assert set(pred["split"].unique()) == {"CAL_TRAIN", "CAL_VAL", "BLIND"}
    blind = pred[pred["split"] == "BLIND"]
    assert blind["occupied"].isna().all()
    assert pred["psi_hat"].between(0.0, 1.0).all()
    assert (pred["psi_low"] <= pred["psi_hat"] + 1e-6).all()
    assert (pred["psi_hat"] <= pred["psi_high"] + 1e-6).all()

    assert eval_full["occupancy_full_auroc"] > eval_full["raw_baseline_auroc"]
    assert eval_full["occupancy_full_brier"] < eval_full["raw_baseline_brier"]
    assert eval_full["weak_identifiability_cells"] > 0

    # Mutate all BLIND detector scores & verify CAL_VAL calibration metrics stay identical
    tables_mut = {k: v.copy() for k, v in tables.items()}
    cal_sites = set(tables_mut["ref"]["site_id"].unique())
    blind_sv = set(tables_mut["surveys"][~tables_mut["surveys"]["site_id"].isin(cal_sites)]["survey_id"])
    mask_blind_det = tables_mut["detector"]["survey_id"].isin(blind_sv)
    tables_mut["detector"].loc[mask_blind_det, "rep_det"] = 1.0
    tables_mut["detector"].loc[mask_blind_det, "model_score_clean"] = 0.99
    _, _, extra_mut = GhostOccupancyModel(score_weight=0.25, val_frac=0.30, seed=42, n_boot=40).fit_predict(tables_mut)
    eval_mut = extra_mut["eval"]

    assert eval_mut["occupancy_full_auroc"] == eval_full["occupancy_full_auroc"]
    assert eval_mut["occupancy_full_brier"] == eval_full["occupancy_full_brier"]
    assert eval_mut["firmware_fp_rate_cal_train"] == eval_full["firmware_fp_rate_cal_train"]
    assert boot.shape == (len(pred), 40)


def test_trend_classification_loss_misleading_stable_and_uncertain() -> None:
    """Synthetic trajectories trigger genuine loss, misleading bias, stable, and uncertain verdicts."""
    rows = []
    boot_rows = []
    scenarios = [
        # (site_id, early_psi, late_psi, early_raw, late_raw, f2_early, f2_late, n_valid, ci_spread)
        ("S_LOSS", 0.85, 0.15, 0.30, 0.04, 0.0, 0.0, 10, 0.04),
        ("S_FAKE", 0.55, 0.45, 0.10, 0.32, 0.0, 0.7, 10, 0.05),
        ("S_STABLE", 0.75, 0.82, 0.25, 0.28, 0.0, 0.1, 10, 0.04),
        ("S_SPARSE", 0.80, 0.20, 0.30, 0.05, 0.0, 0.0, 2, 0.05),
    ]
    rng = np.random.default_rng(7)
    for site_id, pe, pl, re, rl, fe, fl, nv, sp in scenarios:
        for wave, psi, raw, f2 in [("W0", pe, re, fe), ("W1", pe, re, fe), ("W2", pl, rl, fl), ("W3", pl, rl, fl)]:
            lo = max(0.0, psi - sp)
            hi = min(1.0, psi + sp)
            rows.append({
                "site_id": site_id,
                "region": "SOUTH",
                "species_id": "SP01",
                "guild": "canopy_bird",
                "conservation_weight": 3,
                "audit_cost": 2,
                "wave": wave,
                "split": "BLIND",
                "occupied": np.nan,
                "psi_prior": 0.5,
                "psi_hat": psi,
                "psi_bin": psi,
                "psi_low": lo,
                "psi_high": hi,
                "psi_std": sp,
                "ci_width": hi - lo,
                "raw_det_rate": raw,
                "n_surveys": 12,
                "n_valid_surveys": nv,
                "mean_effort": 0.7,
                "f2_share": f2,
                "mean_p1": 0.28,
                "mean_p0": 0.05,
                "weak_identifiability": nv < 4,
            })
            boot_rows.append(np.clip(rng.normal(psi, sp / 2.0, size=60), 0.0, 1.0))

    verdicts, _ = classify_trends(pd.DataFrame(rows), np.vstack(boot_rows))
    by_site = verdicts.set_index("site_id")
    assert by_site.loc["S_LOSS", "verdict"] == TREND_LOSS
    assert by_site.loc["S_FAKE", "verdict"] == TREND_MISLEADING
    assert by_site.loc["S_STABLE", "verdict"] == TREND_STABLE
    assert by_site.loc["S_SPARSE", "verdict"] == TREND_UNCERTAIN
    assert "SPARSE_SURVEYS" in by_site.loc["S_SPARSE", "reason_codes"]


@pytest.mark.skipif(not GHOST_DATA_DIR.exists(), reason="data/ghost dataset not present")
def test_milp_field_plan_constraints_and_infeasibility() -> None:
    """MILP enforces cost <= 30, >= 2 sites per region, uniqueness, and explicit infeasibility."""
    tables, _ = clean_ghost_data(GHOST_DATA_DIR)
    pred, _, extra = GhostOccupancyModel(n_boot=30, seed=42).fit_predict(tables)
    trends, _ = classify_trends(pred, extra["boot_samples"])
    site_scores = compute_site_priorities(trends, tables["sites"])

    plan, summary = optimize_field_plan(site_scores, budget=30.0, min_per_region=2, eligible_splits=("BLIND",))
    assert summary["feasible"] is True
    assert summary["total_cost"] <= 30.0
    assert (plan["split"] == "BLIND").all()
    assert plan["site_id"].is_unique
    for reg in ("NORTH", "CENTRAL", "SOUTH"):
        assert summary["region_counts"].get(reg, 0) >= 2

    bad_plan, bad_summary = optimize_field_plan(site_scores, budget=3.0, min_per_region=2, eligible_splits=("BLIND",))
    assert bad_summary["feasible"] is False
    assert bad_summary["status"] == "infeasible"
    assert len(bad_plan) == 0


@pytest.mark.skipif(not GHOST_DATA_DIR.exists(), reason="data/ghost dataset not present")
def test_ghost_end_to_end_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Full Ghost Population CLI runner succeeds offline and writes all outputs."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("LLM_PROVIDER", "none")

    summary = run_ghost(GHOST_DATA_DIR, tmp_path, budget=30.0, min_per_region=2, seed=42)
    expected = [
        "presence_predictions.csv",
        "trend_verdicts.csv",
        "site_priorities.csv",
        "field_plan.csv",
        "ghost_metrics.json",
        "ghost_report.md",
    ]
    for fname in expected:
        p = tmp_path / fname
        assert p.exists(), f"missing {fname}"
        assert p.stat().st_size > 0, f"empty {fname}"
    assert summary["field_plan"]["feasible"] is True
