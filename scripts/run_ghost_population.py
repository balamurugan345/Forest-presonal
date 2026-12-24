#!/usr/bin/env python
"""Run the Ghost Population bonus mission end-to-end offline.

    python scripts/run_ghost_population.py
    python scripts/run_ghost_population.py --data data/ghost --out outputs/ghost --budget 30
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forest_detective.field_plan import build_ghost_report, compute_site_priorities, optimize_field_plan  # noqa: E402
from forest_detective.occupancy import GhostOccupancyModel, clean_ghost_data  # noqa: E402
from forest_detective.trends import classify_trends  # noqa: E402


def run_ghost(data_dir: Path, out_dir: Path, budget: float = 30.0, min_per_region: int = 2, seed: int = 42) -> dict:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    tables, cleaning = clean_ghost_data(data_dir)
    model = GhostOccupancyModel(score_weight=0.25, val_frac=0.30, seed=seed, n_boot=120)
    pred, obs, extra = model.fit_predict(tables)
    trends, trend_eval = classify_trends(pred, extra["boot_samples"])
    site_scores = compute_site_priorities(trends, tables["sites"])
    plan, plan_summary = optimize_field_plan(
        site_scores, budget=budget, min_per_region=min_per_region, eligible_splits=("BLIND",)
    )
    report_md = build_ghost_report(cleaning, extra["eval"], trends, trend_eval, plan, plan_summary)

    # Export predictions without internal helper columns
    pred_cols = [
        "site_id", "region", "species_id", "guild", "conservation_weight", "wave", "split",
        "occupied", "psi_prior", "psi_hat", "psi_bin", "psi_low", "psi_high", "psi_std", "ci_width",
        "raw_det_rate", "n_surveys", "n_valid_surveys", "mean_effort", "f2_share",
        "mean_p1", "mean_p0", "weak_identifiability",
    ]
    pred[pred_cols].rename(columns={"occupied": "occupied_cal_truth"}).to_csv(out_dir / "presence_predictions.csv", index=False)
    trends.to_csv(out_dir / "trend_verdicts.csv", index=False)
    site_scores.to_csv(out_dir / "site_priorities.csv", index=False)
    if len(plan):
        plan.to_csv(out_dir / "field_plan.csv", index=False)
    else:
        site_scores.head(0).to_csv(out_dir / "field_plan.csv", index=False)

    metrics = {
        "cleaning": cleaning,
        "occupancy_eval": extra["eval"],
        "trends": trend_eval,
        "field_plan": plan_summary,
        "seconds": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "ghost_metrics.json").write_text(json.dumps(metrics, indent=1))
    (out_dir / "ghost_report.md").write_text(report_md)
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "ghost"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "ghost"))
    ap.add_argument("--budget", type=float, default=30.0)
    ap.add_argument("--min-per-region", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    metrics = run_ghost(Path(a.data), Path(a.out), budget=a.budget, min_per_region=a.min_per_region, seed=a.seed)
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
