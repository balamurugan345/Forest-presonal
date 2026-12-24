"""Constrained field-verification optimization and offline report generation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from .trends import TREND_LOSS, TREND_MISLEADING, TREND_UNCERTAIN

PRIORITY_WEIGHTS = {
    "uncertainty": 0.35,
    "likely_loss": 0.30,
    "trend_discrepancy": 0.20,
    "conservation_importance": 0.15,
}


def compute_site_priorities(trends: pd.DataFrame, sites: pd.DataFrame) -> pd.DataFrame:
    """Aggregate species-level uncertainty, local losses, discrepancies and conservation weight per site."""
    rows = []
    split_map = trends.groupby("site_id")["split"].first().to_dict()
    for r in sites.itertuples():
        g = trends[trends["site_id"] == r.site_id]
        if not len(g):
            continue
        unc_raw = float(g["mean_ci_width"].mean() + 0.25 * (g["verdict"] == TREND_UNCERTAIN).mean())
        loss_raw = float(
            np.maximum(0.0, -g["delta_psi"]).mean()
            + 0.35 * (g["verdict"] == TREND_LOSS).mean()
        )
        disc_raw = float(g["discrepancy"].mean() + 0.25 * (g["verdict"] == TREND_MISLEADING).mean())
        # Weight conservation importance by affected/uncertain/declining species at this site
        risk_mask = g["verdict"].isin([TREND_LOSS, TREND_MISLEADING, TREND_UNCERTAIN]) | (g["delta_psi"] < -0.1)
        cons_raw = float((g["conservation_weight"] * np.where(risk_mask, 1.0, 0.25)).mean())
        rows.append({
            "site_id": r.site_id,
            "region": r.region,
            "split": split_map.get(r.site_id, "BLIND"),
            "elevation_m": int(r.elevation_m),
            "audit_cost": int(r.audit_cost),
            "unc_raw": unc_raw,
            "loss_raw": loss_raw,
            "disc_raw": disc_raw,
            "cons_raw": cons_raw,
            "n_losses": int((g["verdict"] == TREND_LOSS).sum()),
            "n_misleading": int((g["verdict"] == TREND_MISLEADING).sum()),
            "n_uncertain": int((g["verdict"] == TREND_UNCERTAIN).sum()),
        })
    df = pd.DataFrame(rows)

    def _norm(s: pd.Series) -> pd.Series:
        lo, hi = float(s.min()), float(s.max())
        return (s - lo) / (hi - lo + 1e-9)

    df["uncertainty_norm"] = _norm(df["unc_raw"]).round(4)
    df["loss_norm"] = _norm(df["loss_raw"]).round(4)
    df["discrepancy_norm"] = _norm(df["disc_raw"]).round(4)
    df["conservation_norm"] = _norm(df["cons_raw"]).round(4)
    df["priority_score"] = (
        PRIORITY_WEIGHTS["uncertainty"] * df["uncertainty_norm"]
        + PRIORITY_WEIGHTS["likely_loss"] * df["loss_norm"]
        + PRIORITY_WEIGHTS["trend_discrepancy"] * df["discrepancy_norm"]
        + PRIORITY_WEIGHTS["conservation_importance"] * df["conservation_norm"]
    ).round(4)
    return df.sort_values("priority_score", ascending=False).reset_index(drop=True)


def optimize_field_plan(
    site_scores: pd.DataFrame,
    budget: float = 30.0,
    min_per_region: int = 2,
    eligible_splits: tuple[str, ...] = ("BLIND",),
) -> tuple[pd.DataFrame, dict]:
    """Select candidate sites maximizing total priority subject to budget and regional minima.

    Constraints:
      - sum(audit_cost_i * x_i) <= budget
      - sum(x_i for i in region r) >= min_per_region for every region in site_scores
      - x_i in {0, 1} (each site selected at most once)

    Explicitly checks feasibility first and never silently violates constraints.
    """
    cand = site_scores[site_scores["split"].isin(eligible_splits)].copy().reset_index(drop=True)
    regions = sorted(site_scores["region"].unique())

    # Pre-check feasibility explicitly
    min_required_cost = 0.0
    for reg in regions:
        rc = cand[cand["region"] == reg].sort_values("audit_cost")
        if len(rc) < min_per_region:
            return pd.DataFrame(), {
                "feasible": False,
                "status": "infeasible",
                "reason": f"Region {reg} has only {len(rc)} eligible sites (< {min_per_region} required).",
                "budget": float(budget),
                "min_per_region": int(min_per_region),
            }
        min_required_cost += float(rc["audit_cost"].head(min_per_region).sum())

    if min_required_cost > budget + 1e-9:
        return pd.DataFrame(), {
            "feasible": False,
            "status": "infeasible",
            "reason": f"Cheapest {min_per_region} sites per region cost {min_required_cost:.0f}, exceeding budget {budget:.0f}.",
            "min_required_cost": float(min_required_cost),
            "budget": float(budget),
            "min_per_region": int(min_per_region),
        }

    n = len(cand)
    c = -cand["priority_score"].to_numpy(dtype=float)  # minimize negative priority
    costs = cand["audit_cost"].to_numpy(dtype=float)

    A_rows = [costs]
    lb = [-np.inf]
    ub = [float(budget)]
    for reg in regions:
        row = (cand["region"] == reg).to_numpy(dtype=float)
        A_rows.append(row)
        lb.append(float(min_per_region))
        ub.append(np.inf)

    res = milp(
        c=c,
        integrality=np.ones(n, dtype=int),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(np.vstack(A_rows), lb, ub),
    )
    if not res.success:
        return pd.DataFrame(), {
            "feasible": False,
            "status": "solver_failed",
            "reason": str(res.message),
            "budget": float(budget),
            "min_per_region": int(min_per_region),
        }

    chosen_mask = np.round(res.x).astype(int) == 1
    plan = cand[chosen_mask].copy().sort_values(["region", "priority_score"], ascending=[True, False]).reset_index(drop=True)
    reg_counts = {reg: int((plan["region"] == reg).sum()) for reg in regions}
    used = int(plan["audit_cost"].sum())

    summary = {
        "feasible": True,
        "status": "optimal",
        "eligible_splits": list(eligible_splits),
        "n_selected": int(len(plan)),
        "total_cost": used,
        "budget": float(budget),
        "budget_remaining": float(budget - used),
        "min_per_region_required": int(min_per_region),
        "region_counts": reg_counts,
        "total_priority": round(float(plan["priority_score"].sum()), 4),
        "weights": PRIORITY_WEIGHTS,
    }
    return plan, summary


def build_ghost_report(
    cleaning: dict,
    occ_eval: dict,
    trends: pd.DataFrame,
    trend_eval: dict,
    plan: pd.DataFrame,
    plan_summary: dict,
) -> str:
    """Generate a deterministic, offline Ghost Population evidence report."""
    blind_t = trends[trends["split"] == "BLIND"]
    b_counts = blind_t["verdict"].value_counts().to_dict()
    reg_loss = blind_t[blind_t["verdict"] == TREND_LOSS].groupby("region").size().to_dict()
    reg_mis = blind_t[blind_t["verdict"] == TREND_MISLEADING].groupby("region").size().to_dict()

    lines = [
        "# Ghost Population Bonus Mission — Offline Evidence Report",
        "",
        "## 1. Data Cleaning & Missing-Not-Zero Integrity",
        f"- Surveys cleaned: `{cleaning['surveys_rows_in']}` -> `{cleaning['surveys_rows_out']}` (`{cleaning['surveys_dups_removed']}` duplicates removed).",
        f"- Detector outputs cleaned: `{cleaning['detector_rows_in']}` -> `{cleaning['detector_rows_out']}` (`{cleaning['detector_dups_removed']}` duplicates, `{cleaning['pct_scores_parsed']}` percentage strings parsed).",
        f"- Unobserved / zero-effort surveys preserved as missing (NOT absence): `{cleaning['zero_effort_surveys']}` zero-active-minute surveys, `{cleaning['missing_reported_detections']}` missing detections.",
        "",
        "## 2. Sampling-Bias Correction & CAL Validation",
        f"- Split: **{occ_eval['cal_train_sites']} CAL-train** sites, **{occ_eval['cal_val_sites']} CAL-val** sites, **{occ_eval['blind_sites']} BLIND** sites (BLIND held strictly independent).",
        f"- Firmware false-positive shift (CAL-train): `F1` FP = `{occ_eval['firmware_fp_rate_cal_train'].get('F1')}` vs `F2` FP = `{occ_eval['firmware_fp_rate_cal_train'].get('F2')}`.",
        f"- **CAL-val performance vs raw detection baseline:**",
        f"  - Raw detection rate: AUROC = `{occ_eval['raw_baseline_auroc']}`, Brier = `{occ_eval['raw_baseline_brier']}`",
        f"  - False-Positive Occupancy (`psi_hat`): AUROC = **`{occ_eval['occupancy_full_auroc']}`**, Brier = **`{occ_eval['occupancy_full_brier']}`**",
        "",
        "## 3. BLIND Ecological Trend Diagnosis (60 BLIND sites x 10 species)",
        f"- **{TREND_LOSS}**: `{b_counts.get(TREND_LOSS, 0)}` site-species trajectories (by region: {reg_loss}).",
        f"- **{TREND_MISLEADING}**: `{b_counts.get(TREND_MISLEADING, 0)}` trajectories driven by firmware F2 false-positive inflation or effort/noise bias (by region: {reg_mis}).",
        f"- **Likely genuine increase / stable**: `{b_counts.get('Likely genuine increase / stable', 0)}` trajectories.",
        f"- **Uncertain / investigate**: `{b_counts.get(TREND_UNCERTAIN, 0)}` trajectories.",
        "",
        "> **Scope limitation:** Local decline/absence reflects site-level occupancy during W0-W3, never global species extinction.",
        "",
        "## 4. Constrained Field-Verification Plan (BLIND sites)",
    ]
    if plan_summary.get("feasible"):
        lines.append(
            f"- Status: **Optimal MILP solution** — selected **{plan_summary['n_selected']} sites** at cost "
            f"**{plan_summary['total_cost']} / {int(plan_summary['budget'])}** units (remaining: {int(plan_summary['budget_remaining'])})."
        )
        lines.append(f"- Regional counts (>= 2 required): {plan_summary['region_counts']}.")
        lines.append("")
        lines.append("| Site | Region | Cost | Priority | Losses | Misleading | Uncertain |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for r in plan.itertuples():
            lines.append(f"| {r.site_id} | {r.region} | {r.audit_cost} | {r.priority_score:.3f} | {r.n_losses} | {r.n_misleading} | {r.n_uncertain} |")
    else:
        lines.append(f"- Status: **Infeasible** — {plan_summary.get('reason')}")
    return "\n".join(lines)
