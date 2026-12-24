#!/usr/bin/env python
"""Print the evaluation of the last run (outputs/metrics.json), mapped to the judging criteria."""
import json
import sys
from pathlib import Path

out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "outputs"
m = json.loads((out / "metrics.json").read_text())
CRIT = {
    "Accuracy of known species recognition": ["known_accuracy_when_answered", "known_coverage", "known_top1_accuracy_all"],
    "Effectiveness of unknown species detection": ["unknown_detection_auroc", "unknown_flagged_as_new_lead", "unknown_not_forced_known", "false_new_lead_rate_on_known"],
    "Noise resilience and uncertainty handling": ["noise_rejection_rate", "known_wrongly_rejected_as_noise", "known_lowsnr_accuracy", "known_blur_accuracy", "known_occluded_accuracy", "overlap_species_recall"],
    "Quality of biological pattern clustering": ["unknown_clustered_fraction", "unknown_cluster_purity", "unknown_cluster_ari"],
    "Ecological reasoning": ["ecological_anomalies_flagged"],
}
for crit, keys in CRIT.items():
    print(f"\n{crit}")
    for k in keys:
        vals = [f"{mod}={m[mod][k]}" for mod in ("audio", "image") if mod in m and m[mod].get(k) is not None]
        if vals:
            print(f"  {k:<36} " + "  ".join(vals))
