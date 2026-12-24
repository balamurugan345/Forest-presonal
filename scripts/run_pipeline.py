#!/usr/bin/env python
"""Run the full Forest Detective investigation.

    python scripts/run_pipeline.py                      # demo data (generated if missing)
    python scripts/run_pipeline.py --data data/real --out outputs/real
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forest_detective.config import get_config  # noqa: E402
from forest_detective.pipeline import run  # noqa: E402
from forest_detective.synth import build_demo  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=None, help="dataset folder (default: data/demo)")
ap.add_argument("--out", default=None, help="output folder (default: outputs)")
ap.add_argument("--limit", type=int, default=None, help="only process the first N observations")
ap.add_argument("--regenerate", action="store_true", help="rebuild the synthetic demo data first")
a = ap.parse_args()
cfg = get_config(data_dir=a.data, out_dir=a.out)
if a.regenerate or not (cfg.data_dir / "field" / "observations.csv").exists():
    if a.data and not a.regenerate:
        sys.exit(f"No field/observations.csv in {cfg.data_dir}. See README > Using real data.")
    build_demo(cfg.data_dir, seed=cfg.seed)
summary = run(cfg, limit=a.limit)
print(json.dumps(summary, indent=1))
