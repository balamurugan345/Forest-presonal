#!/usr/bin/env python
"""Hold AI case hearings for the top-priority cases (needs LLM_API_KEY; see .env.example).

    python scripts/hear_cases.py --top 10
    python scripts/hear_cases.py --case CASE-0144
Reports are cached in outputs/llm_cache.json and shown in the dashboard; a markdown dossier is written too.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from forest_detective.config import get_config  # noqa: E402
from forest_detective.reasoning import CaseHearing  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=None)
ap.add_argument("--top", type=int, default=10)
ap.add_argument("--case", nargs="*")
ap.add_argument("--force", action="store_true", help="ignore the cache")
a = ap.parse_args()
cfg = get_config(out_dir=a.out)
cases = json.loads((cfg.out_dir / "cases.json").read_text())
if a.case:
    cases = [c for c in cases if c["case_id"] in a.case]
else:
    cases = cases[: a.top]
h = CaseHearing(cfg.llm, cfg.out_dir / "llm_cache.json")
if not h.available:
    print("No LLM key configured; writing offline reports. Set LLM_PROVIDER and LLM_API_KEY to use the organisers' model.")
parts = ["# Forest Detective: case dossier\n"]
for c in cases:
    r = h.hear(c, force=a.force)
    tag = r["source"] + (f" ({r.get('model')})" if r["source"] == "llm" else "") + (f" · error: {r['error']}" if r.get("error") else "")
    print(f"{c['case_id']}  {c['verdict']:<22} {c['priority_level']:<8} -> {tag}")
    if r.get("parsed"):
        print("   ", r["parsed"].get("headline", ""))
    parts.append(f"\n---\n\n## {c['case_id']}\n_{tag}_\n\n{r['report']}\n")
out = cfg.out_dir / "case_dossier.md"
out.write_text("\n".join(parts))
print("->", out)
