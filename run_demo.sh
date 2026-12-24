#!/usr/bin/env bash
# One-command demo: install, generate data, investigate, open the dashboard.
set -e
cd "$(dirname "$0")"
python -m pip install -r requirements.txt
python scripts/run_pipeline.py
python scripts/evaluate.py
streamlit run app/dashboard.py
