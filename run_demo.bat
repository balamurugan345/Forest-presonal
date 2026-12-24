@echo off
cd /d %~dp0
python -m pip install -r requirements.txt
python scripts\run_pipeline.py
python scripts\evaluate.py
streamlit run app\dashboard.py
