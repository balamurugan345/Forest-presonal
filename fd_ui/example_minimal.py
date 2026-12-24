"""Standalone check that the kit works in your environment (no backend needed).

    streamlit run fd_ui/example_minimal.py
"""
import sys
from pathlib import Path

import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fd_ui as ui  # noqa: E402

ui.apply_theme("fd_ui check")
st.title("fd_ui check")

ui.stat_strip([{"label": "cases", "value": 12}, {"label": "new leads", "value": 3, "tone": "New lead"},
               {"label": "known", "value": 7, "tone": "Known species"}])

rng = np.random.default_rng(0)
verdicts = ui.VERDICTS
cases = [{"id": f"C-{i:03d}", "subject": f"Signal {i}", "verdict": verdicts[i % 4], "score": int(rng.integers(5, 95)),
          "site_name": "Test site", "time": "2026-11-01 05:30"} for i in range(12)]
left, right = st.columns([5, 7])
with left:
    picked = ui.case_board(cases, height=380)
with right:
    st.write("Selected:", picked)
    ui.verdict_card("New lead", 0.87, headline="Example verdict", meta=[{"label": "priority", "value": "Critical 88"}],
                    reasons=["Nothing in the library is this close."], key=f"v_{picked}")

# a fake call: a rising whistle over noise, 64 mel rows x 400 frames
t = np.arange(400)
spec = rng.random((64, 400)) * 0.2
for k in range(6):
    c0 = 60 + k * 50
    for j in range(25):
        spec[min(63, 30 + j // 2), c0 + j] += 3
sal = np.zeros((8, 10)); sal[2:4, 1:6] = 1
ui.spectrogram_player(spec, duration=5, boxes=[{"t0": 0.7, "t1": 4.2, "f0": 2500, "f1": 5000, "label": "New lead", "verdict": "New lead"}],
                      saliency=sal, title="Synthetic call", key="spec")

ui.suspect_lineup({"Species A": 1.4, "Species B": 1.9, "Species C": 2.3})
pts = [{"x": float(x), "y": float(y), "cluster": f"G{i // 40}" if i % 4 else None, "verdict": "New lead" if i % 5 == 0 else "Needs more evidence"}
       for i, (x, y) in enumerate(rng.normal(size=(120, 2)) + np.repeat([[0, 0], [4, 1], [1, 4]], 40, axis=0))]
st.write("Clicked pattern:", ui.cluster_map(pts, [{"id": "G0", "kind": "Recurring suspect"}, {"id": "G1", "kind": "Emerging pattern"},
                                                  {"id": "G2", "kind": "Environmental artefact"}], height=320))
ui.site_map([{"name": "Site A", "lat": 11.4, "lon": 76.7, "elevation": 2200, "habitat": "shola", "value": 40, "highlight": 3},
             {"name": "Site B", "lat": 11.3, "lon": 76.6, "elevation": 1500, "habitat": "grassland", "value": 18, "highlight": 0}], height=300)
