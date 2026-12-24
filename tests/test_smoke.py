"""Fast end-to-end smoke test on a tiny synthetic dataset:  pytest -q"""
import json
import os

os.environ.setdefault("FD_UMAP", "0")

from forest_detective import VERDICTS
from forest_detective.config import get_config
from forest_detective.metadata import parse_temp, parse_timestamps
from forest_detective.pipeline import Investigator, run
from forest_detective.synth import build_demo


def test_helpers():
    import pandas as pd

    assert parse_temp("57.2 F") == 14.0
    assert parse_temp("14.2C") == 14.2
    ts = parse_timestamps(pd.Series(["2026-11-01 10:00:00", "01/11/2026 10:00", "01-Nov-2026 10:00 AM"]))
    assert ts.dt.month.tolist() == [11, 11, 11]


def test_pipeline_end_to_end(tmp_path):
    data, out = tmp_path / "data", tmp_path / "out"
    build_demo(data, seed=3, scale=0.3, verbose=False)
    summary = run(get_config(data_dir=data, out_dir=out), verbose=False)
    assert summary["n_cases"] > 10
    cases = json.loads((out / "cases.json").read_text())
    assert all(c["verdict"] in VERDICTS for c in cases)
    assert all("report" in c and c["report"] for c in cases)
    m = json.loads((out / "metrics.json").read_text())
    assert m["audio"]["noise_rejection_rate"] > 0.6
    inv = Investigator(out, data)
    import pandas as pd

    c = inv.investigate(data / "samples" / "mystery_call_new_night.wav", "S2", pd.Timestamp("2026-11-12 22:40"))
    assert c["verdict"] in VERDICTS
