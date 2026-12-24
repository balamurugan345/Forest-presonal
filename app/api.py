"""Optional REST API (pip install fastapi uvicorn python-multipart).

    uvicorn app.api:app --reload
    curl -F file=@data/demo/samples/mystery_call_new_night.wav -F site=S2 -F when="2026-11-12 22:40" localhost:8000/investigate
"""
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, Form, UploadFile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from forest_detective.config import get_config  # noqa: E402
from forest_detective.pipeline import Investigator, _json_default  # noqa: E402
from forest_detective.reasoning import CaseHearing  # noqa: E402

cfg = get_config()
app = FastAPI(title="Forest Detective API")
_inv = None


def inv():
    global _inv
    if _inv is None:
        _inv = Investigator(cfg.out_dir, cfg.data_dir)
    return _inv


@app.get("/cases")
def cases(limit: int = 50, verdict: str | None = None):
    cs = json.loads((cfg.out_dir / "cases.json").read_text())
    if verdict:
        cs = [c for c in cs if c["verdict"] == verdict]
    return [{k: c[k] for k in ("case_id", "verdict", "confidence", "priority_score", "priority_level", "site", "timestamp", "known_species")} for c in cs[:limit]]


@app.get("/cases/{case_id}")
def case(case_id: str):
    return next(c for c in json.loads((cfg.out_dir / "cases.json").read_text()) if c["case_id"] == case_id)


@app.post("/investigate")
async def investigate(file: UploadFile = File(...), site: str = Form("S2"), when: str = Form("2026-11-12 22:00"), hear: bool = Form(False)):
    tmp = Path(tempfile.mkdtemp()) / file.filename
    tmp.write_bytes(await file.read())
    c = inv().investigate(tmp, site, pd.Timestamp(when))
    c.pop("_items", None)
    if hear:
        c["hearing"] = CaseHearing(cfg.llm, cfg.out_dir / "llm_cache.json").hear(c)
    return json.loads(json.dumps(c, default=_json_default))
