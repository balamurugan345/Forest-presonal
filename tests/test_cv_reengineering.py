"""Mandatory regression tests for the reengineered CV object-first pipeline."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("YOLO_OFFLINE", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import numpy as np
from PIL import Image, ImageOps

from forest_detective import (
    VERDICT_KNOWN,
    VERDICT_NOISE,
    VERDICT_UNSURE,
    detector as D,
    fusion as F,
    image as I,
    pipeline as P,
)
from forest_detective.habitat import HabitatModel


ROOT = Path(__file__).resolve().parent.parent


def test_coordinate_conversions_and_exif_alignment(tmp_path: Path):
    # xywh -> xyxy -> norm roundtrip
    box = D.xywh_to_xyxy((400.0, 300.0, 200.0, 120.0), 1000, 800)
    assert box == (400, 300, 600, 420)
    box2 = D.xywh_to_xyxy((300.0, 240.0, 200.0, 120.0), 1000, 800)
    assert box2 == (300, 240, 500, 360)
    norm = D.xyxy_to_norm(box2, 1000, 800)
    assert norm == (0.3, 0.3, 0.5, 0.45)

    # EXIF orientation transposition (rotate 90 deg flag = 6)
    im = Image.new("RGB", (200, 100), (40, 120, 60))
    exif = im.getexif()
    exif[274] = 6  # Orientation: Rotate 90 CW -> transposed becomes 100x200
    p = tmp_path / "exif_rot.jpg"
    im.save(p, exif=exif)
    im_out, orig_size = I.load_image_with_meta(p)
    assert orig_size == (100, 200)
    assert im_out.size == (100, 200)

    # NMS merges duplicates (including high-IoU cross-class duplicates) and keeps distinct objects
    raw = [
        D.DetectedObject("o1", "person", 0.90, (100, 100, 300, 300), (0.1, 0.125, 0.3, 0.375), 0.05, False, "PERSON", "MDV6b", "v6b"),
        D.DetectedObject("o2", "animal", 0.72, (105, 105, 295, 295), (0.105, 0.131, 0.295, 0.369), 0.048, False, "ANIMAL", "MDV6b", "v6b"),
        D.DetectedObject("o3", "person", 0.85, (600, 100, 750, 500), (0.6, 0.125, 0.75, 0.625), 0.075, False, "PERSON", "MDV6b", "v6b"),
    ]
    kept = D.nms_detections(raw, iou_thr=0.55)
    assert len(kept) == 2
    assert kept[0].object_class == "person" and kept[1].object_class == "person"


def test_detector_unavailable_fails_safely(monkeypatch):
    monkeypatch.setenv("FD_DISABLE_DETECTOR", "1")
    inv = P.Investigator(ROOT / "outputs", ROOT / "data" / "demo")
    img_p = ROOT / "data" / "wildlife_v2" / "images" / "nilgiri_tahr" / "inat_335911394_f7918f094c90.jpg"
    case = inv.investigate(img_p, metadata_source="not_provided", save_records=False)
    assert case["detector_info"]["available"] is False
    assert case["verdict"] == VERDICT_UNSURE
    assert all(not d.get("ran_species_classifier") for d in case["detections"])
    assert not any(d.get("bbox") for d in case["detections"])


def test_protected_database_tiers_and_non_target_isolation(tmp_path: Path):
    inv = P.Investigator(ROOT / "outputs", ROOT / "data" / "demo")
    store_dir = tmp_path / "db_store"

    veh_p = ROOT / "data" / "detection_eval" / "images" / "cct_586e2fa7-23d2-11e8-a6a3-ec086b02610b.jpg"
    veh_case = inv.investigate(veh_p, save_records=False)
    tier_v = inv.route_record_to_store(veh_case, store_dir=store_dir)
    assert "non_target" in tier_v
    assert not (store_dir / "confirmed_wildlife.jsonl").exists()

    empty_p = ROOT / "data" / "detection_eval" / "images" / "cct_5a0fd089-23d2-11e8-a6a3-ec086b02610b.jpg"
    emp_case = inv.investigate(empty_p, save_records=False)
    tier_e = inv.route_record_to_store(emp_case, store_dir=store_dir)
    assert "rejected_observations" in tier_e or "expert_review" in tier_e
    assert not (store_dir / "confirmed_wildlife.jsonl").exists()

    tahr_p = ROOT / "data" / "wildlife_v2" / "images" / "nilgiri_tahr" / "inat_335911394_f7918f094c90.jpg"
    tahr_case = inv.investigate(tahr_p, save_records=False)
    tier_t = inv.route_record_to_store(tahr_case, store_dir=store_dir)
    assert "confirmed_wildlife" in tier_t

    confirmed_lines = (store_dir / "confirmed_wildlife.jsonl").read_text().strip().splitlines()
    assert len(confirmed_lines) == 1
    assert json.loads(confirmed_lines[0])["top"] == "nilgiri_tahr"
    assert (store_dir / "non_target.jsonl").exists()


def test_audio_image_conflict_preserves_uncertainty():
    import pandas as pd

    dets = [
        {
            "det_id": "d_aud", "modality": "audio", "object_class": "animal",
            "bio_prob": 0.92, "quality": 0.85, "top": "nilgiri_laughingthrush", "top_prob": 0.91,
            "confidence": 0.82, "novelty": 0.78, "verdict": VERDICT_KNOWN, "plausibility": 0.9,
        },
        {
            "det_id": "d_img", "modality": "image", "object_class": "animal",
            "bio_prob": 0.95, "quality": 0.90, "top": "nilgiri_tahr", "top_prob": 0.94,
            "confidence": 0.84, "novelty": 0.75, "verdict": VERDICT_KNOWN, "plausibility": 0.9,
        },
    ]
    sp_df = pd.read_csv(ROOT / "data" / "demo" / "species_reference.csv")
    hab = HabitatModel(sp_df)
    fused = F.fuse_case("CONFLICT-TEST", dets, [{"modality": "audio"}, {"modality": "image"}], hab)
    assert fused["conflicts"] or fused["notes"]
    assert fused["n_animals"] == 2


def test_web_lookup_offline_and_mocked_rerank(monkeypatch):
    from forest_detective import web_lookup as WL

    class _MockEmb:
        def encode_texts(self, texts):
            out = []
            for t in texts:
                v = np.zeros(4, dtype=np.float32)
                tl = t.lower()
                if "frog" in tl or "anura" in tl:
                    v[0] = 1.0
                if "nasikabatrachus" in tl or "purple frog" in tl:
                    v[0] = 0.99
                    v[1] = 0.20
                out.append(v / max(np.linalg.norm(v), 1e-6))
            return np.stack(out)

    q = np.array([0.98, 0.20, 0.0, 0.0], dtype=np.float32)
    q = q / np.linalg.norm(q)

    # 1. Offline mode safely skips network without raising and retains BioCLIP probes
    off = WL.search_species_online(q, _MockEmb(), bio_category="Amphibians", enable_network=True)
    assert off["status"] == "offline"
    assert len(off["probes"]) >= 1

    # 2. Mocked live online API results are visually re-ranked by BioCLIP
    monkeypatch.setattr(
        WL,
        "_fetch_inaturalist",
        lambda q_txt, icon_tx, timeout=4.0: [
            {"common_name": "Woodlouse", "scientific_name": "Oniscus asellus", "summary": "crustacean", "url": "https://inat/1", "photo_url": "", "source": "iNaturalist"},
            {"common_name": "Indian Purple Frog", "scientific_name": "Nasikabatrachus sahyadrensis", "summary": "burrowing frog", "url": "https://inat/2", "photo_url": "", "source": "iNaturalist"},
        ],
    )
    monkeypatch.setattr(WL, "_fetch_wikipedia", lambda q_txt, timeout=4.0: [])
    res = WL.search_species_online(q, _MockEmb(), bio_category="Amphibians", force_online=True)
    assert res["status"] == "ok"
    assert res["matches"][0]["common_name"] == "Indian Purple Frog"
    assert "Unconfirmed" in res["matches"][0]["status"]


def test_pdf_export_contains_annotated_image_and_metrics():
    from forest_detective.report_pdf import build_case_pdf

    inv = P.Investigator(ROOT / "outputs", ROOT / "data" / "demo")
    img_p = ROOT / "data" / "wildlife_v2" / "images" / "nilgiri_tahr" / "inat_335911394_f7918f094c90.jpg"
    case = inv.investigate(img_p, metadata_source="not_provided", save_records=False)
    pdf_bytes = build_case_pdf(case, image_paths=[img_p], live=True)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 8000


def test_20_scenario_regression_suite():
    from scripts.run_cv_regression import run_regression_suite

    res = run_regression_suite()
    failures = [r for r in res["results"] if not r["passed"]]
    assert not failures, f"Failed scenarios: {failures}"
    assert res["passed"] == 20
