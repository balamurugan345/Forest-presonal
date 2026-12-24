"""20-scenario end-to-end CV reengineering regression suite for Forest Detective."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("YOLO_OFFLINE", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image, ImageFilter

from forest_detective import (
    VERDICT_KNOWN,
    VERDICT_NEW,
    VERDICT_NOISE,
    VERDICT_UNSURE,
    pipeline as P,
)


def _make_ir_style(src: Path, out: Path) -> Path:
    im = Image.open(src).convert("L").convert("RGB")
    im.save(out, quality=92)
    return out


def _compose_side_by_side(p1: Path, p2: Path, out: Path, pad: int = 36) -> Path:
    im1 = Image.open(p1).convert("RGB")
    im2 = Image.open(p2).convert("RGB")
    th = 420
    im1 = im1.resize((max(180, int(im1.width * th / im1.height)), th))
    im2 = im2.resize((max(180, int(im2.width * th / im2.height)), th))
    canvas = Image.new("RGB", (im1.width + im2.width + pad, th + 24), (24, 28, 24))
    canvas.paste(im1, (0, 12))
    canvas.paste(im2, (im1.width + pad, 12))
    canvas.save(out, quality=92)
    return out


def _make_blurred(src: Path, out: Path, radius: float = 8.5) -> Path:
    im = Image.open(src).convert("RGB").filter(ImageFilter.GaussianBlur(radius=radius))
    im.save(out, quality=90)
    return out


def _make_partial_edge(src: Path, out: Path) -> Path:
    im = Image.open(src).convert("RGB")
    w, h = im.size
    crop = im.crop((int(w * 0.45), int(h * 0.15), w, int(h * 0.85)))
    canvas = Image.new("RGB", (800, 600), (22, 30, 22))
    cw, ch = 260, 240
    crop_r = crop.resize((cw, ch))
    canvas.paste(crop_r, (800 - cw + 40, 180))  # touches right edge (x2 == 800)
    canvas.save(out, quality=90)
    return out


def _make_distant(bg_src: Path, animal_src: Path, out: Path) -> Path:
    bg = Image.open(bg_src).convert("RGB").resize((1280, 960))
    an = Image.open(animal_src).convert("RGB")
    aw, ah = an.size
    small = an.crop((int(aw * 0.15), int(ah * 0.15), int(aw * 0.85), int(ah * 0.85))).resize((110, 90))
    bg.paste(small, (720, 480))
    bg.save(out, quality=92)
    return out


def _make_camera_artifact(empty_src: Path, out: Path) -> Path:
    arr = np.asarray(Image.open(empty_src).convert("RGB")).copy()
    h, w, _ = arr.shape
    # Bright blown-out vertical IR sensor streak + top salt-and-pepper noise
    arr[h // 4 : (3 * h) // 4, w // 2 - 14 : w // 2 + 14, :] = 252
    arr[0:30, :, :] = 15
    Image.fromarray(arr).save(out, quality=90)
    return out


def build_scenarios(sample_dir: Path) -> list[dict[str, Any]]:
    sample_dir.mkdir(parents=True, exist_ok=True)
    w2 = ROOT / "data" / "wildlife_v2" / "images"
    de = ROOT / "data" / "detection_eval" / "images"

    human_ir_src = w2 / "human" / "ov_neg_177417495_0c9f37f7bad3.jpg"
    human_day = w2 / "human" / "ov_neg_129687531_9e670c05e1ec.jpg"
    veh_ir = de / "cct_586e2fa7-23d2-11e8-a6a3-ec086b02610b.jpg"
    veh_day = de / "cct_58b4a995-23d2-11e8-a6a3-ec086b02610b.jpg"
    empty_ir = de / "cct_5a0fd089-23d2-11e8-a6a3-ec086b02610b.jpg"
    empty_day = de / "cct_59a17c2b-23d2-11e8-a6a3-ec086b02610b.jpg"
    tiger = w2 / "bengal_tiger" / "inat_193308705_2f81aaecd742.jpg"
    leopard = w2 / "leopard" / "inat_36297068_cad55c40a6f8.jpg"
    tahr = w2 / "nilgiri_tahr" / "inat_335911394_f7918f094c90.jpg"
    flycatcher = w2 / "nilgiri_flycatcher" / "inat_18773300_eb58ab4808c9.jpg"
    canid = w2 / "coyote" / "lila_ref_585dab3c-23d2-.jpg"
    deer = w2 / "spotted_deer" / "inat_258122871_b1c30cb04dbd.jpg"
    unseen = w2 / "indian_pangolin" / "inat_103713087_19907a8d1a1f.jpg"
    reptile = w2 / "bengal_monitor" / "inat_9285311_bf8097a21d31.jpg"
    bird = w2 / "indian_peafowl" / "inat_18691530_d3c1c6bc0298.jpg"
    veg_shadow = w2 / "empty_forest" / "lila_ref_58e28217-23d2-.jpg"

    human_ir = _make_ir_style(human_ir_src, sample_dir / "s01_human_ir.jpg")
    mixed_p = _compose_side_by_side(human_ir, deer, sample_dir / "s07_human_and_deer.jpg")
    multi_sp = _compose_side_by_side(tahr, flycatcher, sample_dir / "s08_tahr_and_flycatcher.jpg")
    blur_p = _make_blurred(canid, sample_dir / "s13_blurred_canid.jpg")
    partial_p = _make_partial_edge(leopard, sample_dir / "s14_partial_leopard.jpg")
    distant_p = _make_distant(empty_day, deer, sample_dir / "s15_distant_deer.jpg")
    art_p = _make_camera_artifact(empty_ir, sample_dir / "s20_camera_artifact.jpg")

    scenarios: list[dict[str, Any]] = [
        {"id": "S01", "name": "Human-only infrared", "path": human_ir, "gt": "person", "expect": "non_target_person"},
        {"id": "S02", "name": "Human-only daylight", "path": human_day, "gt": "person", "expect": "non_target_person"},
        {"id": "S03", "name": "Vehicle at night (IR)", "path": veh_ir, "gt": "vehicle", "expect": "non_target_vehicle"},
        {"id": "S04", "name": "Vehicle in daylight", "path": veh_day, "gt": "vehicle", "expect": "non_target_vehicle"},
        {"id": "S05", "name": "Empty infrared forest", "path": empty_ir, "gt": "empty", "expect": "empty_or_no_wildlife"},
        {"id": "S06", "name": "Empty daylight forest", "path": empty_day, "gt": "empty", "expect": "empty_or_no_wildlife"},
        {"id": "S07", "name": "Mixed human + animal", "path": mixed_p, "gt": "person+animal", "expect": "mixed_person_and_animal"},
        {"id": "S08", "name": "Multiple species (Tahr + Flycatcher)", "path": multi_sp, "gt": "multi_species", "expect": "multi_animal"},
        {"id": "S09", "name": "Clear Bengal Tiger", "path": tiger, "gt": "bengal_tiger", "expect": "wildlife_mammal_tiger"},
        {"id": "S10", "name": "Clear Leopard", "path": leopard, "gt": "leopard", "expect": "wildlife_mammal_leopard"},
        {"id": "S11", "name": "Nilgiri Tahr", "path": tahr, "gt": "nilgiri_tahr", "expect": "wildlife_mammal_tahr"},
        {"id": "S12", "name": "Nilgiri Flycatcher", "path": flycatcher, "gt": "nilgiri_flycatcher", "expect": "wildlife_bird_flycatcher"},
        {"id": "S13", "name": "Blurred canid", "path": blur_p, "gt": "blurred_animal", "expect": "uncertain_not_confirmed"},
        {"id": "S14", "name": "Partially visible animal", "path": partial_p, "gt": "partial_animal", "expect": "animal_or_uncertain_not_forced_noise"},
        {"id": "S15", "name": "Distant small animal", "path": distant_p, "gt": "small_animal", "expect": "animal_detected"},
        {"id": "S16", "name": "Unknown wildlife (Indian Pangolin)", "path": unseen, "gt": "unseen_wildlife", "expect": "not_forced_known_ref"},
        {"id": "S17", "name": "Reptile (Bengal Monitor)", "path": reptile, "gt": "reptile", "expect": "wildlife_reptile"},
        {"id": "S18", "name": "Bird (Indian Peafowl)", "path": bird, "gt": "indian_peafowl", "expect": "wildlife_bird"},
        {"id": "S19", "name": "Vegetation and shadows", "path": veg_shadow, "gt": "empty_vegetation", "expect": "empty_or_no_wildlife"},
        {"id": "S20", "name": "Camera IR glare artifact", "path": art_p, "gt": "artifact", "expect": "empty_or_no_wildlife"},
    ]
    return scenarios


def _check_expectation(expect: str, case: dict[str, Any]) -> tuple[bool, str]:
    dets = case.get("detections", [])
    n_ani = case.get("n_animals", 0)
    n_hum = case.get("n_humans", 0)
    n_veh = case.get("n_vehicles", 0)
    verdict = case.get("verdict")
    ani_dets = [d for d in dets if d.get("object_class", "animal") == "animal"]
    top_sp = (ani_dets[0].get("top") if ani_dets else None) or case.get("top")
    top_cat = (ani_dets[0].get("bio_category") if ani_dets else None)
    ran_wildlife = any(d.get("ran_species_classifier") for d in dets)

    if expect == "non_target_person":
        ok = (n_hum >= 1) and (n_ani == 0) and (not ran_wildlife) and verdict == VERDICT_NOISE and (case.get("wildlife_discovery_priority", 0) == 0)
        return ok, f"humans={n_hum}, animals={n_ani}, ran_clf={ran_wildlife}, verdict={verdict}"
    if expect == "non_target_vehicle":
        ok = (n_veh >= 1) and (n_ani == 0) and (not ran_wildlife) and verdict == VERDICT_NOISE and (case.get("wildlife_discovery_priority", 0) == 0)
        return ok, f"vehicles={n_veh}, animals={n_ani}, ran_clf={ran_wildlife}, verdict={verdict}"
    if expect == "empty_or_no_wildlife":
        ok = (n_ani == 0) and (not ran_wildlife) and verdict in (VERDICT_NOISE, VERDICT_UNSURE)
        return ok, f"animals={n_ani}, ran_clf={ran_wildlife}, verdict={verdict}"
    if expect == "mixed_person_and_animal":
        person_clean = all(not d.get("ran_species_classifier") for d in dets if d.get("object_class") == "person")
        ok = (n_hum >= 1) and (n_ani >= 1) and person_clean
        return ok, f"humans={n_hum}, animals={n_ani}, person_clean={person_clean}"
    if expect == "multi_animal":
        ok = (n_ani >= 2)
        return ok, f"animals={n_ani}, species={[d.get('top') for d in ani_dets]}"
    if expect == "wildlife_mammal_tiger":
        ok = (n_ani >= 1) and top_cat == "Mammals" and top_sp == "bengal_tiger" and verdict == VERDICT_KNOWN
        return ok, f"cat={top_cat}, top={top_sp}, verdict={verdict}"
    if expect == "wildlife_mammal_leopard":
        ok = (n_ani >= 1) and top_cat == "Mammals" and top_sp == "leopard" and verdict == VERDICT_KNOWN
        return ok, f"cat={top_cat}, top={top_sp}, verdict={verdict}"
    if expect == "wildlife_mammal_tahr":
        ok = (n_ani >= 1) and top_cat == "Mammals" and top_sp == "nilgiri_tahr" and verdict == VERDICT_KNOWN
        return ok, f"cat={top_cat}, top={top_sp}, verdict={verdict}"
    if expect == "wildlife_bird_flycatcher":
        ok = (n_ani >= 1) and top_cat == "Birds" and top_sp == "nilgiri_flycatcher" and verdict == VERDICT_KNOWN
        return ok, f"cat={top_cat}, top={top_sp}, verdict={verdict}"
    if expect == "uncertain_not_confirmed":
        ok = (verdict != VERDICT_KNOWN) and (case.get("record_tier") != "confirmed_wildlife")
        return ok, f"verdict={verdict}, tier={case.get('record_tier')}, qual={ani_dets[0].get('quality') if ani_dets else 'na'}"
    if expect == "animal_or_uncertain_not_forced_noise":
        ok = (n_ani >= 1 or verdict == VERDICT_UNSURE) and (case.get("record_tier") != "confirmed_wildlife" or n_ani >= 1)
        return ok, f"animals={n_ani}, verdict={verdict}, qual={ani_dets[0].get('quality') if ani_dets else 'na'}"
    if expect == "animal_detected":
        ok = (n_ani >= 1) and ran_wildlife
        return ok, f"animals={n_ani}, top={top_sp}, verdict={verdict}"
    if expect == "not_forced_known_ref":
        ok = verdict != VERDICT_KNOWN and (case.get("record_tier") != "confirmed_wildlife")
        return ok, f"verdict={verdict}, top={top_sp}, zero_shot_cands={len(ani_dets[0].get('candidates', [])) if ani_dets else 0}"
    if expect == "wildlife_reptile":
        ok = (n_ani >= 1) and top_cat in ("Reptiles", "Reptiles and amphibians")
        return ok, f"cat={top_cat}, top={top_sp}, verdict={verdict}"
    if expect == "wildlife_bird":
        ok = (n_ani >= 1) and top_cat == "Birds" and top_sp == "indian_peafowl" and verdict == VERDICT_KNOWN
        return ok, f"cat={top_cat}, top={top_sp}, verdict={verdict}"
    return False, f"unknown expectation {expect}"


def run_regression_suite() -> dict[str, Any]:
    out_dir = ROOT / "outputs"
    data_dir = ROOT / "data" / "demo"
    inv = P.Investigator(out_dir=out_dir, data_dir=data_dir)

    scenarios = build_scenarios(ROOT / "outputs" / "trained" / "regression_20_samples")
    rows: list[dict[str, Any]] = []
    n_pass = 0
    for sc in scenarios:
        p = Path(sc["path"])
        case = inv.investigate(p, site=None, when=None, metadata_source="not_provided", save_records=False)
        ok, note = _check_expectation(sc["expect"], case)
        if ok:
            n_pass += 1
        dets = case.get("detections", [])
        rows.append({
            "scenario_id": sc["id"],
            "name": sc["name"],
            "image_path": str(p.relative_to(ROOT)),
            "ground_truth": sc["gt"],
            "expected": sc["expect"],
            "passed": ok,
            "note": note,
            "n_objects": case.get("n_objects"),
            "n_animals": case.get("n_animals"),
            "n_humans": case.get("n_humans"),
            "n_vehicles": case.get("n_vehicles"),
            "verdict": case.get("verdict"),
            "record_tier": case.get("record_tier"),
            "wildlife_discovery_priority": case.get("wildlife_discovery_priority"),
            "detected_objects": [
                {
                    "object_id": d.get("object_id"),
                    "class": d.get("object_class"),
                    "det_conf": d.get("detector_confidence"),
                    "bbox": d.get("bbox"),
                    "quality": d.get("quality"),
                    "bio_category": d.get("bio_category"),
                    "species_top": d.get("top"),
                    "taxonomic_family": d.get("taxonomic_family"),
                    "verdict": d.get("verdict"),
                    "ran_species_classifier": d.get("ran_species_classifier"),
                }
                for d in dets
            ],
        })

    summary = {
        "total": len(rows),
        "passed": n_pass,
        "failed": len(rows) - n_pass,
        "detector": rows[0]["detected_objects"][0].get("class") if rows and rows[0]["detected_objects"] else None,
        "results": rows,
    }
    out_json = ROOT / "outputs" / "trained" / "regression_20_results.json"
    out_json.write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    res = run_regression_suite()
    for r in res["results"]:
        mark = "PASS" if r["passed"] else "FAIL"
        print(f"[{mark}] {r['scenario_id']} {r['name']}: {r['note']}")
    print(f"\nRegression summary: {res['passed']}/{res['total']} passed.")
