"""Tests for MLP-128 Biological Category Classifier training, calibration, leakage checks, and open-set safety."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forest_detective import VERDICT_KNOWN, VERDICT_NEW, VERDICT_NOISE, VERDICT_UNSURE  # noqa: E402
from forest_detective import image as I  # noqa: E402
from forest_detective.pipeline import Investigator  # noqa: E402
from forest_detective.taxonomy import (  # noqa: E402
    CAT_AMPHIBIANS,
    CAT_BIRDS,
    CAT_INSECTS,
    CAT_MAMMALS,
    CAT_NON_BIO,
    CAT_REPTILES,
)
from scripts.train_mlp128_fixed import compute_cache_fingerprint  # noqa: E402

CANDIDATE_PATH = ROOT / "outputs" / "trained" / "models_mlp128_candidate.joblib"
V2_PATH = ROOT / "outputs" / "trained" / "models_v2.joblib"
REPORTS_DIR = ROOT / "outputs" / "mlp128_training"


def test_embedding_spec_and_canonical_norm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify canonical BioCLIP blend weights and L2 normalization contract."""
    assert I.EMBEDDING_SPEC["backbone"] == "hf-hub:imageomics/bioclip"
    assert I.EMBEDDING_SPEC["dim"] == 512
    assert abs(sum(I.EMBEDDING_SPEC["blend_weights"]) - 1.0) < 1e-6
    assert I.EMBEDDING_SPEC["norm"] == "l2"

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    if not I.is_bioclip_available():
        pytest.skip("BioCLIP weights unavailable offline")

    sample = next((ROOT / "data" / "wildlife_v3" / "images").rglob("*.jpg"), None)
    if sample is None:
        pytest.skip("wildlife_v3 sample image unavailable")

    im = I.load_image(sample)
    vec = I.extract_bioclip_embedding(im, allow_tile_locator=False)
    assert vec.shape == (512,)
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-3

    # Verify crop_features delegates to the same shared extraction path on crops
    crop_im = im.resize((220, 220))
    cvec, _desc = I.crop_features(crop_im, backend="bioclip")
    assert cvec.shape == (512,)
    assert abs(float(np.linalg.norm(cvec)) - 1.0) < 1e-3


def test_embedding_cache_fingerprint_invalidation() -> None:
    """Fingerprint must invalidate whenever manifest order, split, seed, or SHA changes."""
    df = pd.DataFrame(
        [
            {"file_path": "a.jpg", "sha256_verified": "aaa", "biological_category": CAT_BIRDS, "species_id": "s1", "split": "train"},
            {"file_path": "b.jpg", "sha256_verified": "bbb", "biological_category": CAT_MAMMALS, "species_id": "s2", "split": "val"},
        ]
    )
    fp0 = compute_cache_fingerprint(df, seed=42)
    assert fp0 == compute_cache_fingerprint(df, seed=42)
    assert fp0 != compute_cache_fingerprint(df, seed=99)

    df_split = df.copy()
    df_split.loc[1, "split"] = "test"
    assert fp0 != compute_cache_fingerprint(df_split, seed=42)

    df_sha = df.copy()
    df_sha.loc[0, "sha256_verified"] = "zzz"
    assert fp0 != compute_cache_fingerprint(df_sha, seed=42)


def test_calibrated_category_probs_behavior() -> None:
    """Temperature scaling helper must preserve probability axioms and adjust entropy monotonically."""
    class _DummyCatClf:
        classes_ = np.array([CAT_BIRDS, CAT_MAMMALS, CAT_NON_BIO])

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            return np.array([[0.80, 0.15, 0.05]], dtype=np.float32)

    clf = _DummyCatClf()
    vec = np.zeros(512, dtype=np.float32)
    p1 = I.calibrated_category_probs(clf, vec, temperature=1.0)
    assert abs(sum(p1.values()) - 1.0) < 1e-5
    assert abs(p1[CAT_BIRDS] - 0.80) < 1e-4

    p_warm = I.calibrated_category_probs(clf, vec, temperature=2.0)
    assert abs(sum(p_warm.values()) - 1.0) < 1e-5
    assert p_warm[CAT_BIRDS] < p1[CAT_BIRDS]


@pytest.mark.skipif(not (REPORTS_DIR / "split_manifest.csv").exists(), reason="MLP-128 split manifest not generated yet")
def test_dataset_leakage_and_manifest_integrity() -> None:
    """Verify zero cross-split SHA256/group leakage and disjoint unseen test species."""
    df = pd.read_csv(REPORTS_DIR / "split_manifest.csv")
    rep = json.loads((REPORTS_DIR / "dataset_report.json").read_text())
    assert rep["missing_files_removed"] == 0
    assert rep["corrupt_images_removed"] == 0
    assert rep["cross_split_sha256_blocked"] == 0
    assert rep["leaking_groups_detected"] == 0
    assert rep["unseen_species_overlap"] == []
    assert rep["conflicting_species_categories"] == {}

    known_df = df[df["split"] != "test_unseen"]
    assert (known_df.groupby("group_id")["split"].nunique() == 1).all()
    tr_va_sp = set(df[df["split"].isin(["train", "val"])]["species_id"].unique())
    un_sp = set(df[df["split"] == "test_unseen"]["species_id"].unique())
    assert len(tr_va_sp & un_sp) == 0


@pytest.mark.skipif(not CANDIDATE_PATH.exists(), reason="Candidate MLP-128 bundle not built yet")
def test_candidate_bundle_preserves_v2_contract() -> None:
    """Candidate joblib preserves every v2 component and adds calibrated category fields."""
    v2 = joblib.load(V2_PATH)
    cand = joblib.load(CANDIDATE_PATH)
    required_keys = [
        "stage1_detector", "category_clf", "species_clf", "species_temp",
        "image_rec", "audio_rec", "noise_type", "enc_a", "enc_v",
        "bgm", "unknown_bank", "cfg", "species_meta", "training_report",
    ]
    for k in required_keys:
        assert k in v2 and k in cand, f"Missing bundle key: {k}"
    assert "category_temp" in cand and 0.2 <= float(cand["category_temp"]) <= 5.0
    assert "category_min_conf" in cand and 0.25 <= float(cand["category_min_conf"]) <= 0.85
    assert "embedding_spec" in cand
    assert list(cand["species_clf"].classes_) == list(v2["species_clf"].classes_)


@pytest.mark.skipif(not CANDIDATE_PATH.exists(), reason="Candidate MLP-128 bundle not built yet")
def test_end_to_end_scenario_regression(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Validate untouched test & non-target images end-to-end with calibrated MLP-128 candidate."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("YOLO_OFFLINE", "1")
    monkeypatch.setenv("FD_MODEL_BUNDLE", "candidate")
    if not I.is_bioclip_available():
        pytest.skip("BioCLIP offline cache unavailable")

    inv = Investigator(ROOT / "outputs", ROOT / "data" / "demo")
    assert Path(inv.loaded_model_path).name == CANDIDATE_PATH.name

    wdf = pd.read_csv(ROOT / "data" / "wildlife_v3" / "manifest.csv")
    ddf = pd.read_csv(ROOT / "data" / "detection_eval" / "manifest.csv") if (ROOT / "data" / "detection_eval" / "manifest.csv").exists() else pd.DataFrame()

    def _pick_w(species_id: str | None = None, split: str = "test", cat: str | None = None, ir: str | None = None) -> Path | None:
        m = wdf["split"] == split
        if species_id is not None:
            m &= wdf["species_id"] == species_id
        if cat is not None:
            m &= wdf["biological_category"] == cat
        if ir is not None:
            m &= wdf["ir_status"] == ir
        sub = wdf[m]
        if sub.empty:
            return None
        return ROOT / str(sub.iloc[0]["file_path"])

    def _pick_d(scene_type: str) -> Path | None:
        if ddf.empty:
            return None
        sub = ddf[(ddf["split"] == "test") & (ddf["scene_type"] == scene_type)]
        if sub.empty:
            return None
        return ROOT / str(sub.iloc[0]["file_path"])

    results: list[dict[str, Any]] = []

    def _record(name: str, path: Path) -> dict[str, Any]:
        c = inv.investigate(path, site=None, when=None, metadata_source="not_provided")
        d0 = c["detections"][0] if c.get("detections") else {}
        row = {
            "scenario": name,
            "file": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else path.name,
            "verdict": c["verdict"],
            "bio_category": d0.get("bio_category"),
            "top_species": d0.get("top"),
            "category_conf": d0.get("category_confidence"),
            "species_conf": d0.get("species_confidence"),
            "object_classes": [o.get("object_class") for o in c.get("detections", [])],
            "quality": d0.get("quality"),
            "priority": c.get("priority"),
        }
        results.append(row)
        return c

    # 1. Purple Frog (Amphibian) — must not be classified as mammal/elephant
    p_frog = _pick_w(species_id="purple_frog", split="test") or _pick_w(cat=CAT_AMPHIBIANS, split="test")
    if p_frog:
        c = _record("purple_frog_test", p_frog)
        assert c["detections"][0]["bio_category"] == CAT_AMPHIBIANS
        assert c["detections"][0]["top"] != "asian_elephant"

    # 2. Nilgiri Flycatcher (Bird) — must not be classified as mammal
    p_fly = _pick_w(species_id="nilgiri_flycatcher", split="test") or _pick_w(cat=CAT_BIRDS, split="test")
    if p_fly:
        c = _record("nilgiri_flycatcher_test", p_fly)
        assert c["detections"][0]["bio_category"] == CAT_BIRDS

    # 3. Bengal Tiger (Mammal)
    p_tig = _pick_w(species_id="bengal_tiger", split="test") or _pick_w(cat=CAT_MAMMALS, split="test")
    if p_tig:
        c = _record("bengal_tiger_test", p_tig)
        assert c["detections"][0]["bio_category"] == CAT_MAMMALS

    # 4. Reptile
    p_rep = _pick_w(species_id="malabar_pit_viper", split="test") or _pick_w(cat=CAT_REPTILES, split="test")
    if p_rep:
        c = _record("reptile_test", p_rep)
        assert c["detections"][0]["bio_category"] == CAT_REPTILES

    # 5. Insect
    p_ins = _pick_w(species_id="monarch_butterfly", split="test") or _pick_w(species_id="dragonfly", split="test") or _pick_w(cat=CAT_INSECTS, split="test")
    if p_ins:
        c = _record("insect_test", p_ins)
        assert c["detections"][0]["bio_category"] == CAT_INSECTS

    # 6. Empty Forest (from detection_eval test)
    p_emp = _pick_d("empty")
    if p_emp:
        c = _record("empty_forest_test", p_emp)
        assert c["verdict"] in (VERDICT_NOISE, VERDICT_UNSURE)
        assert c["verdict"] != VERDICT_KNOWN

    # 7. Human-only non-target
    p_hum = _pick_d("person")
    if p_hum:
        c = _record("human_only_test", p_hum)
        assert c["verdict"] != VERDICT_KNOWN
        assert any(
            d.get("object_class") == "person" or str(d.get("bio_category", "")).startswith("Non-target") or d.get("bio_category") == CAT_NON_BIO
            for d in c.get("detections", [])
        )

    # 8. Vehicle-only non-target
    p_veh = _pick_d("vehicle")
    if p_veh:
        c = _record("vehicle_only_test", p_veh)
        assert c["verdict"] != VERDICT_KNOWN
        assert any(
            d.get("object_class") == "vehicle" or str(d.get("bio_category", "")).startswith("Non-target") or d.get("bio_category") == CAT_NON_BIO
            for d in c.get("detections", [])
        )

    # 9. Severely blurred wildlife -> low quality, never high-confidence Known Species
    if p_tig:
        blur_p = tmp_path / "blurred_wildlife.jpg"
        with Image.open(p_tig) as bim:
            bim.convert("RGB").filter(ImageFilter.GaussianBlur(radius=14)).save(blur_p, "JPEG")
        c = _record("blurred_wildlife", blur_p)
        assert c["verdict"] != VERDICT_KNOWN

    # 10. Multi-animal detection_eval test frame
    p_mul = _pick_d("multi_animal")
    if p_mul:
        c = _record("multiple_animals_test", p_mul)
        assert len(c.get("detections", [])) >= 1

    # 11. Infrared wildlife test frame
    p_ir = _pick_w(split="test", ir="infrared", cat=CAT_MAMMALS)
    if p_ir:
        c = _record("infrared_wildlife_test", p_ir)
        assert c["detections"][0]["bio_category"] != CAT_BIRDS

    # 12. Unseen species (test_unseen) — never forced into Known Species
    p_un = _pick_w(split="test_unseen")
    if p_un:
        c = _record("unseen_species_test", p_un)
        assert c["verdict"] != VERDICT_KNOWN

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "regression_results.json").write_text(json.dumps({"bundle": CANDIDATE_PATH.name, "scenarios": results}, indent=2))
    assert len(results) >= 8
