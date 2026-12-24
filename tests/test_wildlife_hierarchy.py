"""Regression tests for hierarchical category recognition, zero-shot BioCLIP, and open-set safety."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forest_detective import VERDICT_KNOWN, VERDICT_NEW, VERDICT_NOISE, VERDICT_UNSURE  # noqa: E402
from forest_detective import image as I  # noqa: E402
from forest_detective.config import OpenSetConfig  # noqa: E402
from forest_detective.fusion import fuse_case, priority  # noqa: E402
from forest_detective.habitat import HabitatModel  # noqa: E402
from forest_detective.pipeline import Investigator  # noqa: E402
from forest_detective.recognizer import OpenSetRecognizer, Prediction  # noqa: E402
from forest_detective.taxonomy import CAT_BIRDS, CAT_MAMMALS, CAT_NON_BIO, TaxonomyCatalog  # noqa: E402


def test_bird_to_mammal_blocked_and_zero_shot_ranked() -> None:
    """A bird image must never be forced or accepted into a mammal reference species."""
    rec = OpenSetRecognizer(OpenSetConfig(), "image")
    species_cats = {
        "nilgiri_tahr": CAT_MAMMALS,
        "gaur": CAT_MAMMALS,
        "sambar": CAT_MAMMALS,
        "indian_peafowl": CAT_BIRDS,
    }
    p = Prediction(
        bio_prob=0.92,
        probs={"nilgiri_tahr": 0.48, "gaur": 0.22, "sambar": 0.16, "indian_peafowl": 0.14},
        top="nilgiri_tahr",
        top_prob=0.48,
        novelty=0.95,
        nearest="nilgiri_tahr",
        energy=-2.1,
        distances={"nilgiri_tahr": 0.95, "gaur": 1.12, "sambar": 1.20, "indian_peafowl": 1.25},
        bio_category=CAT_BIRDS,
        category_probs={CAT_BIRDS: 0.91, CAT_MAMMALS: 0.05, CAT_NON_BIO: 0.04},
        category_confidence=0.91,
        candidates=[
            {
                "species_id": "nilgiri_flycatcher",
                "common_name": "Nilgiri Flycatcher",
                "scientific_name": "Eumyias albicaudatus",
                "category": CAT_BIRDS,
                "prob": 0.64,
                "in_reference_library": False,
                "source": "zero_shot_bioclip",
            },
            {
                "species_id": "indian_peafowl",
                "common_name": "Indian Peafowl",
                "scientific_name": "Pavo cristatus",
                "category": CAT_BIRDS,
                "prob": 0.18,
                "in_reference_library": True,
                "source": "zero_shot_bioclip",
            },
        ],
    )
    out = rec.decide(p, quality=1.0, species_categories=species_cats)
    assert out.category_consistent is False
    assert out.verdict == VERDICT_NEW
    assert out.top == "nilgiri_flycatcher"
    assert out.prediction_source == "zero_shot_bioclip"
    assert "not classified as an undiscovered new species" in " ".join(out.reasons or []).lower()


def test_missing_ecological_metadata_never_fabricated() -> None:
    """Missing site/timestamp returns neutral plausibility without inventing values."""
    hab = HabitatModel.from_dir(ROOT / "data" / "demo")
    pl = hab.assess("nilgiri_tahr", elevation=None, habitat=None, when=None, lat=None, lon=None)
    assert pl.score is None
    assert pl.metadata_provided is False
    assert pl.anomalous is False

    meta_dets: list[dict[str, Any]] = [
        {"det_id": "d0", "modality": "image", "verdict": VERDICT_KNOWN, "confidence": 0.85, "top": "nilgiri_tahr",
         "top_prob": 0.85, "novelty": 0.7, "bio_prob": 0.95, "plausibility": None}
    ]
    meta_obs: list[dict[str, Any]] = [{"modality": "image"}]
    case = fuse_case("NEW-TEST", meta_dets, meta_obs, hab)
    assert case["verdict"] == VERDICT_KNOWN
    assert case["ecological_anomaly"] is False
    assert case["species"][0]["plausibility"] is None


def test_taxonomy_catalog_soft_category_filtering() -> None:
    """Confident Birds category filters mammal entries behind birds without needing BioCLIP weights."""
    class _DummyEmbedder:
        def encode_texts(self, texts):
            # Deterministic orthonormal-like vectors seeded by text
            rng = np.random.default_rng(abs(hash("|".join(texts))) % (2**31))
            m = rng.normal(size=(len(texts), 16)).astype(np.float32)
            return m / np.maximum(np.linalg.norm(m, axis=-1, keepdims=True), 1e-8)

    cat = TaxonomyCatalog.from_species_df(pd.read_csv(ROOT / "data" / "demo" / "species_reference.csv"))
    emb: Any = _DummyEmbedder()
    _, sp_emb = cat.ensure_text_embeddings(emb)
    # Feed exact Nilgiri Flycatcher text vector under a strong Birds category distribution
    idx_fly = next(i for i, e in enumerate(cat.entries) if e.species_id == "nilgiri_flycatcher")
    ranked = cat.rank_species(
        sp_emb[idx_fly],
        emb,
        cat_probs={CAT_BIRDS: 0.90, CAT_MAMMALS: 0.04, CAT_NON_BIO: 0.06},
        top_k=3,
    )
    assert ranked[0]["species_id"] == "nilgiri_flycatcher"
    assert all(r["category"] == CAT_BIRDS for r in ranked)


@pytest.mark.skipif(
    not (ROOT / "data" / "eval_wildlife" / "manifest.json").exists() or not (ROOT / "outputs" / "models.joblib").exists(),
    reason="eval_wildlife benchmark or cached demo model missing",
)
def test_bioclip_live_upload_hierarchy_and_scenarios(monkeypatch: pytest.MonkeyPatch) -> None:
    """End-to-end offline check on independent Nilgiri Flycatcher, multi-animal, blur, empty, and non-bio cases."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    if not I.is_bioclip_available():
        pytest.skip("BioCLIP cache unavailable")

    manifest = {m["slug"]: m for m in json.loads((ROOT / "data" / "eval_wildlife" / "manifest.json").read_text())}
    inv = Investigator(ROOT / "outputs", ROOT / "data" / "demo")

    # Clear out-of-reference zero-shot path (e.g., held-out Malabar Trogon) never forced known
    monkeypatch.setenv("FD_USE_V2", "0")
    inv_legacy = Investigator(ROOT / "outputs", ROOT / "data" / "demo")
    c_fly = inv_legacy.investigate(ROOT / manifest["nilgiri_flycatcher"]["file"], site=None, when=None, metadata_source="not_provided")
    d_fly = c_fly["detections"][0]
    assert c_fly["metadata_source"] == "not_provided"
    assert d_fly["plausibility"] is None
    assert d_fly["bio_category"] == CAT_BIRDS
    assert c_fly["verdict"] != VERDICT_KNOWN
    assert any(cd["species_id"] == "nilgiri_flycatcher" for cd in d_fly["candidates"][:3])
    # Non-saturated probability calibration (Top-1 < 0.96, runner-ups > 0.005)
    assert d_fly["candidates"][0]["prob"] < 0.96
    assert d_fly["candidates"][1]["prob"] > 0.005
    # 4 distinct confidences populated cleanly and zero-shot species_confidence strictly < 1.0
    assert 0.50 <= d_fly["category_confidence"] <= 0.99
    assert 0.20 <= d_fly["species_confidence"] < 0.95
    assert 0.55 <= d_fly["novelty_confidence"] <= 0.98
    assert 0.35 <= c_fly["confidence"] <= 0.95
    # No contradictory undocumented-taxon text or unknown-site deployment recommendations
    rep_low = c_fly["report"].lower()
    assert "undocumented taxon" not in rep_low
    assert "no plausible species without reference data" not in rep_low
    assert "deploy an extra recorder or camera at the same site" not in rep_low
    assert "out-of-reference" in rep_low

    # Default v2.0 production model check: Nilgiri Flycatcher now confirmed in-reference, no V6 cluster leak, dynamic priority/novelty
    monkeypatch.setenv("FD_USE_V2", "1")
    inv = Investigator(ROOT / "outputs", ROOT / "data" / "demo")
    c_fly_v2 = inv.investigate(ROOT / manifest["nilgiri_flycatcher"]["file"], site=None, when=None, metadata_source="not_provided")
    assert c_fly_v2["verdict"] == VERDICT_KNOWN
    assert c_fly_v2["detections"][0]["bio_category"] == CAT_BIRDS
    assert c_fly_v2["detections"][0]["top"] == "nilgiri_flycatcher"
    assert c_fly_v2.get("cluster") is None
    assert isinstance(c_fly_v2.get("priority_factors"), dict)
    assert c_fly_v2["detections"][0]["raw_novelty"] != 1.5

    # Held-out unseen bird (Malabar Trogon) never forced known and never matches synthetic V6 cluster
    c_unseen = inv.investigate(ROOT / manifest["unseen_bird"]["file"], site=None, when=None, metadata_source="not_provided")
    assert c_unseen["verdict"] != VERDICT_KNOWN
    assert c_unseen["detections"][0]["bio_category"] == CAT_BIRDS
    assert c_unseen.get("cluster") is None

    # 2. Heavily blurred flycatcher -> object-first detector sees NO_RELIABLE_OBJECT + low quality -> Needs more evidence
    c_blur = inv.investigate(ROOT / manifest["blurred_wildlife"]["file"], site=None, when=None)
    assert c_blur["verdict"] == VERDICT_UNSURE
    assert c_blur["detections"][0]["bio_category"] in (CAT_BIRDS, CAT_NON_BIO)
    assert c_blur["detections"][0]["quality"] < 0.35
    assert "same site" not in c_blur["report"].lower()

    # 3. Multiple-animal composite -> detects 2 distinct regions with both Birds and Mammals
    c_multi = inv.investigate(ROOT / manifest["multiple_animals"]["file"], site=None, when=None)
    assert len(c_multi["detections"]) == 2
    assert {d["bio_category"] for d in c_multi["detections"]} == {CAT_BIRDS, CAT_MAMMALS}

    # 4. Empty forest & non-biological vehicle -> Noise / false alarm
    c_emp = inv.investigate(ROOT / manifest["empty_forest"]["file"], site=None, when=None)
    assert c_emp["verdict"] == VERDICT_NOISE
    c_car = inv.investigate(ROOT / manifest["non_biological"]["file"], site=None, when=None)
    assert c_car["verdict"] == VERDICT_NOISE


def test_nilgiris_geography_check_and_audio_image_conflict() -> None:
    """Confirmed Nilgiris GPS coordinates softly flag out-of-range Americas taxa without rejecting unknowns."""
    hab = HabitatModel.from_dir(ROOT / "data" / "demo")
    pl_coyote = hab.assess("coyote", elevation=2100, habitat="shola", when="2026-11-10T21:00:00", lat=11.37, lon=76.52)
    assert pl_coyote.metadata_provided is True
    assert pl_coyote.checks.get("geography", 1.0) <= 0.30
    assert any("unexpected in the nilgiris" in n.lower() for n in pl_coyote.notes)

    # Audio-image modality disagreement preserves conflict and avoids overconfident single-species confirmation
    conf_dets: list[dict[str, Any]] = [
        {"det_id": "d0", "modality": "audio", "verdict": VERDICT_KNOWN, "confidence": 0.72, "top": "indian_peafowl",
         "top_prob": 0.78, "novelty": 0.70, "bio_prob": 0.90, "plausibility": 0.85, "bio_category": CAT_BIRDS},
        {"det_id": "d1", "modality": "image", "verdict": VERDICT_KNOWN, "confidence": 0.74, "top": "leopard",
         "top_prob": 0.80, "novelty": 0.65, "bio_prob": 0.92, "plausibility": 0.88, "bio_category": CAT_MAMMALS},
    ]
    conf_obs: list[dict[str, Any]] = [{"modality": "audio"}, {"modality": "image"}]
    case = fuse_case("CONFLICT-TEST", conf_dets, conf_obs, hab)
    assert len(case["conflicts"]) >= 1
    assert any("audio suggests" in c.lower() and "camera suggests" in c.lower() for c in case["conflicts"])


def test_human_and_vehicle_nontarget_images_rejected_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Untouched human/vehicle Stage-1 images from wildlife_v2 test split are rejected or held as non-biological."""
    v2_manifest = ROOT / "data" / "wildlife_v2" / "manifest.csv"
    v2_model = ROOT / "outputs" / "trained" / "models_v2.joblib"
    if not v2_manifest.exists() or not v2_model.exists():
        pytest.skip("wildlife_v2 dataset or models_v2 missing")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("FD_USE_V2", "1")
    df = pd.read_csv(v2_manifest)
    hum_te = df[(df["split"] == "test") & (df["species_id"] == "human")].head(1)
    if hum_te.empty:
        pytest.skip("No human test image in split")
    inv = Investigator(ROOT / "outputs", ROOT / "data" / "demo")
    c_hum = inv.investigate(ROOT / hum_te.iloc[0]["file_path"], site=None, when=None, metadata_source="not_provided")
    assert c_hum["verdict"] != VERDICT_KNOWN
    assert c_hum["detections"][0]["verdict"] in {VERDICT_NOISE, VERDICT_UNSURE}


def test_dynamic_priority_varies_and_not_stuck_at_71() -> None:
    """Different taxa and qualities produce distinct priority scores instead of repeating fixed 61/71."""
    hab = HabitatModel.from_dir(ROOT / "data" / "demo")
    d_zs: list[dict[str, Any]] = [
        {"det_id": "d0", "modality": "image", "verdict": VERDICT_NEW, "confidence": 0.60, "top": "indian_peafowl",
         "top_prob": 0.55, "novelty": 1.48, "bio_prob": 0.90, "quality": 0.95, "prediction_source": "zero_shot_bioclip"}
    ]
    d_unres: list[dict[str, Any]] = [
        {"det_id": "d0", "modality": "image", "verdict": VERDICT_NEW, "confidence": 0.85, "top": "unknown_mammal",
         "top_prob": 0.25, "novelty": 1.95, "bio_prob": 0.96, "quality": 0.95, "prediction_source": "trained_bioclip_v2"}
    ]
    obs_img: list[dict[str, Any]] = [{"modality": "image"}]
    c_zs = fuse_case("P-ZS", d_zs, obs_img, hab)
    c_unres = fuse_case("P-UNRES", d_unres, obs_img, hab)
    sc_zs, _, why_zs = priority(c_zs, d_zs, {}, hab)
    sc_unres, _, _ = priority(c_unres, d_unres, {}, hab)
    assert sc_zs < sc_unres
    assert "out-of-reference" in " ".join(why_zs).lower()
    assert sc_unres != 71
    assert isinstance(c_unres.get("priority_factors"), dict)
