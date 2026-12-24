"""Automated tests covering P0/P1 Action Plan requirements:
- Preprocessing (duplicates, missing fields, malformed inputs)
- Multimodal evidence fusion matrix (missing, agreement, conflict, deadlock, co-occurrence, unknown, noise)
- Quantitative simulated fusion benchmark (audio-only vs image-only vs fused)
- Habitat soft prior (must not suppress a genuine New lead)
- LLM CaseHearing JSON schema validation, ML verdict preservation & offline fallback
"""
from __future__ import annotations

import pandas as pd

from forest_detective import VERDICT_KNOWN, VERDICT_NEW, VERDICT_NOISE, VERDICT_UNSURE
from forest_detective.config import LLMConfig
from forest_detective.fusion import fuse_case, priority
from forest_detective.habitat import HabitatModel
from forest_detective.metadata import clean_observations, group_cases
from forest_detective.reasoning import CaseHearing, parse_verdict_json


def _hab() -> HabitatModel:
    sp = pd.DataFrame(
        [
            {
                "species_id": "nilgiri_laughingthrush",
                "common_name": "Nilgiri Laughingthrush",
                "scientific_name": "Montecincla cachinnans",
                "taxon": "bird",
                "modalities": "audio",
                "elev_min_m": 1700,
                "elev_max_m": 2600,
                "habitats": "shola;montane_grassland",
                "activity": "diurnal",
                "active_months": "1-12",
                "iucn": "EN",
                "in_reference_library": True,
                "aliases": "",
            },
            {
                "species_id": "indian_peafowl",
                "common_name": "Indian Peafowl",
                "scientific_name": "Pavo cristatus",
                "taxon": "bird",
                "modalities": "audio;image",
                "elev_min_m": 0,
                "elev_max_m": 1800,
                "habitats": "dry_deciduous;plantation",
                "activity": "crepuscular",
                "active_months": "1-12",
                "iucn": "LC",
                "in_reference_library": True,
                "aliases": "",
            },
            {
                "species_id": "nilgiri_bush_frog",
                "common_name": "Nilgiri Bush Frog",
                "scientific_name": "Raorchestes tinniens",
                "taxon": "amphibian",
                "modalities": "audio",
                "elev_min_m": 1800,
                "elev_max_m": 2600,
                "habitats": "shola",
                "activity": "nocturnal",
                "active_months": "5-11",
                "iucn": "VU",
                "in_reference_library": True,
                "aliases": "",
            },
            {
                "species_id": "sambar",
                "common_name": "Sambar",
                "scientific_name": "Rusa unicolor",
                "taxon": "mammal",
                "modalities": "image",
                "elev_min_m": 0,
                "elev_max_m": 2600,
                "habitats": "shola;dry_deciduous",
                "activity": "nocturnal",
                "active_months": "1-12",
                "iucn": "VU",
                "in_reference_library": True,
                "aliases": "",
            },
        ]
    )
    return HabitatModel(sp, None)


def _det(mod: str, verdict: str, top: str = "", conf: float = 0.85, plaus: float = 0.9, nov: float = 0.6, bio: float = 0.9, prob: float = 0.85, noise_type: str = "") -> dict:
    return {
        "det_id": f"D#{mod}",
        "modality": mod,
        "verdict": verdict,
        "top": top,
        "top_prob": prob,
        "nearest": top or "indian_peafowl",
        "novelty": nov,
        "bio_prob": bio,
        "confidence": conf,
        "plausibility": plaus,
        "noise_type": noise_type,
    }


def test_preprocessing_duplicates_missing_and_malformed():
    sites = pd.DataFrame(
        [
            {"site_id": "S1", "site_name": "Avalanche Shola", "lat": 11.29, "lon": 76.59, "elevation_m": 2050, "habitat": "shola"},
            {"site_id": "S2", "site_name": "Mukurthi Grassland", "lat": 11.37, "lon": 76.52, "elevation_m": 2400, "habitat": "montane_grassland"},
        ]
    )
    sp = _hab().sp.reset_index()
    raw = pd.DataFrame(
        [
            {"File Name": "audio/a1.wav", "Site": "Avalanche Shola", "Recorded At": "01/11/2026 06:15", "Temp": "59 F", "Species": "peacock"},
            {"File Name": "audio/a1.wav", "Site": "Avalanche Shola", "Recorded At": "01/11/2026 06:15", "Temp": "59 F", "Species": "peacock"},  # duplicate
            {"File Name": "images/i1.jpg", "Site": None, "Recorded At": "2026-11-01T06:16:00", "Latitude": 11.371, "Longitude": 76.519, "Temp": "bad_temp", "Species": "sambar?"},
            {"File Name": "audio/bad_ts.wav", "Site": "S1", "Recorded At": "not-a-date", "Temp": "12C", "Species": ""},
        ]
    )
    clean, rep = clean_observations(raw, sites, sp)
    assert rep["duplicates_removed"] == 1
    assert rep["timestamps_unparseable"] == 1
    assert rep["gps_imputed_from_site"] >= 1
    assert rep["sites_from_gps_or_device"] == 1
    assert clean.loc[clean.file == "audio/a1.wav", "temp_c"].iloc[0] == 15.0
    assert clean.loc[clean.file == "images/i1.jpg", "site"].iloc[0] == "S2"
    assert clean.loc[clean.file == "images/i1.jpg", "modality"].iloc[0] == "image"
    cids = group_cases(clean, 3.0)
    assert cids.nunique() == 3


def test_multimodal_fusion_matrix():
    hab = _hab()

    # 1. Clear known audio, image missing
    c1 = fuse_case("C1", [_det("audio", VERDICT_KNOWN, "nilgiri_laughingthrush", conf=0.88)], [{"modality": "audio"}], hab)
    assert c1["verdict"] == VERDICT_KNOWN
    assert "MISSING_IMAGE" in c1["reason_codes"]

    # 2. Clear known image, audio missing
    c2 = fuse_case("C2", [_det("image", VERDICT_KNOWN, "sambar", conf=0.86)], [{"modality": "image"}], hab)
    assert c2["verdict"] == VERDICT_KNOWN
    assert "MISSING_AUDIO" in c2["reason_codes"]

    # 3. Both support same species -> fused > single modality
    c_single = fuse_case("CS", [_det("audio", VERDICT_KNOWN, "indian_peafowl", conf=0.72, plaus=0.9)], [{"modality": "audio"}], hab)
    c_both = fuse_case(
        "CB",
        [
            _det("audio", VERDICT_KNOWN, "indian_peafowl", conf=0.72, plaus=0.9),
            _det("image", VERDICT_KNOWN, "indian_peafowl", conf=0.75, plaus=0.9),
        ],
        [{"modality": "audio"}, {"modality": "image"}],
        hab,
    )
    assert c_both["verdict"] == VERDICT_KNOWN
    assert c_both["confidence"] > c_single["confidence"]
    assert "MULTIMODAL_CORROBORATED" in c_both["reason_codes"]

    # 4a. Audio and image disagree (overlapping modality) with close scores -> deadlock -> Needs more evidence
    c_dead = fuse_case(
        "CD",
        [
            _det("audio", VERDICT_KNOWN, "indian_peafowl", conf=0.70, plaus=0.8),
            _det("image", VERDICT_KNOWN, "sambar", conf=0.69, plaus=0.8),
        ],
        [{"modality": "audio"}, {"modality": "image"}],
        hab,
    )
    assert c_dead["verdict"] == VERDICT_UNSURE
    assert c_dead["conflicts"]
    assert "MODALITY_CONFLICT_DEADLOCK" in c_dead["reason_codes"]

    # 4b. Audio and image disagree (non-overlapping co-occurring: frog call + sambar photo) -> both kept
    c_co = fuse_case(
        "CCO",
        [
            _det("audio", VERDICT_KNOWN, "nilgiri_bush_frog", conf=0.85, plaus=0.9),
            _det("image", VERDICT_KNOWN, "sambar", conf=0.80, plaus=0.9),
        ],
        [{"modality": "audio"}, {"modality": "image"}],
        hab,
    )
    assert c_co["verdict"] == VERDICT_KNOWN
    assert not c_co["conflicts"]
    assert set(c_co["known_species"]) == {"nilgiri_bush_frog", "sambar"}

    # 5. High-quality unknown signal (even with low plausibility) -> New lead, never forced
    c_new = fuse_case("CN", [_det("audio", VERDICT_NEW, "indian_peafowl", conf=0.85, plaus=0.1, nov=1.8)], [{"modality": "audio"}], hab)
    assert c_new["verdict"] == VERDICT_NEW
    sc, _, _ = priority(c_new, [_det("audio", VERDICT_NEW, nov=1.8)], {})
    assert sc >= 55

    # 6. Rain / empty frame vs ambiguous low quality
    c_noise = fuse_case("CNO", [_det("audio", VERDICT_NOISE, conf=0.95, bio=0.05, noise_type="rain")], [{"modality": "audio"}], hab)
    assert c_noise["verdict"] == VERDICT_NOISE
    c_amb = fuse_case("CAMB", [_det("audio", VERDICT_UNSURE, "indian_peafowl", conf=0.45, prob=0.35)], [{"modality": "audio"}], hab)
    assert c_amb["verdict"] == VERDICT_UNSURE


def test_simulated_fusion_improves_confidence():
    hab = _hab()
    # Simulated paired degraded inputs: single weak detection misses >= 0.30 fused threshold,
    # whereas paired audio+image evidence crosses threshold cleanly.
    d_a = _det("audio", VERDICT_UNSURE, "indian_peafowl", conf=0.40, plaus=0.8, prob=0.60, bio=0.70)
    d_i = _det("image", VERDICT_KNOWN, "indian_peafowl", conf=0.48, plaus=0.8, prob=0.70, bio=0.85)
    only_a = fuse_case("SIM-A", [d_a], [{"modality": "audio"}], hab)
    only_i = fuse_case("SIM-I", [d_i], [{"modality": "image"}], hab)
    fused = fuse_case("SIM-F", [d_a, d_i], [{"modality": "audio"}, {"modality": "image"}], hab)
    assert only_a["verdict"] == VERDICT_UNSURE
    assert fused["verdict"] == VERDICT_KNOWN
    assert fused["confidence"] > only_i["confidence"]


def test_llm_guardrails_and_fallback(monkeypatch, tmp_path):
    case = {
        "case_id": "CASE-0001",
        "verdict": VERDICT_NEW,
        "confidence": 0.91,
        "priority_level": "Critical",
        "priority_score": 88,
        "site": "S2",
        "site_name": "Mukurthi Grassland",
        "habitat": "montane_grassland",
        "elevation_m": 2400,
        "timestamp": "2026-11-12 22:40:00",
        "modalities": ["audio"],
        "detections": [_det("audio", VERDICT_NEW, "nilgiri_laughingthrush", conf=0.91, nov=1.75)],
    }

    # Offline fallback
    h_off = CaseHearing(LLMConfig(provider="none", api_key=""), tmp_path / "c1.json")
    r_off = h_off.hear(case)
    assert r_off["source"] == "offline"
    assert r_off["ml_verdict"] == VERDICT_NEW
    assert r_off["case_id"] == "CASE-0001"

    # Invalid LLM schema -> falls back cleanly to deterministic offline report
    h_bad = CaseHearing(LLMConfig(provider="openai", api_key="dummy"), tmp_path / "c2.json")
    monkeypatch.setattr(h_bad, "_call", lambda prompt: "not valid json")
    r_bad = h_bad.hear(case)
    assert r_bad["source"] == "offline"
    assert "schema validation" in (r_bad["error"] or "")
    assert r_bad["ml_verdict"] == VERDICT_NEW

    # Valid LLM response -> parsed + deterministic ml_verdict preserved
    assert parse_verdict_json('```json\n{"verdict":"New lead","confidence":1.4,"priority":"High","headline":"Test","recommended_actions":["Act"]}\n```')["confidence"] == 1.0
    h_ok = CaseHearing(LLMConfig(provider="openai", api_key="dummy"), tmp_path / "c3.json")
    monkeypatch.setattr(
        h_ok,
        "_call",
        lambda prompt: 'Summary\n```json\n{"verdict":"Known species","confidence":0.8,"priority":"High","headline":"Summary","recommended_actions":["Check"]}\n```',
    )
    r_ok = h_ok.hear(case)
    assert r_ok["source"] == "llm"
    assert r_ok["ml_verdict"] == VERDICT_NEW
    assert r_ok["ml_confidence"] == 0.91
