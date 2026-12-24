"""Multimodal fusion: turn per-detection evidence into one case verdict.

* Evidence for each species is combined across detections and modalities with a
  noisy-OR, weighted by observation quality and by ecological plausibility.
* Missing modalities simply contribute nothing (no imputation of evidence).
* Conflicts: if two modalities name different species *and* either species could
  have produced the other modality's evidence, the case is flagged and resolved
  in favour of the stronger, more plausible evidence. If not (a frog call plus a
  sambar photo), they are treated as co-occurring animals.
* Priority: novelty, recurrence across nights, threat status, ecological anomalies
  and human-disturbance noise raise a case up the investigation queue.
"""
from __future__ import annotations

import numpy as np

from . import VERDICT_KNOWN, VERDICT_NEW, VERDICT_NOISE, VERDICT_UNSURE
from .habitat import HabitatModel

IUCN_BONUS = {"CR": 30, "EN": 22, "VU": 14, "NT": 7}
HUMAN_NOISE = {"chainsaw", "vehicle", "gunshot", "engine", "saw"}


def fuse_case(case_id: str, dets: list[dict], obs: list[dict], hab: HabitatModel) -> dict:
    modalities_present = sorted({o["modality"] for o in obs})
    notes = []
    for m in ("audio", "image"):
        if m not in modalities_present:
            notes.append(f"No {m} evidence for this case; decision rests on the other modalities.")

    # Strict object-level separation: only animal / audio-bio detections enter wildlife fusion
    animal_dets = [d for d in dets if d.get("object_class", "animal") == "animal"]
    human_dets = [d for d in dets if d.get("object_class") == "person"]
    vehicle_dets = [d for d in dets if d.get("object_class") == "vehicle"]
    if human_dets or vehicle_dets:
        notes.append(
            f"Excluded {len(human_dets)} human and {len(vehicle_dets)} vehicle non-target object(s) from wildlife species recognition."
        )

    species_ev: dict[str, dict] = {}
    for d in animal_dets:
        if d["verdict"] == VERDICT_KNOWN:
            w = d["confidence"]
        elif d["verdict"] == VERDICT_UNSURE and d["top_prob"] > 0.4:
            w = 0.3 * d["top_prob"] * d["bio_prob"]
        else:
            continue
        e = species_ev.setdefault(d["top"], {"miss": 1.0, "modalities": set(), "n": 0, "plaus": d.get("plausibility")})
        e["miss"] *= 1 - w
        e["modalities"].add(d["modality"])
        e["n"] += 1
    species = []
    for s, e in species_ev.items():
        raw = 1 - e["miss"]
        plaus = e["plaus"]
        # Soft ecological prior: missing metadata never penalizes strong visual evidence
        prior_mult = 0.85 if plaus is None else (0.55 + 0.45 * float(plaus))
        fused = raw * prior_mult
        species.append({"species_id": s, "common_name": hab.common(s), "scientific_name": hab.scientific(s),
                        "evidence": round(float(fused), 3),
                        "raw_evidence": round(float(raw), 3),
                        "plausibility": round(float(plaus), 2) if plaus is not None else None,
                        "modalities": sorted(e["modalities"]), "detections": e["n"], "iucn": hab.iucn(s)})
    species.sort(key=lambda x: -x["evidence"])

    # conflicts between modalities (wildlife animal detections only)
    conflicts = []
    by_mod = {}
    for d in animal_dets:
        if d["verdict"] in (VERDICT_KNOWN, VERDICT_UNSURE) and d["bio_prob"] > 0.5:
            cur = by_mod.get(d["modality"])
            if cur is None or d["confidence"] > cur["confidence"]:
                by_mod[d["modality"]] = d
    if {"audio", "image"} <= set(by_mod):
        a, i = by_mod["audio"], by_mod["image"]
        if a["top"] != i["top"]:
            sp_mods = {s: str(hab.sp.loc[s, "modalities"]) if s in hab.sp.index else "" for s in (a["top"], i["top"])}
            overlap = "image" in sp_mods[a["top"]] or "audio" in sp_mods[i["top"]]
            if overlap:
                winner = max((a, i), key=lambda d: d["confidence"] * (0.4 + 0.6 * (d.get("plausibility") if d.get("plausibility") is not None else 0.5)))
                conflicts.append(f"Audio suggests {hab.common(a['top'])} but camera suggests {hab.common(i['top'])}; "
                                 f"resolved toward {hab.common(winner['top'])} ({winner['modality']}) on quality-weighted, plausibility-adjusted evidence.")
            else:
                notes.append(f"Audio ({hab.common(a['top'])}) and camera ({hab.common(i['top'])}) point to different animals that can co-occur; both kept.")
        else:
            notes.append(f"Audio and camera agree on {hab.common(a['top'])}: independent confirmation.")

    news = [d for d in animal_dets if d["verdict"] == VERDICT_NEW]
    unsure = [
        d for d in dets
        if d["verdict"] == VERDICT_UNSURE and d.get("object_class", "animal") not in ("person", "vehicle")
    ]
    noise = [d for d in dets if d["verdict"] == VERDICT_NOISE or d.get("object_class") in ("person", "vehicle")]
    known = [s for s in species if s["evidence"] >= 0.3 and any(d["verdict"] == VERDICT_KNOWN and d["top"] == s["species_id"] for d in animal_dets)]
    reason_codes = [f"MISSING_{m.upper()}" for m in ("audio", "image") if m not in modalities_present]

    deadlocked = bool(conflicts and len(species) >= 2 and (species[0]["evidence"] - species[1]["evidence"]) < 0.15)
    if news:
        verdict, conf = VERDICT_NEW, max(d["confidence"] for d in news)
        reason_codes.append("NEW_LEAD_OUTSIDE_RADIUS")
    elif deadlocked:
        verdict, conf = VERDICT_UNSURE, min(0.55, species[0]["evidence"] * 0.8)
        reason_codes.append("MODALITY_CONFLICT_DEADLOCK")
    elif known:
        verdict, conf = VERDICT_KNOWN, known[0]["evidence"]
        reason_codes.append("KNOWN_CALIBRATED")
        if len(modalities_present) > 1 and not conflicts:
            reason_codes.append("MULTIMODAL_CORROBORATED")
    elif unsure:
        verdict, conf = VERDICT_UNSURE, float(np.mean([d["confidence"] for d in unsure]))
        reason_codes.append("AMBIGUOUS_OR_LOW_QUALITY")
    else:
        verdict = VERDICT_NOISE
        conf = float(np.mean([d["confidence"] for d in noise])) if noise else 0.9
        reason_codes.append("NOISE_OR_EMPTY_REJECTED")
    if conflicts:
        conf *= 0.8
        if "MODALITY_CONFLICT_DEADLOCK" not in reason_codes:
            reason_codes.append("CONFLICT_RESOLVED")
    anomalies = [s for s in known if s["plausibility"] is not None and s["plausibility"] < 0.35]
    if anomalies:
        reason_codes.append("ECOLOGICAL_ANOMALY")
    noise_types = sorted({d.get("noise_type") for d in noise if d.get("noise_type")})
    human = sorted(set(noise_types) & HUMAN_NOISE)
    if human:
        reason_codes.append("HUMAN_DISTURBANCE")

    primary_det = max(animal_dets, key=lambda d: d.get("confidence", 0.0)) if animal_dets else (max(dets, key=lambda d: d.get("confidence", 0.0)) if dets else {})
    return {
        "case_id": case_id, "verdict": verdict, "confidence": round(float(conf), 3),
        "species": species, "known_species": [s["species_id"] for s in known],
        "n_new": len(news), "n_unsure": len(unsure), "n_noise": len(noise),
        "n_animals": len(animal_dets), "n_humans": len(human_dets), "n_vehicles": len(vehicle_dets),
        "modalities": modalities_present, "conflicts": conflicts, "notes": notes,
        "reason_codes": reason_codes,
        "ecological_anomaly": bool(anomalies), "anomalies": [s["species_id"] for s in anomalies],
        "noise_types": noise_types, "human_disturbance": human,
        "max_novelty": round(float(max([d["novelty"] for d in animal_dets if d["verdict"] != VERDICT_NOISE] or [0])), 2),
        "bio_category": primary_det.get("bio_category", ""),
        "category_confidence": primary_det.get("category_confidence", 0.0),
        "species_confidence": primary_det.get("species_confidence", 0.0),
        "novelty_confidence": primary_det.get("novelty_confidence", 0.0),
        "recognition_status": primary_det.get("recognition_status", ""),
        "prediction_source": primary_det.get("prediction_source", ""),
    }


def priority(case: dict, dets: list[dict], cluster_kinds: dict[str, str], hab: HabitatModel | None = None) -> tuple[int, str, list[str]]:
    """Compute dynamic, explainable priority (0-100) from evidence, novelty, quality, recurrence & conservation."""
    why: list[str] = []
    factors: dict[str, float] = {}
    v = case["verdict"]
    clusters = {d.get("cluster_id") for d in dets if d.get("cluster_id")}
    kinds = {cluster_kinds.get(c, "") for c in clusters}
    max_q = max([float(d.get("quality", 0.7)) for d in dets] or [0.7])
    top_sp = next((d.get("top") for d in dets if d.get("top")), "")
    sp_iucn = hab.iucn(top_sp) if (hab is not None and top_sp) else "NE"

    if v == VERDICT_NEW:
        src = case.get("prediction_source", "")
        nov = float(case.get("max_novelty", 1.1))
        sp_conf = float(case.get("species_confidence", 0.0))
        if src == "zero_shot_bioclip":
            # Ordinary out-of-reference species gets moderate priority; rises if endangered or uncertain
            base = 22.0 + 10.0 * float(np.clip((nov - 1.0) / 1.5, 0.0, 1.0)) + 12.0 * (1.0 - sp_conf)
            factors["base"] = round(base, 1)
            why.append("out-of-reference taxon candidate")
            iucn_b = IUCN_BONUS.get(sp_iucn, 0)
            if iucn_b:
                base += 0.65 * iucn_b
                factors["conservation_relevance"] = round(0.65 * iucn_b, 1)
                why.append(f"conservation priority ({sp_iucn})")
            s = base + 5.0 * max_q
            factors["quality_signal"] = round(5.0 * max_q, 1)
        else:
            base = 46.0 + 20.0 * float(np.clip((nov - 1.05) / 1.2, 0.0, 1.0)) + 6.0 * max_q
            factors["base"] = round(base, 1)
            s = base
            why.append("unfamiliar biological signal")
    elif v == VERDICT_UNSURE:
        sp_conf = float(case.get("species_confidence", 0.0))
        a_only = [d for d in dets if d.get("object_class", "animal") == "animal"] or dets
        bio_p = max([float(d.get("bio_prob", 0.5)) for d in a_only] or [0.5])
        s = 20.0 + 14.0 * bio_p * (1.0 - sp_conf) + 4.0 * max_q
        factors["base"] = round(s, 1)
        why.append("ambiguous evidence needing verification")
    elif v == VERDICT_KNOWN:
        bonus = max([IUCN_BONUS.get(sp["iucn"], 0) for sp in case["species"] if sp["species_id"] in case["known_species"]] or [0])
        s = 8.0 + bonus + 3.0 * max_q
        factors["base"] = round(8.0 + 3.0 * max_q, 1)
        if bonus:
            factors["conservation_relevance"] = float(bonus)
            why.append("threatened species confirmed")
    else:
        if case.get("n_humans", 0) > 0 or case.get("n_vehicles", 0) > 0:
            s = 4.0
            factors["non_target_log"] = 4.0
            why.append("non-target human or vehicle trigger (zero wildlife discovery priority)")
        else:
            s = 0.0
            factors["base"] = 0.0

    if "Recurring suspect" in kinds:
        s += 20.0
        factors["recurrence"] = 20.0
        why.append("recurs across several days (recurring suspect)")
    elif "Recurring unresolved group" in kinds:
        s += 10.0
        factors["recurrence"] = 10.0
        why.append("unresolved observations recur across several days")
    elif "Emerging pattern" in kinds:
        s += 8.0
        factors["recurrence"] = 8.0
        why.append("part of an emerging cluster")

    if case["ecological_anomaly"]:
        s += 28.0
        factors["ecological_anomaly"] = 28.0
        why.append("species far outside its expected range")
    if case["conflicts"]:
        s += 8.0
        factors["modality_conflict"] = 8.0
        why.append("modalities disagree")
    if len(case.get("modalities") or []) > 1 and not case["conflicts"]:
        s += 5.0
        factors["multimodal_corroboration"] = 5.0
    if case["human_disturbance"]:
        hb = 28.0 if v == VERDICT_NOISE else 6.0
        s += hb
        factors["human_disturbance"] = hb
        why.append(f"human disturbance ({', '.join(case['human_disturbance'])})")

    case["priority_factors"] = factors
    score = int(np.clip(round(s), 0, 100))
    case["wildlife_discovery_priority"] = 0 if (v == VERDICT_NOISE or case.get("n_animals", 0) == 0 and "image" in (case.get("modalities") or []) and "audio" not in (case.get("modalities") or [])) else score
    level = "Critical" if score >= 75 else "High" if score >= 50 else "Medium" if score >= 25 else "Low"
    return score, level, why
