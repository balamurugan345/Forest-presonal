"""End-to-end investigation pipeline.

    reference library  ─┬─> audio recogniser (open-set)   ┐
                        ├─> image recogniser (open-set)   │
                        └─> self-supervised encoders      │
    field data ─> clean metadata ─> detections per file ──┴─> plausibility ─> clustering
              ─> cases (site + time window) ─> fusion ─> priority ─> case report

Outputs (in ``out_dir``): cases.json, detections.csv, clusters.csv,
cleaning_report.json, metrics.json (if ground truth exists) and models.joblib
(used by the dashboard to investigate newly uploaded evidence).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.preprocessing import StandardScaler

from . import VERDICT_KNOWN, VERDICT_NEW, VERDICT_NOISE, VERDICT_UNSURE
from . import audio as A
from . import detector as D
from . import image as I
from .config import ROOT, Config, get_config
from .discovery import discover
from .fusion import fuse_case, priority
from .habitat import HabitatModel
from .metadata import clean_observations, group_cases
from .reasoning import offline_report
from .recognizer import LogisticRegression, OpenSetRecognizer
from .ssl import SelfSupervisedEncoder
from .taxonomy import TaxonomyCatalog, infer_family_genus

AUDIO_EXT = {".wav", ".flac", ".ogg", ".mp3"}
IMAGE_EXT = {".jpg", ".jpeg", ".png"}


def log(msg: str, verbose: bool = True) -> None:
    if verbose:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ======================================================================================
# Reference library -> models
# ======================================================================================
def _files(d: Path, exts: set[str]) -> list[Path]:
    return sorted(p for p in d.rglob("*") if p.suffix.lower() in exts) if d.exists() else []


def _image_backend(rec: OpenSetRecognizer | None = None) -> str:
    env = os.environ.get("FD_IMAGE_BACKEND", "").lower()
    if env:
        return env
    if rec is not None and getattr(getattr(rec, "scaler", None), "n_features_in_", 0) == 512:
        return "bioclip"
    return "handcrafted"


def _reference_crop(img: Image.Image, path: Path, backend: str = "", is_background: bool = False) -> Image.Image:
    """Reference images may be labelled crops (use as-is) or full camera-trap frames (crop the animal)."""
    if max(img.size) <= 400 or is_background:
        return img
    md = I.megadetector_detect(path) if os.environ.get("FD_MEGADETECTOR") == "1" else None
    if md:
        return I.crop(img, max(md, key=lambda d: d[1])[0])
    if (backend or _image_backend()) == "bioclip":
        return img
    small = img.copy()
    small.thumbnail((480, 480))
    dets = I._saliency_detect(small, 0.002, 1)
    if not dets:
        return small
    sx, sy = img.size[0] / small.size[0], img.size[1] / small.size[1]
    x0, y0, x1, y1 = dets[0].bbox
    return I.crop(img, (int(x0 * sx), int(y0 * sy), int(x1 * sx), int(y1 * sy)), pad=int(10 * sx))


def build_models(cfg: Config, verbose: bool = True) -> dict:
    ref = cfg.data_dir / "reference"
    acfg = cfg.audio

    # ---- audio ----
    Xa, ya, mels_a = [], [], []
    for sp_dir in sorted(p for p in (ref / "audio").iterdir() if p.is_dir()):
        for f in _files(sp_dir, AUDIO_EXT):
            for y in A.load_audio_windows(f, acfg, max_windows=3):
                an = A.analyse_clip(y, acfg, max_sources=3)
                if not an.sources:
                    continue
                # the dominant source, plus note fragments in the same band (NMF may split a call)
                p0 = an.sources[0].descriptors["peak_hz"]
                for k, src in enumerate(an.sources):
                    if k == 0 or (src.share >= 0.15 and 0.5 < src.descriptors["peak_hz"] / p0 < 2.0):
                        Xa.append(src.features)
                        mels_a.append(src.mel)
                        ya.append(sp_dir.name)
    Xn, yn, mels_n = [], [], []
    for kind_dir in sorted(p for p in (ref / "noise").iterdir() if p.is_dir()):
        for f in _files(kind_dir, AUDIO_EXT):
            for y in A.load_audio_windows(f, acfg, max_windows=2):
                an = A.analyse_clip(y, acfg)
                srcs = an.sources or []
                feats = [s.features for s in srcs] or [A.source_features(an.clean_mel, acfg)[0]]
                Xn += feats
                yn += [kind_dir.name] * len(feats)
                mels_n += [s.mel for s in srcs] or [an.clean_mel]
    log(f"audio reference: {len(Xa)} calls from {len(set(ya))} species, {len(Xn)} noise sources from {len(set(yn))} noise types", verbose)
    audio_rec = OpenSetRecognizer(cfg.openset, "audio").fit(np.array(Xa), np.array(ya), np.array(Xn), seed=cfg.seed)
    nsc = StandardScaler().fit(Xn)
    noise_type = (nsc, LogisticRegression(max_iter=3000, C=0.5).fit(nsc.transform(Xn), yn))

    # ---- images ----
    backend = _image_backend()
    Xi, yi, crops_i, Xb, crops_b = [], [], [], [], []
    for sp_dir in sorted(p for p in (ref / "images").iterdir() if p.is_dir()):
        is_bg = sp_dir.name.startswith("_")
        for f in _files(sp_dir, IMAGE_EXT):
            c = _reference_crop(I.load_image(f), f, backend=backend, is_background=is_bg)
            feat = I.crop_features(c, backend=backend)[0]
            if is_bg:
                Xb.append(feat)
                crops_b.append(c)
            else:
                Xi.append(feat)
                yi.append(sp_dir.name)
                crops_i.append(c)
    log(f"image reference: {len(Xi)} crops from {len(set(yi))} species, {len(Xb)} background crops ({backend})", verbose)
    if backend == "bioclip":
        image_rec = OpenSetRecognizer(
            cfg.openset, "image", C=2.0, pca_dims=48,
            noise_max_bio_prob=0.45, new_min_novelty=1.08,
        ).fit(np.array(Xi), np.array(yi), np.array(Xb), seed=cfg.seed)
    else:
        image_rec = OpenSetRecognizer(
            cfg.openset, "image", C=0.05,
            noise_max_bio_prob=cfg.openset.image_noise_max_bio_prob,
            new_min_novelty=cfg.openset.image_new_min_novelty,
        ).fit(np.array(Xi), np.array(yi), np.array(Xb), seed=cfg.seed)
    return {"audio_rec": audio_rec, "image_rec": image_rec, "noise_type": noise_type,
            "ref_audio_mels": mels_a + mels_n, "ref_audio_labels": ya + ["_noise"] * len(Xn), "ref_audio_feats": np.vstack([Xa, Xn]),
            "ref_crops": crops_i + crops_b, "ref_crop_labels": yi + ["_background"] * len(Xb), "ref_crop_feats": np.vstack([Xi, Xb])}


# ======================================================================================
# Field evidence -> detections
# ======================================================================================
def audio_detections(path: Path, obs: dict, models: dict, cfg: Config) -> tuple[list[dict], list[np.ndarray | None]]:
    rec: OpenSetRecognizer = models["audio_rec"]
    nsc, ntc = models["noise_type"]
    dets: list[dict] = []
    mels: list[np.ndarray | None] = []
    for w, y in enumerate(A.load_audio_windows(path, cfg.audio, max_windows=12)):
        an = A.analyse_clip(y, cfg.audio)
        quality = float(np.clip((an.snr_db - 2) / 12, 0.15, 1.0))
        base = {"obs_id": obs["obs_id"], "file": obs["file"], "modality": "audio", "window": w,
                "quality": round(quality, 2), "snr_db": round(an.snr_db, 1), "quality_flags": ["low SNR"] if quality < 0.4 else []}
        if not an.sources:
            dets.append({**base, "det_id": f"{obs['obs_id']}#w{w}s0", "verdict": VERDICT_NOISE, "confidence": 0.95,
                         "top": "", "top_prob": 0.0, "nearest": "", "novelty": 0.0, "bio_prob": 0.0, "energy": 0.0,
                         "noise_type": "silence", "reasons": ["No energy above the noise floor after spectral gating."],
                         "descriptors": {}})
            mels.append(None)
            continue
        feats_list = [s.features for s in an.sources if s.features is not None]
        if not feats_list:
            continue
        X = np.stack(feats_list)
        for k, (s, p) in enumerate(zip(an.sources, rec.predict(X))):
            p = rec.decide(p, quality)
            d = {**base, "det_id": f"{obs['obs_id']}#w{w}s{k}", **{kk: vv for kk, vv in p.to_dict().items() if kk not in ("probs", "distances")},
                 "probs": p.to_dict()["probs"], "distances": dict(list(p.to_dict()["distances"].items())[:4]),
                 "descriptors": s.descriptors, "share": round(s.share, 2),
                 "time_span_s": [round(w * cfg.audio.clip_seconds + s.t_start, 2), round(w * cfg.audio.clip_seconds + s.t_end, 2)],
                 "freq_span_hz": [round(s.f_low), round(s.f_high)]}
            if p.verdict == VERDICT_NOISE and s.features is not None:
                d["noise_type"] = str(ntc.predict(nsc.transform(s.features[None]))[0])
            dets.append(d)
            mels.append(s.mel)
        _fragment_check([d for d in dets if d.get("window") == w])
    return dets, mels


def _fragment_check(window_dets: list[dict], gap: float = 0.35) -> None:
    """A 'new' source glued in time to a recognised call of species X, and itself nearest to X,
    is most likely a fragment of that call left over by source separation, not a new animal."""
    for d in window_dets:
        if d["verdict"] != VERDICT_NEW:
            continue
        a0, a1 = d["time_span_s"]
        for o in window_dets:
            if o is d or o["verdict"] not in (VERDICT_KNOWN, VERDICT_UNSURE, VERDICT_NEW) or not o.get("time_span_s"):
                continue
            b0, b1 = o["time_span_s"]
            touching = max(a0, b0) - min(a1, b1) < gap
            same = o["top"] == d["nearest"] or o["nearest"] == d["nearest"]
            if touching and same and (o["verdict"] != VERDICT_NEW or o.get("share", 0) > d.get("share", 0)):
                d["verdict"] = VERDICT_UNSURE
                d["confidence"] = 0.5
                d["reasons"] = (d.get("reasons") or []) + [
                    f"Touches a {o['top']} call in the same clip and is closest to {d['nearest']}: probably a fragment of that call."]
                break


def _taxonomy_for(hab: HabitatModel, ref_ids: set[str] | None = None, out_dir: Path | None = None) -> TaxonomyCatalog:
    cache_p = (ROOT / "outputs" / ".bioclip_taxonomy_cache.npz") if out_dir is None else (Path(out_dir) / ".bioclip_taxonomy_cache.npz")
    cat = TaxonomyCatalog.from_species_df(hab.sp.reset_index(), cache_path=cache_p)
    if ref_ids is not None:
        cat.set_reference_species(ref_ids)
    return cat


def _build_candidates(p, taxonomy: TaxonomyCatalog | None, hab: HabitatModel, zs_cands: list[dict], species_cats: dict[str, str] | None) -> list[dict]:
    """Build Top-3 species candidates, separating confirmed reference support from zero-shot hints."""
    def _names(sid: str) -> tuple[str, str]:
        if taxonomy is not None and sid in taxonomy.by_id:
            ent = taxonomy.by_id[sid]
            return ent.common_name, ent.scientific_name
        return hab.common(sid), hab.scientific(sid)

    out: list[dict] = []
    if p.prediction_source == "reference_library" and p.verdict == VERDICT_KNOWN:
        for sid, pr in sorted(p.probs.items(), key=lambda kv: -kv[1])[:3]:
            if species_cats and p.bio_category and species_cats.get(sid) and p.category_probs:
                if p.category_probs.get(p.bio_category, 0.0) >= 0.55 and p.category_probs.get(species_cats[sid], 0.0) < 0.15:
                    continue
            cname, sname = _names(sid)
            out.append({
                "species_id": sid,
                "common_name": cname,
                "scientific_name": sname,
                "category": (species_cats or {}).get(sid, ""),
                "prob": round(float(pr), 4),
                "in_reference_library": True,
                "source": "reference_library",
            })
        if out:
            return out[:3]
    if zs_cands:
        for cand in zs_cands[:3]:
            out.append(cand)
        return out
    for sid, pr in sorted(p.probs.items(), key=lambda kv: -kv[1])[:3]:
        cname, sname = _names(sid)
        out.append({
            "species_id": sid,
            "common_name": cname,
            "scientific_name": sname,
            "category": (species_cats or {}).get(sid, ""),
            "prob": round(float(pr), 4),
            "in_reference_library": True,
            "source": "reference_library",
        })
    return out


def image_detections(
    path: Path,
    obs: dict,
    cam: str,
    bgm: I.BackgroundModel,
    models: dict,
    taxonomy: TaxonomyCatalog | None = None,
    species_cats: dict[str, str] | None = None,
    hab: HabitatModel | None = None,
    live_upload: bool = False,
    v2_bundle: dict | None = None,
) -> tuple[list[dict], list]:
    rec: OpenSetRecognizer = models["image_rec"]
    backend = _image_backend(rec)
    img, orig_size = I.load_image_with_meta(path)
    q = I.quality(img)
    base = {"obs_id": obs["obs_id"], "file": obs["file"], "modality": "image", "quality_flags": q["flags"]}

    use_v2 = (
        live_upload
        and v2_bundle is not None
        and os.environ.get("FD_USE_V2", "1") != "0"
        and I.is_bioclip_available()
        and (backend == "bioclip" or max(img.size) > 260)
    )
    use_bioclip_hierarchy = use_v2 or (backend == "bioclip") or (live_upload and I.is_bioclip_available())

    if use_v2 and v2_bundle is not None:
        rec = v2_bundle["image_rec"]
        backend = "bioclip"
        if "species_meta" in v2_bundle:
            sp_meta = v2_bundle["species_meta"]
            species_cats = {**(species_cats or {}), **dict(zip(sp_meta["species_id"], sp_meta["biological_category"]))}

    W, H = img.size
    enforce_detector = (live_upload or backend == "bioclip") and os.environ.get("FD_USE_DETECTOR", "1") != "0"

    if enforce_detector:
        det_res = D.detect_objects(img, orig_size=orig_size)
        det_info = {
            "backend": det_res.detector.backend,
            "version": det_res.detector.version,
            "available": det_res.detector.available,
            "model_path": det_res.detector.model_path,
            "checksum": det_res.detector.checksum,
            "device": det_res.detector.device,
            "load_ms": det_res.detector.load_ms,
            "infer_ms": det_res.infer_ms,
            "status": det_res.status,
            "used_tiling": det_res.used_tiling,
            "max_raw_conf": det_res.max_raw_conf,
            "orig_size": list(orig_size),
            "input_size": [W, H],
            "error": det_res.error,
        }

        if det_res.status == "DETECTOR_UNAVAILABLE":
            return [{
                **base,
                "det_id": f"{obs['obs_id']}#d0",
                "object_id": "obj0",
                "object_class": "unknown",
                "detector_confidence": 0.0,
                "detector_model": det_res.detector.backend,
                "detector_version": det_res.detector.version,
                "detector_info": det_info,
                "routing_decision": "DETECTOR_UNAVAILABLE",
                "ran_species_classifier": False,
                "verdict": VERDICT_UNSURE,
                "object_verdict": "Detector unavailable",
                "confidence": 0.0,
                "quality": round(q["score"], 2),
                "top": "", "top_prob": 0.0, "nearest": "", "novelty": 0.0, "raw_novelty": 0.0,
                "bio_prob": 0.0, "energy": 0.0,
                "bio_category": "", "category_confidence": 0.0, "category_consistent": True,
                "prediction_source": "detector_unavailable",
                "recognition_status": "Detector unavailable — wildlife classification halted safely",
                "candidates": [], "species_candidates": [], "record_tier": "expert_review",
                "reasons": [f"Mandatory object detector unavailable ({det_res.error}); refused unrestricted whole-frame species naming."],
                "descriptors": {},
            }], [None]

        if det_res.status == "NO_RELIABLE_OBJECT":
            degraded = (q["sharpness"] < 25.0) or (q["brightness"] < 0.08) or (q["contrast"] < 0.04) or (q["score"] < 0.35)
            # Conservative secondary biological check for small reptiles, amphibians, insects & perched birds missed by MegaDetector
            rescued_objs: list[D.DetectedObject] = []
            if not degraded and q["score"] >= 0.45 and use_bioclip_hierarchy and taxonomy is not None and I.is_bioclip_available():
                bc_sec = I._bioclip()
                f_sec = I.extract_bioclip_embedding(img, allow_tile_locator=False)
                zs_sec = taxonomy.predict_category(f_sec, bc_sec)
                bio_sig, _ = taxonomy.biological_signal_score(f_sec, bc_sec)
                st1_ok = True
                d1_animal_p = 0.0
                if v2_bundle is not None and v2_bundle.get("stage1_detector") is not None:
                    det1 = v2_bundle["stage1_detector"]
                    d1_p = det1.predict_proba(f_sec[None])[0]
                    d1_idx = int(np.argmax(d1_p))
                    d1_lbl = str(det1.classes_[d1_idx])
                    if d1_lbl == "animal":
                        d1_animal_p = float(d1_p[d1_idx])
                    elif d1_lbl in ("human", "vehicle", "empty_or_object"):
                        st1_ok = False
                sec_nonbio = float(zs_sec.get("Background and non-biological objects", 0.0))
                sec_bio_only = {ck: cv for ck, cv in zs_sec.items() if ck != "Background and non-biological objects"}
                sec_top_cat = max(sec_bio_only, key=lambda k: sec_bio_only[k])
                sec_top_p = float(sec_bio_only[sec_top_cat])

                mlp_ok = False
                mlp_top_p = 0.0
                if v2_bundle is not None and v2_bundle.get("category_clf") is not None:
                    c_p = I.calibrated_category_probs(
                        v2_bundle["category_clf"], f_sec, temperature=float(v2_bundle.get("category_temp", 1.0))
                    )
                    c_nb = float(c_p.get("Background and non-biological objects", 0.0))
                    c_bio = {ck: cv for ck, cv in c_p.items() if ck != "Background and non-biological objects"}
                    if c_bio:
                        c_top = max(c_bio, key=lambda k: c_bio[k])
                        mlp_top_p = float(c_bio[c_top])
                        mlp_ok = (c_nb < 0.08) and (d1_animal_p >= 0.85) and (c_top in ("Amphibians", "Reptiles", "Insects", "Birds")) and (mlp_top_p >= 0.88)

                zs_ok = (
                    sec_nonbio < 0.25
                    and bio_sig >= 0.72
                    and sec_top_cat in ("Amphibians", "Reptiles", "Insects", "Birds")
                    and sec_top_p >= 0.68
                )
                if st1_ok and (zs_ok or mlp_ok):
                    rescued_objs = [
                        D.DetectedObject(
                            object_id="obj0",
                            object_class="animal",
                            confidence=round(float(min(0.49, 0.55 * max(sec_top_p, mlp_top_p))), 3),
                            bbox=(0, 0, W, H),
                            bbox_norm=(0.0, 0.0, 1.0, 1.0),
                            area_frac=1.0,
                            touches_edge=False,
                            routing="SECONDARY_BIOLOGICAL_CHECK",
                            detector_model="Secondary BioCLIP Organism Check",
                            detector_version="bioclip-sec-v1",
                            tiled=False,
                        )
                    ]
                    det_info["status"] = "SECONDARY_BIOLOGICAL_CHECK"

            if not rescued_objs:
                verdict_empty = VERDICT_UNSURE if degraded else VERDICT_NOISE
                status_empty = (
                    "No reliable object detected (degraded blur or low light)"
                    if degraded else "Empty frame (no animal, person, or vehicle detected)"
                )
                reason_empty = (
                    f"Detector found no reliable object (max raw conf {det_res.max_raw_conf:.2f}) and frame quality is degraded "
                    f"(sharpness {q['sharpness']:.1f}, brightness {q['brightness']:.2f}) — cannot rule out blurred or hidden wildlife."
                    if degraded else
                    f"Empty frame: MegaDetector found no animal, person, or vehicle (max raw conf {det_res.max_raw_conf:.2f}); "
                    "no fabricated bounding boxes or species candidates."
                )
                return [{
                    **base,
                    "det_id": f"{obs['obs_id']}#d0",
                    "object_id": "obj0",
                    "object_class": "empty",
                    "detector_confidence": round(det_res.max_raw_conf, 3),
                    "detector_model": det_res.detector.backend,
                    "detector_version": det_res.detector.version,
                    "detector_info": det_info,
                    "routing_decision": "NO_RELIABLE_OBJECT",
                    "ran_species_classifier": False,
                    "verdict": verdict_empty,
                    "object_verdict": VERDICT_UNSURE if degraded else "Empty frame / Background",
                    "confidence": 0.35 if degraded else round(float(np.clip(1.0 - det_res.max_raw_conf, 0.75, 0.98)), 3),
                    "quality": round(q["score"], 2),
                    "top": "", "top_prob": 0.0, "nearest": "", "novelty": 0.0, "raw_novelty": 0.0,
                    "bio_prob": 0.0, "energy": 0.0,
                    "bio_category": "Background and non-biological objects",
                    "category_confidence": 0.35 if degraded else round(float(np.clip(1.0 - det_res.max_raw_conf, 0.75, 0.98)), 3),
                    "category_consistent": True,
                    "prediction_source": "megadetector_v6",
                    "recognition_status": status_empty,
                    "candidates": [], "species_candidates": [],
                    "noise_type": "" if degraded else "empty frame",
                    "record_tier": "expert_review" if degraded else "rejected_empty",
                    "reasons": [reason_empty],
                    "descriptors": {},
                }], [None]
            found_objs = rescued_objs
        else:
            found_objs = det_res.objects
    else:
        # Synthetic Demo / handcrafted background-model path (not MegaDetector)
        det_info = {
            "backend": "BackgroundModel (demo synthetic)", "version": "demo-bgm",
            "available": True, "model_path": "builtin", "checksum": "", "device": "cpu",
            "load_ms": 0.0, "infer_ms": 0.0, "status": "OK", "used_tiling": False,
            "max_raw_conf": 1.0, "orig_size": list(orig_size), "input_size": [W, H], "error": None,
        }
        bgm_found = bgm.detect(img, cam, full_fallback=(backend == "bioclip"))
        if not bgm_found:
            return [{**base, "det_id": f"{obs['obs_id']}#d0", "object_class": "empty", "verdict": VERDICT_NOISE,
                     "confidence": 0.9, "quality": round(q["score"], 2), "ran_species_classifier": False,
                     "top": "", "top_prob": 0.0, "nearest": "", "novelty": 0.0, "raw_novelty": 0.0, "bio_prob": 0.0,
                     "energy": 0.0, "bio_category": "Background and non-biological objects", "category_confidence": 0.9,
                     "category_consistent": True, "prediction_source": "background_model",
                     "recognition_status": "Environmental noise / non-biological object", "candidates": [],
                     "noise_type": "empty frame", "record_tier": "rejected_empty",
                     "reasons": ["Nothing differs from this camera's background model: empty trigger."],
                     "descriptors": {}, "detector_info": det_info}], [None]
        found_objs = [
            D.DetectedObject(
                object_id=f"obj{idx_b}", object_class="animal", confidence=1.0,
                bbox=fd.bbox, bbox_norm=D.xyxy_to_norm(fd.bbox, W, H),
                area_frac=fd.area_frac, touches_edge=fd.touches_edge,
                routing="ANIMAL", detector_model="BackgroundModel", detector_version="demo-bgm", tiled=False,
            )
            for idx_b, fd in enumerate(bgm_found)
        ]

    bc = I._bioclip() if use_bioclip_hierarchy else None
    dets, crops = [], []
    for k, obj in enumerate(found_objs):
        is_full = obj.bbox == (0, 0, W, H)
        subj_crop = img if is_full else I.crop(img, obj.bbox, pad=6 if enforce_detector else 0)
        sq = I.subject_quality(subj_crop, area_frac=obj.area_frac, touches_edge=obj.touches_edge) if enforce_detector else q

        # Strict Stage-1 Non-Target Routing: Humans & Vehicles NEVER enter wildlife species classifier
        if obj.routing in ("PERSON", "VEHICLE"):
            nt_lbl = "Non-target (Human)" if obj.routing == "PERSON" else "Non-target (Vehicle)"
            nt_noise = "human detected" if obj.routing == "PERSON" else "vehicle detected"
            d_nt = {
                **base,
                "det_id": f"{obs['obs_id']}#d{k}",
                "object_id": obj.object_id,
                "object_class": obj.object_class,
                "detector_confidence": round(obj.confidence, 3),
                "detector_model": obj.detector_model,
                "detector_version": obj.detector_version,
                "detector_info": det_info,
                "routing_decision": obj.routing,
                "ran_species_classifier": False,
                "verdict": VERDICT_NOISE,
                "object_verdict": nt_lbl,
                "confidence": round(obj.confidence, 3),
                "quality": round(sq["score"], 2),
                "quality_flags": sq["flags"],
                "top": "", "top_name": "", "scientific_name": "", "top_prob": 0.0, "nearest": "",
                "novelty": 0.0, "raw_novelty": 0.0, "bio_prob": 0.0, "energy": 0.0,
                "animal_presence_confidence": 0.0,
                "bio_category": nt_lbl,
                "category_confidence": round(obj.confidence, 3),
                "category_consistent": True,
                "species_confidence": 0.0,
                "novelty_confidence": 0.0,
                "taxonomic_family": "", "taxonomic_genus": "", "species_status": "Non-target",
                "prediction_source": "megadetector_v6",
                "recognition_status": f"{nt_lbl} ({obj.confidence:.0%}) — excluded from wildlife species classifier",
                "candidates": [], "species_candidates": [], "probs": {}, "distances": {},
                "noise_type": nt_noise,
                "record_tier": "non_target",
                "reasons": [
                    f"{obj.detector_model} detected {obj.object_class} ({obj.confidence:.0%}); "
                    "routed directly as non-target without wildlife species classification."
                ],
                "descriptors": {"width_px": subj_crop.size[0], "height_px": subj_crop.size[1], "infrared": I.is_ir(subj_crop)},
                "bbox": list(map(int, D.scale_bbox(obj.bbox, (W, H), orig_size) if orig_size != (W, H) else obj.bbox)),
                "bbox_norm": list(obj.bbox_norm),
                "area_frac": obj.area_frac,
            }
            if use_v2 and v2_bundle is not None:
                d_nt["model_version"] = v2_bundle.get("model_version", "v2.0-wildlife-bioclip")
            dets.append(d_nt)
            crops.append(subj_crop)
            continue

        # Animal, Ambiguous Object, or Secondary Biological Check -> Shared canonical BioCLIP features & quality
        c_rec = subj_crop if (enforce_detector or len(found_objs) > 1 or not is_full) else img
        f, desc = I.crop_features(c_rec, backend=backend, loc_box=None)
        quality = float(sq["score"])
        if obj.routing in ("AMBIGUOUS_OBJECT", "SECONDARY_BIOLOGICAL_CHECK"):
            # Uncertain/secondary localization cannot auto-confirm Known Species
            quality = min(quality, 0.44)
        flags = list(sq["flags"]) + (
            ["ambiguous detector confidence"] if obj.routing == "AMBIGUOUS_OBJECT"
            else (["secondary biological rescue (no MD box)"] if obj.routing == "SECONDARY_BIOLOGICAL_CHECK" else [])
        )

        p = rec.predict(f[None])[0]
        p.object_class = "animal"
        zs_cands: list[dict] = []
        cat_probs: dict[str, float] = {}

        if use_v2 and v2_bundle is not None:
            cat_clf = v2_bundle["category_clf"]
            cat_temp = float(v2_bundle.get("category_temp", 1.0))
            cat_probs = I.calibrated_category_probs(cat_clf, f, temperature=cat_temp)
            # Inside confirmed MegaDetector animal crops, ignore background competition unless overwhelming (>0.80)
            if obj.routing == "ANIMAL" and cat_probs.get("Background and non-biological objects", 0.0) < 0.80:
                bio_only = {ck: cv for ck, cv in cat_probs.items() if ck != "Background and non-biological objects"}
                s_bio = sum(bio_only.values()) + 1e-8
                cat_probs = {ck: (cv / s_bio if ck != "Background and non-biological objects" else 0.0) for ck, cv in cat_probs.items()}
            # Soft BioCLIP zero-shot biology reconciliation for out-of-distribution/rare classes
            if bc is not None and taxonomy is not None:
                zs_cat = taxonomy.predict_category(f, bc)
                if obj.routing == "ANIMAL" and zs_cat.get("Background and non-biological objects", 0.0) < 0.80:
                    zb = {ck: cv for ck, cv in zs_cat.items() if ck != "Background and non-biological objects"}
                    s_zb = sum(zb.values()) + 1e-8
                    zs_cat = {ck: (cv / s_zb if ck != "Background and non-biological objects" else 0.0) for ck, cv in zs_cat.items()}
                tr_top = max(cat_probs.values()) if cat_probs else 0.0
                zs_top = max(zs_cat.values()) if zs_cat else 0.0
                # Stronger trained calibrated MLP-128 receives higher weight unless strongly uncertain vs BioCLIP
                w_zs = 0.65 if (zs_top >= 0.70 and tr_top < 0.65) else 0.25
                cat_probs = {
                    ck: (1.0 - w_zs) * cat_probs.get(ck, 0.0) + w_zs * zs_cat.get(ck, 0.0)
                    for ck in set(cat_probs) | set(zs_cat)
                }
            top_cat = max(cat_probs, key=lambda k: cat_probs[k])
            p.bio_category = top_cat
            p.category_probs = cat_probs
            p.category_confidence = float(cat_probs[top_cat])

            sp_clf = v2_bundle.get("species_clf")
            sp_temp = float(v2_bundle.get("species_temp", 1.0))
            if sp_clf is not None and hasattr(sp_clf, "decision_function"):
                lg = sp_clf.decision_function(f[None]) / sp_temp
                lg = lg - lg.max(axis=1, keepdims=True)
                cal_p = np.exp(lg)
                cal_p = (cal_p / cal_p.sum(axis=1, keepdims=True))[0]
                p.probs = {str(sid): float(pv) for sid, pv in zip(sp_clf.classes_, cal_p)}
                j_top = int(np.argmax(cal_p))
                p.top = str(sp_clf.classes_[j_top])
                p.top_prob = float(cal_p[j_top])

            if taxonomy is not None:
                zs_cands = taxonomy.rank_species(f, bc, cat_probs=cat_probs, top_k=3)
                p.candidates = zs_cands
            p.prediction_source = "trained_bioclip_v2"
        elif use_bioclip_hierarchy and bc is not None and taxonomy is not None:
            cat_vec = f if (backend == "bioclip" and len(f) == 512) else bc(I.enhance(c_rec))
            cat_probs = taxonomy.predict_category(cat_vec, bc)
            if obj.routing == "ANIMAL" and cat_probs.get("Background and non-biological objects", 0.0) < 0.80:
                bio_only = {ck: cv for ck, cv in cat_probs.items() if ck != "Background and non-biological objects"}
                s_bio = sum(bio_only.values()) + 1e-8
                cat_probs = {ck: (cv / s_bio if ck != "Background and non-biological objects" else 0.0) for ck, cv in cat_probs.items()}
            top_cat = max(cat_probs, key=lambda k: cat_probs[k])
            p.bio_category = top_cat
            p.category_probs = cat_probs
            p.category_confidence = float(cat_probs[top_cat])
            zs_cands = taxonomy.rank_species(cat_vec, bc, cat_probs=cat_probs, top_k=3)
            p.candidates = zs_cands

        # When animal was localized reliably by MegaDetector (conf >= 0.40), do not reject as empty noise
        if enforce_detector and obj.routing == "ANIMAL" and obj.confidence >= 0.40:
            p.bio_prob = max(p.bio_prob, float(obj.confidence))

        cat_min_conf = float(v2_bundle.get("category_min_conf", 0.42)) if v2_bundle is not None else 0.42
        p = rec.decide(p, quality, species_categories=species_cats, category_min_conf=cat_min_conf)
        if p.verdict == VERDICT_NOISE:
            p.candidates = []
        elif hab is not None:
            p.candidates = _build_candidates(p, taxonomy, hab, zs_cands, species_cats)

        # Hierarchical taxonomic Family / Genus fallback when species cannot be confirmed
        top_sci = ""
        if p.top and taxonomy is not None and p.top in taxonomy.by_id:
            top_sci = taxonomy.by_id[p.top].scientific_name
        elif p.top and hab is not None:
            top_sci = hab.scientific(p.top)
        fam, gen = infer_family_genus(top_sci)
        if p.verdict == VERDICT_KNOWN:
            p.taxonomic_family = fam
            p.taxonomic_genus = gen
            p.species_status = "Confirmed"
        elif p.candidates:
            # Aggregate family evidence across category-consistent Top-3 candidates only
            fam_scores: dict[str, float] = {}
            for cd in p.candidates[:3]:
                if p.bio_category and cd.get("category") and cd["category"] != p.bio_category:
                    continue
                cf_fam, _ = infer_family_genus(cd.get("scientific_name"))
                if cf_fam:
                    fam_scores[cf_fam] = fam_scores.get(cf_fam, 0.0) + float(cd.get("prob", 0.0))
            best_fam = max(fam_scores, key=lambda k: fam_scores[k]) if fam_scores else (fam if (top_sci and fam) else "")
            p.taxonomic_family = f"{best_fam} (tentative)" if best_fam else ""
            p.taxonomic_genus = f"{gen} (tentative)" if (gen and p.species_confidence >= 0.35) else ""
            if p.verdict == VERDICT_NEW:
                p.species_status = "Out-of-reference (Tentative)" if p.prediction_source == "zero_shot_bioclip" else "Unresolved"
            else:
                p.species_status = "Tentative" if p.species_confidence >= 0.35 else "Unresolved"
                if best_fam and p.verdict == VERDICT_UNSURE:
                    p.reasons = (p.reasons or []) + [f"Hierarchical taxonomy: {p.bio_category} · {best_fam} (tentative); species unresolved."]

        if bc is not None and p.verdict in (VERDICT_NEW, VERDICT_UNSURE):
            hint = I.bioclip_visual_hint(subj_crop)
            if hint:
                desc["visual_hint"] = hint

        rec_tier = (
            "confirmed_wildlife" if (p.verdict == VERDICT_KNOWN and quality >= 0.48 and obj.routing == "ANIMAL")
            else ("tentative_wildlife" if p.verdict == VERDICT_NEW
                  else ("expert_review" if p.verdict == VERDICT_UNSURE else "rejected_empty"))
        )

        pd_ = p.to_dict()
        d = {
            **base,
            "det_id": f"{obs['obs_id']}#d{k}",
            "object_id": obj.object_id,
            "object_class": "animal",
            "detector_confidence": round(obj.confidence, 3),
            "detector_model": obj.detector_model,
            "detector_version": obj.detector_version,
            "detector_info": det_info,
            "routing_decision": obj.routing,
            "ran_species_classifier": True,
            **{kk: vv for kk, vv in pd_.items() if kk not in ("probs", "distances")},
            "probs": pd_["probs"],
            "distances": dict(list(pd_["distances"].items())[:4]),
            "quality": round(quality, 2),
            "quality_flags": flags,
            "subject_quality": sq,
            "descriptors": desc,
            "bbox": list(map(int, D.scale_bbox(obj.bbox, (W, H), orig_size) if orig_size != (W, H) else obj.bbox)),
            "bbox_norm": list(obj.bbox_norm),
            "area_frac": obj.area_frac,
            "object_verdict": p.verdict,
            "species_candidates": p.candidates or [],
            "record_tier": rec_tier,
        }
        if use_v2 and v2_bundle is not None:
            d["model_version"] = v2_bundle.get("model_version", "v2.0-wildlife-bioclip")
        if p.verdict == VERDICT_NOISE:
            d["noise_type"] = "empty / non-biological object" if p.bio_category == "Background and non-biological objects" else "vegetation / background motion"
        dets.append(d)
        crops.append(subj_crop)

    # Same-frame multi-animal consistency guard:
    # Avoid slapping a weak out-of-reference species name (e.g. 32% zero-shot guess on a dark/noisy crop)
    # onto another individual of a confirmed high-confidence species in the same frame and category.
    confirmed_by_cat: dict[str, list[dict]] = {}
    for d in dets:
        if (
            d.get("object_class") == "animal"
            and d.get("verdict") == VERDICT_KNOWN
            and d.get("top")
            and float(d.get("species_confidence") or 0.0) >= 0.85
            and d.get("bio_category")
        ):
            confirmed_by_cat.setdefault(str(d["bio_category"]), []).append(d)

    for d in dets:
        if (
            d.get("object_class") != "animal"
            or d.get("verdict") == VERDICT_KNOWN
            or d.get("prediction_source") not in ("zero_shot_bioclip", "open_set_unknown")
            or float(d.get("species_confidence") or 0.0) >= 0.50
        ):
            continue
        cat_peers = confirmed_by_cat.get(str(d.get("bio_category") or ""), [])
        if not cat_peers:
            continue
        d_probs = d.get("probs") or {}
        d_near = str(d.get("nearest") or "")
        best_peer = max(cat_peers, key=lambda p_: float(p_.get("species_confidence") or 0.0))
        peer_sp = str(best_peer["top"])
        peer_prob = float(d_probs.get(peer_sp, 0.0))
        if d_near == peer_sp or peer_prob >= 0.20:
            peer_name = str(best_peer.get("top_name") or (hab.common(peer_sp) if hab else peer_sp))
            old_top = str(d.get("top") or "unresolved")
            d["verdict"] = VERDICT_UNSURE
            d["object_verdict"] = VERDICT_UNSURE
            d["top"] = peer_sp
            d["top_name"] = peer_name
            d["top_prob"] = round(max(peer_prob, float(d.get("top_prob") or 0.0)), 4)
            d["species_confidence"] = round(max(peer_prob, min(0.60, float(d.get("species_confidence") or 0.0))), 4)
            d["species_status"] = "Tentative"
            d["prediction_source"] = "same_frame_consistency"
            d["record_tier"] = "expert_review"
            d["recognition_status"] = f"Consistent with confirmed same-frame {peer_name} (lower-clarity crop)"
            d["reasons"] = list(d.get("reasons") or []) + [
                f"Weak out-of-reference guess ({old_top}) held back: crop lies in the same frame and category "
                f"({d.get('bio_category')}) as high-confidence {peer_name} ({best_peer.get('species_confidence', 0):.0%}) "
                f"and aligns with its reference features (p={peer_prob:.2f}, nearest={d_near})."
            ]

    return dets, crops


# ======================================================================================
# Main run
# ======================================================================================
def run(cfg: Config | None = None, verbose: bool = True, limit: int | None = None) -> dict:
    cfg = cfg or get_config()
    t0 = time.time()
    data, out = cfg.data_dir, cfg.out_dir
    out.mkdir(parents=True, exist_ok=True)
    sites = pd.read_csv(data / "sites.csv")
    species = pd.read_csv(data / "species_reference.csv")
    hab = HabitatModel.from_dir(data)

    log("cleaning metadata", verbose)
    obs, cleaning = clean_observations(pd.read_csv(data / "field" / "observations.csv"), sites, species)
    obs = obs[obs["file"].map(lambda f: (data / "field" / f).exists())].reset_index(drop=True)
    if limit:
        obs = obs.head(limit)
    cleaning["files_found"] = len(obs)

    log("learning from the reference library", verbose)
    models = build_models(cfg, verbose)
    ref_img_ids = set(map(str, models["image_rec"].classes_))
    taxonomy = _taxonomy_for(hab, ref_img_ids, out_dir=out) if _image_backend(models["image_rec"]) == "bioclip" else None
    species_cats = hab.species_categories()

    log("building camera background models", verbose)
    obs["camera"] = obs["device"].fillna(obs["site"]).astype(str)
    frames: dict[str, list[Image.Image]] = {}
    for _, r in obs[obs.modality == "image"].iterrows():
        frames.setdefault(r.camera, []).append(I.load_image(data / "field" / r.file))
    bgm = I.BackgroundModel().fit(frames)
    del frames

    log(f"investigating {len(obs)} field observations", verbose)
    dets, items = [], []
    for _, r in obs.iterrows():
        path = data / "field" / r.file
        o = r.to_dict()
        if r.modality == "audio":
            ds, its = audio_detections(path, o, models, cfg)
        else:
            ds, its = image_detections(
                path, o, r.camera, bgm, models,
                taxonomy=taxonomy, species_cats=species_cats, hab=hab, live_upload=False,
            )
        for d in ds:
            top_id = d.get("top", "")
            near_id = d.get("nearest", "")
            d["top_name"] = (taxonomy.by_id[top_id].common_name if taxonomy and top_id in taxonomy.by_id else hab.common(top_id)) if top_id else ""
            d["scientific_name"] = (taxonomy.by_id[top_id].scientific_name if taxonomy and top_id in taxonomy.by_id else hab.scientific(top_id)) if top_id else ""
            d["nearest_name"] = hab.common(near_id) if near_id else ""
            d.update({"site": r.site, "timestamp": str(r.timestamp), "date": str(r.date), "hour": int(r.hour) if not pd.isna(r.hour) else None,
                      "lat": r.lat, "lon": r.lon})
            if d["verdict"] != VERDICT_NOISE and d.get("top"):
                pl = hab.assess(d["top"], r.elevation_m, r.habitat, r.timestamp, r.lat, r.lon)
                d["plausibility"] = round(pl.score, 3) if pl.score is not None else None
                d["plausibility_notes"] = pl.notes
                d["plausibility_checks"] = {k: round(v, 2) for k, v in pl.checks.items()}
        dets += ds
        items += its
    log(f"{len(dets)} detections", verbose)

    # ---- self-supervised embeddings + discovery ----
    log("training self-supervised encoders on unlabelled observations", verbose)
    rng = np.random.default_rng(cfg.seed)
    a_idx = [i for i, d in enumerate(dets) if d["modality"] == "audio" and items[i] is not None]
    v_idx = [i for i, d in enumerate(dets) if d["modality"] == "image" and items[i] is not None]
    fa = lambda S: A.source_features(S, cfg.audio)[0]
    img_backend = _image_backend(models["image_rec"])
    fi = lambda c: I.crop_features(c, backend=img_backend)[0]
    a_items = [items[i] for i in a_idx] + models["ref_audio_mels"]
    v_items = [items[i] for i in v_idx] + models["ref_crops"]
    a_feats = np.vstack([np.stack([fa(items[i]) for i in a_idx]), models["ref_audio_feats"]]) if a_idx else models["ref_audio_feats"]
    v_feats = np.vstack([np.stack([fi(items[i]) for i in v_idx]), models["ref_crop_feats"]]) if v_idx else models["ref_crop_feats"]
    enc_a = SelfSupervisedEncoder(seed=cfg.seed).fit(a_items, fa, lambda S, g: A.augment_mel(S, g), a_feats)
    enc_v = SelfSupervisedEncoder(seed=cfg.seed).fit(v_items, fi, lambda c, g: I.augment_crop(c, g), v_feats)
    emb = {}
    if a_idx:
        for i, e in zip(a_idx, enc_a.transform(a_feats[: len(a_idx)])):
            emb[i] = e
    if v_idx:
        for i, e in zip(v_idx, enc_v.transform(v_feats[: len(v_idx)])):
            emb[i] = e

    log("clustering unknowns (UMAP + HDBSCAN)", verbose)
    cluster_tables = []
    for mod, prefix in (("audio", "A"), ("image", "V")):
        bio_min = models["audio_rec"].cfg.noise_max_bio_prob if mod == "audio" else models["image_rec"].cfg.noise_max_bio_prob
        idx = [i for i in emb if dets[i]["modality"] == mod and dets[i]["verdict"] in (VERDICT_NEW, VERDICT_UNSURE)
               and dets[i]["bio_prob"] >= bio_min]
        if len(idx) < 3:
            continue
        meta = pd.DataFrame([{k: dets[i].get(k) for k in ("date", "site", "hour", "bio_prob", "novelty", "verdict", "top")} for i in idx])
        labels, xy, table = discover(np.stack([emb[i] for i in idx]), meta, min_cluster_size=max(3, len(idx) // 25), prefix=prefix, seed=cfg.seed)
        for i, lab, p in zip(idx, labels, xy):
            dets[i]["cluster_id"] = f"{prefix}{lab + 1}" if lab >= 0 else None
            dets[i]["umap_x"], dets[i]["umap_y"] = float(p[0]), float(p[1])
        if len(table):
            table["modality"] = mod
            cluster_tables.append(table)
    clusters = pd.concat(cluster_tables, ignore_index=True) if cluster_tables else pd.DataFrame(
        columns=["cluster_id", "size", "distinct_days", "sites", "kind", "modality"])
    cluster_kinds = dict(zip(clusters.cluster_id, clusters.kind))
    cl_lookup = {str(row["cluster_id"]): row for row in clusters.to_dict("records")} if len(clusters) else {}

    # ---- cases ----
    log("fusing evidence into cases", verbose)
    obs["case_id"] = group_cases(obs, cfg.case_window_minutes)
    # renumber chronologically
    order = obs.groupby("case_id")["timestamp"].min().sort_values().index
    ren = {c: f"CASE-{i + 1:04d}" for i, c in enumerate(order)}
    obs["case_id"] = obs["case_id"].map(ren)
    case_of = dict(zip(obs.obs_id, obs.case_id))
    for d in dets:
        d["case_id"] = case_of[d["obs_id"]]
    sl = sites.set_index("site_id")
    cases = []
    for cid, g in obs.groupby("case_id"):
        cdets = [d for d in dets if d["case_id"] == cid]
        first = g.iloc[0]
        case = fuse_case(str(cid), cdets, g.to_dict("records"), hab)
        score, level, why = priority(case, cdets, cluster_kinds)
        cl_ids = [d.get("cluster_id") for d in cdets if d.get("cluster_id") and d["verdict"] in (VERDICT_NEW, VERDICT_UNSURE)]
        mods_new = sorted({d["modality"] for d in cdets if d["verdict"] == VERDICT_NEW})
        suspects = []
        for m in mods_new:
            suspects += hab.candidates_without_reference(first.elevation_m, first.habitat, first.timestamp, m)
        case.update({
            "site": first.site, "site_name": sl.loc[first.site, "site_name"] if first.site in sl.index else first.site,
            "habitat": first.habitat, "elevation_m": None if pd.isna(first.elevation_m) else int(first.elevation_m),
            "lat": float(first.lat), "lon": float(first.lon), "timestamp": str(g.timestamp.min()), "date": str(first.date),
            "hour": int(first.hour) if not pd.isna(first.hour) else None, "temp_c": float(first.temp_c),
            "files": g.file.tolist(), "priority_score": score, "priority_level": level, "priority_reasons": why,
            "cluster": cl_lookup.get(max(set(cl_ids), key=cl_ids.count)) if cl_ids else None,
            "suspects_without_reference": suspects,
            "annotator_labels": [x for x in g.annotator_label.dropna().astype(str).tolist() if x.strip()],
            "detections": cdets,
        })
        if case["cluster"]:
            case["cluster"] = {k: (int(v) if isinstance(v, (np.integer,)) else float(v) if isinstance(v, np.floating) else v)
                               for k, v in case["cluster"].items()}
        case["report"] = offline_report(case)
        cases.append(case)
    cases.sort(key=lambda c: (-c["priority_score"], c["case_id"]))

    # ---- save ----
    det_df = pd.DataFrame([{k: (json.dumps(v, default=str) if isinstance(v, (dict, list)) else v) for k, v in d.items()} for d in dets])
    det_df.to_csv(out / "detections.csv", index=False)
    clusters.to_csv(out / "clusters.csv", index=False)
    obs.to_csv(out / "observations_clean.csv", index=False)
    (out / "cases.json").write_text(json.dumps(cases, indent=1, default=_json_default))
    (out / "cleaning_report.json").write_text(json.dumps(cleaning, indent=1))
    bank = [{"det_id": dets[i]["det_id"], "case_id": dets[i]["case_id"], "cluster_id": dets[i]["cluster_id"],
             "modality": dets[i]["modality"], "date": dets[i]["date"], "site": dets[i]["site"], "emb": emb[i]}
            for i in emb if dets[i].get("cluster_id")]
    joblib.dump({"unknown_bank": bank, "audio_rec": models["audio_rec"], "image_rec": models["image_rec"], "noise_type": models["noise_type"],
                 "enc_a": enc_a, "enc_v": enc_v, "bgm": bgm, "cfg": cfg}, out / "models.joblib", compress=3)
    summary = {
        "n_observations": len(obs), "n_cases": len(cases), "n_detections": len(dets),
        "verdicts": pd.Series([c["verdict"] for c in cases]).value_counts().to_dict(),
        "clusters": len(clusters), "seconds": round(time.time() - t0, 1),
    }
    gt = data / "field" / "ground_truth.csv"
    if gt.exists():
        from .evaluation import evaluate

        metrics = evaluate(det_df, cases, pd.read_csv(gt), obs)
        (out / "metrics.json").write_text(json.dumps(metrics, indent=1, default=_json_default))
        summary["metrics"] = metrics["headline"]
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=_json_default))
    log(f"done in {summary['seconds']} s -> {out}", verbose)
    return summary


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    if isinstance(o, set):
        return sorted(o)
    return str(o)


# ======================================================================================
# Live investigation of a single new file (dashboard / API)
# ======================================================================================
class Investigator:
    """Investigate newly uploaded evidence with the trained models."""

    cfg: Config
    audio_rec: Any
    image_rec: Any
    noise_type: Any
    enc_a: Any
    enc_v: Any
    bgm: I.BackgroundModel
    unknown_bank: list[dict[str, Any]]
    cluster_info: dict[str, Any]
    cluster_kinds: dict[str, str]
    sites: pd.DataFrame
    taxonomy: TaxonomyCatalog | None
    v2_bundle: dict[str, Any] | None = None

    def __init__(self, out_dir: Path, data_dir: Path | None = None):
        out_path = Path(out_dir)
        mfile = out_path / "models_v2.joblib" if (out_path / "models_v2.joblib").exists() else (out_path / "models.joblib")
        b = joblib.load(mfile)
        self.__dict__.update(b)
        self.out_dir = out_path
        self.loaded_model_path = str(mfile.relative_to(ROOT)) if mfile.is_relative_to(ROOT) else str(mfile)
        self.hab = HabitatModel.from_dir(Path(data_dir or self.cfg.data_dir))
        self.species_cats = self.hab.species_categories()
        self.is_synthetic = bool(getattr(self, "is_synthetic", "demo" in str(data_dir or getattr(self.cfg, "data_dir", "")).lower()))
        self.model_version = getattr(
            self,
            "model_version",
            "v1-demo-synthetic" if self.is_synthetic else "v1-real-caltech",
        )
        v2_dir = ROOT / "outputs" / "trained"
        cand_file = v2_dir / "models_mlp128_candidate.joblib"
        v2_file = v2_dir / "models_v2.joblib"
        active_meta_p = v2_dir / "active_model.json"
        bundle_pref = os.environ.get("FD_MODEL_BUNDLE", "").strip().lower()
        selected_v2 = v2_file
        if bundle_pref == "candidate" and cand_file.exists():
            selected_v2 = cand_file
        elif bundle_pref == "v2":
            selected_v2 = v2_file
        elif active_meta_p.exists():
            try:
                am = json.loads(active_meta_p.read_text())
                if am.get("active_bundle") == "models_mlp128_candidate.joblib" and cand_file.exists():
                    selected_v2 = cand_file
            except Exception:
                pass

        if mfile.name not in ("models_v2.joblib", "models_mlp128_candidate.joblib") and selected_v2.exists() and os.environ.get("FD_USE_V2", "1") != "0":
            self.v2_bundle = joblib.load(selected_v2)
            self.loaded_model_path = str(selected_v2.relative_to(ROOT)) if selected_v2.is_relative_to(ROOT) else str(selected_v2)
        elif mfile.name in ("models_v2.joblib", "models_mlp128_candidate.joblib"):
            self.v2_bundle = b
        else:
            self.v2_bundle = None

        ref_src = self.v2_bundle["image_rec"] if self.v2_bundle else self.image_rec
        ref_ids = set(map(str, getattr(ref_src, "classes_", [])))
        self.taxonomy = _taxonomy_for(self.hab, ref_ids, out_dir=self.out_dir)
        if self.v2_bundle and "species_meta" in self.v2_bundle:
            for r in self.v2_bundle["species_meta"].itertuples():
                if r.species_id not in self.taxonomy.by_id:
                    from .taxonomy import TaxonEntry

                    entry = TaxonEntry(
                        species_id=r.species_id,
                        common_name=r.common_name,
                        scientific_name=r.scientific_name,
                        taxon=r.biological_category.lower(),
                        category=r.biological_category,
                        description=r.common_name,
                        in_reference_library=bool(r.in_reference_library),
                    )
                    self.taxonomy.entries.append(entry)
                    self.taxonomy.by_id[r.species_id] = entry
        cl_path = out_path / "clusters.csv"
        cl = pd.read_csv(cl_path) if cl_path.exists() and cl_path.stat().st_size > 5 else pd.DataFrame()
        self.cluster_info = {r["cluster_id"]: r for r in cl.to_dict("records")} if len(cl) else {}
        self.cluster_kinds = {k: v["kind"] for k, v in self.cluster_info.items()}
        sites = pd.read_csv(Path(data_dir or self.cfg.data_dir) / "sites.csv")
        self.sites = sites.set_index("site_id")

    @staticmethod
    def route_record_to_store(case: dict, store_dir: Path | None = None) -> dict[str, list[str]]:
        """Persist observations into separated biodiversity vs non-target storage tiers.

        Never inserts humans, vehicles, empty frames, blurred/low-quality animal crops,
        or unconfirmed zero-shot taxa into confirmed_wildlife.jsonl.
        """
        base_dir = Path(store_dir or (ROOT / "outputs" / "records"))
        base_dir.mkdir(parents=True, exist_ok=True)
        written: dict[str, list[str]] = {}
        dets = case.get("detections") or []
        for d in dets:
            tier = d.get("record_tier")
            if not tier:
                oc = d.get("object_class", "animal")
                if oc in ("person", "vehicle"):
                    tier = "non_target"
                elif oc == "empty" or d.get("verdict") == VERDICT_NOISE:
                    tier = "rejected_observations"
                elif (
                    oc == "animal"
                    and d.get("verdict") == VERDICT_KNOWN
                    and float(d.get("quality", 0.0)) >= 0.48
                    and d.get("prediction_source") == "reference_library"
                ):
                    tier = "confirmed_wildlife"
                elif d.get("verdict") == VERDICT_NEW:
                    tier = "tentative_wildlife"
                else:
                    tier = "expert_review"
            if tier == "rejected_empty":
                tier = "rejected_observations"
            rec_row = {
                "case_id": case.get("case_id"),
                "det_id": d.get("det_id"),
                "timestamp": case.get("timestamp"),
                "site": case.get("site"),
                "object_class": d.get("object_class", "animal"),
                "detector_confidence": d.get("detector_confidence"),
                "bbox": d.get("bbox"),
                "crop_quality": d.get("quality"),
                "bio_category": d.get("bio_category"),
                "top": d.get("top"),
                "species_confidence": d.get("species_confidence"),
                "verdict": d.get("verdict"),
                "object_verdict": d.get("object_verdict"),
                "prediction_source": d.get("prediction_source"),
                "record_tier": tier,
            }
            p_out = base_dir / f"{tier}.jsonl"
            with p_out.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec_row, default=_json_default) + "\n")
            written.setdefault(tier, []).append(str(d.get("det_id")))
        return written

    def investigate(
        self,
        path: Path,
        site: str | None = None,
        when: pd.Timestamp | None = None,
        metadata_source: str | None = None,
        save_records: bool = False,
        enable_web_lookup: bool = False,
    ) -> dict:
        path = Path(path)
        s = self.sites.loc[site] if site and site in self.sites.index else None
        site_row: dict[str, Any] = s.to_dict() if isinstance(s, pd.Series) else (dict(s) if isinstance(s, dict) else {})
        obs = {"obs_id": path.stem, "file": path.name, "modality": "audio" if path.suffix.lower() in AUDIO_EXT else "image"}
        models = {"audio_rec": self.audio_rec, "image_rec": self.image_rec, "noise_type": self.noise_type}
        items: list[Any]
        if obs["modality"] == "audio":
            dets, a_items = audio_detections(path, obs, models, self.cfg)
            items = list(a_items)
        else:
            cams = [k[0] for k in self.bgm.bg if site and (k[0] == site or k[0].endswith(site))]
            dets, items = image_detections(
                path, obs, cams[0] if cams else (site or "upload"), self.bgm, models,
                taxonomy=self.taxonomy, species_cats=self.species_cats, hab=self.hab, live_upload=True,
                v2_bundle=self.v2_bundle,
            )
        has_meta = bool(site_row) or when is not None
        meta_src = metadata_source or ("user_provided" if has_meta else "not_provided")
        for d in dets:
            d.setdefault("plausibility", None)
            top_id = d.get("top", "")
            near_id = d.get("nearest", "")
            d["top_name"] = (self.taxonomy.by_id[top_id].common_name if top_id in self.taxonomy.by_id else self.hab.common(top_id)) if top_id else ""
            d["scientific_name"] = (self.taxonomy.by_id[top_id].scientific_name if top_id in self.taxonomy.by_id else self.hab.scientific(top_id)) if top_id else ""
            d["nearest_name"] = self.hab.common(near_id) if near_id else ""
            d.update({"site": site, "timestamp": str(when) if when is not None else None, "hour": when.hour if when is not None else None})
            if d.get("object_class", "animal") == "animal" and d["verdict"] != VERDICT_NOISE and top_id:
                if has_meta:
                    el_v = site_row.get("elevation_m")
                    hab_v = site_row.get("habitat")
                    lat_v = site_row.get("lat")
                    lon_v = site_row.get("lon")
                    pl = self.hab.assess(
                        top_id,
                        float(el_v) if pd.notna(el_v) else None,
                        str(hab_v) if pd.notna(hab_v) else None,
                        when,
                        float(lat_v) if pd.notna(lat_v) else None,
                        float(lon_v) if pd.notna(lon_v) else None,
                    )
                    d["plausibility"] = round(pl.score, 3) if pl.score is not None else None
                    d["plausibility_notes"] = pl.notes
                else:
                    d["plausibility"] = None
                    d["plausibility_notes"] = ["Ecological validation unavailable — location or timestamp not provided."]
            elif d.get("object_class") == "animal" and d["verdict"] != VERDICT_NOISE and not has_meta:
                d["plausibility"] = None
                d["plausibility_notes"] = ["Ecological validation unavailable — location or timestamp not provided."]
        self._match_clusters(dets, items, obs["modality"])
        case = fuse_case("NEW-EVIDENCE", dets, [obs], self.hab)
        kinds = {c: k for c, k in getattr(self, "cluster_kinds", {}).items()}
        score, level, why = priority(case, dets, kinds, hab=self.hab)
        suspects = []
        if case["verdict"] == VERDICT_NEW and site_row and case.get("n_animals", 0) > 0:
            el_s = site_row.get("elevation_m")
            hab_s = site_row.get("habitat")
            suspects = self.hab.candidates_without_reference(
                float(el_s) if pd.notna(el_s) else None,
                str(hab_s) if pd.notna(hab_s) else None,
                when,
                obs["modality"],
            )

        det_info0 = (dets[0].get("detector_info") if dets else None) or {}
        resolved_mv = dets[0].get("model_version", self.model_version) if dets else self.model_version
        inf_log = {
            "detector_backend": det_info0.get("backend", "none"),
            "detector_version": det_info0.get("version", ""),
            "detector_available": det_info0.get("available", True),
            "detector_status": det_info0.get("status", "OK"),
            "detector_checksum": det_info0.get("checksum", ""),
            "loaded_model_path": self.loaded_model_path,
            "model_version": resolved_mv,
            "orig_size": det_info0.get("orig_size"),
            "input_size": det_info0.get("input_size"),
            "used_tiling": det_info0.get("used_tiling", False),
            "detected_objects": [
                {
                    "object_id": d.get("object_id", f"obj{i}"),
                    "object_class": d.get("object_class", "animal"),
                    "confidence": d.get("detector_confidence"),
                    "bbox": d.get("bbox"),
                    "routing": d.get("routing_decision"),
                    "ran_species_classifier": d.get("ran_species_classifier", True),
                    "record_tier": d.get("record_tier"),
                }
                for i, d in enumerate(dets)
            ],
            "final_verdict": case["verdict"],
        }
        case.update({
            "site": site,
            "site_name": str(site_row["site_name"]) if site_row.get("site_name") is not None else ("Not provided" if not site else site),
            "habitat": str(site_row["habitat"]) if pd.notna(site_row.get("habitat")) else None,
            "elevation_m": int(float(site_row["elevation_m"])) if pd.notna(site_row.get("elevation_m")) else None,
            "timestamp": str(when) if when is not None else None,
            "metadata_source": meta_src,
            "model_version": resolved_mv,
            "detector_info": det_info0,
            "inference_log": inf_log,
            "priority_score": score, "priority_level": level, "priority_reasons": why,
            "suspects_without_reference": suspects, "detections": dets, "files": [str(path)], "cluster": None,
        })
        cl = [d["cluster_id"] for d in dets if d.get("cluster_id")]
        if cl:
            c = max(set(cl), key=cl.count)
            case["cluster"] = {"cluster_id": c, **self.cluster_info.get(c, {})}
            case["cluster_matches"] = next(d["cluster_matches"] for d in dets if d.get("cluster_id") == c)
        case["report"] = offline_report(case)
        if enable_web_lookup and obs["modality"] == "image" and I.is_bioclip_available():
            wl_target = next(
                (
                    (d, items[idx])
                    for idx, d in enumerate(dets)
                    if d.get("object_class", "animal") == "animal"
                    and d.get("verdict") != VERDICT_KNOWN
                    and idx < len(items)
                    and items[idx] is not None
                ),
                None,
            )
            if wl_target is not None:
                from .web_lookup import search_species_online

                d_wl, crop_wl = wl_target
                if isinstance(crop_wl, Image.Image):
                    bc_wl: Any = I._bioclip()
                    wl_emb = bc_wl(I.enhance(crop_wl))
                    lat_r = site_row.get("lat")
                    lon_r = site_row.get("lon")
                    reg_hint = (
                        "India"
                        if (pd.notna(lat_r) and pd.notna(lon_r) and 6.0 <= float(lat_r) <= 36.0 and 68.0 <= float(lon_r) <= 98.0)
                        else ""
                    )
                    case["web_lookup"] = search_species_online(
                        wl_emb,
                        bc_wl,
                        bio_category=str(d_wl.get("bio_category") or ""),
                        seed_candidates=d_wl.get("candidates"),
                        region_hint=reg_hint,
                        force_online=True,
                    )
        if save_records:
            case["stored_tiers"] = self.route_record_to_store(case, self.out_dir / "records")
        case["_items"] = items
        return case

    def _match_clusters(self, dets: list[dict], items: list, modality: str, k: int = 5) -> None:
        """Link new unknown evidence to genuine unknown clusters strictly on credible wildlife embeddings."""
        # Never attribute synthetic Demo clusters to real live uploaded images
        if modality == "image" and (self.is_synthetic or self.v2_bundle is not None):
            for d in dets:
                if d.get("object_class", "animal") == "animal" and d["verdict"] in (VERDICT_NEW, VERDICT_UNSURE):
                    d["cluster_isolated"] = True
            return
        bank = [b for b in getattr(self, "unknown_bank", []) if b["modality"] == modality]
        if not bank:
            return
        E = np.stack([b["emb"] for b in bank])
        enc = self.enc_a if modality == "audio" else self.enc_v
        img_backend = _image_backend(self.image_rec)
        for d, it in zip(dets, items):
            if it is None or d.get("object_class", "animal") != "animal" or d["verdict"] not in (VERDICT_NEW, VERDICT_UNSURE):
                continue
            if float(d.get("quality", 1.0)) < 0.40:
                continue
            f = A.source_features(it, self.cfg.audio)[0] if modality == "audio" else I.crop_features(it, backend=img_backend)[0]
            sims = E @ enc.transform(f[None])[0]
            top = np.argsort(-sims)[:k]
            thr = 0.90 if modality == "audio" else 0.88
            det_cat = d.get("bio_category", "")
            votes = [
                bank[j]["cluster_id"]
                for j in top
                if sims[j] >= thr and (not det_cat or not bank[j].get("bio_category") or bank[j].get("bio_category") == det_cat)
            ]
            if len(votes) >= 3 or (len(votes) >= 2 and len(set(votes)) == 1):
                cid = max(set(votes), key=votes.count)
                d["cluster_id"] = cid
                d["cluster_matches"] = [{"case_id": bank[j]["case_id"], "date": bank[j]["date"], "site": bank[j]["site"],
                                         "similarity": round(float(sims[j]), 3)} for j in top if bank[j]["cluster_id"] == cid]
            else:
                d["cluster_isolated"] = True
