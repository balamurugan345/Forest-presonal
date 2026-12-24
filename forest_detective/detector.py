"""Mandatory genuine object detection layer powered by MegaDetector v6 (YOLOv9c).

Enforces strict object-first routing before any wildlife species recognition:
- PERSON           -> Non-target human observation (never enters BioCLIP species classifier)
- VEHICLE          -> Non-target vehicle observation (never enters BioCLIP species classifier)
- ANIMAL           -> Wildlife crop quality + hierarchical species recognition
- AMBIGUOUS_OBJECT -> Needs more evidence (low detector confidence animal candidate)
- NO_RELIABLE_OBJECT -> Empty frame or blurred/low-light Needs more evidence
- DETECTOR_UNAVAILABLE -> Explicit fail-safe stop (never falls back to whole-frame species guesses)
"""
from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .config import ROOT

DEFAULT_MD_WEIGHTS = ROOT / "outputs" / "trained" / "detectors" / "MDV6b-yolov9c.pt"
MD_CLASS_MAP = {0: "animal", 1: "person", 2: "vehicle"}


@dataclass
class DetectedObject:
    object_id: str
    object_class: str  # "animal" | "person" | "vehicle"
    confidence: float
    bbox: tuple[int, int, int, int]  # XYXY pixel coordinates in loaded image space
    bbox_norm: tuple[float, float, float, float]
    area_frac: float
    touches_edge: bool
    routing: str  # "ANIMAL" | "PERSON" | "VEHICLE" | "AMBIGUOUS_OBJECT"
    detector_model: str
    detector_version: str
    tiled: bool = False


@dataclass
class DetectorStatus:
    available: bool
    backend: str
    version: str
    model_path: str
    checksum: str
    device: str
    load_ms: float
    error: str | None = None


@dataclass
class DetectionResult:
    status: str  # "OK" | "AMBIGUOUS_OBJECT" | "NO_RELIABLE_OBJECT" | "DETECTOR_UNAVAILABLE"
    objects: list[DetectedObject]
    detector: DetectorStatus
    input_size: tuple[int, int]  # (W, H)
    orig_size: tuple[int, int]   # (orig_W, orig_H) before thumbnail scaling
    infer_ms: float = 0.0
    max_raw_conf: float = 0.0
    used_tiling: bool = False
    error: str | None = None


# --------------------------------------------------------------------------------------
# Coordinate & NMS Utilities (explicitly unit-tested)
# --------------------------------------------------------------------------------------
def xywh_to_xyxy(bbox_xywh: tuple[float, float, float, float], W: int, H: int) -> tuple[int, int, int, int]:
    """Convert COCO XYWH pixel coordinates into clamped integer XYXY coordinates."""
    x, y, w, h = bbox_xywh
    x0 = max(0, min(W, int(round(x))))
    y0 = max(0, min(H, int(round(y))))
    x1 = max(x0, min(W, int(round(x + max(0.0, w)))))
    y1 = max(y0, min(H, int(round(y + max(0.0, h)))))
    return (x0, y0, x1, y1)


def xyxy_to_norm(bbox_xyxy: tuple[int, int, int, int], W: int, H: int) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = bbox_xyxy
    w, h = max(1, W), max(1, H)
    return (round(x0 / w, 4), round(y0 / h, 4), round(x1 / w, 4), round(y1 / h, 4))


def scale_bbox(
    bbox: tuple[int, int, int, int],
    src_size: tuple[int, int],
    dst_size: tuple[int, int],
) -> tuple[int, int, int, int]:
    """Map XYXY coordinates accurately between original and resized image dimensions."""
    sw, sh = max(1, src_size[0]), max(1, src_size[1])
    dw, dh = max(1, dst_size[0]), max(1, dst_size[1])
    sx, sy = dw / sw, dh / sh
    x0 = max(0, min(dw, int(round(bbox[0] * sx))))
    y0 = max(0, min(dh, int(round(bbox[1] * sy))))
    x1 = max(x0, min(dw, int(round(bbox[2] * sx))))
    y1 = max(y0, min(dh, int(round(bbox[3] * sy))))
    return (x0, y0, x1, y1)


def bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    ua = max(1, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return float(inter / ua)


def nms_detections(objs: list[DetectedObject], iou_thr: float = 0.45) -> list[DetectedObject]:
    """Class-aware NMS plus high-IoU cross-class duplicate suppression."""
    kept: list[DetectedObject] = []
    for cand in sorted(objs, key=lambda o: -o.confidence):
        suppressed = False
        for prev in kept:
            iou = bbox_iou(cand.bbox, prev.bbox)
            if cand.object_class == prev.object_class and iou >= iou_thr:
                suppressed = True
                break
            # Prevent a lower-confidence duplicate animal box on the same physical person/vehicle
            if iou >= 0.70:
                suppressed = True
                break
        if not suppressed:
            kept.append(cand)
    return kept


def _file_sha256_short(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


@lru_cache(maxsize=2)
def _load_megadetector(weights_str: str) -> tuple[object | None, DetectorStatus]:
    wp = Path(weights_str)
    os.environ.setdefault("YOLO_OFFLINE", "1")
    if os.environ.get("FD_DISABLE_DETECTOR") == "1":
        return None, DetectorStatus(
            available=False, backend="MegaDetector v6 (MDV6b-yolov9c)", version="v6-yolov9c",
            model_path=str(wp), checksum="", device="none", load_ms=0.0,
            error="Detector disabled via FD_DISABLE_DETECTOR=1",
        )
    if not wp.exists():
        return None, DetectorStatus(
            available=False, backend="MegaDetector v6 (MDV6b-yolov9c)", version="v6-yolov9c",
            model_path=str(wp), checksum="", device="none", load_ms=0.0,
            error=f"Weights missing at {wp}",
        )
    t0 = time.perf_counter()
    try:
        import torch
        from ultralytics import YOLO  # type: ignore[import-not-found]

        device = "mps" if (torch.backends.mps.is_available() and os.environ.get("FD_USE_MPS", "0") == "1") else "cpu"
        model = YOLO(str(wp))
        chk = _file_sha256_short(wp)
        load_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return (model, device), DetectorStatus(
            available=True, backend="MegaDetector v6 (MDV6b-yolov9c)", version="v6b-yolov9c",
            model_path=str(wp.relative_to(ROOT)) if wp.is_relative_to(ROOT) else str(wp),
            checksum=chk, device=device, load_ms=load_ms, error=None,
        )
    except Exception as exc:
        return None, DetectorStatus(
            available=False, backend="MegaDetector v6 (MDV6b-yolov9c)", version="v6b-yolov9c",
            model_path=str(wp), checksum="", device="none",
            load_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            error=f"Detector initialization failed: {type(exc).__name__}: {exc}",
        )


def detector_status(weights_path: Path | None = None) -> DetectorStatus:
    wp = (weights_path or Path(os.environ.get("FD_MD_WEIGHTS", str(DEFAULT_MD_WEIGHTS)))).resolve()
    if os.environ.get("FD_DISABLE_DETECTOR") == "1":
        return DetectorStatus(
            available=False, backend="MegaDetector v6 (MDV6b-yolov9c)", version="v6-yolov9c",
            model_path=str(wp), checksum="", device="none", load_ms=0.0,
            error="Detector disabled via FD_DISABLE_DETECTOR=1",
        )
    _, st = _load_megadetector(str(wp))
    return st


def detect_objects(
    img: Image.Image,
    orig_size: tuple[int, int] | None = None,
    weights_path: Path | None = None,
    animal_conf: float = 0.28,
    person_conf: float = 0.30,
    vehicle_conf: float = 0.30,
    ambig_conf: float = 0.20,
    iou_thr: float = 0.45,
    tile_fallback: bool = True,
) -> DetectionResult:
    """Run mandatory MegaDetector v6 inference with safe coordinate clamping, tiling, and routing."""
    wp = (weights_path or Path(os.environ.get("FD_MD_WEIGHTS", str(DEFAULT_MD_WEIGHTS)))).resolve()
    W, H = img.size
    osize = orig_size or (W, H)
    if os.environ.get("FD_DISABLE_DETECTOR") == "1":
        st = detector_status(wp)
        return DetectionResult(
            status="DETECTOR_UNAVAILABLE", objects=[], detector=st,
            input_size=(W, H), orig_size=osize, error=st.error,
        )
    loaded, st = _load_megadetector(str(wp))

    if loaded is None or not st.available:
        return DetectionResult(
            status="DETECTOR_UNAVAILABLE", objects=[], detector=st,
            input_size=(W, H), orig_size=osize, error=st.error,
        )

    model, device = loaded
    rgb = img.convert("RGB")
    t0 = time.perf_counter()
    raw_cands: list[DetectedObject] = []
    max_raw = 0.0

    def _run_crop(crop_im: Image.Image, ox: int, oy: int, is_tiled: bool) -> None:
        nonlocal max_raw
        res = model.predict(crop_im, conf=ambig_conf, iou=iou_thr, imgsz=640, device=device, verbose=False)[0]  # type: ignore[attr-defined]
        if res.boxes is None or len(res.boxes) == 0:
            return
        names = getattr(model, "names", MD_CLASS_MAP)
        for box, cls_i, cf_t in zip(res.boxes.xyxy, res.boxes.cls, res.boxes.conf):
            cf = float(cf_t)
            max_raw = max(max_raw, cf)
            cname = str(names.get(int(cls_i), MD_CLASS_MAP.get(int(cls_i), "animal"))).lower()
            if cname not in ("animal", "person", "vehicle"):
                cname = "animal"
            bx0, by0, bx1, by1 = [float(v) for v in box.tolist()]
            x0 = max(0, min(W, int(round(bx0 + ox))))
            y0 = max(0, min(H, int(round(by0 + oy))))
            x1 = max(x0, min(W, int(round(bx1 + ox))))
            y1 = max(y0, min(H, int(round(by1 + oy))))
            if (x1 - x0) < 10 or (y1 - y0) < 10:
                continue
            area = float((x1 - x0) * (y1 - y0)) / max(W * H, 1)
            # Zoomed tiles require high confidence so magnified rocks/bushes never false-trigger empty frames
            if is_tiled and cf < 0.72:
                continue
            edge = x0 <= 2 or y0 <= 2 or x1 >= W - 2 or y1 >= H - 2
            thr = animal_conf if cname == "animal" else (person_conf if cname == "person" else vehicle_conf)
            if cf < thr and area < 0.015:
                continue
            routing = (
                "ANIMAL" if (cname == "animal" and cf >= thr)
                else ("PERSON" if (cname == "person" and cf >= thr)
                      else ("VEHICLE" if (cname == "vehicle" and cf >= thr) else "AMBIGUOUS_OBJECT"))
            )
            raw_cands.append(DetectedObject(
                object_id="", object_class=cname, confidence=round(cf, 4),
                bbox=(x0, y0, x1, y1), bbox_norm=xyxy_to_norm((x0, y0, x1, y1), W, H),
                area_frac=round(area, 4), touches_edge=edge, routing=routing,
                detector_model=st.backend, detector_version=st.version, tiled=is_tiled,
            ))

    _run_crop(rgb, 0, 0, is_tiled=False)
    reliable = [o for o in raw_cands if o.routing in ("ANIMAL", "PERSON", "VEHICLE")]

    used_tiling = False
    if tile_fallback and not reliable and max(W, H) >= 640:
        # 2x2 overlapping tiled scan for small/distant wildlife & vehicles
        used_tiling = True
        tw, th = int(round(W * 0.58)), int(round(H * 0.58))
        offsets = [(0, 0), (W - tw, 0), (0, H - th), (W - tw, H - th)]
        for ox, oy in offsets:
            _run_crop(rgb.crop((ox, oy, ox + tw, oy + th)), ox, oy, is_tiled=True)

    merged = nms_detections(raw_cands, iou_thr=iou_thr)
    reliable = [o for o in merged if o.routing in ("ANIMAL", "PERSON", "VEHICLE")]
    # Keep reliable objects when present; otherwise retain top ambiguous detections for Needs More Evidence
    final_objs = reliable if reliable else merged[:3]
    for idx, obj in enumerate(final_objs):
        obj.object_id = f"obj{idx}"

    infer_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    status = "OK" if reliable else ("AMBIGUOUS_OBJECT" if final_objs else "NO_RELIABLE_OBJECT")
    return DetectionResult(
        status=status, objects=final_objs, detector=st,
        input_size=(W, H), orig_size=osize, infer_ms=infer_ms,
        max_raw_conf=round(max_raw, 4), used_tiling=used_tiling,
    )
