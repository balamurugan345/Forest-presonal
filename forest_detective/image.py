"""Visual evidence from camera traps.

* quality assessment (dark / blurred / low contrast) and enhancement
* animal detection by per-camera background modelling (day and IR-night models),
  with an optional MegaDetector plug-in for real data
* crop embeddings: colour, gradient-orientation (HOG-like) and texture features;
  optional BioCLIP embeddings when ``open_clip`` is installed
* occlusion saliency for explanations
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from scipy import ndimage

EPS = 1e-8
CROP = 64


# --------------------------------------------------------------------------------------
# Quality and enhancement
# --------------------------------------------------------------------------------------
MAX_SIDE = 1280

EMBEDDING_SPEC: dict[str, object] = {
    "backbone": "hf-hub:imageomics/bioclip",
    "dim": 512,
    "blend_weights": [0.25, 0.40, 0.35],  # [raw, enhanced, localized_subject]
    "focus_frac": 0.78,
    "norm": "l2",
    "spec_version": "bioclip_blend_v2",
}


def _subject_focus_crop(img: Image.Image, ce: Image.Image, loc_box: tuple[int, int, int, int] | None = None) -> Image.Image:
    """Return localized subject crop matching training and inference preprocessing."""
    Wc, Hc = img.size
    if loc_box is not None:
        lx0, ly0, lx1, ly1 = max(0, loc_box[0]), max(0, loc_box[1]), min(Wc, loc_box[2]), min(Hc, loc_box[3])
        if lx1 - lx0 >= 16 and ly1 - ly0 >= 16 and (lx0, ly0, lx1, ly1) != (0, 0, Wc, Hc):
            return crop(ce, (lx0, ly0, lx1, ly1), pad=0)
    # Fallback centered focus crop (reduces perimeter foliage while keeping aspect)
    mx, my = max(2, int(0.11 * Wc)), max(2, int(0.11 * Hc))
    if Wc - 2 * mx >= 16 and Hc - 2 * my >= 16:
        return ce.crop((mx, my, Wc - mx, Hc - my))
    return ce


def extract_bioclip_embedding(
    c: Image.Image,
    loc_box: tuple[int, int, int, int] | None = None,
    allow_tile_locator: bool = True,
) -> np.ndarray:
    """Shared canonical 512-dim L2-normalized BioCLIP embedding (0.25 raw + 0.40 enh + 0.35 subj)."""
    bc = _bioclip()
    Wc, Hc = c.size
    ce = enhance(c)
    use_box = loc_box
    if use_box is None and allow_tile_locator and max(Wc, Hc) > 400:
        cand_box, loc_prob = bc.locate_animal(c)
        if loc_prob >= 0.45:
            use_box = cand_box
    c_loc = _subject_focus_crop(c, ce, loc_box=use_box)
    embs = bc.encode_batch([c, ce, c_loc])
    feats = 0.25 * embs[0] + 0.40 * embs[1] + 0.35 * embs[2]
    feats = (feats / (np.linalg.norm(feats) + EPS)).astype(np.float32)
    return np.nan_to_num(feats)


def calibrated_category_probs(cat_clf, vec: np.ndarray, temperature: float = 1.0) -> dict[str, float]:
    """Compute temperature-scaled biological category probabilities from any scikit-learn estimator."""
    x = np.atleast_2d(vec)
    raw_p = np.clip(cat_clf.predict_proba(x)[0], 1e-7, 1.0)
    T = float(max(0.15, temperature))
    if abs(T - 1.0) <= 1e-3:
        probs = raw_p / raw_p.sum()
    else:
        logits = np.log(raw_p) / T
        logits = logits - logits.max()
        ex = np.exp(logits)
        probs = ex / ex.sum()
    return {str(cls): float(p) for cls, p in zip(cat_clf.classes_, probs)}


def load_image_with_meta(path: str | Path) -> tuple[Image.Image, tuple[int, int]]:
    """Load EXIF-normalized RGB image along with original (W, H) dimensions before downscaling."""
    with Image.open(path) as im0:
        im = ImageOps.exif_transpose(im0).convert("RGB")
    orig_size = im.size
    if max(im.size) > MAX_SIDE:
        im.thumbnail((MAX_SIDE, MAX_SIDE))
    return im, orig_size


def load_image(path: str | Path) -> Image.Image:
    """Load as EXIF-normalized RGB; very large camera-trap frames are downscaled."""
    im, _ = load_image_with_meta(path)
    return im


def is_ir(img: Image.Image) -> bool:
    a = np.asarray(img.resize((64, 48)), np.float32)
    return float(np.abs(a[..., 0] - a[..., 1]).mean() + np.abs(a[..., 1] - a[..., 2]).mean()) < 4.0


def quality(img: Image.Image) -> dict:
    g = np.asarray(img.convert("L"), np.float32)
    lap = ndimage.laplace(g)
    brightness = float(g.mean() / 255)
    sharp = float(lap.var())
    contrast = float(g.std() / 255)
    flags = []
    ir = is_ir(img)
    dark_thr = 0.1 if ir else 0.22  # IR frames are expected to be dim
    if brightness < dark_thr:
        flags.append("dark")
    if sharp < 25:
        flags.append("blurred")
    if contrast < 0.06:
        flags.append("low contrast")
    if ir:
        flags.append("infrared/night")
    score = float(np.clip(min(1, brightness / (dark_thr + 0.08)) * min(1, sharp / 60) ** 0.5 * min(1, contrast / 0.1) ** 0.5, 0.05, 1))
    return {"brightness": brightness, "sharpness": sharp, "contrast": contrast, "flags": flags, "score": score}


def subject_quality(
    crop_img: Image.Image,
    area_frac: float = 1.0,
    touches_edge: bool = False,
    fragments: int = 1,
) -> dict:
    """Assess diagnostic image quality strictly on the detected animal crop.

    Trims a small outer rim (when large enough) so camera OSD timestamps or border
    artifacts do not inflate subject sharpness, and checks motion blur, focus,
    crop pixel resolution, contrast, exposure, and occlusion/edge clipping.
    """
    Wc, Hc = crop_img.size
    g_full = np.asarray(crop_img.convert("L"), np.float32)
    # Trim 6% edge when crop is >= 48 px to exclude frame borders / OSD stamps
    if Wc >= 48 and Hc >= 48:
        mx, my = max(2, int(0.06 * Wc)), max(2, int(0.06 * Hc))
        g = g_full[my:Hc - my, mx:Wc - mx]
    else:
        g = g_full

    lap = ndimage.laplace(g)
    gx, gy = ndimage.sobel(g, axis=1), ndimage.sobel(g, axis=0)
    tenengrad = float(np.mean(gx * gx + gy * gy))
    sharp = float(lap.var())
    brightness = float(g.mean() / 255.0)
    contrast = float(g.std() / 255.0)
    min_dim = min(Wc, Hc)
    ir = is_ir(crop_img)

    # Normalise sub-metrics to [0, 1]
    sharp_ref = 75.0 if ir else 95.0
    ten_ref = 1600.0 if ir else 2200.0
    focus_score = float(np.clip(0.55 * min(1.0, (sharp / sharp_ref) ** 0.5) + 0.45 * min(1.0, (tenengrad / ten_ref) ** 0.5), 0.05, 1.0))
    res_score = float(np.clip(min(1.0, min_dim / 64.0) * (1.0 if area_frac >= 0.01 else max(0.55, (area_frac / 0.01) ** 0.4)), 0.15, 1.0))
    dark_thr = 0.09 if ir else 0.18
    exp_score = float(np.clip(min(1.0, brightness / (dark_thr + 0.08)) * min(1.0, contrast / 0.085) ** 0.5, 0.08, 1.0))
    if brightness > 0.94:
        exp_score *= 0.70

    flags: list[str] = []
    if sharp < 32.0 or tenengrad < 500.0 or focus_score < 0.52:
        flags.append("subject blurred")
    if min_dim < 44:
        flags.append("low crop resolution")
    if area_frac < 0.008:
        flags.append("distant small subject")
    if touches_edge:
        flags.append("cut off at frame edge")
    if fragments > 1:
        flags.append("partially obstructed")
    if brightness < dark_thr:
        flags.append("dark")
    elif brightness > 0.94:
        flags.append("overexposed")
    if contrast < 0.055:
        flags.append("low contrast")
    if ir:
        flags.append("infrared/night")

    occ_pen = 0.80 if touches_edge else 1.0
    if fragments > 1:
        occ_pen *= 0.82
    raw_score = (0.48 * focus_score + 0.24 * res_score + 0.28 * exp_score) * occ_pen
    # Severe motion blur or unreadable crop caps total diagnostic quality below confirmation threshold
    if "subject blurred" in flags and focus_score < 0.46:
        raw_score = min(raw_score, 0.42)
    if min_dim < 28:
        raw_score = min(raw_score, 0.45)

    return {
        "brightness": round(brightness, 3),
        "sharpness": round(sharp, 1),
        "tenengrad": round(tenengrad, 1),
        "contrast": round(contrast, 3),
        "focus_score": round(focus_score, 3),
        "resolution_score": round(res_score, 3),
        "min_dim_px": int(min_dim),
        "flags": flags,
        "score": round(float(np.clip(raw_score, 0.05, 1.0)), 3),
    }


def enhance(img: Image.Image) -> Image.Image:
    """Auto-contrast + gamma lift for dark frames + mild unsharp mask."""
    q = quality(img)
    out = ImageOps.autocontrast(img, cutoff=1)
    if q["brightness"] < 0.34:
        lut = [int(255 * (i / 255) ** 0.62) for i in range(256)] * 3
        out = out.point(lut)
    if q["sharpness"] < 55:
        out = out.filter(ImageFilter.UnsharpMask(radius=2, percent=120, threshold=2))
    return out


# --------------------------------------------------------------------------------------
# Detection
# --------------------------------------------------------------------------------------
@dataclass
class Detection:
    bbox: tuple[int, int, int, int]
    area_frac: float
    touches_edge: bool
    fragments: int
    crop: Image.Image | None = None
    features: np.ndarray | None = None
    descriptors: dict = field(default_factory=dict)


class BackgroundModel:
    """Median background per (camera, day/IR) built from that camera's own frames.

    Camera traps fire in sequences from a fixed viewpoint, so the median frame is
    a good empty-scene estimate; foreground = what differs from it.
    """

    def __init__(self):
        self.bg: dict[tuple[str, bool], np.ndarray] = {}

    @staticmethod
    def _norm(a: np.ndarray) -> np.ndarray:
        return a / (a.mean() + EPS) * 100

    def fit(self, frames_by_camera: dict[str, list[Image.Image]]) -> "BackgroundModel":
        for cam, frames in frames_by_camera.items():
            for night in (False, True):
                arrs = [np.asarray(f, np.float32) for f in frames if is_ir(f) == night]
                if len(arrs) < 3:
                    continue
                shapes = [a.shape for a in arrs]
                modal = max(set(shapes), key=shapes.count)
                fs = [self._norm(a) for a in arrs if a.shape == modal]
                if len(fs) >= 3:
                    self.bg[(cam, night)] = np.median(np.stack(fs), axis=0)
        return self

    def detect(self, img: Image.Image, cam: str, min_area_frac=0.004, max_dets=4, full_fallback: bool = False) -> list[Detection]:
        night = is_ir(img)
        bg = self.bg.get((cam, night))
        a = np.asarray(img, np.float32)
        H, W = a.shape[:2]
        if bg is None or bg.shape != a.shape:
            if full_fallback:
                return [Detection((0, 0, W, H), 1.0, False, 1)]
            return _saliency_detect(img, min_area_frac, max_dets)
        diff = np.abs(self._norm(a) - bg).sum(-1)
        diff = ndimage.gaussian_filter(diff, 1.5)
        thr = max(30.0 if not night else 40.0, float(np.percentile(diff, 99.5)) * 0.35)
        mask = diff > thr
        mask = ndimage.binary_opening(mask, iterations=1)
        mask = ndimage.binary_closing(mask, iterations=3)
        lab, n = ndimage.label(mask)
        if n == 0:
            return []
        objs = ndimage.find_objects(lab)
        areas = ndimage.sum(mask, lab, range(1, n + 1))
        dets = []
        for idx in np.argsort(-areas):
            if areas[idx] / (H * W) < min_area_frac:
                break
            sl = objs[idx]
            y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
            # count nearby fragments (occlusion splits an animal into pieces)
            grown = ndimage.binary_dilation(lab == idx + 1, iterations=6)
            frags = len(set(np.unique(lab[grown])) - {0})
            dets.append(Detection((x0, y0, x1, y1), float(areas[idx] / (H * W)),
                                  x0 <= 1 or y0 <= 1 or x1 >= W - 1 or y1 >= H - 1, frags))
            if len(dets) >= max_dets:
                break
        return _nms(dets)


def _nms(dets: list[Detection], iou_thr=0.3) -> list[Detection]:
    keep = []
    for d in dets:
        if all(_iou(d.bbox, k.bbox) < iou_thr for k in keep):
            keep.append(d)
    return keep


def _iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / (ua + EPS)


def _saliency_detect(img: Image.Image, min_area_frac: float, max_dets: int) -> list[Detection]:
    """Fallback for a single frame with no background model: local-contrast saliency."""
    g = np.asarray(img.convert("L"), np.float32)
    s = np.abs(g - ndimage.gaussian_filter(g, 15))
    s = ndimage.gaussian_filter(s, 3)
    mask = s > np.percentile(s, 97)
    lab, n = ndimage.label(ndimage.binary_closing(mask, iterations=3))
    H, W = g.shape
    out = []
    if n == 0:
        return out
    areas = ndimage.sum(mask, lab, range(1, n + 1))
    objs = ndimage.find_objects(lab)
    for idx in np.argsort(-areas)[:max_dets]:
        if areas[idx] / (H * W) < min_area_frac:
            break
        sl = objs[idx]
        out.append(Detection((sl[1].start, sl[0].start, sl[1].stop, sl[0].stop), float(areas[idx] / (H * W)), False, 1))
    return out


def megadetector_detect(path: str | Path, conf: float = 0.2):
    """Optional: MegaDetector v5 via PytorchWildlife if installed. Returns list of (bbox, conf) or None."""
    try:
        from PytorchWildlife.models import detection as pw_detection
    except Exception:
        return None
    model = pw_detection.MegaDetectorV5()
    res = model.single_image_detection(str(path))
    out = []
    for (x0, y0, x1, y1), c, cls in zip(res["detections"].xyxy, res["detections"].confidence, res["detections"].class_id):
        if c >= conf and int(cls) == 0:  # 0 = animal
            out.append(((int(x0), int(y0), int(x1), int(y1)), float(c)))
    return out


def crop(img: Image.Image, bbox, pad: int = 10) -> Image.Image:
    x0, y0, x1, y1 = bbox
    W, H = img.size
    return img.crop((max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)))


# --------------------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------------------
def foreground_mask(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Segment the animal inside a crop: pixels that differ from the crop's border colour.

    Makes features independent of how loosely the detector cropped the animal.
    ``a`` is float RGB in [0, 1]. Returns (mask, border colour).
    """
    H, W, _ = a.shape
    b = max(2, min(H, W) // 12)
    border = np.concatenate([a[:b].reshape(-1, 3), a[-b:].reshape(-1, 3), a[:, :b].reshape(-1, 3), a[:, -b:].reshape(-1, 3)])
    med = np.median(border, 0)
    dist = np.linalg.norm(a - med, axis=-1)
    thr = max(0.08, float(np.percentile(np.linalg.norm(border - med, axis=-1), 90)) * 1.3)
    m = ndimage.gaussian_filter(dist, 1) > thr
    m = ndimage.binary_opening(m, iterations=1)
    m = ndimage.binary_fill_holes(ndimage.binary_closing(m, iterations=2))
    lab, n = ndimage.label(m)
    if n > 1:
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        m = np.isin(lab, np.where(sizes >= 0.15 * sizes.max())[0] + 1)
    if m.mean() < 0.03:
        m = np.ones_like(m)
    return m, med


def crop_features(c: Image.Image, backend: str | None = None, loc_box: tuple[int, int, int, int] | None = None) -> tuple[np.ndarray, dict]:
    """Colour, silhouette, gradient-orientation and texture features (or BioCLIP) of an animal crop."""
    mode = (backend if backend is not None else os.environ.get("FD_IMAGE_BACKEND", "")).lower()
    S = CROP
    ir = is_ir(c)
    ce = enhance(c)
    Wc, Hc = c.size
    if mode == "bioclip":
        feats = extract_bioclip_embedding(c, loc_box=loc_box, allow_tile_locator=(loc_box is None))
        desc = {"width_px": Wc, "height_px": Hc, "aspect": round(Wc / max(Hc, 1), 2),
                "dominant_hue": "n/a (IR)" if ir else "bioclip", "texture_contrast": 0.0,
                "foreground_fraction": 1.0, "infrared": ir}
        return feats, desc
    a = np.asarray(ce.resize((S, S)), np.float32) / 255
    m, med = foreground_mask(a)
    w = m.astype(np.float32)
    ws = w.sum() + EPS
    hsv = np.asarray(Image.fromarray((a * 255).astype(np.uint8)).convert("HSV"), np.float32) / 255
    hh = np.histogram(hsv[..., 0], 12, (0, 1), weights=hsv[..., 1] * w)[0]
    hh = hh / (hh.sum() + EPS) * min(1, (hsv[..., 1] * w).sum() / ws * 4)
    vh = np.histogram(hsv[..., 2], 6, (0, 1), weights=w)[0] / ws
    sh = np.histogram(hsv[..., 1], 4, (0, 1), weights=w)[0] / ws
    g = a.mean(-1)
    gb = np.where(m, g, med.mean())
    gn = (gb - gb[m].mean()) / (gb[m].std() + 0.02) * m
    gx, gy = ndimage.sobel(gn, 1), ndimage.sobel(gn, 0)
    mag, ang = np.hypot(gx, gy), (np.arctan2(gy, gx) % np.pi) / np.pi
    hog, cs = [], S // 4
    for i in range(4):
        for j in range(4):
            h = np.histogram(ang[i * cs:(i + 1) * cs, j * cs:(j + 1) * cs], 8, (0, 1), weights=mag[i * cs:(i + 1) * cs, j * cs:(j + 1) * cs])[0]
            hog.append(h / (np.linalg.norm(h) + 0.5))
    hog = np.concatenate(hog)
    ys, xs = np.where(m)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    sil = np.asarray(Image.fromarray((m[y0:y1, x0:x1] * 255).astype(np.uint8)).resize((8, 6)), np.float32) / 255
    hp = (g - ndimage.gaussian_filter(g, 1.5))[m]
    tex = np.array([hp.std(), np.abs(hp).mean(), (hp > 0.06).mean(), (hp < -0.06).mean()]) * 6
    Wc, Hc = c.size
    shape = np.array([np.log((x1 - x0) / (y1 - y0)), m.mean(), np.log(Wc / max(Hc, 1)), float(ir)])
    ch = (a * w[..., None]).reshape(-1, 3).sum(0) / ws
    ch = ch / (ch.sum() + EPS)
    feats = np.concatenate([hh, sh, vh, hog * 0.6, sil.ravel(), tex, shape, ch * 2]).astype(np.float32)
    names = ["red", "orange", "yellow", "yellow-green", "green", "green", "cyan", "blue", "blue", "violet", "magenta", "red"]
    desc = {"width_px": Wc, "height_px": Hc, "aspect": round((x1 - x0) / (y1 - y0), 2),
            "dominant_hue": "n/a (IR)" if ir or hh.sum() < 0.05 else names[int(np.argmax(hh))],
            "texture_contrast": round(float(hp.std()), 3), "foreground_fraction": round(float(m.mean()), 2), "infrared": ir}
    return np.nan_to_num(feats), desc


def augment_crop(c: Image.Image, rng: np.random.Generator) -> Image.Image:
    w, h = c.size
    dx, dy = int(rng.integers(0, max(1, w // 8))), int(rng.integers(0, max(1, h // 8)))
    c = c.crop((dx, dy, w - int(rng.integers(0, max(1, w // 8))), h - int(rng.integers(0, max(1, h // 8)))))
    if rng.random() < 0.5:
        c = ImageOps.mirror(c)
    if rng.random() < 0.4:
        c = c.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.5, 2.0))))
    a = np.asarray(c, np.float32) * rng.uniform(0.6, 1.3) + rng.normal(0, 5, (c.size[1], c.size[0], 3))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def occlusion_saliency(c: Image.Image, score_fn, grid: int = 6, backend: str | None = None) -> np.ndarray:
    a = np.asarray(c.resize((96, 96)), np.uint8).copy()
    base = score_fn(crop_features(Image.fromarray(a), backend=backend)[0])
    sal = np.zeros((grid, grid))
    s = 96 // grid
    mean = a.reshape(-1, 3).mean(0).astype(np.uint8)
    for i in range(grid):
        for j in range(grid):
            b = a.copy()
            b[i * s:(i + 1) * s, j * s:(j + 1) * s] = mean
            sal[i, j] = base - score_fn(crop_features(Image.fromarray(b), backend=backend)[0])
    sal = np.maximum(sal, 0)
    return sal / (sal.max() + EPS)


# --------------------------------------------------------------------------------------
# Optional plug-in: BioCLIP embeddings
# --------------------------------------------------------------------------------------
_BIOCLIP = None
_BIOCLIP_AVAILABLE: bool | None = None


def is_bioclip_available() -> bool:
    """Return True if open_clip + locally cached BioCLIP weights load cleanly."""
    global _BIOCLIP_AVAILABLE
    if _BIOCLIP_AVAILABLE is not None:
        return _BIOCLIP_AVAILABLE
    try:
        _bioclip()
        _BIOCLIP_AVAILABLE = True
    except Exception:
        _BIOCLIP_AVAILABLE = False
    return _BIOCLIP_AVAILABLE


def _bioclip() -> "BioCLIPEmbedder":
    global _BIOCLIP
    if _BIOCLIP is None:
        _BIOCLIP = BioCLIPEmbedder()
    return _BIOCLIP


def bioclip_locate_animal(img: Image.Image) -> tuple[tuple[int, int, int, int], float]:
    """Zero-shot BioCLIP animal-vs-background tile scanner for uncropped camera-trap frames."""
    return _bioclip().locate_animal(img)


def bioclip_detect_animals(img: Image.Image, max_dets: int = 3) -> list[tuple[tuple[int, int, int, int], float]]:
    """Detect single or multiple distinct animals in a frame using BioCLIP region scoring."""
    return _bioclip().detect_animals(img, max_dets=max_dets)


def bioclip_visual_hint(crop_img: Image.Image, top_k: int = 2) -> str:
    """Uncalibrated BioCLIP taxonomic clue for unknown/unsure animal crops."""
    return _bioclip().visual_hint(crop_img, top_k=top_k)


class BioCLIPEmbedder:
    """Wraps BioCLIP (imageomics/bioclip) if ``open_clip_torch`` is installed.

    Use ``FD_IMAGE_BACKEND=bioclip`` to switch the image embedding to BioCLIP.
    BioCLIP is trained on the Tree of Life and transfers well to camera traps.
    """

    _HINT_TAXA = [
        ("Domestic / Wild Cat (Felidae)", "a wildlife camera trap photo of a domestic cat or wild cat Felis"),
        ("Virginia Opossum (Didelphis)", "a wildlife camera trap photo of a Virginia opossum Didelphis virginiana"),
        ("Raccoon (Procyon lotor)", "a wildlife camera trap photo of a raccoon Procyon lotor"),
        ("Coyote / Fox (Canidae)", "a wildlife camera trap photo of a coyote or fox Canis"),
        ("Mule Deer / Sambar (Cervidae)", "a wildlife camera trap photo of a deer Odocoileus or Rusa"),
        ("Rabbit / Hare (Lagomorpha)", "a wildlife camera trap photo of a rabbit or hare Sylvilagus"),
        ("Bird (Aves)", "a wildlife camera trap photo of a wild bird perched or on the ground Aves"),
        ("Squirrel / Rodent", "a wildlife camera trap photo of a squirrel or rodent Sciurus"),
        ("Mustelid / Marten / Skunk", "a wildlife camera trap photo of a marten badger or skunk Mustelidae"),
        ("Leopard / Big Cat", "a wildlife camera trap photo of a leopard Panthera pardus"),
        ("Nilgiri Tahr / Wild Goat / Gaur", "a wildlife camera trap photo of a wild goat tahr or gaur Bovidae"),
    ]

    def __init__(self):
        import open_clip  # noqa: F401  (raises ImportError if missing)
        import torch

        self.torch = torch
        self.open_clip = open_clip
        self.device = "cuda" if torch.cuda.is_available() else ("mps" if (torch.backends.mps.is_available() and os.environ.get("FD_USE_MPS", "0") == "1") else "cpu")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip")
        self.model = self.model.to(self.device).eval()
        self.tokenizer = open_clip.get_tokenizer("hf-hub:imageomics/bioclip")
        self._loc_text = None
        self._hint_text = None

    def encode_batch(self, imgs: list[Image.Image]) -> np.ndarray:
        xs = self.torch.stack([self.preprocess(im) for im in imgs]).to(self.device)
        with self.torch.no_grad():
            vf = self.model.encode_image(xs)
            vf = vf / vf.norm(dim=-1, keepdim=True)
        return vf.cpu().numpy().astype(np.float32)

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        tok = self.tokenizer(texts).to(self.device)
        with self.torch.no_grad():
            tf = self.model.encode_text(tok)
            tf = tf / tf.norm(dim=-1, keepdim=True)
        return tf.cpu().numpy().astype(np.float32)

    def _animal_text_feats(self):
        if self._loc_text is None:
            prompts = self.tokenizer([
                "a wildlife camera trap photo showing a wild animal, bird, mammal, reptile, amphibian, or insect",
                "an empty forest scene or non-biological man-made object vehicle car tripod ground grass trees without an animal",
            ])
            with self.torch.no_grad():
                tf = self.model.encode_text(prompts)
                self._loc_text = tf / tf.norm(dim=-1, keepdim=True)
        return self._loc_text

    def _candidate_boxes(self, W: int, H: int) -> list[tuple[int, int, int, int]]:
        return [
            (0, int(0.15 * H), int(0.45 * W), int(0.85 * H)),
            (int(0.55 * W), int(0.15 * H), W, int(0.85 * H)),
            (0, int(0.45 * H), int(0.42 * W), H),
            (int(0.58 * W), int(0.45 * H), W, H),
            (int(0.20 * W), 0, int(0.80 * W), int(0.55 * H)),
            (int(0.22 * W), int(0.15 * H), int(0.78 * W), int(0.85 * H)),
        ]

    def locate_animal(self, img: Image.Image) -> tuple[tuple[int, int, int, int], float]:
        """Find the single best bounding region containing an animal."""
        dets = self.detect_animals(img, max_dets=1)
        return dets[0]

    def detect_animals(self, img: Image.Image, max_dets: int = 3) -> list[tuple[tuple[int, int, int, int], float]]:
        """Detect 1 or more non-overlapping animals (or full frame if none passes)."""
        W, H = img.size
        if max(W, H) <= 400:
            return [((0, 0, W, H), 1.0)]
        ce = enhance(img)
        boxes = self._candidate_boxes(W, H) + [(0, 0, W, H)]
        vf_np = self.encode_batch([ce.crop(b) for b in boxes])
        vf = self.torch.from_numpy(vf_np)
        tf = self._animal_text_feats()
        with self.torch.no_grad():
            probs = ((vf @ tf.T) * 20.0).softmax(dim=-1)[:, 0].numpy()

        tile_probs = probs[:-1]
        full_prob = float(probs[-1])
        bi = int(np.argmax(tile_probs))
        best_p = float(tile_probs[bi])
        if best_p < 0.45:
            return [((0, 0, W, H), full_prob)]

        kept: list[tuple[tuple[int, int, int, int], float, np.ndarray]] = [
            (boxes[bi], best_p, vf_np[bi])
        ]
        if max_dets > 1 and full_prob >= 0.40:
            # Multi-animal detection requires genuinely distinct non-overlapping halves (e.g. left & right animals)
            lr_boxes = [
                (0, int(0.05 * H), int(0.48 * W), int(0.95 * H)),
                (int(0.52 * W), int(0.05 * H), W, int(0.95 * H)),
            ]
            lr_emb = self.encode_batch([ce.crop(b) for b in lr_boxes])
            with self.torch.no_grad():
                lr_p = ((self.torch.from_numpy(lr_emb) @ tf.T) * 20.0).softmax(dim=-1)[:, 0].numpy()
            if float(lr_p[0]) >= 0.45 and float(lr_p[1]) >= 0.45 and float(lr_emb[0] @ lr_emb[1]) < 0.45:
                return [(lr_boxes[0], float(lr_p[0])), (lr_boxes[1], float(lr_p[1]))]
        return [(b, p) for b, p, _ in kept]

    def visual_hint(self, crop_img: Image.Image, top_k: int = 2) -> str:
        if self._hint_text is None:
            self._hint_text = self.encode_texts([p for _, p in self._HINT_TAXA])
        ef = self(enhance(crop_img))
        sims = ef @ self._hint_text.T
        order = np.argsort(-sims)[:top_k]
        return ", ".join(f"{self._HINT_TAXA[i][0]} ({sims[i]:.2f})" for i in order if sims[i] >= 0.18)

    def __call__(self, c: Image.Image) -> np.ndarray:
        return self.encode_batch([c])[0]


COCO_HUMAN_LABELS = {"person"}
COCO_VEHICLE_LABELS = {"bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat"}
COCO_ANIMAL_LABELS = {"bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"}


@lru_cache(maxsize=1)
def _coco_detector():
    """Load locally cached TorchVision FasterRCNN-MobileNetV3 offline (never downloads at runtime)."""
    ckpt = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth"
    if not ckpt.exists():
        return None
    try:
        import torch
        from torchvision.models.detection import (
            FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
            fasterrcnn_mobilenet_v3_large_320_fpn,
        )

        m = fasterrcnn_mobilenet_v3_large_320_fpn(weights=None, weights_backbone=None).eval()
        m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        cats = FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT.meta["categories"]
        return m, cats, torch
    except Exception:
        return None


def coco_detect_objects(img: Image.Image, min_score: float = 0.60) -> list[dict]:
    """Run offline COCO object detector (human/vehicle/animal pre-screening)."""
    loaded = _coco_detector()
    if loaded is None:
        return []
    m, cats, torch = loaded
    from torchvision.transforms.functional import to_tensor

    rgb = img.convert("RGB")
    W, H = rgb.size
    with torch.no_grad():
        out = m([to_tensor(rgb)])[0]
    dets: list[dict] = []
    for box, lbl_i, sc in zip(out["boxes"], out["labels"], out["scores"]):
        score = float(sc)
        if score < min_score:
            continue
        lbl = str(cats[int(lbl_i)])
        kind = "human" if lbl in COCO_HUMAN_LABELS else ("vehicle" if lbl in COCO_VEHICLE_LABELS else ("animal" if lbl in COCO_ANIMAL_LABELS else "object"))
        x0, y0, x1, y1 = [int(round(v)) for v in box.tolist()]
        area = float(max(0, x1 - x0) * max(0, y1 - y0)) / max(W * H, 1)
        dets.append({"label": lbl, "kind": kind, "score": score, "bbox": (x0, y0, x1, y1), "area_frac": area})
    return dets
