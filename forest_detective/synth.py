"""Synthetic Nilgiris demo data.

Creates a small, deliberately messy dataset that exercises every part of the
pipeline so the project runs out of the box on a CPU laptop:

* a labelled reference library (like BirdCLEF/Xeno-canto train audio, ESC-50
  noise and labelled camera-trap crops) for the *known* species only;
* three weeks of "field" recordings and camera-trap frames from seven Nilgiris
  sites, including overlapping calls, low-SNR clips, rain/wind/vehicle/chainsaw
  noise, empty camera triggers, night IR, blurred and occluded frames;
* species that are NOT in the reference library (a hidden real species and two
  undocumented "mystery" animals) so open-set detection can be scored;
* messy metadata (mixed timestamp formats, site-name variants, missing GPS,
  temperatures with units, duplicated rows, inconsistent annotator labels).

The calls and animals are simple procedural stand-ins, not real recordings.
Swap in real data with the scripts in ``scripts/`` (see README).
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from PIL import Image, ImageDraw, ImageFilter

SR = 22050
CLIP = 5.0

# --------------------------------------------------------------------------------------
# Ecology tables (approximate, for demo use)
# --------------------------------------------------------------------------------------
SITES = [
    # id, name, lat, lon, elevation_m, habitat
    ("S1", "Avalanche Shola", 11.2885, 76.5915, 2050, "shola"),
    ("S2", "Mukurthi Grassland", 11.3710, 76.5180, 2400, "montane_grassland"),
    ("S3", "Doddabetta Shola", 11.4020, 76.7350, 2500, "shola"),
    ("S4", "Upper Bhavani", 11.2290, 76.5480, 2000, "riparian"),
    ("S5", "Masinagudi Fringe", 11.5700, 76.6400, 950, "dry_deciduous"),
    ("S6", "Kotagiri Tea Estate", 11.4210, 76.8620, 1750, "plantation"),
    ("S7", "Parsons Valley", 11.3650, 76.6180, 2200, "riparian"),
]

SPECIES = [
    # id, common, scientific, taxon, modality, elev_min, elev_max, habitats, activity, months, iucn, in_reference, aliases
    ("nilgiri_laughingthrush", "Nilgiri Laughingthrush", "Montecincla cachinnans", "bird", "audio", 1700, 2600,
     "shola;montane_grassland;plantation", "diurnal", "1-12", "EN", True, "nilgiri laughing thrush;black-chinned laughingthrush"),
    ("nilgiri_flycatcher", "Nilgiri Flycatcher", "Eumyias albicaudatus", "bird", "audio", 1000, 2600,
     "shola;riparian", "diurnal", "1-12", "NT", True, "nilgiri blue flycatcher"),
    ("malabar_whistling_thrush", "Malabar Whistling Thrush", "Myophonus horsfieldii", "bird", "audio", 0, 2200,
     "riparian;shola;dry_deciduous", "crepuscular", "1-12", "LC", True, "whistling schoolboy;whistling thrush"),
    ("white_cheeked_barbet", "White-cheeked Barbet", "Psilopogon viridis", "bird", "audio", 0, 1800,
     "dry_deciduous;plantation;riparian", "diurnal", "1-12", "LC", True, "small green barbet;barbet"),
    ("indian_peafowl", "Indian Peafowl", "Pavo cristatus", "bird", "audio;image", 0, 1800,
     "dry_deciduous;plantation;scrub", "crepuscular", "1-12", "LC", True, "peacock;peafowl;peahen"),
    ("nilgiri_bush_frog", "Nilgiri Bush Frog", "Raorchestes tinniens", "amphibian", "audio", 1800, 2600,
     "shola;montane_grassland", "nocturnal", "5-11", "VU", True, "raorchestes;bush frog"),
    ("nilgiri_tahr", "Nilgiri Tahr", "Nilgiritragus hylocrius", "mammal", "image", 1200, 2600,
     "montane_grassland", "diurnal", "1-12", "EN", True, "tahr;varaiaadu"),
    ("gaur", "Gaur", "Bos gaurus", "mammal", "image", 0, 2300,
     "dry_deciduous;shola;plantation;montane_grassland;riparian", "cathemeral", "1-12", "VU", True, "indian bison;bison"),
    ("sambar", "Sambar", "Rusa unicolor", "mammal", "image", 0, 2600,
     "dry_deciduous;shola;plantation;montane_grassland;riparian", "nocturnal", "1-12", "VU", True, "sambar deer"),
    ("leopard", "Leopard", "Panthera pardus", "mammal", "image", 0, 2600,
     "dry_deciduous;shola;plantation;montane_grassland;riparian", "cathemeral", "1-12", "VU", True, "panther"),
    ("nilgiri_marten", "Nilgiri Marten", "Martes gwatkinsii", "mammal", "image", 1000, 2600,
     "shola;riparian", "diurnal", "1-12", "VU", True, "marten"),
    # Real species that is plausible here but has NO reference recordings in our library
    ("nilgiri_pipit", "Nilgiri Pipit", "Anthus nilghiriensis", "bird", "audio", 1500, 2600,
     "montane_grassland", "diurnal", "1-12", "VU", False, "pipit"),
]
SPECIES_COLS = ["species_id", "common_name", "scientific_name", "taxon", "modalities", "elev_min_m", "elev_max_m",
                "habitats", "activity", "active_months", "iucn", "in_reference_library", "aliases"]

KNOWN_AUDIO = ["nilgiri_laughingthrush", "nilgiri_flycatcher", "malabar_whistling_thrush",
               "white_cheeked_barbet", "indian_peafowl", "nilgiri_bush_frog"]
KNOWN_IMAGE = ["nilgiri_tahr", "gaur", "sambar", "leopard", "nilgiri_marten", "indian_peafowl"]
NOISE_TYPES = ["rain", "wind", "stream", "vehicle", "chainsaw"]


# --------------------------------------------------------------------------------------
# Audio synthesis
# --------------------------------------------------------------------------------------
def _tone(freq: np.ndarray, harmonics=(1.0,), am: np.ndarray | None = None) -> np.ndarray:
    phase = 2 * np.pi * np.cumsum(freq) / SR
    out = np.zeros_like(freq)
    for k, a in enumerate(harmonics, start=1):
        valid = freq * k < SR / 2 - 200
        out += a * np.sin(k * phase) * valid
    if am is not None:
        out *= am
    return out


def _env(n: int, attack=0.1, release=0.2) -> np.ndarray:
    e = np.ones(n)
    a, r = max(1, int(n * attack)), max(1, int(n * release))
    e[:a] = np.linspace(0, 1, a)
    e[-r:] = np.linspace(1, 0, r)
    return e


def _place(dst: np.ndarray, src: np.ndarray, start: int) -> None:
    end = min(len(dst), start + len(src))
    if start < len(dst) and end > start:
        dst[start:end] += src[: end - start]


def _bandnoise(n: int, lo: float, hi: float, rng) -> np.ndarray:
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR)
    spec[(f < lo) | (f > hi)] = 0
    x = np.fft.irfft(spec, n)
    return x / (np.abs(x).max() + 1e-9)


def call(species: str, rng: np.random.Generator) -> np.ndarray:
    """Return one call/song bout for ``species`` (mono float, peak ~1)."""
    p = rng.uniform(0.95, 1.05)  # individual pitch variation
    parts: list[tuple[int, np.ndarray]] = []
    if species == "nilgiri_laughingthrush":
        n_notes = rng.integers(5, 9)
        for i in range(n_notes):
            f0 = (2600 - 1100 * i / n_notes) * p
            n = int(0.12 * SR)
            f = np.linspace(f0 * 1.05, f0 * 0.93, n)
            parts.append((int(i * 0.19 * SR), _tone(f, (1.0, 0.45, 0.15)) * _env(n)))
    elif species == "nilgiri_flycatcher":
        n = int(rng.uniform(1.1, 1.6) * SR)
        t = np.arange(n) / SR
        f = (4300 + 900 * t + 1100 * np.sin(2 * np.pi * rng.uniform(6, 8) * t)) * p
        parts.append((0, _tone(f, (1.0, 0.1)) * _env(n, 0.05, 0.1)))
    elif species == "malabar_whistling_thrush":
        for i in range(3):
            n = int(0.5 * SR)
            x = np.linspace(0, 1, n)
            f = (1800 + 800 * np.sin(np.pi * x) + rng.uniform(-150, 150)) * p
            parts.append((int(i * 0.8 * SR), _tone(f) * _env(n, 0.15, 0.25)))
    elif species == "white_cheeked_barbet":
        for i in range(rng.integers(10, 15)):
            n = int(0.08 * SR)
            f = np.full(n, 900 * p)
            parts.append((int(i * 0.25 * SR), _tone(f, (1.0, 0.6, 0.3)) * _env(n, 0.2, 0.4)))
    elif species == "indian_peafowl":
        n1, n2 = int(0.35 * SR), int(0.5 * SR)
        am1 = 1 + 0.3 * np.sin(2 * np.pi * 40 * np.arange(n1) / SR)
        am2 = 1 + 0.3 * np.sin(2 * np.pi * 40 * np.arange(n2) / SR)
        h = (1.0, 0.8, 0.6, 0.4, 0.25)
        parts.append((0, _tone(np.linspace(700, 1100, n1) * p, h, am1) * _env(n1)))
        parts.append((int(0.45 * SR), _tone(np.linspace(1100, 800, n2) * p, h, am2) * _env(n2)))
    elif species == "nilgiri_bush_frog":
        for b in range(2):
            for i in range(rng.integers(8, 13)):
                n = int(0.015 * SR)
                parts.append((int((b * 1.6 + i * 0.083) * SR), _tone(np.full(n, 3000 * p)) * np.hanning(n)))
    elif species == "nilgiri_pipit":  # hidden: real species, absent from reference library
        for i in range(4):
            n = int(0.3 * SR)
            am = 0.5 + 0.5 * np.sin(2 * np.pi * 60 * np.arange(n) / SR)
            parts.append((int(i * 0.5 * SR), _bandnoise(n, 4000 * p, 7000 * p, rng) * am * _env(n)))
    elif species == "mystery_caller":  # hidden: undocumented, recurs at night in Mukurthi
        for i in range(rng.integers(6, 9)):
            n = int(0.15 * SR)
            f0 = (5200 if i % 2 == 0 else 6600) * p
            am = 0.6 + 0.4 * np.sin(2 * np.pi * 25 * np.arange(n) / SR)
            parts.append((int(i * 0.22 * SR), _tone(np.full(n, f0), (1.0,), am) * _env(n)))
    else:
        raise ValueError(species)
    total = max(s + len(x) for s, x in parts)
    out = np.zeros(total)
    for s, x in parts:
        _place(out, x, s)
    return out / (np.abs(out).max() + 1e-9)


def noise(kind: str, n: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(n) / SR
    if kind == "rain":
        x = _bandnoise(n, 300, 10000, rng) * 0.6
        drops = np.zeros(n)
        idx = rng.integers(0, n, size=int(40 * n / SR))
        drops[idx] = rng.uniform(0.3, 1.0, len(idx))
        x += np.convolve(drops, np.exp(-np.arange(200) / 30), mode="same") * _bandnoise(n, 1000, 8000, rng)
    elif kind == "wind":
        x = _bandnoise(n, 20, 600, rng) * (0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(0.2, 0.6) * t) ** 2)
    elif kind == "stream":
        x = _bandnoise(n, 300, 3500, rng)
    elif kind == "vehicle":
        f = 110 + 30 * np.tanh((t - CLIP / 2) * 2)
        env = np.exp(-((t - CLIP / 2) ** 2) / 1.5)
        x = (_tone(f, (1.0, 0.7, 0.5, 0.35, 0.2, 0.1)) * 0.6 + _bandnoise(n, 50, 2500, rng) * 0.5) * env
    elif kind == "chainsaw":
        f = 120 + 25 * np.sin(2 * np.pi * 0.7 * t)
        x = _tone(f, tuple(1 / k for k in range(1, 30))) * (0.8 + 0.2 * np.sin(2 * np.pi * 9 * t))
        x += _bandnoise(n, 800, 5000, rng) * 0.3
    else:
        raise ValueError(kind)
    return x / (np.abs(x).max() + 1e-9)


def pink(n: int, rng) -> np.ndarray:
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR)
    spec /= np.sqrt(np.maximum(f, 20))
    x = np.fft.irfft(spec, n)
    return x / (np.abs(x).max() + 1e-9)


def make_clip(rng, species=(), noise_kind=None, snr_db=18.0, noise_level=0.3) -> np.ndarray:
    n = int(SR * CLIP)
    bg = pink(n, rng) * 0.02
    sig = np.zeros(n)
    for sp in species:
        c = call(sp, rng)
        start = rng.integers(0, max(1, n - len(c)))
        _place(sig, c * rng.uniform(0.7, 1.0), start)
    if noise_kind:
        bg += noise(noise_kind, n, rng) * noise_level
    if len(species):
        p_sig = np.mean(sig[sig != 0] ** 2) if np.any(sig) else 1
        p_bg = np.mean(bg ** 2)
        sig *= math.sqrt(p_bg * 10 ** (snr_db / 10) / (p_sig + 1e-12))
    x = sig + bg
    return (x / (np.abs(x).max() + 1e-9) * 0.8).astype(np.float32)


# --------------------------------------------------------------------------------------
# Camera-trap image synthesis
# --------------------------------------------------------------------------------------
W, H = 320, 240


def background(rng, habitat: str) -> Image.Image:
    base = {"shola": (40, 80, 40), "montane_grassland": (110, 130, 60), "riparian": (50, 90, 70),
            "dry_deciduous": (140, 120, 70), "plantation": (60, 110, 50)}.get(habitat, (70, 100, 60))
    arr = np.zeros((H, W, 3), np.float32) + base
    arr += rng.normal(0, 18, (H // 8, W // 8, 1)).repeat(8, 0).repeat(8, 1)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    for _ in range(rng.integers(2, 6)):
        x = int(rng.integers(0, W))
        w = int(rng.integers(8, 24))
        _shape(d.rectangle, [x, 0, x + w, H], fill=tuple(int(v) for v in rng.integers(50, 90, 3)))
    for _ in range(120):
        x, y = int(rng.integers(0, W)), int(rng.integers(H // 2, H))
        d.line([x, y, x + int(rng.integers(-4, 5)), y - int(rng.integers(5, 15))],
               fill=(int(base[0] * 0.7), int(min(255, base[1] * 1.2)), int(base[2] * 0.7)), width=1)
    return img.filter(ImageFilter.GaussianBlur(1.2))


def _shape(fn, box, *args, **kw):
    x0, y0, x1, y1 = box
    fn([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)], *args, **kw)


def draw_animal(img: Image.Image, species: str, rng, scale=1.0, cx=None, cy=None) -> tuple[int, int, int, int]:
    d = ImageDraw.Draw(img)
    s = scale * rng.uniform(0.85, 1.15)
    flip = -1 if rng.random() < 0.5 else 1
    cx = int(cx if cx is not None else rng.integers(70, W - 70))
    cy = int(cy if cy is not None else rng.integers(110, H - 50))
    col = {
        "nilgiri_tahr": (105, 78, 50), "gaur": (38, 30, 24), "sambar": (98, 84, 70), "leopard": (200, 150, 60),
        "nilgiri_marten": (60, 38, 22), "indian_peafowl": (25, 60, 165), "undocumented_y": (132, 130, 120),
    }[species]
    jitter = tuple(int(np.clip(c + rng.integers(-12, 13), 0, 255)) for c in col)
    bw, bh, leg = 34 * s, 16 * s, 18 * s
    if species == "gaur":
        bw, bh, leg = 46 * s, 22 * s, 20 * s
    if species == "nilgiri_marten":
        bw, bh, leg = 30 * s, 8 * s, 7 * s
    if species == "undocumented_y":
        bw, bh, leg = 24 * s, 9 * s, 8 * s
    if species == "indian_peafowl":
        bw, bh, leg = 14 * s, 11 * s, 16 * s
    # legs
    for dx in (-0.7, -0.4, 0.4, 0.7) if species != "indian_peafowl" else (-0.2, 0.2):
        x = cx + dx * bw
        lc = (235, 235, 225) if species == "gaur" else tuple(max(0, c - 20) for c in jitter)
        _shape(d.rectangle, [x - 2 * s, cy, x + 2 * s, cy + bh + leg], fill=jitter)
        if species == "gaur":
            _shape(d.rectangle, [x - 2 * s, cy + bh + leg * 0.5, x + 2 * s, cy + bh + leg], fill=lc)
    # tail
    if species in ("leopard", "nilgiri_marten", "undocumented_y"):
        tx = cx - flip * bw
        d.line([tx, cy, tx - flip * bw * 0.9, cy + bh * 0.5 - (6 * s if species != "leopard" else -10 * s)],
               fill=jitter, width=max(2, round((5 if species != "leopard" else 3) * s)))
        if species == "undocumented_y":  # ringed tail
            for k in range(4):
                px = tx - flip * bw * (0.2 + 0.2 * k)
                _shape(d.ellipse, [px - 3 * s, cy - 3 * s, px + 3 * s, cy + 3 * s], fill=(30, 30, 30))
    if species == "indian_peafowl":  # long green train
        d.polygon([(cx - flip * bw * 0.6, cy), (cx - flip * bw * 4, cy + bh * 1.6), (cx - flip * bw * 3.6, cy + bh * 2.4)],
                  fill=(30, 120, 70))
    _shape(d.ellipse, [cx - bw, cy - bh, cx + bw, cy + bh], fill=jitter)
    hx = cx + flip * bw * 0.95
    hy = cy - bh * (0.9 if species != "indian_peafowl" else 2.2)
    hr = 9 * s if species not in ("nilgiri_marten", "undocumented_y", "indian_peafowl") else 6 * s
    if species == "indian_peafowl":
        d.line([cx + flip * bw * 0.5, cy - bh * 0.5, hx, hy], fill=jitter, width=max(2, round(4 * s)))
    _shape(d.ellipse, [hx - hr, hy - hr, hx + hr, hy + hr], fill=jitter)
    # species marks
    if species == "nilgiri_tahr":
        _shape(d.ellipse, [cx - bw * 0.5, cy - bh, cx + bw * 0.3, cy - bh * 0.2], fill=(165, 160, 150))
        _shape(d.arc, [hx - hr, hy - 2.2 * hr, hx + hr, hy], 180, 320, fill=(25, 20, 15), width=max(2, round(3 * s)))
    elif species == "gaur":
        _shape(d.ellipse, [cx + flip * bw * 0.1, cy - bh * 1.5, cx + flip * bw * 0.7, cy - bh * 0.3], fill=jitter)
    elif species == "sambar":
        _shape(d.ellipse, [hx - hr * 1.4, hy - hr * 1.8, hx - hr * 0.4, hy - hr * 0.6], fill=jitter)
        if rng.random() < 0.6:
            d.line([hx, hy - hr, hx + flip * 6 * s, hy - 26 * s], fill=(70, 55, 40), width=2)
            d.line([hx + flip * 3 * s, hy - 15 * s, hx - flip * 6 * s, hy - 22 * s], fill=(70, 55, 40), width=2)
    elif species == "leopard":
        for _ in range(int(28 * s)):
            px, py = rng.uniform(cx - bw * 0.9, cx + bw * 0.9), rng.uniform(cy - bh * 0.8, cy + bh * 0.8)
            r = 2.2 * s
            _shape(d.ellipse, [px - r, py - r, px + r, py + r], fill=(25, 20, 10))
    elif species == "nilgiri_marten":
        _shape(d.ellipse, [hx - hr * 1.2, hy, hx + hr * 0.6, hy + hr * 1.6], fill=(235, 190, 40))
    elif species == "undocumented_y":
        for k in (-0.4, 0.0, 0.4):
            d.line([cx - bw * 0.9, cy + k * bh, cx + bw * 0.9, cy + k * bh], fill=(240, 240, 235), width=max(1, round(2 * s)))
        _shape(d.rectangle, [hx - hr, hy - hr * 0.3, hx + hr, hy + hr * 0.3], fill=(15, 15, 15))
    elif species == "indian_peafowl":
        d.line([hx, hy - hr, hx, hy - hr * 2.4], fill=(20, 60, 160), width=2)
    x0 = int(max(0, min(cx - bw, hx - hr, cx - flip * bw * 4 if species == "indian_peafowl" else 1e9) - 4))
    x1 = int(min(W, max(cx + bw, hx + hr, cx - flip * bw * 4 if species == "indian_peafowl" else -1e9) + 4))
    x0, x1 = min(x0, x1), max(x0, x1)
    y0 = max(0, round(min(cy - bh * 1.6, hy - hr * 2.5) - 4))
    y1 = min(H, round(cy + bh + leg + 4))
    return x0, y0, x1, y1


def degrade(img: Image.Image, rng, night=False, blur=0.0, occlude=False, bbox=None) -> Image.Image:
    if occlude and bbox is not None:
        d = ImageDraw.Draw(img)
        x0, y0, x1, y1 = bbox
        for _ in range(int(rng.integers(6, 12))):
            px = rng.uniform(x0, x0 + (x1 - x0) * 0.6)
            py = rng.uniform(y0, y1)
            r = rng.uniform(6, 14)
            _shape(d.ellipse, [px - r, py - r * 0.6, px + r, py + r * 0.6], fill=(25, int(rng.integers(60, 90)), 25))
    if blur > 0:
        img = img.filter(ImageFilter.GaussianBlur(float(blur)))
    if night:
        g = np.asarray(img.convert("L"), np.float32) * rng.uniform(0.35, 0.55)
        if bbox is not None:  # the IR flash lights up the nearby animal more than the background
            x0, y0, x1, y1 = bbox
            g[y0:y1, x0:x1] *= 1.6
        g += rng.normal(0, 6, g.shape)
        g = np.clip(g, 0, 255).astype(np.uint8)
        img = Image.fromarray(np.stack([g] * 3, -1))
    return img


def night_bg(bg: Image.Image) -> Image.Image:
    g = (np.asarray(bg.convert("L"), np.float32) * 0.45).astype(np.uint8)
    return Image.fromarray(np.stack([g] * 3, -1))


def frame_from(bg: Image.Image, rng, sway=False) -> Image.Image:
    arr = np.asarray(bg, np.float32) * rng.uniform(0.9, 1.1)
    arr += rng.normal(0, 3, arr.shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if sway:  # moving vegetation: the classic false trigger
        d = ImageDraw.Draw(img)
        for _ in range(int(rng.integers(3, 8))):
            x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
            r = int(rng.integers(5, 16))
            _shape(d.ellipse, [x - r, y - r // 2, x + r, y + r // 2], fill=(40, int(rng.integers(90, 140)), 40))
    return img


# --------------------------------------------------------------------------------------
# Dataset builder
# --------------------------------------------------------------------------------------
def _night_time(day: datetime, rng) -> datetime:
    return day + timedelta(hours=float(rng.choice([rng.uniform(19, 23.9), rng.uniform(0, 4.5) + 24])))


def _day_time(day: datetime, rng) -> datetime:
    return day + timedelta(hours=float(rng.uniform(6.5, 17.5)))


def _dawn_dusk(day: datetime, rng) -> datetime:
    return day + timedelta(hours=float(rng.choice([rng.uniform(5.5, 7.5), rng.uniform(17.2, 19.0)])))


def _time_for(sp: str, day: datetime, rng) -> datetime:
    act = {s[0]: s[8] for s in SPECIES}.get(sp, "cathemeral")
    if act == "diurnal":
        return _day_time(day, rng)
    if act == "nocturnal":
        return _night_time(day, rng)
    if act == "crepuscular":
        return _dawn_dusk(day, rng)
    return day + timedelta(hours=float(rng.uniform(0, 24)))


def _sites_for(sp: str) -> list[str]:
    row = {s[0]: s for s in SPECIES}[sp]
    out = []
    for sid, _, _, _, elev, hab in SITES:
        if row[5] <= elev <= row[6] and hab in row[7].split(";"):
            out.append(sid)
    return out or [SITES[0][0]]


def build_demo(out: Path, seed: int = 7, scale: float = 1.0, verbose: bool = True) -> Path:
    """Generate the demo dataset into ``out`` and return it."""
    rng = np.random.default_rng(seed)
    out = Path(out)
    for sub in ["reference/audio", "reference/noise", "reference/images", "field/audio", "field/images"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    sites = pd.DataFrame(SITES, columns=["site_id", "site_name", "lat", "lon", "elevation_m", "habitat"])
    sites.to_csv(out / "sites.csv", index=False)
    pd.DataFrame(SPECIES, columns=SPECIES_COLS).to_csv(out / "species_reference.csv", index=False)
    site_hab = dict(zip(sites.site_id, sites.habitat))

    n_ref = max(6, int(24 * scale))
    # ---- reference audio library (known species only) ----
    for sp in KNOWN_AUDIO:
        (out / "reference/audio" / sp).mkdir(exist_ok=True)
        for i in range(n_ref):
            x = make_clip(rng, [sp], noise_kind=None if rng.random() < 0.7 else rng.choice(["wind", "stream"]),
                          snr_db=rng.uniform(12, 25), noise_level=0.2)
            sf.write(out / "reference/audio" / sp / f"{sp}_{i:03d}.wav", x, SR)
    for kind in NOISE_TYPES:
        (out / "reference/noise" / kind).mkdir(exist_ok=True)
        for i in range(max(4, int(12 * scale))):
            x = make_clip(rng, [], noise_kind=kind, noise_level=rng.uniform(0.3, 1.0))
            sf.write(out / "reference/noise" / kind / f"{kind}_{i:03d}.wav", x, SR)

    # ---- reference image library: labelled crops, plus background/vegetation crops ----
    for sp in KNOWN_IMAGE:
        (out / "reference/images" / sp).mkdir(exist_ok=True)
        for i in range(n_ref):
            hab = rng.choice(["shola", "montane_grassland", "riparian", "dry_deciduous", "plantation"])
            img = background(rng, hab)
            bbox = draw_animal(img, sp, rng, scale=rng.uniform(0.8, 1.4))
            img = degrade(img, rng, night=rng.random() < 0.3, blur=float(rng.choice([0, 0, 1.5])), bbox=bbox)
            x0, y0, x1, y1 = bbox
            pad = int(rng.integers(6, 15))
            img.crop((max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad))).save(
                out / "reference/images" / sp / f"{sp}_{i:03d}.jpg", quality=92)
    (out / "reference/images/_background").mkdir(exist_ok=True)
    for i in range(max(10, int(40 * scale))):
        hab = rng.choice(["shola", "montane_grassland", "riparian", "dry_deciduous", "plantation"])
        img = background(rng, hab)
        d = ImageDraw.Draw(img)
        cx, cy = int(rng.integers(40, W - 40)), int(rng.integers(30, H - 30))
        for _ in range(int(rng.integers(1, 5))):  # moving leaves, like a false trigger
            x, y = cx + int(rng.integers(-15, 16)), cy + int(rng.integers(-10, 11))
            r = int(rng.integers(5, 16))
            d.ellipse([x - r, y - r // 2, x + r, y + r // 2], fill=(40, int(rng.integers(90, 140)), 40))
        if rng.random() < 0.35:
            img = night_bg(img)
        cw, ch = int(rng.integers(30, 70)), int(rng.integers(20, 50))
        img.crop((max(0, cx - cw // 2), max(0, cy - ch // 2), min(W, cx + cw // 2), min(H, cy + ch // 2))).save(
            out / "reference/images/_background" / f"bg_{i:03d}.jpg", quality=92)

    # ---- field deployment ----
    start = datetime(2026, 10, 20)
    days = [start + timedelta(days=d) for d in range(21)]
    rows, truth = [], []
    cam_bg = {sid: background(rng, site_hab[sid]) for sid in sites.site_id}
    cam_bg_night = {sid: night_bg(b) for sid, b in cam_bg.items()}

    def add_audio(name, x, site, ts, labels, category, note=""):
        sf.write(out / "field/audio" / name, x, SR)
        rows.append({"file": f"audio/{name}", "site": site, "timestamp": ts, "modality": "audio", "labels": labels})
        truth.append({"file": f"audio/{name}", "true_labels": ";".join(labels), "category": category})

    def add_image(name, img, site, ts, labels, category, note=""):
        img.save(out / "field/images" / name, quality=88)
        rows.append({"file": f"images/{name}", "site": site, "timestamp": ts, "modality": "image", "labels": labels})
        truth.append({"file": f"images/{name}", "true_labels": ";".join(labels), "category": category})

    def k(n):
        return max(1, round(n * scale))

    def _day() -> datetime:
        return days[rng.integers(0, len(days))]

    ai = 0
    # known single-species clips at plausible sites/times (some low SNR / noisy)
    for _ in range(k(110)):
        sp = rng.choice(KNOWN_AUDIO)
        site = rng.choice(_sites_for(sp))
        ts = _time_for(sp, _day(), rng)
        noisy = rng.random() < 0.25
        x = make_clip(rng, [sp], noise_kind=rng.choice(NOISE_TYPES) if noisy else None,
                      snr_db=rng.uniform(2, 8) if noisy else rng.uniform(10, 22), noise_level=rng.uniform(0.2, 0.5))
        add_audio(f"rec_{ai:04d}.wav", x, site, ts, [sp], "known_lowsnr" if noisy else "known"); ai += 1
    # overlapping calls (two species at once)
    for _ in range(k(20)):
        a, b = rng.choice(["nilgiri_laughingthrush", "nilgiri_flycatcher", "malabar_whistling_thrush", "nilgiri_bush_frog"], 2, replace=False)
        site = rng.choice(["S1", "S3", "S7"])
        ts = _dawn_dusk(_day(), rng)
        add_audio(f"rec_{ai:04d}.wav", make_clip(rng, [a, b], snr_db=rng.uniform(12, 20)), site, ts, [a, b], "known_overlap"); ai += 1
    # the mystery caller: recurring at night in Mukurthi (plus one sighting at Doddabetta)
    nights = rng.choice(len(days), 6, replace=False)
    for j, d in enumerate(sorted(nights)):
        for _ in range(2 if j % 2 == 0 else 1):
            add_audio(f"rec_{ai:04d}.wav", make_clip(rng, ["mystery_caller"], snr_db=rng.uniform(10, 18)),
                      "S2", _night_time(days[d], rng), ["mystery_caller"], "unknown"); ai += 1
    add_audio(f"rec_{ai:04d}.wav", make_clip(rng, ["mystery_caller"], snr_db=12), "S3",
              _night_time(days[12], rng), ["mystery_caller"], "unknown"); ai += 1
    # hidden real species (no reference recordings)
    for _ in range(k(8)):
        add_audio(f"rec_{ai:04d}.wav", make_clip(rng, ["nilgiri_pipit"], snr_db=rng.uniform(10, 18)),
                  rng.choice(["S2", "S2", "S3"]), _day_time(_day(), rng), ["nilgiri_pipit"], "unknown"); ai += 1
    # pure environmental noise
    for _ in range(k(40)):
        kind = rng.choice(NOISE_TYPES)
        site = {"vehicle": "S6", "chainsaw": rng.choice(["S5", "S6"]), "stream": rng.choice(["S4", "S7"])}.get(kind, rng.choice(sites.site_id))
        add_audio(f"rec_{ai:04d}.wav", make_clip(rng, [], noise_kind=kind, noise_level=rng.uniform(0.3, 1.0)),
                  site, _day_time(_day(), rng), [kind], "noise"); ai += 1
    # empty recordings (recorder triggered, nothing there)
    for _ in range(k(10)):
        add_audio(f"rec_{ai:04d}.wav", make_clip(rng, []), rng.choice(sites.site_id),
                  _night_time(_day(), rng), [], "empty"); ai += 1
    # ecological anomalies: known species far outside their range
    for sp, site, when in [("white_cheeked_barbet", "S3", _day_time), ("white_cheeked_barbet", "S3", _day_time),
                           ("indian_peafowl", "S2", _night_time)]:
        add_audio(f"rec_{ai:04d}.wav", make_clip(rng, [sp], snr_db=16), site, when(_day(), rng),
                  [sp], "known_anomaly"); ai += 1

    ii = 0
    # camera traps: known mammals
    for _ in range(k(80)):
        sp = rng.choice(KNOWN_IMAGE)
        site = rng.choice(_sites_for(sp))
        ts = _time_for(sp, _day(), rng)
        night = ts.hour >= 19 or ts.hour < 6
        img = frame_from(cam_bg[site], rng)
        bbox = draw_animal(img, sp, rng, scale=rng.uniform(0.8, 1.5))
        r = rng.random()
        img = degrade(img, rng, night=night, blur=float(rng.uniform(2.5, 4)) if r < 0.15 else 0.0, occlude=0.15 <= r < 0.3, bbox=bbox)
        cat = "known_blur" if r < 0.15 else "known_occluded" if r < 0.3 else "known"
        add_image(f"cam_{ii:04d}.jpg", img, site, ts, [sp], cat); ii += 1
    # multiple animals in one frame
    for _ in range(k(5)):
        site = rng.choice(["S1", "S4", "S7"])
        img = frame_from(cam_bg[site], rng)
        draw_animal(img, "sambar", rng, scale=1.1, cx=90, cy=150)
        draw_animal(img, "sambar", rng, scale=0.9, cx=235, cy=165)
        add_image(f"cam_{ii:04d}.jpg", img, site, _day_time(_day(), rng), ["sambar", "sambar"], "known_multi"); ii += 1
    # empty triggers
    for _ in range(k(35)):
        site = rng.choice(sites.site_id)
        night = rng.random() < 0.4
        img = frame_from(cam_bg_night[site] if night else cam_bg[site], rng, sway=rng.random() < 0.7)
        ts = _night_time(_day(), rng) if night else _day_time(_day(), rng)
        add_image(f"cam_{ii:04d}.jpg", img, site, ts, [], "empty"); ii += 1
    # undocumented small carnivore: recurring at night in two shola sites
    for j in range(7):
        site = ["S1", "S7"][j % 2]
        ts = _night_time(days[2 + j * 2], rng)
        img = frame_from(cam_bg[site], rng)
        bbox = draw_animal(img, "undocumented_y", rng, scale=rng.uniform(1.0, 1.4))
        add_image(f"cam_{ii:04d}.jpg", degrade(img, rng, night=True, bbox=bbox), site, ts, ["undocumented_y"], "unknown"); ii += 1
    # anomaly: Nilgiri tahr photographed in lowland dry forest
    for _ in range(2):
        img = frame_from(cam_bg["S5"], rng)
        draw_animal(img, "nilgiri_tahr", rng, scale=1.2)
        add_image(f"cam_{ii:04d}.jpg", img, "S5", _day_time(_day(), rng), ["nilgiri_tahr"], "known_anomaly"); ii += 1
    # paired evidence: peafowl seen and heard at the same moment in Masinagudi
    for _ in range(k(6)):
        ts = _dawn_dusk(_day(), rng)
        x = make_clip(rng, ["indian_peafowl"], snr_db=rng.uniform(10, 18))
        add_audio(f"rec_{ai:04d}.wav", x, "S5", ts, ["indian_peafowl"], "known"); ai += 1
        img = frame_from(cam_bg["S5"], rng)
        draw_animal(img, "indian_peafowl", rng, scale=1.3)
        add_image(f"cam_{ii:04d}.jpg", img, "S5", ts + timedelta(seconds=40), ["indian_peafowl"], "known"); ii += 1
    # paired evidence: leopard on camera + noisy audio at the same time (audio says noise)
    for _ in range(k(3)):
        ts = _night_time(_day(), rng)
        add_audio(f"rec_{ai:04d}.wav", make_clip(rng, [], noise_kind="wind", noise_level=0.8), "S1", ts, ["wind"], "noise"); ai += 1
        img = frame_from(cam_bg["S1"], rng)
        bbox = draw_animal(img, "leopard", rng, scale=1.2)
        add_image(f"cam_{ii:04d}.jpg", degrade(img, rng, night=True, bbox=bbox), "S1", ts + timedelta(seconds=25), ["leopard"], "known"); ii += 1

    # ---- held-out samples for the live "investigate new evidence" demo ----
    (out / "samples").mkdir(exist_ok=True)
    sf.write(out / "samples" / "mystery_call_new_night.wav", make_clip(rng, ["mystery_caller"], snr_db=14), SR)
    sf.write(out / "samples" / "flycatcher_clean.wav", make_clip(rng, ["nilgiri_flycatcher"], snr_db=18), SR)
    sf.write(out / "samples" / "overlap_thrush_and_flycatcher.wav",
             make_clip(rng, ["malabar_whistling_thrush", "nilgiri_flycatcher"], snr_db=16), SR)
    sf.write(out / "samples" / "chainsaw.wav", make_clip(rng, [], noise_kind="chainsaw", noise_level=0.9), SR)
    sf.write(out / "samples" / "laughingthrush_in_rain.wav", make_clip(rng, ["nilgiri_laughingthrush"], noise_kind="rain", snr_db=6, noise_level=0.4), SR)
    img = frame_from(cam_bg["S1"], rng)
    bbox = draw_animal(img, "undocumented_y", rng, scale=1.3)
    degrade(img, rng, night=True, bbox=bbox).save(out / "samples" / "striped_night_visitor_S1.jpg", quality=90)
    img = frame_from(cam_bg["S2"], rng)
    draw_animal(img, "nilgiri_tahr", rng, scale=1.4)
    img.save(out / "samples" / "tahr_mukurthi_S2.jpg", quality=90)

    meta = pd.DataFrame(rows)
    meta = _make_messy(meta, sites, rng)
    meta.to_csv(out / "field" / "observations.csv", index=False)
    pd.DataFrame(truth).to_csv(out / "field" / "ground_truth.csv", index=False)
    _write_occurrences(out, sites, rng)
    (out / "README.txt").write_text(
        "Synthetic demo data generated by forest_detective.synth. Procedural stand-ins, not real recordings.\n"
        "reference/ = labelled library of KNOWN species (+ noise, + background crops)\n"
        "field/     = deployment data to investigate (observations.csv is intentionally messy)\n"
        "field/ground_truth.csv is only used by scripts/evaluate.py\n")
    if verbose:
        print(f"demo data -> {out}  ({ai} recordings, {ii} camera frames)")
    return out


def _make_messy(meta: pd.DataFrame, sites: pd.DataFrame, rng) -> pd.DataFrame:
    """Inject the kinds of problems real field metadata has."""
    variants = {
        "S1": ["S1", "Avalanche Shola", "avalanche", "S-1"], "S2": ["S2", "Mukurthi Grassland", "mukurthi", "MUKURTHI NP"],
        "S3": ["S3", "Doddabetta Shola", "doddabetta"], "S4": ["S4", "Upper Bhavani", "upper bhavani"],
        "S5": ["S5", "Masinagudi Fringe", "masinagudi"], "S6": ["S6", "Kotagiri Tea Estate", "kotagiri"],
        "S7": ["S7", "Parsons Valley", "parsons valley", "Parson's Valley"],
    }
    sl = sites.set_index("site_id")
    fmt_choices = ["%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M", "%Y-%m-%dT%H:%M:%S", "%d-%b-%Y %I:%M %p"]
    out = []
    for _, r in meta.iterrows():
        site = r.site
        ts: datetime = r.timestamp
        lat, lon = sl.loc[site, "lat"] + rng.normal(0, 0.002), sl.loc[site, "lon"] + rng.normal(0, 0.002)
        temp_c = 22 - 0.0058 * sl.loc[site, "elevation_m"] + 5 + rng.normal(0, 2) - (4 if ts.hour < 6 or ts.hour > 19 else 0)
        rec = {
            "File Name": r.file,
            "Site": rng.choice(variants[site]),
            "Recorded At": ts.strftime(fmt_choices[int(rng.integers(0, len(fmt_choices)))]),
            "Latitude": round(lat, 5) if rng.random() > 0.07 else None,
            "Longitude": round(lon, 5) if rng.random() > 0.07 else None,
            "Temp": (f"{temp_c:.1f}C" if rng.random() < 0.5 else f"{temp_c * 9 / 5 + 32:.1f} F") if rng.random() > 0.1 else "",
            "Modality": r.modality if rng.random() > 0.05 else "",
            "Annotator Label": _annotate(list(r.labels), rng),
            "Device": ("AudioMoth-" if r.modality == "audio" else "Browning-") + site,
        }
        out.append(rec)
    df = pd.DataFrame(out)
    # duplicated uploads
    dup = df.sample(n=min(8, len(df)), random_state=int(rng.integers(0, 1e6)))
    return pd.concat([df, dup], ignore_index=True).sample(frac=1.0, random_state=1).reset_index(drop=True)


def _annotate(labels: list[str], rng) -> str:
    """Field-team labels: sparse, inconsistent spelling, sometimes wrong."""
    if rng.random() > 0.35:
        return ""
    if not labels:
        return str(rng.choice(["empty", "nothing", "", "false trigger"]))
    sp = labels[0]
    row = {s[0]: s for s in SPECIES}.get(sp)
    if row is None:
        return str(rng.choice(["unknown call", "??", "unidentified", "insect?", "noise"]))
    opts = [row[1], row[2], row[1].lower(), sp, row[12].split(";")[0], row[1] + "?"]
    if rng.random() < 0.1:  # annotation error
        return str(rng.choice([s[1] for s in SPECIES]))
    return str(rng.choice(opts))


def _write_occurrences(out: Path, sites: pd.DataFrame, rng) -> None:
    """A GBIF-style occurrence table (demo stand-in for scripts/download_gbif.py output)."""
    recs = []
    for row in SPECIES:
        sp, elev_min, elev_max, habs = row[0], row[5], row[6], row[7].split(";")
        for _, s in sites.iterrows():
            if elev_min - 100 <= s.elevation_m <= elev_max + 100 and s.habitat in habs:
                for _ in range(int(rng.integers(3, 12))):
                    recs.append({"species_id": sp, "scientificName": row[2],
                                 "decimalLatitude": s.lat + rng.normal(0, 0.03), "decimalLongitude": s.lon + rng.normal(0, 0.03),
                                 "eventDate": f"20{int(rng.integers(15, 26))}-{int(rng.integers(1, 13)):02d}-15", "source": "synthetic-demo"})
    pd.DataFrame(recs).to_csv(out / "occurrences.csv", index=False)


if __name__ == "__main__":  # pragma: no cover
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data" / "demo"))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args()
    build_demo(Path(a.out), a.seed, a.scale)
