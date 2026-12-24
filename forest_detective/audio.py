"""Acoustic evidence: cleaning, noise separation, overlapping-source separation, features.

Pipeline for one recording::

    load -> resample/mono -> band-pass -> spectral gating (stationary noise removal)
         -> mel spectrogram -> NMF source separation (overlapping calls)
         -> per-source feature vector (+ biological-signal descriptors)

Everything is NumPy/SciPy/scikit-learn so it runs on any laptop. If ``birdnetlib``
is installed you can add BirdNET predictions as extra evidence (see ``birdnet_predict``).
"""
from __future__ import annotations

import warnings
from math import gcd
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import ndimage, signal  # pyrefly: ignore[untyped-import]
from sklearn.decomposition import NMF  # pyrefly: ignore[untyped-import]

from .config import AudioConfig

EPS = 1e-10


# --------------------------------------------------------------------------------------
# Loading and cleaning
# --------------------------------------------------------------------------------------
def load_audio(path: str | Path, cfg: AudioConfig) -> np.ndarray:
    """Load any soundfile-readable file (wav/flac/ogg), mono, resampled, fixed length."""
    y, sr = sf.read(str(path), always_2d=True, dtype="float32")
    y = y.mean(axis=1)
    if sr != cfg.sr:
        g = gcd(sr, cfg.sr)
        y = signal.resample_poly(y, cfg.sr // g, sr // g).astype(np.float32)
    n = int(cfg.sr * cfg.clip_seconds)
    if len(y) < n:
        y = np.pad(y, (0, n - len(y)))
    return y[:n]


def load_audio_windows(path: str | Path, cfg: AudioConfig, max_windows: int = 12) -> list[np.ndarray]:
    """Split a long recording (e.g. a BirdCLEF soundscape) into clip-length windows."""
    y, sr = sf.read(str(path), always_2d=True, dtype="float32")
    y = y.mean(axis=1)
    if sr != cfg.sr:
        g = gcd(sr, cfg.sr)
        y = signal.resample_poly(y, cfg.sr // g, sr // g).astype(np.float32)
    n = int(cfg.sr * cfg.clip_seconds)
    wins = [y[i:i + n] for i in range(0, max(1, len(y) - n // 2), n)][:max_windows]
    return [np.pad(w, (0, n - len(w))) for w in wins]


def bandpass(y: np.ndarray, cfg: AudioConfig) -> np.ndarray:
    hi = min(cfg.bandpass_high, cfg.sr / 2 * 0.95)
    sos = signal.butter(6, [cfg.bandpass_low, hi], btype="band", fs=cfg.sr, output="sos")
    return signal.sosfiltfilt(sos, y).astype(np.float32)


def stft(y: np.ndarray, cfg: AudioConfig) -> np.ndarray:
    _, _, z = signal.stft(y, fs=cfg.sr, nperseg=cfg.n_fft, noverlap=cfg.n_fft - cfg.hop)
    return z


def istft(z: np.ndarray, cfg: AudioConfig, n: int) -> np.ndarray:
    _, y = signal.istft(z, fs=cfg.sr, nperseg=cfg.n_fft, noverlap=cfg.n_fft - cfg.hop)
    y = np.asarray(y, np.float32)
    return np.pad(y, (0, max(0, n - len(y))))[:n]


def spectral_gate(z: np.ndarray, cfg: AudioConfig) -> tuple[np.ndarray, np.ndarray]:
    """Stationary-noise spectral gating.

    The noise floor per frequency is estimated from the quieter 25% of frames.
    Bins that do not rise ``gate_db`` above it are attenuated, with a smoothed mask
    to avoid musical-noise artefacts. Returns (gated STFT, mask).
    """
    mag = np.abs(z)
    floor = np.percentile(mag, 25, axis=1, keepdims=True)
    thresh = floor * 10 ** (cfg.gate_db / 20)
    mask = (mag > thresh).astype(np.float32)
    mask = ndimage.uniform_filter(mask, size=(3, 5))
    gain = cfg.gate_floor + (1 - cfg.gate_floor) * np.clip(mask * 1.5, 0, 1)
    return z * gain, gain


@lru_cache(maxsize=4)
def mel_filterbank(sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    def hz2mel(f):
        return 2595 * np.log10(1 + f / 700)

    def mel2hz(m):
        return 700 * (10 ** (m / 2595) - 1)

    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    mpts = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2))
    fb = np.zeros((n_mels, len(freqs)), np.float32)
    for i in range(n_mels):
        lo, c, hi = mpts[i], mpts[i + 1], mpts[i + 2]
        up = (freqs - lo) / (c - lo + EPS)
        down = (hi - freqs) / (hi - c + EPS)
        fb[i] = np.maximum(0, np.minimum(up, down))
    fb /= fb.sum(axis=1, keepdims=True) + EPS
    return fb


def mel_freqs(cfg: AudioConfig) -> np.ndarray:
    m = np.linspace(2595 * np.log10(1 + cfg.fmin / 700), 2595 * np.log10(1 + cfg.fmax / 700), cfg.n_mels + 2)[1:-1]
    return 700 * (10 ** (m / 2595) - 1)


def to_mel(mag: np.ndarray, cfg: AudioConfig) -> np.ndarray:
    return mel_filterbank(cfg.sr, cfg.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax) @ mag


# --------------------------------------------------------------------------------------
# Overlapping-source separation
# --------------------------------------------------------------------------------------
@dataclass
class Source:
    """One separated sound source in a clip."""

    mel: np.ndarray  # (n_mels, T) magnitude of this source only
    share: float  # fraction of the clip's (gated) energy
    t_start: float
    t_end: float
    f_low: float
    f_high: float
    features: np.ndarray | None = None
    descriptors: dict = field(default_factory=dict)


def _merge_groups(H: np.ndarray, W: np.ndarray, corr_thresh: float = 0.6, smooth: int = 31) -> list[list[int]]:
    """Components whose activations co-vary (harmonics, note sequences) belong to one source."""
    k = H.shape[0]
    parent = list(range(k))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    Hs = ndimage.uniform_filter1d(H, smooth, axis=1)  # ~0.35 s: alternating notes of one call merge
    C = np.corrcoef(Hs + EPS * np.random.default_rng(0).random(Hs.shape))
    for i in range(k):
        for j in range(i + 1, k):
            if C[i, j] > corr_thresh:
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(k):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _span(S: np.ndarray, fr: float) -> tuple[float, float]:
    act = S.sum(0)
    on = np.where(act > 0.2 * act.max())[0]
    return float(on.min() * fr), float((on.max() + 1) * fr)


def _merge_adjacent(parts: list[np.ndarray], mf: np.ndarray, fr: float, ratio=1.35, gap=0.15) -> list[np.ndarray]:
    """Merge pieces that are close in frequency and touch or overlap in time.

    NMF often splits one call into note fragments (a descending laughingthrush
    series, an alternating two-note trill). Pieces from different species tend
    to sit in different frequency bands, so they are kept apart.
    """
    parts = list(parts)
    changed = True
    while changed and len(parts) > 1:
        changed = False
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                pi, pj = float(mf[np.argmax(parts[i].sum(1))]), float(mf[np.argmax(parts[j].sum(1))])
                (a0, a1), (b0, b1) = _span(parts[i], fr), _span(parts[j], fr)
                near_t = max(a0, b0) - min(a1, b1) < gap
                near_f = max(pi, pj) / min(pi, pj) < ratio
                if near_t and near_f:
                    parts[i] = parts[i] + parts[j]
                    parts.pop(j)
                    changed = True
                    break
            if changed:
                break
    return parts


def separate_sources(mel: np.ndarray, cfg: AudioConfig, max_sources: int | None = None) -> list[Source]:
    """Split a gated mel spectrogram into sources with NMF + activation grouping."""
    V = mel + EPS
    k = cfg.nmf_components
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = NMF(n_components=k, init="nndsvda", beta_loss="kullback-leibler", solver="mu",
                    max_iter=250, random_state=0)
        Wm = np.asarray(model.fit_transform(V), np.float32)
        Hm = np.asarray(model.components_, np.float32)
    approx = Wm @ Hm + EPS
    total = float((V ** 2).sum())
    fr = cfg.hop / cfg.sr
    mf = mel_freqs(cfg)
    parts = [V * ((Wm[:, g] @ Hm[g, :]) / approx) for g in _merge_groups(Hm, Wm)]  # Wiener-style soft masks
    parts = _merge_adjacent(parts, mf, fr)
    out = []
    for S in parts:
        share = float((S ** 2).sum() / (total + EPS))
        if share < cfg.min_source_share:
            continue
        act = S.sum(0)
        on = np.where(act > 0.2 * act.max())[0]
        prof = S.sum(1)
        band = np.where(prof > 0.15 * prof.max())[0]
        out.append(Source(S, share, float(on.min() * fr), float((on.max() + 1) * fr),
                          float(mf[band.min()]), float(mf[band.max()])))
    out.sort(key=lambda s: -s.share)
    return out[: max_sources or len(out)]


# --------------------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------------------
def source_features(S: np.ndarray, cfg: AudioConfig) -> tuple[np.ndarray, dict]:
    """Fixed-length, gain-invariant description of a (separated) mel spectrogram.

    Returns (feature vector, human-readable descriptors used by the explainer).
    """
    S = np.maximum(S, EPS)
    act = S.sum(0)
    active = act > 0.15 * act.max()
    if active.sum() < 2:
        active = act >= np.sort(act)[-2]
    Sa = S[:, active]
    L = np.log(Sa)
    L = L - L.max()
    mean_band = L.mean(1)
    std_band = L.std(1)

    def _pool(v: np.ndarray) -> np.ndarray:
        return v.reshape(-1, 2).mean(1)  # 64 -> 32

    prof = Sa.sum(1)
    prof = np.sqrt(prof / prof.sum())
    mf = mel_freqs(cfg)
    peak = mf[np.argmax(Sa, axis=0)]
    lp = np.log2(peak)
    t = np.arange(len(lp))
    slope = float(np.polyfit(t, lp, 1)[0] * len(lp)) if len(lp) > 2 else 0.0
    dpk = float(np.abs(np.diff(lp)).mean()) if len(lp) > 1 else 0.0
    centroid = (mf[:, None] * Sa).sum(0) / Sa.sum(0)
    bw = np.sqrt(((mf[:, None] - centroid) ** 2 * Sa).sum(0) / Sa.sum(0))
    flat = np.exp(np.log(Sa).mean(0)) / Sa.mean(0)  # spectral flatness, ~1 noise, ~0 tonal
    # temporal modulation (pulse rate) of the source envelope
    env = act / (act.max() + EPS)
    frame_rate = cfg.sr / cfg.hop
    spec = np.abs(np.fft.rfft(env - env.mean())) ** 2
    mfreq = np.fft.rfftfreq(len(env), 1 / frame_rate)
    bands = [(0.5, 2), (2, 4), (4, 8), (8, 16), (16, 32)]
    mod = np.array([spec[(mfreq >= a) & (mfreq < b)].sum() for a, b in bands])
    mod = mod / (mod.sum() + EPS)
    onsets = len(signal.find_peaks(env, height=0.3, distance=max(1, int(0.05 * frame_rate)))[0])
    frac = active.mean()
    scalar = np.array([
        np.log2(np.median(peak)) - 11, np.std(lp), slope, dpk,
        np.log2(np.median(centroid)) - 11, np.median(bw) / 2000, np.median(flat), np.std(flat),
        frac, np.log1p(onsets) / 3, np.log1p((np.diff(np.where(active)[0]) > 1).sum()) / 3,
    ])
    feats = np.concatenate([_pool(mean_band) / 10, _pool(std_band) / 3, prof, mod, scalar]).astype(np.float32)
    desc = {
        "peak_hz": float(np.median(peak)),
        "freq_range_hz": (float(np.percentile(peak, 5)), float(np.percentile(peak, 95))),
        "fm_slope_oct": float(slope),
        "tonality": float(1 - np.median(flat)),
        "pulse_rate_band": ["0.5-2", "2-4", "4-8", "8-16", "16-32"][int(np.argmax(mod))] + " Hz",
        "n_onsets": onsets,
        "active_fraction": float(frac),
    }
    return np.nan_to_num(feats), desc


# --------------------------------------------------------------------------------------
# Full clip analysis
# --------------------------------------------------------------------------------------
@dataclass
class ClipAnalysis:
    raw_mel: np.ndarray
    clean_mel: np.ndarray
    clean_audio: np.ndarray
    sources: list[Source]
    rms_clean: float
    snr_db: float
    silent: bool


def analyse_clip(y: np.ndarray, cfg: AudioConfig, max_sources: int = 3) -> ClipAnalysis:
    y = bandpass(y, cfg)
    z = stft(y, cfg)
    raw_mel = to_mel(np.abs(z), cfg)
    zg, gain = spectral_gate(z, cfg)
    clean_mel = to_mel(np.abs(zg), cfg)
    clean = istft(zg, cfg, len(y))
    rms_clean = float(np.sqrt(np.mean(clean ** 2)))
    sig = float((np.abs(z) ** 2 * (gain > 0.5)).sum())
    nse = float((np.abs(z) ** 2 * (gain <= 0.5)).sum())
    snr = 10 * np.log10((sig + EPS) / (nse + EPS))
    peak = float(np.abs(y).max() + EPS)
    silent = rms_clean / peak < cfg.silence_rms * 5 or (gain > 0.5).mean() < 0.004
    sources = [] if silent else separate_sources(clean_mel, cfg, max_sources)
    for s in sources:
        s.features, s.descriptors = source_features(s.mel, cfg)
    return ClipAnalysis(raw_mel, clean_mel, clean, sources, rms_clean, float(snr), bool(silent))


def dominant_source_features(y: np.ndarray, cfg: AudioConfig) -> tuple[np.ndarray, dict]:
    """Features of the strongest source (used for labelled reference clips)."""
    a = analyse_clip(y, cfg, max_sources=1)
    if not a.sources or a.sources[0].features is None:
        f, d = source_features(a.clean_mel, cfg)
        return f, d
    return a.sources[0].features, a.sources[0].descriptors


# --------------------------------------------------------------------------------------
# Augmentations (for the self-supervised encoder)
# --------------------------------------------------------------------------------------
def augment_mel(S: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    S = S * rng.uniform(0.5, 2.0)
    S = np.roll(S, int(rng.integers(-40, 40)), axis=1)
    sh = int(rng.integers(-1, 2))
    if sh:
        S = np.roll(S, sh, axis=0)
    floor = np.percentile(S, 60) * rng.uniform(0.2, 1.5)
    S = S + floor * rng.random(S.shape)
    if rng.random() < 0.5:  # time mask
        t0 = int(rng.integers(0, max(1, S.shape[1] - 30)))
        S[:, t0:t0 + int(rng.integers(5, 30))] *= 0.1
    return S


# --------------------------------------------------------------------------------------
# Explainability: occlusion saliency on the spectrogram
# --------------------------------------------------------------------------------------
def occlusion_saliency(S: np.ndarray, cfg: AudioConfig, score_fn, grid=(8, 10)) -> np.ndarray:
    """Model-agnostic saliency (Grad-CAM-like heatmap without gradients).

    ``score_fn(features) -> float`` is the score being explained (e.g. probability
    of the predicted species, or distance to the nearest known species).
    Each tile of the spectrogram is masked in turn; the drop in score is its importance.
    """
    base = score_fn(source_features(S, cfg)[0])
    fb, tb = grid
    F, T = S.shape
    sal = np.zeros(grid)
    fill = np.percentile(S, 10)
    for i in range(fb):
        for j in range(tb):
            Sm = S.copy()
            Sm[i * F // fb:(i + 1) * F // fb, j * T // tb:(j + 1) * T // tb] = fill
            sal[i, j] = base - score_fn(source_features(Sm, cfg)[0])
    sal = np.maximum(sal, 0)
    sal = sal / (sal.max() + EPS)
    return np.kron(sal, np.ones((int(np.ceil(F / fb)), int(np.ceil(T / tb)))))[:F, :T]


# --------------------------------------------------------------------------------------
# Optional plug-in: BirdNET
# --------------------------------------------------------------------------------------
def birdnet_predict(path: str | Path, lat: float | None = None, lon: float | None = None, min_conf: float = 0.25):
    """Return BirdNET detections if ``birdnetlib`` is installed, else ``None``.

    BirdNET is a strong pretrained bird classifier; use its output as an extra
    modality in fusion when working on real BirdCLEF / Xeno-canto audio.
    """
    try:
        from birdnetlib import Recording  # type: ignore
        from birdnetlib.analyzer import Analyzer  # type: ignore
    except Exception:
        return None
    rec = Recording(Analyzer(), str(path), lat=lat, lon=lon, min_conf=min_conf)
    rec.analyze()
    return rec.detections
