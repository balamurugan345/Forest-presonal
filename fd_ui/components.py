"""Animated, lag-free components for Streamlit.

Every component renders in the browser (canvas / SVG / CSS), so hovering, filtering,
searching, playing audio and toggling views never trigger a Streamlit rerun. Only real
choices (clicking a case, clicking a cluster) send a value back to Python.

Inputs are plain Python lists and dicts, so they work with any backend.
"""
from __future__ import annotations

import base64
import io
import mimetypes
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import streamlit.components.v1 as components

_FRONTEND = Path(__file__).resolve().parent / "frontend"
_component = components.declare_component("fd_ui", path=str(_FRONTEND))

VERDICTS = ["Known species", "New lead", "Needs more evidence", "Noise / false alarm"]


def _call(kind: str, key: str | None, default=None, **args):
    return _component(kind=kind, key=key, default=default, **args)


# ----------------------------------------------------------------------------------- helpers
def quantize_spectrogram(spec: Any, max_cols: int = 360, already_db: bool = False, flip: bool = True,
                         floor_percentile: float = 65.0, ceil_percentile: float = 99.8) -> list[list[int]]:
    """Turn a (freq x time) magnitude or dB array into compact 0-255 rows for the browser.

    Low frequencies are assumed to be row 0 (librosa/scipy convention); ``flip`` puts them at the bottom.
    The colour range runs from the 65th percentile (background) to the loudest 0.2%, so calls stand out.
    Columns are resampled to at most ``max_cols`` so the payload stays small (fast reruns).
    """
    a = np.asarray(spec, dtype=np.float32)
    z = a if already_db else 20 * np.log10(np.maximum(a, 1e-10))
    lo, hi = np.percentile(z, floor_percentile), np.percentile(z, ceil_percentile)
    q = np.clip((z - lo) / (hi - lo + 1e-9) * 255, 0, 255)
    if q.shape[1] > max_cols:
        q = q[:, np.linspace(0, q.shape[1] - 1, max_cols).astype(int)]
    if flip:
        q = q[::-1]
    return q.astype(np.uint8).tolist()


def to_data_url(src: Any, mime: str | None = None) -> str:
    """Path, bytes, or PIL image -> data: URL (so components work without a file server)."""
    if src is None:
        return ""
    if isinstance(src, str) and src.startswith(("data:", "http://", "https://")):
        return src
    if hasattr(src, "save"):  # PIL image
        buf = io.BytesIO()
        src.convert("RGB").save(buf, "JPEG", quality=85)
        data, mime = buf.getvalue(), "image/jpeg"
    elif isinstance(src, (str, Path)):
        p = Path(src)
        data = p.read_bytes()
        mime = mime or mimetypes.guess_type(p.name)[0] or "application/octet-stream"
    else:
        data = bytes(src)
        mime = mime or "application/octet-stream"
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


# ----------------------------------------------------------------------------------- components
def stat_strip(items: Sequence[dict], key: str | None = None) -> None:
    """Counting-up headline numbers.  items: [{"label": "New leads", "value": 30, "tone": "New lead"}]
    ``tone`` is a verdict name (colours the number) or use ``color`` with any CSS colour."""
    _call("stats", key, items=list(items), anim_key="stats")


def case_board(cases: Sequence[dict], selected: str | None = None, height: int = 520,
               verdicts: Iterable[str] | None = None, key: str | None = "fd_case_board") -> str | None:
    """Searchable, filterable investigation queue. Returns the id of the clicked case.

    cases: [{"id", "subject", "verdict", "score", "level", "site", "site_name", "time", "cluster", "tags": [...]}]
    Only ``id``, ``subject`` and ``verdict`` are required. Search and filter chips run in the browser.
    """
    return _call("board", key, default=selected, cases=list(cases), selected=selected, height=height,
                 verdicts=list(verdicts) if verdicts else None)


def verdict_card(verdict: str, confidence: float, headline: str = "", meta: Sequence[dict] = (),
                 reasons: Sequence[str] = (), key: str | None = None) -> None:
    """Verdict with a stamp-in animation and a confidence ring. Animates when the verdict/case changes.
    meta: [{"label": "priority", "value": "Critical 88"}]"""
    _call("verdict", key, verdict=verdict, confidence=float(confidence), headline=headline,
          meta=[{"label": m["label"], "value": str(m["value"])} for m in meta], reasons=list(reasons),
          anim_key=f"{verdict}|{headline}")


def spectrogram_player(spec: Any, audio: Any = None, duration: float = 5.0, fmin: float = 200.0, fmax: float = 10000.0,
                       spec_raw: Any = None, boxes: Sequence[dict] = (), saliency: Any = None, title: str = "",
                       height: int = 220, scan: bool = True, scan_ms: int = 1400, spec_label: str = "Cleaned", scale: str = "mel",
                       key: str | None = None) -> None:
    """Spectrogram that scans in, then plays the recording with a moving playhead (click to seek).

    spec / spec_raw: 2-D arrays (freq x time, magnitude) or lists already from ``quantize_spectrogram``.
    audio: path, bytes or URL. boxes: [{"t0","t1","f0","f1","label","verdict"}] in seconds and Hz.
    scale: frequency axis of the rows, "mel" (default), "log" or "linear"; used to place boxes.
    saliency: optional small 2-D grid in [0, 1] (rows top=high frequency) shown as a heat overlay.
    """
    def prep(s):
        if s is None:
            return None
        if isinstance(s, list) and s and isinstance(s[0], list) and isinstance(s[0][0], int):
            return s
        return quantize_spectrogram(s)

    _call("spectrogram", key, spec=prep(spec), spec_raw=prep(spec_raw), audio=to_data_url(audio, "audio/wav") if audio is not None else None,
          duration=float(duration), fmin=float(fmin), fmax=float(fmax), boxes=[dict(b) for b in boxes],
          saliency=np.asarray(saliency).round(3).tolist() if saliency is not None else None, title=title,
          height=height, scan_ms=scan_ms if scan else 0, spec_label=spec_label, scale=scale,
          anim_key=f"{title}|{len(boxes)}" if scan else "static")


def bar_list(items: Sequence[dict], marks: Sequence[dict] = (), title: str = "", max_value: float | None = None,
             color: str = "#9bc98a", decimals: int = 2, key: str | None = None) -> None:
    """Animated horizontal bars. items: [{"label", "value", "color"?, "text"?}];
    marks: vertical threshold lines [{"at": 1.0, "label": "typical member", "color": "#9bc98a"}]."""
    _call("bars", key, items=[dict(i) for i in items], marks=[dict(m) for m in marks], title=title, max=max_value,
          color=color, decimals=decimals, anim_key=title)


def suspect_lineup(distances: dict[str, float], known: float = 1.0, new: float = 1.1, title: str = "How far from each known species",
                   top: int = 6, key: str | None = None) -> None:
    """Distance to each known species divided by that species' typical spread. 1 = typical member."""
    items = sorted(distances.items(), key=lambda kv: kv[1])[:top]
    col = lambda v: "#9bc98a" if v <= known else ("#f4b740" if v >= new else "#b7a6e8")
    bar_list([{"label": k, "value": float(v), "color": col(v)} for k, v in items],
             marks=[{"at": known, "label": "typical member", "color": "#9bc98a"}, {"at": new, "label": "new lead", "color": "#f4b740"}],
             title=title, max_value=max(new * 1.6, max([v for _, v in items] or [1]) * 1.05), key=key)


def score_groups(groups: Sequence[dict], key: str | None = None) -> None:
    """Grouped metric bars (0-1). groups: [{"title", "items": [{"label", "values": [{"name", "value", "color"}]}]}]"""
    _call("score_groups", key, groups=list(groups), anim_key="scores")


def cluster_map(points: Sequence[dict], clusters: Sequence[dict] = (), selected: str | None = None, height: int = 420,
                colors: dict | None = None, key: str | None = "fd_cluster_map") -> str | None:
    """2-D embedding scatter (UMAP/t-SNE/PCA). Points fly in from the centre once; hover shows labels.
    points: [{"x", "y", "cluster", "label", "verdict"}]; clusters: [{"id", "kind"}]. Returns the clicked cluster id."""
    return _call("scatter", key, default=selected, points=list(points), clusters=list(clusters), selected=selected,
                 height=height, colors=colors, anim_key="scatter")


def timeline(events: Sequence[dict], start: str, end: str, title: str = "", key: str | None = None) -> None:
    """Dots on day lanes. events: [{"date": "2026-10-24", "lane": "S2", "verdict", "label"}]"""
    _call("timeline", key, events=list(events), start=start, end=end, title=title, anim_key=title)


def site_map(sites: Sequence[dict], height: int = 420, key: str | None = None) -> None:
    """Offline SVG map (no tiles). sites: [{"name","lat","lon","elevation","habitat","value","highlight"}];
    sites with highlight > 0 pulse (e.g. new leads)."""
    _call("sitemap", key, sites=list(sites), height=height, anim_key="map")


def camera_frame(image: Any, boxes: Sequence[dict] = (), width: int | None = None, height: int | None = None,
                 alt: str = "camera-trap frame", max_width: int = 920, enhanced: bool = False, key: str | None = None) -> None:
    """Camera-trap frame with detection boxes that draw themselves, plus an Enhance toggle (brightens dark or IR frames in the browser).
    boxes: [{"bbox": [x0,y0,x1,y1], "bbox_norm": [nx0,ny0,nx1,ny1], "label", "short_label", "verdict"}] in the image's pixel coordinates."""
    if (width is None or height is None) and hasattr(image, "size"):
        width, height = image.size
    if width is None or height is None:
        from PIL import Image, ImageOps

        with Image.open(image if not isinstance(image, (bytes, bytearray)) else io.BytesIO(image)) as im0:
            im_tr = ImageOps.exif_transpose(im0) or im0
            width, height = im_tr.size
    _call("frame", key, src=to_data_url(image, "image/jpeg"), boxes=[dict(b) for b in boxes], width=width, height=height,
          alt=alt, max_width=max_width, enhanced=enhanced, anim_key=str(image) if isinstance(image, (str, Path)) else str(id(image)))


def report(markdown_text: str) -> None:
    """Case report text with the theme's report styling."""
    import streamlit as st

    st.markdown(f"<div class='fd-report'>\n\n{markdown_text}\n\n</div>", unsafe_allow_html=True)
