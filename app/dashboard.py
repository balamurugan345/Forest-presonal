"""Forest Detective: Nocturnal Canopy Forensic Workstation powered by fd_ui.

    streamlit run app/dashboard.py
"""
from __future__ import annotations

import html
import json
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import fd_ui as ui  # noqa: E402
from forest_detective import VERDICT_KNOWN, VERDICT_NEW, VERDICT_NOISE, VERDICT_UNSURE, VERDICTS  # noqa: E402
from forest_detective import image as I  # noqa: E402
from forest_detective.config import get_config  # noqa: E402
from forest_detective.reasoning import CaseHearing, evidence_packet, recommended_actions  # noqa: E402

ui.apply_theme("Forest Detective · Canopy Forensics", "🕵️", "wide")

A_EXT = {".wav", ".flac", ".ogg", ".mp3"}
SCREENS = ["Cases", "Patterns", "Sites", "Investigate", "Model check", "Ghost"]
PLOT_BG = "#15373b"
PLOT_TEXT = "#dde8e2"
PLOT_GRID = "#2a5357"


def _safe_json(val, fallback=None):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return [] if fallback is None else fallback
    if isinstance(val, (list, dict)):
        return val
    if isinstance(val, str) and val.strip():
        try:
            return json.loads(val)
        except Exception:
            return [] if fallback is None else fallback
    return [] if fallback is None else fallback


def style_fig(fig: go.Figure, height: int = 340, margin: dict[str, Any] | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(21,55,59,0.55)",
        font={"family": "Atkinson Hyperlegible, sans-serif", "color": PLOT_TEXT, "size": 12},
        height=height,
        margin=margin or dict(l=18, r=18, t=42, b=18),
    )
    fig.update_xaxes(gridcolor=PLOT_GRID, zerolinecolor=PLOT_GRID)
    fig.update_yaxes(gridcolor=PLOT_GRID, zerolinecolor=PLOT_GRID)
    return fig


# --------------------------------------------------------------------------------------
# Sidebar: Dataset switcher & AI hearing config
# --------------------------------------------------------------------------------------
cfg = get_config()
presets = {
    "Demo · Nilgiris (synthetic)": (ROOT / "data" / "demo", ROOT / "outputs"),
    "Real · LILA + Xeno-canto + ESC-50": (ROOT / "data" / "real", ROOT / "outputs" / "real"),
    "Custom paths": (cfg.data_dir, cfg.out_dir),
}

with st.sidebar:
    st.markdown("### 🕵️ Canopy Ops")
    st.caption("Mission 02 · Beyond the Canopy")
    preset = st.radio("Workspace dataset", list(presets), index=0, key="ws_preset")
    if preset == "Custom paths":
        data_dir = Path(st.text_input("Data directory", str(cfg.data_dir)))
        out_dir = Path(st.text_input("Results directory", str(cfg.out_dir)))
    else:
        data_dir, out_dir = presets[preset]
        real_ready = (ROOT / "data" / "real" / "field" / "observations.csv").exists()
        if preset.startswith("Real") and not real_ready:
            st.warning("Real dataset not prepared yet. Run the download scripts in `scripts/` first.")
    cfg.data_dir, cfg.out_dir = data_dir, out_dir

    st.divider()
    st.markdown("**AI Case Hearing**")
    if cfg.llm.enabled:
        st.success(f"`{cfg.llm.provider}` · `{cfg.llm.resolved_model}`", icon="🧠")
    else:
        st.info("Offline forensic writer active. Set `LLM_API_KEY` in `.env` for live LLM hearings.")

    if st.button("Re-run pipeline", width="stretch"):
        from forest_detective.pipeline import run

        with st.spinner("Running full open-set investigation pipeline..."):
            run(cfg)
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()

    st.caption("v2 · `fd_ui` · Hierarchical BioCLIP · Offline-capable")


if not (out_dir / "cases.json").exists():
    st.title("Forest Detective")
    st.warning(f"No investigation results found in `{out_dir}` yet.")
    if st.button("Generate demo data (if needed) and run investigation", type="primary"):
        from forest_detective.pipeline import run
        from forest_detective.synth import build_demo

        with st.spinner("Running investigation pipeline..."):
            if not (data_dir / "field" / "observations.csv").exists():
                build_demo(data_dir)
            run(cfg)
        st.rerun()
    st.stop()


# --------------------------------------------------------------------------------------
# Cached Loaders
# --------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_cases(out: str, mtime: float) -> list[dict]:
    return json.loads((Path(out) / "cases.json").read_text())


@st.cache_data(show_spinner=False)
def load_detections(out: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(Path(out) / "detections.csv")


@st.cache_data(show_spinner=False)
def load_clusters(out: str, mtime: float) -> list[dict]:
    p = Path(out) / "clusters.csv"
    if not p.exists() or p.stat().st_size <= 5:
        return []
    return pd.read_csv(p).to_dict("records")


@st.cache_data(show_spinner=False)
def load_json_cached(path_str: str, mtime: float) -> dict:
    p = Path(path_str)
    return json.loads(p.read_text()) if p.exists() else {}


@st.cache_data(show_spinner=False)
def load_sites(data: str) -> list[dict]:
    return pd.read_csv(Path(data) / "sites.csv").to_dict("records")


@st.cache_data(show_spinner=False)
def load_species(data: str) -> pd.DataFrame:
    return pd.read_csv(Path(data) / "species_reference.csv")


@st.cache_data(show_spinner=False, max_entries=64)
def spectrogram_for(path: str):
    """Raw and cleaned mel spectrograms quantized for fast browser playback."""
    from forest_detective.audio import analyse_clip, load_audio

    acfg = get_config().audio
    a = analyse_clip(load_audio(path, acfg), acfg)
    return ui.quantize_spectrogram(a.clean_mel), ui.quantize_spectrogram(a.raw_mel), acfg.clip_seconds, acfg.fmin, acfg.fmax


@st.cache_data(show_spinner=False)
def board_rows(cases_list: list[dict]) -> list[dict]:
    rows = []
    for c in cases_list:
        dets = c.get("detections", [])
        names = sorted({d.get("top_name") for d in dets if d.get("verdict") == VERDICT_KNOWN and d.get("top_name")})
        if c["verdict"] == VERDICT_NEW:
            cat_hint = c.get("bio_category")
            subject = f"Unfamiliar {cat_hint.lower()}" if cat_hint else ("Unfamiliar " + " and ".join(c.get("modalities") or ["signal"]))
        elif c["verdict"] == VERDICT_NOISE:
            subject = ", ".join(c.get("noise_types") or []).capitalize() or "Background noise"
        elif names:
            subject = ", ".join(names)
        else:
            subject = "Unclear " + " and ".join(c.get("modalities") or ["signal"])
        tags = []
        if c.get("ecological_anomaly"):
            tags.append("ecological anomaly")
        if c.get("human_disturbance"):
            tags.append(", ".join(c["human_disturbance"]))
        if c.get("bio_category"):
            tags.append(c["bio_category"])
        rows.append({
            "id": c["case_id"],
            "subject": subject,
            "verdict": c["verdict"],
            "score": c.get("priority_score", 0),
            "level": c.get("priority_level", ""),
            "site": c.get("site"),
            "site_name": c.get("site_name"),
            "time": str(c.get("timestamp") or "")[:16],
            "cluster": (c.get("cluster") or {}).get("cluster_id"),
            "tags": tags,
        })
    return sorted(rows, key=lambda r: -r["score"])


@st.cache_resource(show_spinner="Loading wildlife models")
def investigator(out: str, data: str, mtime: float):
    from forest_detective.pipeline import Investigator

    return Investigator(Path(out), Path(data))


@st.cache_resource(show_spinner=False)
def get_hearing(out: str) -> CaseHearing:
    return CaseHearing(get_config().llm, Path(out) / "llm_cache.json")


mtime = (out_dir / "cases.json").stat().st_mtime
cases = load_cases(str(out_dir), mtime)
summary = load_json_cached(str(out_dir / "summary.json"), mtime)
metrics = load_json_cached(str(out_dir / "metrics.json"), mtime)
cleaning = load_json_cached(str(out_dir / "cleaning_report.json"), mtime)
species_ref = load_species(str(data_dir))
common = dict(zip(species_ref.species_id, species_ref.common_name))
hearing = get_hearing(str(out_dir))


# --------------------------------------------------------------------------------------
# Header, Interactive Guide Popup (@st.dialog), & Top KPI Stat Strip
# --------------------------------------------------------------------------------------
GUIDE_DIR = ROOT / "app" / "assets" / "guide"
GUIDE_STEPS: list[dict[str, Any]] = [
    {
        "title": "Step 1 of 6 · Why Forest Detective? (Cases Overview)",
        "why": (
            "Ordinary wildlife AI forces every unknown sound or animal photo into a fixed species label, "
            "creating false biodiversity counts and hiding rare species. Forest Detective separates every observation into "
            "4 honest verdicts: Known species, New lead, Needs more evidence, and Noise / false alarm."
        ),
        "how": [
            "1. Use the search bar or verdict pills (Known species, New lead, Needs more evidence, Noise) on the left to filter the priority queue.",
            "2. Click any prioritized case to open its full forensic evidence packet on the right.",
            "3. Play the audio clip with the Raw vs Cleaned spectrogram toggle and review the Detective verdict ring.",
        ],
        "img": "1_cases.jpg",
        "caption": "Cases workspace: searchable priority queue + verdict stamp + Raw/Cleaned spectrogram player",
    },
    {
        "title": "Step 2 of 6 · Visual Evidence, Line-Up & Ecology",
        "why": (
            "Shows why a case was confirmed or held back — pairing animal detection boxes with calibrated distance line-ups "
            "and habitat plausibility checks (elevation, habitat, time of day, season, occurrence records)."
        ),
        "how": [
            "1. Inspect the camera-trap detection boxes and toggle Enhance in the top-right corner to inspect dark/IR frames.",
            "2. Compare the Suspect line-up distances (<= 1.0 typical member vs >= 1.1 unfamiliar new lead).",
            "3. Click Hold AI Case Hearing to weigh all audio, camera, and habitat clues into a plain-English report.",
        ],
        "img": "2_camera_case.jpg",
        "caption": "Camera-trap inspection: bounding box overlay + suspect distance line-up + ecological fit bars",
    },
    {
        "title": "Step 3 of 6 · Pattern Discovery (Recurring Unknowns)",
        "why": (
            "Even when a species is missing from the reference library, recurring sightings at different nights or stations "
            "signal a real undocumented resident rather than random noise."
        ),
        "how": [
            "1. Open the Patterns tab from the top navigation bar.",
            "2. Explore the 2-D UMAP embedding scatter of unlabelled unknown detections.",
            "3. Click any cluster pill or dot (e.g. Pattern A5) to inspect its recurrence timeline and camera gallery.",
        ],
        "img": "3_patterns.jpg",
        "caption": "Pattern Discovery: UMAP clustering + multi-night recurrence timeline",
    },
    {
        "title": "Step 4 of 6 · Offline Site Map & Ecological Trends",
        "why": (
            "Helps conservation rangers pinpoint exactly which stations harbor new leads and track confirmed species activity "
            "without needing an internet connection."
        ),
        "how": [
            "1. Open the Sites tab to view the reserve network map (halo size scales with elevation; amber pulse = new leads).",
            "2. Hover over any site dot to inspect habitat type, elevation, detections, and new-lead count.",
            "3. Scroll down to view the species-by-site heatmap and daily wildlife activity trends.",
        ],
        "img": "4_sites.jpg",
        "caption": "Sites overview: offline reserve map highlighting new-lead hotspots",
    },
    {
        "title": "Step 5 of 6 · Live Wildlife Investigation (Upload Your Own Media)",
        "why": (
            "Lets you test any new wildlife photo or audio clip right away. Stage-1 BioCLIP separates Birds, Mammals, "
            "Reptiles, Amphibians, Insects, and Noise first so a bird is never mislabeled as a mammal."
        ),
        "how": [
            "1. Open the Investigate tab and upload a .jpg/.png/.wav/.mp3 file (or pick a built-in demo sample).",
            "2. Leave site/time metadata unchecked for pure visual testing, or enable optional site/time checks.",
            "3. Click Investigate to view Biological Category, Top-3 species candidates (Confirmed vs Tentative Zero-Shot), and explanation.",
        ],
        "img": "5_investigate.jpg",
        "caption": "Live Investigation studio: instant hierarchical classification, open-set verdict & spectrogram/image boxes",
    },
    {
        "title": "Step 6 of 6 · Model Benchmarks & Ghost Population Audits",
        "why": (
            "Proves scientific reliability on held-out species before deployment, and extends the platform in Ghost to "
            "separate camera firmware false-positive drift from true ecological occupancy under strict audit budgets."
        ),
        "how": [
            "1. Open Model check to audit audio vs camera accuracy, unknown AUROC, noise rejection, and before-vs-after benchmarks.",
            "2. Open Ghost to inspect firmware F1/F2 false-positive inflation, corrected presence trajectories, and MILP field plans.",
            "3. Open the top-left sidebar (<<) anytime to switch between Demo, Real (LILA + Xeno-canto + ESC-50), or Custom datasets.",
        ],
        "img": "6_model_check.jpg",
        "caption": "Model evaluation: open-set benchmarks across known accuracy, unknown isolation, and noise rejection",
    },
]


@st.cache_data(show_spinner=False)
def _guide_carousel_html() -> str:
    slides_data = []
    for stp in GUIDE_STEPS:
        ip = GUIDE_DIR / stp["img"]
        slides_data.append({
            "title": stp["title"],
            "why": stp["why"],
            "how": stp["how"],
            "caption": stp["caption"],
            "img": ui.to_data_url(ip) if ip.exists() else "",
        })
    payload = json.dumps(slides_data)
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{background:transparent;color:#dde8e2;font-family:"Atkinson Hyperlegible","Segoe UI",system-ui,sans-serif;overflow:hidden}}
  .wrap{{display:flex;flex-direction:column;gap:10px;padding:2px 2px 4px 2px}}
  .topbar{{display:flex;align-items:center;justify-content:space-between;gap:10px}}
  .step-title{{font-family:"Bricolage Grotesque","Segoe UI",sans-serif;font-size:15px;font-weight:700;color:#dde8e2}}
  .controls{{display:flex;align-items:center;gap:8px}}
  .btn{{background:#0f2a2e;color:#dde8e2;border:1px solid #2a5357;border-radius:8px;padding:6px 13px;font-size:13px;font-weight:700;cursor:pointer;transition:border-color .15s,color .15s,transform .1s}}
  .btn:hover:not(:disabled){{border-color:#f4b740;color:#f4b740}}
  .btn:active:not(:disabled){{transform:scale(.97)}}
  .btn:disabled{{opacity:.38;cursor:not-allowed}}
  .btn.accent{{background:#f4b740;color:#1d1a0f;border-color:#f4b740}}
  .btn.accent:hover:not(:disabled){{color:#1d1a0f;filter:brightness(1.06)}}
  .dots{{display:flex;gap:5px;align-items:center}}
  .dot{{width:24px;height:6px;border-radius:999px;background:#2a5357;border:none;cursor:pointer;transition:background .25s,width .25s}}
  .dot.active{{background:#f4b740;width:36px}}
  .prog-track{{height:5px;background:#0f2a2e;border-radius:999px;overflow:hidden;border:1px solid #2a5357}}
  .prog-fill{{height:100%;background:#f4b740;border-radius:999px;transition:width .35s cubic-bezier(.22,.8,.22,1)}}
  .viewport{{width:100%;overflow:hidden;border-radius:12px}}
  .track{{display:flex;width:100%;transition:transform .38s cubic-bezier(.22,.8,.22,1);will-change:transform}}
  .slide{{min-width:100%;display:grid;grid-template-columns:1fr 1.12fr;gap:16px;align-items:start;padding:2px}}
  .card{{background:rgba(15,42,46,.82);border:1px solid #2a5357;border-radius:12px;padding:13px 15px}}
  .sec-why{{font-size:12.5px;font-weight:700;color:#9bc98a;margin-bottom:4px;text-transform:uppercase;letter-spacing:.04em}}
  .txt-why{{font-size:13px;line-height:1.48;color:#dde8e2;margin-bottom:11px}}
  .sec-how{{font-size:12.5px;font-weight:700;color:#f4b740;margin-bottom:5px;text-transform:uppercase;letter-spacing:.04em}}
  .how-item{{font-size:12.8px;line-height:1.46;color:#dde8e2;margin-bottom:5px}}
  .shot-box{{background:#0f2a2e;border:1px solid #2a5357;border-radius:12px;padding:8px;text-align:center}}
  .shot-box img{{width:100%;max-height:262px;object-fit:contain;border-radius:8px;display:block;margin:0 auto}}
  .cap{{font-size:11.5px;color:#93aaa3;margin-top:6px}}
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div id="stTitle" class="step-title"></div>
    <div class="controls">
      <div id="dots" class="dots"></div>
      <button id="prevBtn" class="btn">⬅️ Prev</button>
      <button id="nextBtn" class="btn accent">Next ➡️</button>
    </div>
  </div>
  <div class="prog-track"><div id="progFill" class="prog-fill"></div></div>
  <div class="viewport"><div id="track" class="track"></div></div>
</div>
<script>
const STEPS = {payload};
let idx = 0;
const track = document.getElementById("track");
const dots = document.getElementById("dots");
const titleEl = document.getElementById("stTitle");
const progEl = document.getElementById("progFill");
const prevBtn = document.getElementById("prevBtn");
const nextBtn = document.getElementById("nextBtn");

function esc(s){{return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;")}}

STEPS.forEach((s, i) => {{
  const slide = document.createElement("div");
  slide.className = "slide";
  slide.innerHTML = `
    <div class="card">
      <div class="sec-why">🌿 Why this matters</div>
      <div class="txt-why">${{esc(s.why)}}</div>
      <div class="sec-how">🚀 How to use it</div>
      ${{s.how.map(h => `<div class="how-item">${{esc(h)}}</div>`).join("")}}
    </div>
    <div class="shot-box">
      ${{s.img ? `<img src="${{s.img}}" alt="${{esc(s.title)}}">` : ""}}
      <div class="cap">${{esc(s.caption)}}</div>
    </div>`;
  track.appendChild(slide);

  const d = document.createElement("button");
  d.className = "dot";
  d.title = `Step ${{i+1}}`;
  d.onclick = () => go(i);
  dots.appendChild(d);
}});

function go(n){{
  idx = Math.max(0, Math.min(STEPS.length - 1, n));
  track.style.transform = `translateX(-${{idx * 100}}%)`;
  titleEl.textContent = STEPS[idx].title;
  progEl.style.width = `${{((idx + 1) / STEPS.length) * 100}}%`;
  prevBtn.disabled = idx === 0;
  nextBtn.disabled = idx === STEPS.length - 1;
  nextBtn.textContent = idx === STEPS.length - 1 ? "Last Step" : "Next ➡️";
  Array.from(dots.children).forEach((d, i) => d.classList.toggle("active", i === idx));
}}

prevBtn.onclick = () => go(idx - 1);
nextBtn.onclick = () => go(idx + 1);
window.addEventListener("keydown", e => {{
  if (e.key === "ArrowRight") go(idx + 1);
  if (e.key === "ArrowLeft") go(idx - 1);
}});
go(0);
</script>
</body>
</html>"""


def _close_guide():
    st.session_state.guide_open = False


@st.dialog("📖 Forest Detective · Interactive Guide & Purpose", width="large", on_dismiss=_close_guide)
def show_guide_modal():
    import streamlit.components.v1 as components

    components.html(_guide_carousel_html(), height=415, scrolling=False)
    c_sp, c_ok = st.columns([3.5, 1.3])
    c_sp.caption("Use Next ➡️ / ⬅️ Prev or keyboard arrows to slide smoothly between steps.")
    if c_ok.button("✅ Start Exploring", type="primary", width="stretch", key="gd_done"):
        st.session_state.guide_open = False
        st.rerun()


if "guide_open" not in st.session_state:
    st.session_state.guide_open = True

hdr_l, hdr_r = st.columns([5, 1.3], vertical_alignment="bottom")
with hdr_l:
    st.title("Forest Detective")
    st.caption("Every recording and camera frame becomes a case. The ones nobody can name rise to the top.")
with hdr_r:
    if st.button("📖 How to Use (Guide)", width="stretch", key="btn_open_guide"):
        st.session_state.guide_step = 0
        st.session_state.guide_open = True

if st.session_state.get("guide_open", False):
    show_guide_modal()

vc = summary.get("verdicts") or pd.Series([c["verdict"] for c in cases]).value_counts().to_dict()
ui.stat_strip([
    {"label": "cases opened", "value": summary.get("n_cases", len(cases))},
    {"label": "new leads", "value": int(vc.get(VERDICT_NEW, 0)), "tone": VERDICT_NEW},
    {"label": "known species", "value": int(vc.get(VERDICT_KNOWN, 0)), "tone": VERDICT_KNOWN},
    {"label": "need more evidence", "value": int(vc.get(VERDICT_UNSURE, 0)), "tone": VERDICT_UNSURE},
    {"label": "false alarms", "value": int(vc.get(VERDICT_NOISE, 0)), "tone": VERDICT_NOISE},
    {"label": "recurring patterns", "value": int(summary.get("clusters", len(load_clusters(str(out_dir), mtime))))},
], key=f"stats_{out_dir}")

screen = st.segmented_control(
    "Screen",
    SCREENS,
    default="Cases",
    label_visibility="collapsed",
    key="screen",
) or "Cases"


# --------------------------------------------------------------------------------------
# Shared Forensic Case File Renderer (used by Cases & Investigate)
# --------------------------------------------------------------------------------------
def _render_hierarchy_panel(case: dict, dets: list[dict]) -> None:
    img_all = [d for d in dets if d.get("modality") == "image"]
    det_info = case.get("detector_info") or case.get("detector") or {}
    if not img_all and not det_info:
        return

    if det_info and not det_info.get("available", True):
        st.error(
            f"**DETECTOR UNAVAILABLE** (`{det_info.get('backend', 'detector')}`): "
            f"{det_info.get('error') or 'Object detector weights missing or failed to load. Wildlife classification halted safely.'}"
        )

    animal_dets = [
        d for d in img_all
        if d.get("object_class", "animal") == "animal" and (d.get("bio_category") or d.get("candidates") or d.get("top"))
    ]
    human_dets = [d for d in img_all if d.get("object_class") == "person"]
    vehicle_dets = [d for d in img_all if d.get("object_class") == "vehicle"]
    n_animals = int(case.get("n_animals", len(animal_dets)))
    n_humans = int(case.get("n_humans", len(human_dets)))
    n_vehicles = int(case.get("n_vehicles", len(vehicle_dets)))
    n_objects = int(case.get("n_objects", len([d for d in img_all if d.get("object_id") or d.get("bbox")])))

    det_backend = det_info.get("backend") or "megadetector-v6"
    det_ver = det_info.get("version") or (img_all[0].get("detector_version") if img_all else "MDV6b-yolov9c")
    det_sha = det_info.get("checksum") or det_info.get("weights_sha256")
    det_status_txt = f"{det_backend} ({det_ver})" + (f" · {str(det_sha)[:8]}" if det_sha else "")
    det_badge = (
        f"<span class='fd-badge' style='background:#0f766e;color:#ccfbf1;'>Detector: {html.escape(det_status_txt)}</span>"
        if det_info.get("available", True)
        else f"<span class='fd-badge' style='background:#7f1d1d;color:#fee2e2;'>Detector Unavailable: {html.escape(str(det_backend))}</span>"
    )
    obj_counts_badge = (
        f"<span class='fd-badge' style='background:#1e293b;color:#e2e8e2;'>"
        f"Objects: {n_objects} · Animals: {n_animals} · Humans: {n_humans} · Vehicles: {n_vehicles}</span>"
    )

    if animal_dets:
        d0 = animal_dets[0]
        src_raw = d0.get("prediction_source", "reference_library")
        is_confirmed = d0["verdict"] == VERDICT_KNOWN and src_raw == "reference_library"
        if is_confirmed:
            src_badge = "<span class='fd-badge' style='background:#166534;color:#dcfce7;'>Confirmed (Reference Library)</span>"
        elif src_raw == "zero_shot_bioclip":
            src_badge = "<span class='fd-badge' style='background:#6d28d9;color:#ede9fe;'>Tentative Suggestion (Zero-Shot BioCLIP · Unconfirmed)</span>"
        else:
            src_badge = f"<span class='fd-badge' style='background:#334155;color:#e2e8f0;'>{html.escape(str(d0.get('recognition_status') or d0['verdict']))}</span>"

        cat_txt = f"{d0.get('bio_category') or 'Unknown'} ({d0.get('category_confidence', 0):.0%})"
        cands = _safe_json(d0.get("candidates"), [])
        top_cand = cands[0] if cands else {}
        disp_common = d0.get("top_name") or top_cand.get("common_name") or (common.get(d0.get("top"), "") if d0.get("top") else "Unidentified")
        disp_sci = d0.get("scientific_name") or top_cand.get("scientific_name") or ""
        tax_fam = d0.get("taxonomic_family") or ""
        tax_gen = d0.get("taxonomic_genus") or ""
        sp_status = d0.get("species_status") or ("confirmed_species" if is_confirmed else "tentative_species")
        tax_line = " · ".join(
            p for p in [
                f"Family: {tax_fam}" if tax_fam else "",
                f"Genus: {tax_gen}" if tax_gen else "",
                f"Taxonomic Resolution: {sp_status.replace('_', ' ')}",
            ] if p
        )
        plaus_val = d0.get("plausibility")
        plaus_txt = (
            f"{plaus_val:.2f}"
            if isinstance(plaus_val, (int, float))
            else "Ecological validation unavailable — location or timestamp not provided."
        )

        meta_src = case.get("metadata_source")
        meta_badge = ""
        if meta_src == "not_provided":
            meta_badge = "<span class='fd-badge' style='background:#334155;color:#cbd5e1;'>Visual-only (no site/time metadata)</span>"
        elif meta_src == "user_provided":
            meta_badge = "<span class='fd-badge' style='background:#0f766e;color:#ccfbf1;'>User-provided metadata</span>"
        m_ver = case.get("model_version") or d0.get("model_version") or "hierarchical-bioclip"
        ver_badge = f"<span class='fd-badge' style='background:#1e293b;color:#93c5fd;'>Model: {html.escape(str(m_ver))}</span>"

        det_conf = d0.get("detector_confidence", d0.get("animal_presence_confidence", d0.get("bio_prob", 0.0)))
        raw_nov = d0.get("raw_novelty", d0.get("novelty", 0.0))

        st.html(
            f"""
            <div class='fd-hier-card'>
              <div>
                {src_badge}
                {det_badge}
                {obj_counts_badge}
                <span class='fd-badge' style='background:#115e59;color:#ccfbf1;'>Category: {html.escape(cat_txt)}</span>
                {meta_badge}
                {ver_badge}
              </div>
              <div style='font-family:"Bricolage Grotesque",sans-serif;font-size:1.15rem;font-weight:700;margin-top:8px;color:#dde8e2;'>
                {html.escape(str(disp_common))}
                {f"<span style='font-weight:400;font-style:italic;color:#93aaa3;'> ({html.escape(disp_sci)})</span>" if disp_sci else ""}
              </div>
              {f"<div style='font-size:0.82rem;color:#b7a6e8;margin-top:2px;'>{html.escape(tax_line)}</div>" if tax_line else ""}
              <div style='font-size:0.84rem;color:#93aaa3;margin-top:6px;line-height:1.5;'>
                <b style='color:#dde8e2;'>Status:</b> {html.escape(str(d0.get('recognition_status') or d0['verdict']))} ·
                <b style='color:#dde8e2;'>Detector Conf:</b> {det_conf:.0%} ·
                <b style='color:#dde8e2;'>Category Confidence:</b> {d0.get('category_confidence', 0):.0%} ·
                <b style='color:#dde8e2;'>Species ID Confidence:</b> {d0.get('species_confidence', d0.get('top_prob', 0)):.0%} ·
                <b style='color:#dde8e2;'>Novelty Confidence:</b> {d0.get('novelty_confidence', 0):.0%} ·
                <b style='color:#dde8e2;'>Verdict Confidence:</b> {case.get('confidence', 0):.0%}<br/>
                <b style='color:#dde8e2;'>Subject Crop Quality:</b> {d0.get('quality', 0):.0%} ·
                <b style='color:#dde8e2;'>Raw Novelty Ratio:</b> {raw_nov:.2f}× ·
                <b style='color:#dde8e2;'>Ecological Plausibility:</b> {html.escape(plaus_txt)}
              </div>
            </div>
            """
        )

        if len(animal_dets) > 1:
            multi_summary = ", ".join(
                f"{d.get('object_id') or 'obj'}: {d.get('bio_category', '?')} — {d.get('top_name') or d.get('top') or 'unknown'} ({d.get('confidence', 0):.0%})"
                for d in animal_dets
            )
            st.caption(f"🐾 Multi-animal regions detected ({len(animal_dets)}): {multi_summary}")

        if cands:
            st.markdown("**Top-3 Plausible Species Candidates**")
            cand_rows = [
                {
                    "Rank": i + 1,
                    "Common Name": cd.get("common_name", cd.get("species_id")),
                    "Scientific Name": cd.get("scientific_name", "—"),
                    "Category": cd.get("category", "—"),
                    "Score": round(float(cd.get("prob", 0.0)), 3),
                    "Support": "Confirmed Reference" if (is_confirmed and i == 0 and cd.get("source") == "reference_library") else (
                        "Reference Library" if cd.get("source") == "reference_library" else "Zero-Shot BioCLIP (Tentative)"
                    ),
                }
                for i, cd in enumerate(cands[:3])
            ]
            st.dataframe(pd.DataFrame(cand_rows), hide_index=True, width="stretch")
    else:
        st.html(
            f"""
            <div class='fd-hier-card'>
              <div>
                <span class='fd-badge' style='background:#334155;color:#e2e8f0;'>Non-Target / No Wildlife Confirmed</span>
                {det_badge}
                {obj_counts_badge}
              </div>
              <div style='font-size:0.86rem;color:#93aaa3;margin-top:8px;'>
                Object-first routing stopped wildlife classification because no target wildlife animal region was detected
                (Humans: {n_humans}, Vehicles: {n_vehicles}, Animals: {n_animals}).
              </div>
            </div>
            """
        )

    if any(d.get("object_id") for d in img_all):
        st.markdown("**Detected Objects Breakdown (Object-First Routing)**")
        obj_rows = [
            {
                "Object": d.get("object_id") or "—",
                "Class": str(d.get("object_class") or "—").capitalize(),
                "Det Conf": f"{float(d.get('detector_confidence', 0.0)):.0%}",
                "Crop Quality": f"{float(d.get('quality', 0.0)):.0%}",
                "Bio Category": d.get("bio_category") or "Non-target (Skipped)",
                "Taxonomic Label": (
                    d.get("object_verdict")
                    if d.get("object_class") in ("person", "vehicle")
                    else (
                        f"{d.get('top_name') or d.get('top') or 'Unresolved'}"
                        + (f" [{d.get('taxonomic_family')}]" if d.get("taxonomic_family") else "")
                    )
                ),
                "Object Verdict": d.get("object_verdict") or d.get("verdict"),
                "DB Tier": d.get("record_tier") or "—",
            }
            for d in img_all
        ]
        st.dataframe(pd.DataFrame(obj_rows), hide_index=True, width="stretch")

    exp_d = animal_dets[0] if animal_dets else (img_all[0] if img_all else None)
    if exp_d and exp_d.get("reasons"):
        st.caption("**Explanation:** " + " ".join(exp_d["reasons"]))
    pf = case.get("priority_factors")
    if isinstance(pf, dict) and pf:
        pf_txt = ", ".join(f"{k.replace('_', ' ')}: +{v}" if k != "base" else f"base: {v}" for k, v in pf.items() if isinstance(v, (int, float)) and v)
        st.caption(f"**Priority breakdown ({case.get('priority_score', '')}/100):** {pf_txt}")
    acts = recommended_actions(case)
    if acts:
        st.caption("**Recommended investigation:** " + "; ".join(acts))

    if case.get("inference_log"):
        with st.expander("🔍 Inference Diagnostic Log & DB Routing Tier", expanded=False):
            tier_disp = case.get("stored_tiers") or case.get("record_tier") or (img_all[0].get("record_tier") if img_all else "unrouted")
            st.write(f"**Storage Tier:** `{tier_disp}` · **Wildlife Discovery Priority:** `{case.get('wildlife_discovery_priority', case.get('priority_score', 0))}/100`")
            st.json(case["inference_log"])


def case_file(case: dict, live: bool = False) -> None:
    dets = case.get("detections", [])
    reasons = (case.get("priority_reasons") or []) + (case.get("notes") or [])[:2]
    head = {
        VERDICT_NEW: "Outside the calibrated reference library — never forced into a known species.",
        VERDICT_KNOWN: "Matches the reference library and aligns with site ecology.",
        VERDICT_UNSURE: "Biological signal detected, but confidence or quality is insufficient to commit.",
        VERDICT_NOISE: "No wildlife animal confirmed; trigger matches background or non-biological content.",
    }.get(case["verdict"], "")

    meta_items = [{"label": "priority", "value": f"{case.get('priority_level', '')} {case.get('priority_score', '')}"}]
    if case.get("site") and case.get("site_name"):
        meta_items.append({"label": "site", "value": case["site_name"]})
    if case.get("elevation_m") is not None:
        meta_items.append({"label": "elevation", "value": f"{case['elevation_m']} m"})
    if case.get("timestamp"):
        meta_items.append({"label": "recorded", "value": str(case["timestamp"])[:16]})
    if not case.get("site") and not case.get("timestamp"):
        meta_items.append({"label": "metadata", "value": "visual-only (no site/time)"})

    v_cols = {
        VERDICT_KNOWN: "#9bc98a",
        VERDICT_NEW: "#b7a6e8",
        VERDICT_UNSURE: "#f4b740",
        VERDICT_NOISE: "#7e918b",
    }
    vc_hex = v_cols.get(case["verdict"], "#93aaa3")
    conf_v = float(max(0.0, min(1.0, case.get("confidence", 0.0))))
    circ = 2.0 * 3.14159265 * 28.0
    dash_off = circ * (1.0 - conf_v)
    meta_html = "".join(
        f"<div style='min-width:110px;'><div style='font-family:\"Bricolage Grotesque\",sans-serif;font-weight:700;font-size:1.28rem;color:#dde8e2;line-height:1.15;'>{html.escape(m['value'])}</div>"
        f"<div style='font-size:0.78rem;color:#93aaa3;margin-top:2px;'>{html.escape(m['label'])}</div></div>"
        for m in meta_items
    )
    reasons_html = (
        "<ul style='margin:12px 0 0 0;padding-left:18px;color:#dde8e2;font-size:0.92rem;line-height:1.45;'>"
        + "".join(f"<li style='margin:3px 0;'>{html.escape(str(r))}</li>" for r in reasons)
        + "</ul>"
    ) if reasons else ""

    st.html(
        f"""
        <div style='position:relative;border-radius:14px;padding:18px 22px;margin:4px 0 12px 0;
                    background:linear-gradient(120deg, color-mix(in srgb,{vc_hex} 16%, #15373b), #15373b 62%);
                    border:1px solid color-mix(in srgb,{vc_hex} 45%, #2a5357);'>
          <div style='display:flex;justify-content:space-between;align-items:flex-start;gap:16px;'>
            <div style='min-width:0;flex:1;'>
              <div style='font-family:"Bricolage Grotesque",sans-serif;font-weight:700;font-size:2.05rem;line-height:1.08;color:{vc_hex};letter-spacing:-0.02em;'>
                {html.escape(str(case["verdict"]))}
              </div>
              <div style='margin-top:6px;font-size:0.98rem;color:#dde8e2;max-width:64ch;'>
                {html.escape(head)}
              </div>
            </div>
            <svg width="72" height="72" viewBox="0 0 72 72" style="flex:none;" aria-label="confidence {round(conf_v * 100)} percent">
              <circle cx="36" cy="36" r="28" fill="none" stroke="#2a5357" stroke-width="6.5"/>
              <circle cx="36" cy="36" r="28" fill="none" stroke="{vc_hex}" stroke-width="6.5" stroke-linecap="round"
                      stroke-dasharray="{circ:.2f}" stroke-dashoffset="{dash_off:.2f}"
                      transform="rotate(-90 36 36)"/>
              <text x="36" y="42" text-anchor="middle" fill="#dde8e2"
                    style='font-family:"Bricolage Grotesque",sans-serif;font-weight:700;font-size:17px;'>{round(conf_v * 100)}</text>
            </svg>
          </div>
          <div style='display:flex;flex-wrap:wrap;gap:22px;margin-top:14px;'>
            {meta_html}
          </div>
          {reasons_html}
        </div>
        """
    )

    _render_hierarchy_panel(case, dets)

    audio_dets = [d for d in dets if d["modality"] == "audio"]
    img_dets = [d for d in dets if d["modality"] == "image"]

    if audio_dets:
        ap = Path(case["files"][0]) if (live and case.get("files")) else (data_dir / "field" / audio_dets[0]["file"])
        if ap.exists():
            clean, raw, dur, fmin, fmax = spectrogram_for(str(ap))
            boxes = [
                {
                    "t0": d["time_span_s"][0],
                    "t1": d["time_span_s"][1],
                    "f0": d["freq_span_hz"][0],
                    "f1": d["freq_span_hz"][1],
                    "label": d.get("top_name") if d["verdict"] == VERDICT_KNOWN else d["verdict"],
                    "verdict": d["verdict"],
                }
                for d in audio_dets
                if d.get("time_span_s") and d.get("freq_span_hz") and d["verdict"] != VERDICT_NOISE
            ]
            ui.spectrogram_player(
                clean,
                audio=ap,
                spec_raw=raw,
                duration=dur,
                fmin=fmin,
                fmax=fmax,
                boxes=boxes,
                title=audio_dets[0]["file"],
                key=f"spec_{case['case_id']}_{live}",
            )

    if img_dets:
        from PIL import Image, ImageOps

        files_to_show = [Path(case["files"][0])] if (live and case.get("files")) else [data_dir / "field" / f for f in sorted({d["file"] for d in img_dets})]
        for idx_p, ip in enumerate(files_to_show[:2]):
            if ip.exists():
                f_boxes = []
                matched_dets = []
                for d in img_dets:
                    if not (d.get("bbox") and (live or d["file"] == ip.name or str(ip).endswith(d["file"]))):
                        continue
                    n_tag = len(f_boxes) + 1
                    oc = d.get("object_class", "animal")
                    d_conf = float(d.get("detector_confidence", d.get("bio_prob", 0.0)))
                    if oc in ("person", "vehicle"):
                        role = "Human" if oc == "person" else "Vehicle"
                        short_lbl = f"#{n_tag} {role} {d_conf:.0%}"
                        bx_lbl = f"#{n_tag} {d.get('object_verdict') or f'Non-target: {role}'} ({d_conf:.0%})"
                        bx_verdict = VERDICT_NOISE
                    else:
                        sp_nm = d.get("top_name") or d.get("top") or d.get("taxonomic_family") or "Unresolved"
                        short_name = str(sp_nm).replace(" (tentative)", "")
                        if len(short_name) > 16:
                            short_name = short_name[:15] + "…"
                        sp_conf = float(d.get("species_confidence") or 0.0)
                        conf_disp = sp_conf if (d.get("top") and sp_conf > 0) else d_conf
                        short_lbl = f"#{n_tag} {short_name} {conf_disp:.0%}"
                        cat_nm = d.get("bio_category") or "Wildlife"
                        bx_lbl = f"#{n_tag} {cat_nm}: {sp_nm} ({conf_disp:.0%})"
                        bx_verdict = d.get("verdict", VERDICT_UNSURE)
                    bnorm = _safe_json(d.get("bbox_norm"), None)
                    f_boxes.append({
                        "bbox": _safe_json(d["bbox"]),
                        "bbox_norm": bnorm if (isinstance(bnorm, list) and len(bnorm) == 4) else None,
                        "verdict": bx_verdict,
                        "label": bx_lbl,
                        "short_label": short_lbl,
                    })
                    matched_dets.append((n_tag, d, bx_lbl, bx_verdict))
                ui.camera_frame(str(ip), boxes=f_boxes, max_width=920, key=f"img_{case['case_id']}_{idx_p}_{live}")

                if matched_dets:
                    with Image.open(ip) as im_raw:
                        im_tr = ImageOps.exif_transpose(im_raw) or im_raw
                        im_full = im_tr.convert("RGB")
                        iw, ih = im_full.size
                    st.markdown("**🎯 Spotted Detections Gallery (Zoomed Crops)**")
                    g_cols = st.columns(min(4, len(matched_dets)), gap="small")
                    for idx_c, (n_tag, dc, bx_lbl, bx_verdict) in enumerate(matched_dets):
                        bn = _safe_json(dc.get("bbox_norm"), None)
                        if isinstance(bn, list) and len(bn) == 4:
                            cx0, cy0, cx1, cy1 = int(bn[0] * iw), int(bn[1] * ih), int(bn[2] * iw), int(bn[3] * ih)
                        else:
                            bx = _safe_json(dc["bbox"], [0, 0, iw, ih])
                            cx0, cy0, cx1, cy1 = map(int, bx)
                        pad_px = max(12, int(0.12 * max(cx1 - cx0, cy1 - cy0)))
                        crop_im = im_full.crop((
                            max(0, cx0 - pad_px),
                            max(0, cy0 - pad_px),
                            min(iw, cx1 + pad_px),
                            min(ih, cy1 + pad_px),
                        ))
                        col_w = g_cols[idx_c % min(4, len(matched_dets))]
                        qual_txt = f"Q {float(dc.get('quality', 0.0)):.0%}"
                        col_w.image(crop_im, caption=f"{bx_lbl} · {qual_txt} · {bx_verdict}", width="stretch")

    animal_leads = [
        d for d in dets
        if d.get("object_class", "animal") == "animal" and d.get("verdict") != VERDICT_NOISE
    ]
    lead = max(animal_leads, key=lambda d: d.get("novelty") or 0, default=None)
    c1, c2 = st.columns(2, gap="large")
    with c1:
        dists = _safe_json(lead.get("distances"), {}) if lead else {}
        if isinstance(dists, dict) and dists:
            ui.suspect_lineup(
                {common.get(k, k.replace("_", " ").capitalize()): float(v) for k, v in dists.items()},
                title="Suspect line-up (distance / typical radius)",
                key=f"lineup_{case['case_id']}_{live}",
            )
    with c2:
        pchecks = _safe_json(lead.get("plausibility_checks"), {}) if lead else {}
        if lead and isinstance(pchecks, dict) and pchecks:
            ui.bar_list(
                [
                    {
                        "label": k.replace("_", " ").capitalize(),
                        "value": float(v),
                        "color": "#9bc98a" if v >= 0.7 else ("#f4b740" if v >= 0.4 else "#ff8a5b"),
                    }
                    for k, v in pchecks.items()
                ],
                title=f"Does {lead.get('top_name') or 'it'} belong here?",
                max_value=1,
                key=f"eco_{case['case_id']}_{live}",
            )

    if case.get("suspects_without_reference"):
        with st.expander("Plausible ecological candidates missing from reference library", expanded=False):
            for s in case["suspects_without_reference"]:
                st.markdown(f"- **{s['common_name']}** (*{s['scientific_name']}*), IUCN {s['iucn']}, habitat fit {s['plausibility']:.0%}")

    # Forensic Report & Live AI Case Hearing
    h_key = f"hearing_{case['case_id']}_{live}"
    col_h1, col_h2 = st.columns([2, 1])
    with col_h1:
        if st.button(
            "Hold AI Case Hearing",
            key=f"btn_hear_{case['case_id']}_{live}",
            type="primary",
            width="stretch",
            disabled=not hearing.available,
            help=None if hearing.available else "Set LLM_PROVIDER and LLM_API_KEY in .env for AI case hearings",
        ):
            with st.spinner("Weighing acoustic, visual, and ecological evidence..."):
                st.session_state[h_key] = hearing.hear(case)
    res = st.session_state.get(h_key)
    rep_md = res["report"] if (res and not res.get("error")) else case.get("report", "")
    if res and res.get("error"):
        st.error(f"LLM hearing fallback to offline report: {res['error']}")
    with col_h2:
        import base64
        import streamlit.components.v1 as components
        from forest_detective.report_pdf import build_case_pdf

        pdf_img_paths = (
            [Path(case["files"][0])]
            if (live and case.get("files"))
            else [data_dir / "field" / fn for fn in sorted({str(d["file"]) for d in img_dets if d.get("file")})]
        )
        pdf_bytes = build_case_pdf(case, image_paths=pdf_img_paths, rep_md=rep_md, live=live)
        pdf_fname = f"{case['case_id']}_report.pdf"
        st.download_button(
            "⬇️ Export Report (.pdf)",
            data=pdf_bytes,
            file_name=pdf_fname,
            mime="application/pdf",
            key=f"dl_rep_{case['case_id']}_{live}",
            on_click="ignore",
            width="stretch",
        )
        pdf_b64 = base64.b64encode(pdf_bytes).decode("ascii")
        safe_fname = html.escape(pdf_fname, quote=True)
        components.html(
            f"""
            <style>
              body {{ margin:0; padding:0; background:transparent; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }}
              .fd-pdf-a {{
                display:flex; align-items:center; justify-content:center; gap:6px;
                width:100%; box-sizing:border-box; padding:7px 12px; border-radius:10px;
                border:1px solid rgba(155,201,138,0.35); background:#15373b; color:#dde8e2;
                font-size:13px; font-weight:500; text-decoration:none; cursor:pointer;
                transition:border-color .15s, background .15s;
              }}
              .fd-pdf-a:hover {{ border-color:#f4b740; background:#1b454a; color:#ffffff; }}
            </style>
            <a id="fdPdfLink" class="fd-pdf-a" download="{safe_fname}" href="#">⬇️ Direct Save PDF (Safari / Backup)</a>
            <script>
              (function(){{
                const b64 = "{pdf_b64}";
                const bin = atob(b64);
                const bytes = new Uint8Array(bin.length);
                for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
                const blob = new Blob([bytes], {{type: "application/pdf"}});
                const url = URL.createObjectURL(blob);
                const a = document.getElementById("fdPdfLink");
                a.href = url;
                a.download = "{safe_fname}";
              }})();
            </script>
            """,
            height=40,
        )
    if rep_md:
        ui.report(rep_md)

    if not live:
        rev_path = out_dir / "expert_reviews.json"
        reviews = json.loads(rev_path.read_text()) if rev_path.exists() else {}
        cur_rev = reviews.get(case["case_id"], {})
        with st.expander("🧑‍🔬 Expert Review & Audit Trail", expanded=bool(cur_rev)):
            rev_opts = ["Unreviewed", "Confirmed Known", "Verified New Lead", "Needs More Evidence", "Noise / False Alarm"]
            cur_status = cur_rev.get("status", "Unreviewed")
            r_status = st.selectbox(
                "Biologist ruling",
                rev_opts,
                index=rev_opts.index(cur_status) if cur_status in rev_opts else 0,
                key=f"rev_st_{case['case_id']}",
            )
            r_label = st.text_input("Verified species / taxon label (optional)", value=cur_rev.get("verified_label", ""), key=f"rev_lb_{case['case_id']}")
            r_note = st.text_area("Review note", value=cur_rev.get("note", ""), height=68, key=f"rev_nt_{case['case_id']}")
            if st.button("Save Review", key=f"rev_save_{case['case_id']}"):
                reviews[case["case_id"]] = {
                    "case_id": case["case_id"],
                    "status": r_status,
                    "verified_label": r_label.strip(),
                    "note": r_note.strip(),
                    "ml_verdict": case["verdict"],
                    "ml_confidence": case.get("confidence"),
                    "reviewed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                rev_path.write_text(json.dumps(reviews, indent=1))
                st.success("Review saved to audit trail (models not auto-retrained).")


# --------------------------------------------------------------------------------------
# Screen 1: Cases
# --------------------------------------------------------------------------------------
@st.fragment
def cases_screen():
    rows = board_rows(cases)
    if not rows:
        st.info("No cases found.")
        return
    left, right = st.columns([5, 7], gap="large")
    with left:
        picked = ui.case_board(rows, selected=st.session_state.get("case") or rows[0]["id"], height=660, key=f"board_{out_dir}")
        if picked:
            st.session_state.case = picked
    with right:
        cid = st.session_state.get("case") or rows[0]["id"]
        case = next((c for c in cases if c["case_id"] == cid), cases[0])
        st.subheader(f"Case {case['case_id']}")
        case_file(case, live=False)


# --------------------------------------------------------------------------------------
# Screen 2: Patterns
# --------------------------------------------------------------------------------------
@st.fragment
def patterns_screen():
    det = load_detections(str(out_dir), mtime)
    clusters = load_clusters(str(out_dir), mtime)
    if "umap_x" not in det.columns or det.dropna(subset=["umap_x"]).empty:
        st.info("No unknown detections to cluster in this dataset.")
        return
    pts = det.dropna(subset=["umap_x"])
    points = [
        {
            "x": float(ux),
            "y": float(uy),
            "cluster": cl_id if isinstance(cl_id, str) else None,
            "verdict": vd,
            "label": f"{md}, {st_id}, {dt}",
        }
        for ux, uy, cl_id, vd, md, st_id, dt in zip(
            pts["umap_x"], pts["umap_y"], pts["cluster_id"], pts["verdict"], pts["modality"], pts["site"], pts["date"]
        )
    ]
    left, right = st.columns([7, 5], gap="large")
    with left:
        sel = ui.cluster_map(
            points,
            [{"id": c["cluster_id"], "kind": c["kind"]} for c in clusters],
            selected=st.session_state.get("sel_cluster"),
            height=480,
            key=f"cmap_{out_dir}",
        )
        if sel:
            st.session_state.sel_cluster = sel
    with right:
        sel_id = st.session_state.get("sel_cluster")
        c = next((x for x in clusters if x["cluster_id"] == sel_id), None)
        if not c:
            st.subheader("Pick a pattern")
            st.write("Each dot is one observation the model refused to force into a known species. Click a cluster to inspect when and where it recurred.")
        else:
            st.subheader(f"Pattern {c['cluster_id']}: {c['kind']}")
            st.write(
                f"{c['size']} detections across {c['distinct_days']} different days at {c['sites']} "
                f"({c['nocturnal_share']:.0%} at night). Seen from {c['first_seen']} to {c['last_seen']}."
            )
            members = det[det.cluster_id == sel_id]
            if len(members):
                ui.timeline(
                    [
                        {"date": str(r.date), "lane": str(r.site), "verdict": str(r.verdict), "label": f"{r.site} {r.timestamp}"}
                        for r in members.itertuples()
                    ],
                    start=str(det.date.min()),
                    end=str(det.date.max()),
                    title=str(sel_id),
                    key=f"tl_{sel_id}_{out_dir}",
                )
                img_mem = members[members.modality == "image"].head(6)
                if len(img_mem):
                    gcols = st.columns(3)
                    for i_g, r in enumerate(img_mem.itertuples()):
                        p_img = data_dir / "field" / str(r.file)
                        if p_img.exists():
                            gcols[i_g % 3].image(I.enhance(I.load_image(p_img)), caption=f"{r.site} · {r.date}", width="stretch")


# --------------------------------------------------------------------------------------
# Screen 3: Sites
# --------------------------------------------------------------------------------------
def sites_screen():
    det = load_detections(str(out_dir), mtime)
    sites_list = load_sites(str(data_dir))
    by = det.groupby("site").agg(n=("det_id", "size"), new=("verdict", lambda s: int((s == VERDICT_NEW).sum())))
    ui.site_map(
        [
            {
                "name": s["site_name"],
                "lat": float(s["lat"]),
                "lon": float(s["lon"]),
                "elevation": int(s["elevation_m"]),
                "habitat": str(s["habitat"]).replace("_", " "),
                "value": int(by.n.get(s["site_id"], 0)),
                "highlight": int(by.new.get(s["site_id"], 0)),
            }
            for s in sites_list
        ],
        height=440,
        key=f"smap_{out_dir}",
    )
    kn = det[det.verdict == VERDICT_KNOWN].copy()
    if len(kn):
        kn["species"] = kn["top"].map(lambda s: common.get(s, s))
        piv = pd.crosstab(kn["species"], kn["site"])
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.plotly_chart(style_fig(px.imshow(piv, text_auto=True, color_continuous_scale="Tealgrn", aspect="auto", title="Known Species Detections by Site"), height=340), width="stretch")
        with c2:
            if "date" in kn.columns:
                daily = kn.groupby(["date", "species"]).size().reset_index(name="detections")
                st.plotly_chart(style_fig(px.line(daily, x="date", y="detections", color="species", markers=True, title="Daily Confirmed Species Activity"), height=340), width="stretch")


# --------------------------------------------------------------------------------------
# Screen 4: Investigate
# --------------------------------------------------------------------------------------
def investigate_screen():
    st.subheader("Open a new case")
    st.caption(
        "Upload a wildlife photo or audio clip (or pick a built-in demo sample). "
        "Hierarchical BioCLIP classifies biological category first, compares against calibrated reference species, "
        "and surfaces tentative zero-shot taxonomic candidates when outside the reference library."
    )
    sites_list = load_sites(str(data_dir))
    site_names = {s["site_id"]: s["site_name"] for s in sites_list}
    samples = sorted((data_dir / "samples").glob("*")) if (data_dir / "samples").exists() else []

    with st.form("inv"):
        c1, c2, c3 = st.columns([2, 1.5, 1.5])
        f = c1.file_uploader("Recording or camera frame", type=["wav", "flac", "ogg", "mp3", "jpg", "jpeg", "png"])
        sample = c1.selectbox("...or pick a demo sample", ["(none)"] + [p.name for p in samples])
        attach_meta = c2.checkbox(
            "Provide site & timestamp metadata (optional)",
            value=False,
            help="Leave unchecked when testing external photos so synthetic demo site/date defaults are never fabricated.",
        )
        save_live = c2.checkbox(
            "Route result to tiered observation store",
            value=True,
            help="Saves into confirmed / tentative / expert_review / non_target / rejected JSONL stores safely without polluting confirmed species.",
        )
        online_lookup = True
        site_sel = c2.selectbox("Site", [s["site_id"] for s in sites_list], format_func=lambda s: f"{s} · {site_names.get(s, s)}")
        day = c3.date_input("Observation Date", pd.Timestamp("2026-11-12"))
        hour = c3.time_input("Observation Time", pd.Timestamp("2026-11-12 22:40").time())
        go_btn = st.form_submit_button("Investigate", type="primary")

    if go_btn:
        path = None
        if f is not None:
            tmp_dir = Path(tempfile.mkdtemp())
            path = tmp_dir / f.name
            path.write_bytes(f.getvalue())
        elif sample != "(none)":
            path = data_dir / "samples" / sample

        if path is None:
            st.warning("Upload a file or choose a demo sample first.")
        else:
            with st.spinner("Running MegaDetector v6 object detection, object-first routing & BioCLIP inference..."):
                t_inf = time.perf_counter()
                use_site = site_sel if attach_meta else None
                day_val = day[0] if isinstance(day, tuple) else day
                use_when = pd.Timestamp.combine(day_val, hour) if (attach_meta and day_val is not None and hour is not None) else None
                meta_src = (
                    ("synthetic_demo" if (f is None and sample != "(none)" and "demo" in str(data_dir).lower()) else "user_provided")
                    if attach_meta
                    else "not_provided"
                )
                case = investigator(str(out_dir), str(data_dir), mtime).investigate(
                    path, site=use_site, when=use_when, metadata_source=meta_src, save_records=save_live,
                    enable_web_lookup=online_lookup,
                )
                case["inference_ms"] = round((time.perf_counter() - t_inf) * 1000.0, 1)
                case.pop("_items", None)
                case["files"] = [str(path)]
                st.session_state.new_case = case

    if "new_case" in st.session_state:
        lc = st.session_state.new_case
        if lc.get("inference_ms") is not None:
            st.caption(f"⏱️ Live inference completed in {lc['inference_ms']} ms")
        case_file(lc, live=True)


# --------------------------------------------------------------------------------------
# Screen 5: Model Check
# --------------------------------------------------------------------------------------
def model_screen():
    if not metrics:
        st.info("No `field/ground_truth.csv` benchmark available in this workspace.")
    else:
        col = {"Audio": "#f4b740", "Camera": "#9bc98a"}

        def g(k):
            return [{"name": n, "value": (metrics.get(src) or {}).get(k), "color": col[n]} for n, src in (("Audio", "audio"), ("Camera", "image"))]

        ui.score_groups(
            [
                {
                    "title": "Naming known species",
                    "items": [
                        {"label": "Right when it answers", "values": g("known_accuracy_when_answered")},
                        {"label": "Answers at all", "values": g("known_coverage")},
                    ],
                },
                {
                    "title": "Catching the unknown",
                    "items": [
                        {"label": "Separates unknown from known", "values": g("unknown_detection_auroc")},
                        {"label": "Unknown kept out of known", "values": g("unknown_not_forced_known")},
                        {"label": "Groups same unknown together", "values": g("unknown_cluster_purity")},
                    ],
                },
                {
                    "title": "Ignoring noise",
                    "items": [
                        {"label": "Noise rejected", "values": g("noise_rejection_rate")},
                        {"label": "Known lost as noise", "values": g("known_wrongly_rejected_as_noise")},
                    ],
                },
            ],
            key=f"scores_{out_dir}",
        )

    ew_path = ROOT / "outputs" / "eval_wildlife_report.json"
    if ew_path.exists():
        st.divider()
        st.subheader("Independent Wildlife Hierarchy Benchmark (Before vs After)")
        ew = json.loads(ew_path.read_text())
        bef, aft = ew.get("before_legacy", {}), ew.get("after_hierarchical_bioclip", {})
        comp_df = pd.DataFrame([
            {
                "Metric": k.replace("_", " ").capitalize(),
                "Before (Legacy Flat)": bef.get(k),
                "After (Hierarchical BioCLIP)": aft.get(k),
            }
            for k in aft
        ])
        st.dataframe(comp_df, hide_index=True, width="stretch")

    tr_rep_p = ROOT / "outputs" / "trained" / "training_report.json"
    if tr_rep_p.exists():
        st.divider()
        rep = json.loads(tr_rep_p.read_text())
        st.subheader(f"Trained Production Model Diagnostics · `{rep.get('model_version', 'v2')}`")
        sp_m = rep.get("stage3_species", {})
        s1_m = rep.get("stage1_detector", {})
        s2_m = rep.get("stage2_category", {})
        cal_m = rep.get("calibration", {})
        os_m = rep.get("open_set_untouched", {})
        op_m = rep.get("operational", {})
        ds_sp = rep.get("dataset_splits", {})
        ui.stat_strip([
            {"label": "stage-1 4-way acc", "value": f"{s1_m.get('test_4way_accuracy', 0):.1%}", "tone": VERDICT_KNOWN},
            {"label": "stage-2 cat acc", "value": f"{s2_m.get('test_accuracy', 0):.1%}", "tone": VERDICT_KNOWN},
            {"label": "top-1 / top-3 sp", "value": f"{sp_m.get('top1_accuracy', 0):.0%} / {sp_m.get('top3_accuracy', 0):.0%}", "tone": VERDICT_KNOWN},
            {"label": "temp-scaled ECE", "value": f"{cal_m.get('calibrated_ece', 0):.3f}", "tone": VERDICT_UNSURE},
            {"label": "open-set AUROC", "value": f"{os_m.get('unknown_auroc', 0):.3f}", "tone": VERDICT_NEW},
            {"label": "mean latency", "value": f"{op_m.get('mean_inference_ms', 0):.0f} ms"},
        ], key="v2_model_strip")
        st.caption(
            f"**Dataset provenance:** `{rep.get('dataset_dir')}` · splits: train={ds_sp.get('train', 0)}, val={ds_sp.get('val', 0)}, "
            f"test={ds_sp.get('test', 0)}, held-out unseen={ds_sp.get('test_unseen', 0)} · "
            f"Supported reference classes: **{sp_m.get('n_classes', 0)}** ({sp_m.get('selected_model', '')}) + offline BioCLIP zero-shot catalog."
        )
        m_tabs = st.tabs(["📊 Metrics & Calibration", "🖼️ Evaluation Curves & Confusion", "⚠️ Provenance & Known Limitations"])
        with m_tabs[0]:
            c_m1, c_m2 = st.columns(2, gap="large")
            with c_m1:
                st.markdown("**Before vs After on Untouched Test Split (`n=146` + `66` unseen)**")
                bva = rep.get("before_vs_after", {})
                st.dataframe(pd.DataFrame([
                    {"Metric": k.replace("_", " ").capitalize(), "Legacy Baseline": bva.get("before", {}).get(k), "Trained v2": bva.get("after", {}).get(k)}
                    for k in bva.get("after", {})
                ]), hide_index=True, width="stretch")
                ir_ab = sp_m.get("ir_ablation", {})
                if ir_ab:
                    st.caption(
                        f"**Infrared evaluation (`val n={ir_ab.get('val_ir_count')}`, `test n={ir_ab.get('test_ir_count')}`):** "
                        f"val IR acc (no aug) {ir_ab.get('val_ir_acc_no_aug')} vs with aug {ir_ab.get('val_ir_acc_with_aug')}; "
                        f"untouched test IR acc {ir_ab.get('test_ir_acc_final')}."
                    )
            with c_m2:
                st.markdown(f"**Temperature Scaling (`T={cal_m.get('temperature_opt')}`) & Open-Set Gate**")
                def _fmt_f(v):
                    return f"{float(v):.4f}" if isinstance(v, (int, float)) else "—"
                st.dataframe(pd.DataFrame([
                    {"Measure": "NLL (Test)", "Raw": _fmt_f(cal_m.get("raw_nll")), "Calibrated": _fmt_f(cal_m.get("calibrated_nll"))},
                    {"Measure": "Brier Top-1", "Raw": _fmt_f(cal_m.get("raw_brier_top1")), "Calibrated": _fmt_f(cal_m.get("calibrated_brier_top1"))},
                    {"Measure": "ECE (10-bin)", "Raw": _fmt_f(cal_m.get("raw_ece")), "Calibrated": _fmt_f(cal_m.get("calibrated_ece"))},
                    {"Measure": "Answered Known Acc", "Raw": "—", "Calibrated": _fmt_f(os_m.get("known_accuracy_when_answered"))},
                    {"Measure": "Coverage (Known)", "Raw": "—", "Calibrated": _fmt_f(os_m.get("known_coverage"))},
                    {"Measure": "Unseen Not Forced Known", "Raw": "—", "Calibrated": _fmt_f(os_m.get("unknown_not_forced_known"))},
                ]), hide_index=True, width="stretch")
        with m_tabs[1]:
            plots_dir = ROOT / "outputs" / "trained" / "plots"
            plot_specs = [
                ("confusion_category.png", "Stage-2 Biological Category Confusion Matrix"),
                ("reliability_diagram.png", "Confidence Reliability Diagram (Uncalibrated vs Temp-Scaled)"),
                ("roc_pr_openset.png", "Open-Set Unknown ROC & Precision-Recall Curves"),
                ("learning_curves.png", "Training Convergence vs Validation Loss"),
                ("before_after_comparison.png", "Untouched Test Suite Before vs After"),
            ]
            p_cols = st.columns(2, gap="medium")
            p_idx = 0
            for fn, cap in plot_specs:
                pp = plots_dir / fn
                if pp.exists():
                    p_cols[p_idx % 2].image(str(pp), caption=cap, width="stretch")
                    p_idx += 1
        with m_tabs[2]:
            ds_sum_p = ROOT / "data" / "wildlife_v2" / "dataset_summary.json"
            if ds_sum_p.exists():
                ds_sum = json.loads(ds_sum_p.read_text())
                st.write("**Data sources:**", ds_sum.get("sources", {}), " · **IR split:**", ds_sum.get("ir_counts", {}))
            st.warning(
                "**Honest Model Limitations:** "
                "(1) `vehicle` has only 3 samples in `wildlife_v2` because Wikimedia category queries returned subcategories. "
                "(2) Untouched IR species accuracy (`75%`) still trails daylight RGB (`87.5%`). "
                "(3) Unseen species FAR (`34.9%`) remains elevated when held-out species share visual genus traits (e.g., *nilgiri_wood_pigeon*, *malabar_trogon*), routed conservatively into `zero_shot_bioclip` or `Needs more evidence`. "
                "(4) Acoustic classification uses NMF + handcrafted spectral/envelope descriptors (not pretrained BioCLAP/BirdNET), yielding ~50% known coverage on real field clips (`91.7%` precision when answered). "
                "(5) CPU BioCLIP inference averages ~550 ms per frame."
            )

    det_bench_p = ROOT / "outputs" / "trained" / "detector_benchmark.json"
    if det_bench_p.exists():
        st.divider()
        dbm = json.loads(det_bench_p.read_text())
        det_meta = dbm.get("detector", {})
        ds_meta = dbm.get("dataset", {})
        aft_d = dbm.get("after_megadetector_v6", {})
        bef_d = dbm.get("before_legacy_grid", {})
        rte_d = dbm.get("end_to_end_routing", {})
        opr_d = dbm.get("operational", {})
        st.subheader(f"Stage-0 Object Detector Benchmark · `{det_meta.get('backend', 'MegaDetector v6')} ({det_meta.get('version', 'v6b-yolov9c')})`")
        ui.stat_strip([
            {"label": "mAP@0.50 (test)", "value": f"{aft_d.get('mAP@0.50', 0):.3f}", "tone": VERDICT_KNOWN},
            {"label": "mAP@0.50:0.95", "value": f"{aft_d.get('mAP@0.50:0.95', 0):.3f}", "tone": VERDICT_KNOWN},
            {"label": "mean matched IoU", "value": f"{aft_d.get('mean_iou', 0):.3f}", "tone": VERDICT_KNOWN},
            {"label": "vehicle→wildlife FPR", "value": f"{rte_d.get('vehicle_to_wildlife_rate', 0):.0%}", "tone": VERDICT_KNOWN},
            {"label": "detector latency", "value": f"{aft_d.get('mean_latency_ms', 0):.0f} ms"},
            {"label": "load time / weights", "value": f"{opr_d.get('detector_load_ms', 0):.0f} ms · {opr_d.get('mdv6_weights_mb', 0):.1f} MB"},
        ], key="mdv6_bench_strip")
        c_d1, c_d2 = st.columns(2, gap="large")
        with c_d1:
            st.markdown(f"**Before (Legacy Grid) vs After (MegaDetector v6) — Untouched Test (`n={ds_meta.get('test_bbox_images', aft_d.get('n_images'))}`)**")
            st.dataframe(pd.DataFrame([
                {"Metric": k, "Legacy Grid": bef_d.get(k), "MegaDetector v6": aft_d.get(k)}
                for k in ("precision", "recall", "f1", "mAP@0.50", "mAP@0.50:0.95", "mean_iou", "empty_rejection_rate", "mean_latency_ms")
            ]), hide_index=True, width="stretch")
        with c_d2:
            per_cls = aft_d.get("per_class", {})
            if per_cls:
                st.markdown("**Per-Class Detection Performance (Animal / Vehicle)**")
                st.dataframe(pd.DataFrame([
                    {"Class": cls_name.capitalize(), **cls_vals}
                    for cls_name, cls_vals in per_cls.items()
                ]), hide_index=True, width="stretch")

    with st.expander("Automated Metadata Cleaning & Quality Report", expanded=False):
        st.dataframe(pd.DataFrame(list(cleaning.items()), columns=["check", "fixes_applied"]), hide_index=True, width="stretch")


# --------------------------------------------------------------------------------------
# Screen 6: Ghost Population Bonus Mission
# --------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_ghost_outputs(out_str: str, gm_mtime: float):
    go_dir = Path(out_str)
    gm = json.loads((go_dir / "ghost_metrics.json").read_text())
    pred_df = pd.read_csv(go_dir / "presence_predictions.csv")
    tr_df = pd.read_csv(go_dir / "trend_verdicts.csv")
    sp_df = pd.read_csv(go_dir / "site_priorities.csv")
    fp_df = pd.read_csv(go_dir / "field_plan.csv") if (go_dir / "field_plan.csv").exists() else pd.DataFrame()
    rep_txt = (go_dir / "ghost_report.md").read_text() if (go_dir / "ghost_report.md").exists() else ""
    return gm, pred_df, tr_df, sp_df, fp_df, rep_txt


def ghost_screen():
    ghost_data_dir = ROOT / "data" / "ghost"
    ghost_out_dir = ROOT / "outputs" / "ghost"
    ghost_metrics_path = ghost_out_dir / "ghost_metrics.json"

    hdr_l, hdr_r = st.columns([4, 1.3])
    with hdr_l:
        st.subheader("👻 Ghost Population · Detection vs True Presence")
        st.caption(
            "Separates firmware F1/F2 false-positive inflation and zero-effort survey drop-offs "
            "from calibrated occupancy (ψ), then plans constrained field audits with MILP."
        )
    with hdr_r:
        if ghost_data_dir.exists() and st.button("🔄 Run Ghost Analysis", width="stretch"):
            from scripts.run_ghost_population import run_ghost

            with st.spinner("Running offline Ghost Population pipeline..."):
                run_ghost(ghost_data_dir, ghost_out_dir)
            st.cache_data.clear()
            st.rerun()

    if not ghost_metrics_path.exists():
        st.info("Ghost Population outputs have not been generated yet.")
        if ghost_data_dir.exists() and st.button("Generate Ghost Outputs Offline", type="primary"):
            from scripts.run_ghost_population import run_ghost

            run_ghost(ghost_data_dir, ghost_out_dir)
            st.cache_data.clear()
            st.rerun()
        return

    gm, gp_pred, gp_trends, gp_sites, gp_plan, gp_report = load_ghost_outputs(
        str(ghost_out_dir), ghost_metrics_path.stat().st_mtime
    )
    occ_eval = gm.get("occupancy_eval", {})
    tr_eval = gm.get("trends", {})
    fp_summary = gm.get("field_plan", {})
    blind_counts = tr_eval.get("counts_blind", {})

    ui.stat_strip([
        {"label": "survey sites", "value": gp_pred["site_id"].nunique() if len(gp_pred) else 0},
        {"label": "BLIND local loss", "value": int(blind_counts.get("Likely genuine local loss", 0)), "tone": VERDICT_NEW},
        {"label": "BLIND misleading", "value": int(blind_counts.get("Likely misleading decline / increase", 0)), "tone": VERDICT_UNSURE},
        {"label": "MILP selected", "value": int(fp_summary.get("n_selected", 0)), "tone": VERDICT_KNOWN},
    ], key="ghost_stats")

    g_tabs = st.tabs(["📈 Trend Comparison", "🧪 Calibration & Evidence", "🧭 Regional Priorities", "📋 MILP Field Plan", "📦 Report & Exports"])
    with g_tabs[0]:
        f1, f2, f3 = st.columns(3)
        split_opt = f1.selectbox("Split", ["BLIND", "ALL", "CAL_VAL", "CAL_TRAIN"], index=0, key="gp_split")
        region_opt = f2.selectbox("Region", ["ALL"] + sorted(gp_pred["region"].dropna().unique().tolist()), index=0, key="gp_region")
        species_opt = f3.selectbox("Species", ["ALL (mean across species)"] + sorted(gp_pred["species_id"].dropna().unique().tolist()), index=0, key="gp_species")

        sub_p = gp_pred.copy()
        if split_opt != "ALL":
            sub_p = sub_p[sub_p["split"] == split_opt]
        if region_opt != "ALL":
            sub_p = sub_p[sub_p["region"] == region_opt]
        if not species_opt.startswith("ALL"):
            sub_p = sub_p[sub_p["species_id"] == species_opt]

        if not sub_p.empty:
            wave_agg = (
                sub_p.groupby("wave", as_index=False)
                .agg(
                    raw_det_rate=("raw_det_rate", "mean"),
                    psi_hat=("psi_hat", "mean"),
                    psi_low=("psi_low", "mean"),
                    psi_high=("psi_high", "mean"),
                    f2_share=("f2_share", "mean"),
                    mean_effort=("mean_effort", "mean"),
                    occupied_cal_truth=("occupied_cal_truth", "mean"),
                )
                .sort_values("wave")
            )
            fig_tr = go.Figure()
            fig_tr.add_trace(go.Scatter(x=wave_agg["wave"], y=wave_agg["psi_high"], mode="lines", line={"width": 0}, showlegend=False, hoverinfo="skip"))
            fig_tr.add_trace(go.Scatter(x=wave_agg["wave"], y=wave_agg["psi_low"], mode="lines", line={"width": 0}, fill="tonexty", fillcolor="rgba(155, 201, 138, 0.22)", name="Corrected ψ 90% CI"))
            fig_tr.add_trace(go.Scatter(x=wave_agg["wave"], y=wave_agg["psi_hat"], mode="lines+markers", name="Corrected Presence (ψ̂)", line={"color": "#9bc98a", "width": 3}))
            fig_tr.add_trace(go.Scatter(x=wave_agg["wave"], y=wave_agg["raw_det_rate"], mode="lines+markers", name="Raw Detection Rate", line={"color": "#f4b740", "width": 2.5, "dash": "dash"}))
            if wave_agg["occupied_cal_truth"].notna().any():
                fig_tr.add_trace(go.Scatter(x=wave_agg["wave"], y=wave_agg["occupied_cal_truth"], mode="lines+markers", name="CAL True Occupancy", line={"color": "#38bdf8", "width": 2, "dash": "dot"}))
            fig_tr.update_layout(title=f"Raw Detections vs Corrected Occupancy ({split_opt} · {region_opt})", yaxis={"range": [0, 1]})
            st.plotly_chart(style_fig(fig_tr, height=370), width="stretch")

    with g_tabs[1]:
        ev_l, ev_r = st.columns(2)
        with ev_l:
            st.markdown("**Held-Out CAL-Val Calibration vs Raw Baseline**")
            st.dataframe(pd.DataFrame([
                {"Model": "Raw Detection Baseline", "AUROC": occ_eval.get("raw_baseline_auroc"), "Brier": occ_eval.get("raw_baseline_brier")},
                {"Model": "Prior Only", "AUROC": occ_eval.get("prior_only_auroc"), "Brier": occ_eval.get("prior_only_brier")},
                {"Model": "Occupancy (Binary)", "AUROC": occ_eval.get("occupancy_binary_auroc"), "Brier": occ_eval.get("occupancy_binary_brier")},
                {"Model": "Occupancy (Full + Score)", "AUROC": occ_eval.get("occupancy_full_auroc"), "Brier": occ_eval.get("occupancy_full_brier")},
            ]), hide_index=True, width="stretch")
        with ev_r:
            fp_rates = occ_eval.get("firmware_fp_rate_cal_train", {})
            tp_rates = occ_eval.get("firmware_tp_rate_cal_train", {})
            st.markdown("**Firmware Shift (CAL-Train Empirical Rates)**")
            st.dataframe(pd.DataFrame([
                {"Firmware": fw, "False Positive p0": fp_rates.get(fw), "True Positive p1": tp_rates.get(fw)}
                for fw in sorted(set(fp_rates) | set(tp_rates))
            ]), hide_index=True, width="stretch")
        ev_cols = ["site_id", "region", "split", "species_id", "psi_early", "psi_late", "delta_psi", "delta_low", "delta_high", "prob_decline", "raw_early", "raw_late", "verdict", "confidence", "reason_codes"]
        ev_sorted = gp_trends.sort_values(["confidence", "prob_decline"], ascending=False) if "prob_decline" in gp_trends else gp_trends
        st.dataframe(ev_sorted[ev_cols].head(250), hide_index=True, width="stretch", height=350)

    with g_tabs[2]:
        st.caption("Coordinates are absent in `sites.csv`; regional bar chart & site rankings avoid fabricated spatial coordinates.")
        blind_sites = gp_sites[gp_sites["split"] == "BLIND"] if "split" in gp_sites.columns else gp_sites
        reg_df = blind_sites.groupby("region", as_index=False).agg(sites=("site_id", "count"), mean_priority=("priority_score", "mean"), total_losses=("n_losses", "sum"), total_misleading=("n_misleading", "sum"))
        st.plotly_chart(style_fig(px.bar(reg_df, x="region", y="mean_priority", color="region", title="Mean BLIND Site Priority by Region"), height=320), width="stretch")
        st.dataframe(blind_sites.head(25), hide_index=True, width="stretch")

    with g_tabs[3]:
        fc1, fc2, fc3, fc4 = st.columns(4)
        fc1.metric("Solver Status", f"{fp_summary.get('status', '—').upper()}")
        fc2.metric("Selected Sites", f"{fp_summary.get('n_selected', 0)}")
        fc3.metric("Total Cost / Budget", f"{fp_summary.get('total_cost', 0)} / {fp_summary.get('budget', 30):.0f}")
        fc4.metric("Total Priority", f"{fp_summary.get('total_priority', 0):.3f}")
        if len(gp_plan):
            st.dataframe(gp_plan, hide_index=True, width="stretch")
        with st.expander("Test Custom MILP Budget / Regional Constraint"):
            from forest_detective.field_plan import optimize_field_plan

            tb = st.slider("Test Budget", 2, 60, 30, 1, key="gp_test_budget")
            tm = st.slider("Min Sites per Region", 1, 5, 2, 1, key="gp_test_min_reg")
            c_plan, c_sum = optimize_field_plan(gp_sites, budget=float(tb), min_per_region=tm, eligible_splits=("BLIND",))
            if c_sum["feasible"]:
                st.success(f"Feasible ({c_sum['status']}): {c_sum['n_selected']} sites, cost {c_sum['total_cost']}/{c_sum['budget']:.0f}, regions {c_sum['region_counts']}")
                st.dataframe(c_plan, hide_index=True, width="stretch")
            else:
                st.error(f"Infeasible: {c_sum.get('reason', 'Constraints cannot be met within budget.')}")

    with g_tabs[4]:
        dl_files = [("presence_predictions.csv", "text/csv"), ("trend_verdicts.csv", "text/csv"), ("site_priorities.csv", "text/csv"), ("field_plan.csv", "text/csv"), ("ghost_metrics.json", "application/json"), ("ghost_report.md", "text/markdown")]
        dc = st.columns(3)
        for idx_d, (fn, mime) in enumerate(dl_files):
            fp = ghost_out_dir / fn
            if fp.exists():
                dc[idx_d % 3].download_button(f"⬇️ {fn}", data=fp.read_bytes(), file_name=fn, mime=mime, on_click="ignore", width="stretch", key=f"dl_{fn}")
        if gp_report:
            st.divider()
            ui.report(gp_report)


{
    "Cases": cases_screen,
    "Patterns": patterns_screen,
    "Sites": sites_screen,
    "Investigate": investigate_screen,
    "Model check": model_screen,
    "Ghost": ghost_screen,
}[screen]()
