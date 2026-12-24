"""App-wide Streamlit theme: palette, typography and a single page-load reveal."""
from __future__ import annotations

from typing import Literal

import streamlit as st

PALETTE = {
    "dusk": "#0f2a2e", "canopy": "#15373b", "ridge": "#1c4448", "line": "#2a5357",
    "mist": "#dde8e2", "mist_dim": "#93aaa3",
    "known": "#9bc98a", "new": "#b7a6e8", "unsure": "#f4b740", "noise": "#7e918b", "ember": "#ff8a5b",
}
VERDICT_COLORS = {"Known species": PALETTE["known"], "New lead": PALETTE["new"],
                  "Needs more evidence": PALETTE["unsure"], "Noise / false alarm": PALETTE["noise"]}

_CSS = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:wght@400;700&family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&display=swap">
<style>
:root{--fd-dusk:%(dusk)s;--fd-canopy:%(canopy)s;--fd-ridge:%(ridge)s;--fd-line:%(line)s;--fd-mist:%(mist)s;--fd-dim:%(mist_dim)s;
      --fd-new:%(new)s;--fd-known:%(known)s;--fd-unsure:%(unsure)s;--fd-noise:%(noise)s}
html, body, [data-testid="stAppViewContainer"], .stApp{background:
   radial-gradient(1200px 600px at 85%% -10%%, rgba(244,183,64,.07), transparent 60%%),
   radial-gradient(900px 500px at -10%% 110%%, rgba(155,201,138,.06), transparent 60%%), var(--fd-dusk)!important}
.stApp, .stApp p, .stApp li, .stApp label, .stMarkdown, .stText, .stApp input, .stApp textarea, .stApp select,
.stApp button{font-family:"Atkinson Hyperlegible","Segoe UI",system-ui,sans-serif!important}
.stApp h1, .stApp h2, .stApp h3, .stApp h4{font-family:"Bricolage Grotesque","Segoe UI",system-ui,sans-serif!important;letter-spacing:-.015em;color:var(--fd-mist)}
.stApp h1{font-size:2.6rem!important;font-weight:700!important;line-height:1.05!important}
.stApp h2{font-size:1.6rem!important;font-weight:700!important}
.stApp h3{font-size:1.25rem!important;font-weight:700!important}
[data-testid="stHeader"]{background:transparent!important}
[data-testid="stSidebar"]{background:var(--fd-canopy)!important;border-right:1px solid var(--fd-line)}
.block-container{padding-top:2.2rem!important;max-width:1400px}
/* tabs as a quiet segmented rail */
[data-baseweb="tab-list"]{gap:4px;border-bottom:1px solid var(--fd-line)}
[data-baseweb="tab"]{background:transparent!important;border-radius:8px 8px 0 0!important;padding:8px 14px!important}
[data-baseweb="tab"][aria-selected="true"]{background:var(--fd-canopy)!important}
[data-baseweb="tab"][aria-selected="true"] p{color:var(--fd-new)!important}
[data-baseweb="tab-highlight"]{background:var(--fd-new)!important}
/* buttons */
.stButton>button, .stDownloadButton>button, [data-testid="stFormSubmitButton"]>button{border-radius:10px;border:1px solid var(--fd-line);background:var(--fd-canopy);color:var(--fd-mist);transition:transform .12s, border-color .15s}
.stButton>button:hover{border-color:var(--fd-new);color:var(--fd-new)}
.stButton>button:active{transform:scale(.98)}
.stButton>button[kind="primary"], [data-testid="stFormSubmitButton"]>button[kind="primary"]{background:var(--fd-new);color:#1d1a0f;border-color:var(--fd-new);font-weight:700}
/* inputs, expanders, containers */
[data-baseweb="select"]>div, [data-baseweb="input"]>div, .stTextInput input, .stDateInput input{background:var(--fd-canopy)!important;border-color:var(--fd-line)!important}
[data-testid="stExpander"], [data-testid="stVerticalBlockBorderWrapper"]{border-color:var(--fd-line)!important;border-radius:12px!important;background:rgba(21,55,59,.55)}
[data-testid="stMetricValue"]{font-family:"Bricolage Grotesque",sans-serif!important;font-weight:700}
[data-testid="stFileUploaderDropzone"]{background:var(--fd-canopy)!important;border:1.5px dashed var(--fd-line)!important;border-radius:12px}
iframe{color-scheme:dark}
/* the one page-load moment: main column rises in once */
.main .block-container, [data-testid="stMainBlockContainer"]{animation:fd-rise .6s cubic-bezier(.2,.8,.2,1) both}
@keyframes fd-rise{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
/* keep reruns calm: no grey-out flash while Streamlit recomputes */
[data-stale="true"]{opacity:1!important;transition:none!important}
.fd-report{border-left:3px solid var(--fd-new);padding:4px 0 4px 16px;max-width:75ch}
.fd-badge{display:inline-flex;align-items:center;padding:2px 10px;border-radius:999px;font-weight:700;font-size:0.74rem;margin-right:6px;letter-spacing:0.01em}
.fd-hier-card{background:rgba(21,55,59,.72);border:1px solid var(--fd-line);border-radius:12px;padding:12px 16px;margin:8px 0 12px 0}
.fd-kpi-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin:10px 0 14px 0}
.fd-kpi{background:rgba(21,55,59,.72);border:1px solid var(--fd-line);border-radius:12px;padding:10px 14px}
.fd-kpi-label{font-size:0.70rem;text-transform:uppercase;letter-spacing:.06em;color:var(--fd-dim)}
.fd-kpi-val{font-family:"Bricolage Grotesque",sans-serif;font-size:1.4rem;font-weight:700;color:var(--fd-mist);margin-top:2px}
.fd-kpi-sub{font-size:0.74rem;color:var(--fd-dim);margin-top:2px}
/* Compact, well-fitted modal guide */
[data-testid="stDialog"] [role="dialog"]{background:var(--fd-canopy)!important;border:1px solid var(--fd-line)!important;border-radius:16px!important;max-height:86vh!important}
[data-testid="stDialog"] [role="dialog"] img{max-height:270px!important;width:auto!important;max-width:100%%!important;object-fit:contain!important;border-radius:10px!important;border:1px solid var(--fd-line)!important;margin:0 auto!important;display:block!important}
@media (prefers-reduced-motion: reduce){*{animation:none!important;transition:none!important}}
</style>
"""


def apply_theme(
    page_title: str = "Forest Detective",
    page_icon: str = "🕵️",
    layout: Literal["centered", "wide"] = "wide",
    set_page: bool = True,
) -> None:
    """Call once at the top of your app (before any other st.* call if ``set_page`` is True)."""
    if set_page:
        try:
            st.set_page_config(page_title=page_title, page_icon=page_icon, layout=layout, initial_sidebar_state="collapsed")
        except Exception:  # already set by the host app
            pass
    st.html(_CSS % PALETTE)
