import html as html_lib
import sqlite3
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))

from explain import explain_row  # noqa: E402
from features import TYPES, build_features  # noqa: E402
from risk_scoring import assign_risk_level  # noqa: E402

DB_PATH = BASE_DIR / "data" / "processed" / "fraudsense.db"
MODEL_PATH = BASE_DIR / "models" / "fraud_rf.pkl"

# WattVision Technical Telemetry Palette
CYAN_NEON = "#00E5FF"
ALERT_RED = "#FF453A"
LIME_GREEN = "#32D74B"
AREA_GREEN = "#30D158"
WARN_AMBER = "#FF9F0A"

RISK_ORDER = ["Low", "Medium", "High"]
RISK_COLORS = {
    "Low": LIME_GREEN,
    "Medium": WARN_AMBER,
    "High": ALERT_RED,
}
CHART_HEIGHT = 340

EXAMPLES = {
    "Normal payment": dict(
        type="PAYMENT", amount=1500.0, old_org=20000.0, new_org=18500.0,
        old_dest=0.0, new_dest=0.0, hour=14, merchant=True,
    ),
    "Suspicious transfer (account emptied)": dict(
        type="TRANSFER", amount=850000.0, old_org=850000.0, new_org=0.0,
        old_dest=0.0, new_dest=0.0, hour=3, merchant=False,
    ),
    "Large cash-out": dict(
        type="CASH_OUT", amount=2500000.0, old_org=2500000.0, new_org=0.0,
        old_dest=100000.0, new_dest=100000.0, hour=2, merchant=False,
    ),
}

PLOT_CONFIG = {
    "displaylogo": False,
    "modeBarButtonsToRemove": [
        "zoom2d", "pan2d", "select2d", "lasso2d", "zoomIn2d", "zoomOut2d",
        "autoScale2d", "resetScale2d", "hoverClosestCartesian",
        "hoverCompareCartesian", "toggleSpikelines",
    ],
    "toImageButtonOptions": {"format": "png", "filename": "fraudsense_chart", "scale": 2},
}

# Selector that is true when light mode toggle is switched ON (default is WattVision Dark #121212).
LIGHT = ':root:has(.st-key-theme_toggle :is(input:checked,input[aria-checked="true"]))'

SCROLL_TOP_JS = """
<script>
(function () {
  var doc;
  try {
    doc = (window.parent && window.parent.document) ? window.parent.document : document;
  } catch (e) { doc = document; }
  if (doc.__fsTopBound3) { return; }
  doc.__fsTopBound3 = true;

  function goHome() {
    var tabs = doc.querySelectorAll('[data-baseweb="tab"]');
    if (tabs && tabs.length > 0 && tabs[0].getAttribute('aria-selected') !== 'true') {
      tabs[0].click();
    }
    var all = doc.querySelectorAll('*');
    for (var i = 0; i < all.length; i++) {
      var el = all[i];
      if (el.scrollTop > 0) {
        try { el.scrollTo({ top: 0, behavior: 'smooth' }); } catch (err) { el.scrollTop = 0; }
      }
    }
    try { (window.parent || window).scrollTo({ top: 0, behavior: 'smooth' }); } catch (err) {}
  }

  doc.addEventListener('click', function (e) {
    var t = e.target;
    if (t && t.closest && t.closest('.fs-brand')) { goHome(); }
  }, true);
})();
</script>
"""

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700;800&display=swap');

:root{
  --topbar-h:58px;
  --cyan:#00E5FF;
  --cyan-dim:rgba(0,229,255,.14);
  --cyan-border:rgba(0,229,255,.35);
  --red:#FF453A;
  --red-bg:#3A1C1C;
  --green:#32D74B;
  --amber:#FF9F0A;

  --bg:#121212;
  --surface:#1E1E1E;
  --surface-hover:#252525;
  --input:#262629;
  --text:#FFFFFF;
  --muted:#98989D;
  --border:#2C2C2E;
  --grid:#2C2C2E;
  --shadow:0 4px 16px rgba(0,0,0,.45);
  color-scheme:dark;
}

LIGHT{
  --cyan:#0097A7;
  --cyan-dim:rgba(0,151,167,.12);
  --cyan-border:rgba(0,151,167,.35);
  --red:#D93025;
  --red-bg:#FDECEA;
  --green:#1E8E3E;
  --amber:#E37400;

  --bg:#F2F4F7;
  --surface:#FFFFFF;
  --surface-hover:#F7F9FC;
  --input:#F1F3F6;
  --text:#111827;
  --muted:#6B7280;
  --border:#DCE1E8;
  --grid:#E5E7EB;
  --shadow:0 2px 10px rgba(17,24,39,.06);
  color-scheme:light;
}

html,body,.stApp,[data-testid="stMain"],[data-testid="stAppViewContainer"],section.main{
  scroll-behavior:smooth;
  font-family:'Inter',-apple-system,BlinkMacSystemFont,sans-serif;
}
.stApp{background:var(--bg);color:var(--text)}
[data-testid="stMain"]{overflow-x:hidden}
.stApp,[data-testid="stSidebar"],.topbar,.result,.table-wrap,[class*="st-key-card_"]{
  transition:background-color .25s ease,border-color .25s ease,color .25s ease;
}
[data-stale="true"]{opacity:1!important;transition:none!important}
[data-testid="stAppDeployButton"],[data-testid="stMainMenu"],[data-testid="stStatusWidget"],[data-testid="stDecoration"],footer{display:none!important}
[data-testid="stElementContainer"]:has(style){display:none!important}
[data-testid="stElementContainer"]:has(iframe),[data-testid="stElementContainer"]:has(.fs-js){position:absolute!important;width:0;height:0;margin:0!important;overflow:hidden}
[data-testid="stElementContainer"]:has(.topbar){position:absolute!important;width:0;height:0;margin:0!important}
.block-container,[data-testid="stMainBlockContainer"]{padding:calc(var(--topbar-h) + 1.5rem) 2rem 2.5rem!important;max-width:1320px}
.stApp :is(h1,h2,h3,h4,p,li,label,strong){color:var(--text)}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p{color:var(--muted);font-size:.82rem}

/* ---- fixed top bar ---- */
.topbar{position:fixed;top:0;left:0;right:0;height:var(--topbar-h);z-index:999993;display:flex;align-items:center;gap:14px;padding:0 74px 0 60px;background:var(--surface);border-bottom:1px solid var(--border);box-shadow:var(--shadow)}
.fs-brand{display:flex;align-items:center;gap:10px;cursor:pointer;user-select:none;-webkit-tap-highlight-color:transparent;padding:4px 8px;border-radius:8px;transition:background-color .2s ease}
.fs-brand:hover{background:var(--cyan-dim)}
.fs-brand *{pointer-events:none}
.fs-brand .logo{font-size:1.35rem;line-height:1;color:var(--cyan)}
.fs-brand .name{font-size:1.15rem;font-weight:700;letter-spacing:-.01em;color:var(--text)}
.fs-tag{font-size:.8rem;font-weight:500;color:var(--muted);padding-left:14px;border-left:1px solid var(--border);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}

[data-testid="stHeader"]{background:transparent!important;height:var(--topbar-h)!important;z-index:999994!important;pointer-events:none;box-shadow:none!important}
[data-testid="stExpandSidebarButton"],[data-testid="stExpandSidebarButton"] *,[data-testid="stSidebarCollapsedControl"],[data-testid="stSidebarCollapsedControl"] *{pointer-events:auto;color:var(--text)!important;fill:var(--text)!important}

/* ---- theme icon (single button, top right) ---- */
.st-key-theme_toggle{position:fixed!important;top:9px;right:14px;z-index:999996;width:auto!important}
.st-key-theme_toggle label{display:flex!important;align-items:center;justify-content:center;width:40px;height:40px;margin:0!important;padding:0!important;border-radius:10px;background:var(--bg);border:1px solid var(--border);cursor:pointer;transition:border-color .2s ease}
.st-key-theme_toggle label:hover{border-color:var(--cyan)}
.st-key-theme_toggle label>:not(input):not(:has([data-testid="stMarkdownContainer"])){display:none!important}
.st-key-theme_toggle label>div{margin:0!important;padding:0!important}
.st-key-theme_toggle [data-testid="stMarkdownContainer"]{margin:0!important}
.st-key-theme_toggle [data-testid="stMarkdownContainer"] p{font-size:0!important;line-height:0!important;margin:0!important}
.st-key-theme_toggle [data-testid="stMarkdownContainer"] p::before{content:"☀️";font-size:1.1rem;line-height:1}
LIGHT .st-key-theme_toggle [data-testid="stMarkdownContainer"] p::before{content:"🌙"}
.st-key-theme_toggle [data-testid="stTooltipIcon"],.st-key-theme_toggle [data-testid="stTooltipHoverTarget"]{display:none!important}

/* ---- sidebar ---- */
[data-testid="stSidebar"]{background:var(--surface)!important;border-right:1px solid var(--border)}
[data-testid="stSidebar"]>div:first-child{background:var(--surface);padding-top:var(--topbar-h)!important}
[data-testid="stSidebarHeader"]{padding:.5rem 1rem .2rem!important;height:auto!important;margin:0!important}
[data-testid="stSidebarUserContent"]{padding:.35rem 1.1rem 1.5rem!important}
[data-testid="stSidebarCollapseButton"] button,[data-testid="stSidebarCollapseButton"] button *{color:var(--text)!important;fill:var(--text)!important}
.side-title{font-size:1.05rem;font-weight:700;color:var(--text);margin:.1rem 0 .85rem;padding-bottom:.5rem;border-bottom:1px solid var(--border)}

/* ---- typography & section headers ---- */
.section-title{font-size:1.35rem;font-weight:600;letter-spacing:-.01em;color:var(--text);margin:.1rem 0 .2rem}
.section-sub{font-size:.875rem;color:var(--muted);margin-bottom:1rem}

/* ---- KPI cards: pop-in/pop-out hover + colored left accent + single-line numbers ---- */
.kpi-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(205px,1fr));gap:1rem;margin:.25rem 0 1.5rem}
.kpi{
  background:var(--surface);
  border:1px solid var(--border);
  border-left:4px solid var(--cyan);
  border-radius:16px;
  padding:18px 20px;
  box-shadow:var(--shadow);
  cursor:default;
  transition:transform .22s cubic-bezier(.34,1.56,.64,1),box-shadow .22s ease,border-color .22s ease;
}
.kpi:hover{
  transform:translateY(-4px) scale(1.015);
  box-shadow:0 10px 24px rgba(0,0,0,.22);
}
.kpi.high{border-left-color:var(--red)}
.kpi.medium{border-left-color:var(--amber)}
.kpi.good{border-left-color:var(--green)}
.kpi-label{font-size:.76rem;font-weight:600;letter-spacing:.03em;text-transform:uppercase;color:var(--muted);margin-bottom:.45rem}
.kpi-value{
  font-family:'JetBrains Mono',monospace;
  font-size:clamp(1.25rem,1.75vw,1.7rem);
  font-weight:700;
  line-height:1.15;
  color:var(--cyan);
  white-space:nowrap;
}
.kpi-value.high{color:var(--red)}.kpi-value.medium{color:var(--amber)}.kpi-value.good{color:var(--green)}

/* ---- Alert / Result Card ---- */
.result{background:var(--surface);border:1px solid var(--border);border-left:4px solid var(--cyan);border-radius:16px;padding:20px;box-shadow:var(--shadow)}
.result.alert-high{background:var(--red-bg);border-color:rgba(255,69,58,.35);border-left:4px solid var(--red)}
.result.alert-high .kpi-label,.result.alert-high .why-title,.result.alert-high li{color:var(--red)}
.result.alert-medium{border-left:4px solid var(--amber)}
.result.alert-low{border-left:4px solid var(--green)}

.pill{display:inline-block;padding:.22rem .75rem;border-radius:999px;font-family:'JetBrains Mono',monospace;font-size:.78rem;font-weight:700}
.result .pill{margin-top:.65rem}
.pill-low{background:rgba(50,215,75,.15);color:var(--green);border:1px solid rgba(50,215,75,.3)}
.pill-medium{background:rgba(255,159,10,.15);color:var(--amber);border:1px solid rgba(255,159,10,.3)}
.pill-high{background:rgba(255,69,58,.18);color:var(--red);border:1px solid rgba(255,69,58,.4)}

.why-title{margin-top:1rem;padding-top:.75rem;border-top:1px solid var(--border);font-weight:600;font-size:.9rem;color:var(--text)}
.result ul{margin:.45rem 0 0 1.1rem;padding:0;font-size:.875rem;color:var(--text)}
.result li{margin-bottom:.3rem;line-height:1.45}
.hint{padding:20px;background:var(--surface);border:1px dashed var(--border);border-radius:16px;color:var(--muted);font-size:.875rem}
[class*="st-key-card_"]{background:var(--surface);border:1px solid var(--border);border-radius:16px;padding:20px;box-shadow:var(--shadow)}

/* ---- html tables ---- */
.table-wrap{width:100%;box-sizing:border-box;overflow:auto;-webkit-overflow-scrolling:touch;border:1px solid var(--border);border-radius:16px;background:var(--surface);box-shadow:var(--shadow);margin:.35rem 0 1rem 0}
.table-wrap table{width:100%;margin:0;border:0!important;border-collapse:separate;border-spacing:0;font-size:.86rem}
.table-wrap th,.table-wrap td{border-top:0!important;border-left:0!important;border-right:1px solid var(--border)!important;vertical-align:middle}
.table-wrap th:last-child,.table-wrap td:last-child{border-right:0!important}
.table-wrap th{position:sticky;top:0;z-index:2;background:#18181A;color:var(--muted);text-align:left;font-size:.76rem;letter-spacing:.04em;text-transform:uppercase;font-weight:700;padding:.85rem 1.1rem;border-bottom:1px solid var(--border)!important;white-space:nowrap}
LIGHT .table-wrap th{background:#F8FAFC}
.table-wrap th:nth-child(1),.table-wrap th:nth-child(3){text-align:right}
.table-wrap th:nth-child(7){text-align:center}
.table-wrap td{padding:.8rem 1.1rem;border-bottom:1px solid var(--border)!important;color:var(--text);white-space:nowrap;transition:background-color .15s ease}
.table-wrap tbody tr:hover td{background:var(--surface-hover)}
.table-wrap td:nth-child(7){text-align:center}
.table-wrap td.wrap{white-space:normal;min-width:290px;line-height:1.5;text-align:left}
.table-wrap td.num{font-family:'JetBrains Mono',monospace;font-variant-numeric:tabular-nums;text-align:right;font-weight:600}
.table-wrap tr:last-child td{border-bottom:0!important}
.table-wrap::-webkit-scrollbar{width:6px;height:6px}
.table-wrap::-webkit-scrollbar-track{background:transparent}
.table-wrap::-webkit-scrollbar-thumb{background:var(--border);border-radius:999px}
.bar{display:inline-block;vertical-align:middle;width:72px;height:8px;border-radius:999px;background:var(--input);border:1px solid var(--border);margin-right:.55rem;overflow:hidden}
.bar span{display:block;height:100%;background:linear-gradient(90deg,var(--cyan),var(--red))}
.table-wrap td b{font-family:'JetBrains Mono',monospace;font-size:.82rem}

/* ---- tabs ---- */
.stTabs [data-baseweb="tab-list"]{gap:.25rem;border-bottom:1px solid var(--border);overflow-x:auto;scrollbar-width:none}
.stTabs [data-baseweb="tab-list"]::-webkit-scrollbar{display:none}
.stTabs [data-baseweb="tab"]{height:2.75rem;padding:0 1.1rem;background:transparent;outline:none!important;box-shadow:none!important}
.stTabs [data-baseweb="tab"]:focus,.stTabs [data-baseweb="tab"]:focus-visible{outline:none!important;box-shadow:none!important}
.stTabs [data-baseweb="tab"] p{color:var(--muted);font-weight:600;font-size:.9rem;white-space:nowrap}
.stTabs [aria-selected="true"] p{color:var(--cyan)!important}
.stTabs [data-baseweb="tab-highlight"]{background:var(--cyan)!important}
.stTabs [data-baseweb="tab-border"]{display:none}
.stTabs [data-baseweb="tab-panel"]{padding-top:1.35rem}

/* ---- buttons ---- */
button[data-testid="stBaseButton-secondary"]{background:var(--surface)!important;border:1px solid var(--border)!important;border-radius:10px!important;white-space:nowrap}
button[data-testid="stBaseButton-secondary"] *{color:var(--text)!important;font-weight:600!important}
button[data-testid="stBaseButton-secondary"]:hover{border-color:var(--cyan)!important}
button[data-testid="stBaseButton-secondary"]:hover *{color:var(--cyan)!important}

button[data-testid="stBaseButton-primary"]{background:var(--cyan)!important;border:1px solid var(--cyan)!important;border-radius:10px!important;padding:.5rem 1.4rem!important;white-space:nowrap;box-shadow:0 0 18px rgba(0,229,255,.28)}
button[data-testid="stBaseButton-primary"] *{color:#121212!important;font-weight:700!important}
LIGHT button[data-testid="stBaseButton-primary"] *{color:#FFFFFF!important}
button[data-testid="stBaseButton-primary"]:hover{filter:brightness(1.08)}

/* ---- select / multiselect: gray box matching number inputs + shadowed pill chips in sidebar ---- */
[data-testid="stSelectbox"] *,[data-testid="stMultiSelect"] *{background-color:transparent!important;background-image:none!important}
[data-testid="stSelectbox"] [data-baseweb="select"],[data-testid="stMultiSelect"] [data-baseweb="select"]{background-color:var(--input)!important;border:1px solid var(--border)!important;border-radius:10px!important;transition:none!important}
[data-testid="stSelectbox"] [data-baseweb="select"]:focus-within,[data-testid="stMultiSelect"] [data-baseweb="select"]:focus-within{border-color:var(--cyan)!important}
[data-testid="stSelectbox"] [data-baseweb="select"]>div,[data-testid="stMultiSelect"] [data-baseweb="select"]>div{border:0!important;border-radius:10px!important;gap:6px!important}
html body .stApp [data-testid="stSelectbox"] *,html body .stApp [data-testid="stMultiSelect"] *{color:var(--text)!important;-webkit-text-fill-color:var(--text)!important;opacity:1!important}
html body .stApp [data-testid="stSelectbox"] svg,html body .stApp [data-testid="stMultiSelect"] svg{fill:var(--muted)!important;color:var(--muted)!important}

/* ---- dropdown list ---- */
[data-baseweb="popover"]:has([role="listbox"]) *{background-color:transparent!important;background-image:none!important}
[data-baseweb="popover"]:has([role="listbox"]){background-color:var(--surface)!important;border:1px solid var(--border);border-radius:10px;box-shadow:var(--shadow)}
[data-baseweb="popover"]:has([role="listbox"]) li,[data-baseweb="popover"]:has([role="listbox"]) li *{color:var(--text)!important}
[data-baseweb="popover"]:has([role="listbox"]) li:hover,[data-baseweb="popover"]:has([role="listbox"]) li[aria-selected="true"]{background-color:var(--surface-hover)!important}

/* ---- number input ---- */
[data-testid="stNumberInputContainer"]{background:var(--input)!important;border:1px solid var(--border)!important;border-radius:10px!important;overflow:hidden;box-shadow:none!important}
[data-testid="stNumberInputContainer"]:focus-within{border-color:var(--cyan)!important}
[data-testid="stNumberInputContainer"] [data-baseweb="input"],[data-testid="stNumberInputContainer"] [data-baseweb="base-input"],[data-testid="stNumberInputContainer"] input{background:transparent!important;border:0!important;border-radius:0!important;box-shadow:none!important;outline:none!important}
[data-testid="stNumberInputContainer"] input{font-family:'JetBrains Mono',monospace!important;text-align:center;color:var(--text)!important;-webkit-text-fill-color:var(--text)!important;font-weight:600}
[data-testid="stNumberInputStepDown"],[data-testid="stNumberInputStepUp"]{background:transparent!important;border:0!important;border-left:1px solid var(--border)!important;border-radius:0!important;color:var(--text)!important}
[data-testid="stNumberInputStepDown"]:hover,[data-testid="stNumberInputStepUp"]:hover{background:var(--surface-hover)!important}
[data-testid="stNumberInputStepDown"] *,[data-testid="stNumberInputStepUp"] *{color:var(--text)!important;fill:var(--text)!important}
[data-testid="InputInstructions"]{display:none!important}
input::placeholder{color:var(--muted)!important;-webkit-text-fill-color:var(--muted)!important;opacity:1}

[data-testid="stSlider"] label p,[data-testid="stSliderThumbValue"],[data-testid="stThumbValue"]{color:var(--text)!important;font-family:'JetBrains Mono',monospace}
[data-testid="stTickBarMin"],[data-testid="stTickBarMax"]{color:var(--muted)!important;font-family:'JetBrains Mono',monospace}

/* ---- charts follow the theme ---- */
.js-plotly-plot .main-svg text{fill:var(--text)!important}
.js-plotly-plot .xtick text,.js-plotly-plot .ytick text{fill:var(--muted)!important;font-family:'JetBrains Mono',monospace!important}
.js-plotly-plot .gridlayer path{stroke:var(--grid)!important}
.js-plotly-plot .modebar{background:transparent!important}
.js-plotly-plot .modebar-btn path{fill:var(--muted)!important}
.js-plotly-plot .modebar-btn:hover path{fill:var(--cyan)!important}

/* ---- responsive: tablet ---- */
@media (max-width:900px){
[data-testid="stHorizontalBlock"]{flex-wrap:wrap!important;gap:1rem!important}
[data-testid="stHorizontalBlock"]>[data-testid="stColumn"],[data-testid="stHorizontalBlock"]>[data-testid="column"]{flex:1 1 100%!important;min-width:100%!important;width:100%!important}
[data-testid="stColumn"] [data-testid="stHorizontalBlock"]{gap:.75rem!important}
[data-testid="stColumn"] [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]{flex:1 1 calc(50% - .5rem)!important;min-width:calc(50% - .5rem)!important;width:calc(50% - .5rem)!important}
.block-container,[data-testid="stMainBlockContainer"]{padding-left:1.25rem!important;padding-right:1.25rem!important}
}
/* ---- responsive: phone ---- */
@media (max-width:640px){
.block-container,[data-testid="stMainBlockContainer"]{padding:calc(var(--topbar-h) + 1rem) .9rem 2rem!important}
.topbar{padding:0 62px 0 52px}
.fs-tag{display:none}
.fs-brand .name{font-size:1.05rem}
.st-key-theme_toggle{right:10px}
.kpi-grid{grid-template-columns:repeat(2,1fr);gap:.65rem}
.kpi{padding:14px;border-radius:14px}
.kpi-value{font-size:clamp(1rem,4.5vw,1.35rem)}
.kpi-label{font-size:.7rem}
.section-title{font-size:1.1rem}
.section-sub{font-size:.82rem}
.table-wrap table{font-size:.8rem}
.table-wrap th,.table-wrap td{padding:.55rem .7rem}
.table-wrap td.wrap{min-width:200px}
[class*="st-key-card_"]{padding:14px}
.stTabs [data-baseweb="tab"]{padding:0 .75rem}
}
@media (max-width:560px){
[data-testid="stColumn"] [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]{flex:1 1 100%!important;min-width:100%!important;width:100%!important}
}
/* ---- FILTER PILLS (final override) ---- */
html body .stApp [data-testid="stMultiSelect"] [data-baseweb="tag"]{
  background-color:var(--cyan-dim)!important;
  border:1px solid var(--cyan-border)!important;
  border-radius:999px!important;
  box-shadow:0 1px 4px rgba(0,0,0,.18)!important;
  padding:2px 6px 2px 11px!important;
  margin:3px 4px 3px 0!important;
  max-width:100%!important;
}
html body .stApp [data-testid="stMultiSelect"] [data-baseweb="tag"] *{
  background-color:transparent!important;
  color:var(--cyan)!important;
  -webkit-text-fill-color:var(--cyan)!important;
  fill:var(--cyan)!important;
  font-family:'JetBrains Mono',monospace!important;
  font-size:.78rem!important;
  font-weight:600!important;
}
""".replace("LIGHT", LIGHT)

st.set_page_config(
    page_title="FraudSense",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="auto",
)
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


# ---------------- Data ----------------
@st.cache_data
def load_scores() -> pd.DataFrame:
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql("SELECT * FROM scored_transactions", conn)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


df = load_scores()
bundle = load_model()

PROBS = df["fraud_probability"].to_numpy()
ACTUAL = (df["isFraud"] == 1).to_numpy()
ALL_TYPES = sorted(df["type"].unique())

for _key, _value in EXAMPLES["Normal payment"].items():
    st.session_state.setdefault(f"in_{_key}", _value)
st.session_state.setdefault("score_out", None)


def apply_example():
    example = EXAMPLES.get(st.session_state["example"])
    if example:
        for key, value in example.items():
            st.session_state[f"in_{key}"] = value
    st.session_state["score_out"] = None


# ---------------- Helpers ----------------
def esc(value) -> str:
    return html_lib.escape(str(value))


def style_fig(fig, height=CHART_HEIGHT):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=10, r=10, t=56, b=10),
        title_x=0,
        title_font_size=15,
        legend_title_text="",
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0),
        bargap=0.3,
        dragmode=False,
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(zeroline=False)
    return fig


def show_chart(fig, height=CHART_HEIGHT):
    st.plotly_chart(
        style_fig(fig, height), use_container_width=True, config=PLOT_CONFIG, theme=None
    )


def kpi_grid(items):
    cards = "".join(
        f'<div class="kpi {tone}"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value {tone}">{value}</div></div>'
        for label, value, tone in items
    )
    st.markdown(f'<div class="kpi-grid">{cards}</div>', unsafe_allow_html=True)


def section(title: str, sub: str = ""):
    st.markdown(
        f'<div class="section-title">{title}</div><div class="section-sub">{sub}</div>',
        unsafe_allow_html=True,
    )


def hint(text: str):
    st.markdown(f'<div class="hint">{text}</div>', unsafe_allow_html=True)


def render_table(data, formats=None, bars=(), pills=(), wrap_cols=(), max_height=None):
    formats = formats or {}
    head = "".join(f"<th>{esc(c)}</th>" for c in data.columns)
    rows = []
    for row in data.itertuples(index=False):
        cells = []
        for col, val in zip(data.columns, row):
            if col in pills:
                cells.append(f'<td><span class="pill pill-{esc(val).lower()}">{esc(val)}</span></td>')
            elif col in bars:
                pct = max(0.0, min(1.0, float(val))) * 100
                cells.append(
                    f'<td><span class="bar"><span style="width:{pct:.0f}%"></span></span>'
                    f"<b>{float(val):.2f}</b></td>"
                )
            elif col in formats:
                cells.append(f'<td class="num">{esc(formats[col](val))}</td>')
            elif col in wrap_cols:
                cells.append(f'<td class="wrap">{esc(val)}</td>')
            else:
                cells.append(f"<td>{esc(val)}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    style = f' style="max-height:{max_height}px"' if max_height else ""
    st.markdown(
        f'<div class="table-wrap"{style}><table><thead><tr>{head}</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div>',
        unsafe_allow_html=True,
    )


@st.cache_data
def pr_curve() -> pd.DataFrame:
    rows = []
    for t in np.round(np.arange(0.05, 0.951, 0.05), 2):
        flagged = PROBS >= t
        tp = int((flagged & ACTUAL).sum())
        fp = int((flagged & ~ACTUAL).sum())
        fn = int((~flagged & ACTUAL).sum())
        rows.append({
            "Threshold": t,
            "Precision": tp / (tp + fp) if (tp + fp) else 0.0,
            "Recall": tp / (tp + fn) if (tp + fn) else 0.0,
        })
    return pd.DataFrame(rows).melt("Threshold", var_name="Metric", value_name="Score")


# ---------------- Fixed top bar + theme icon ----------------
st.markdown(
    '<div class="topbar">'
    '<div class="fs-brand" title="Go to Overview"><span class="logo">🛡️</span>'
    '<span class="name">FraudSense</span></div>'
    '<span class="fs-tag">Transaction Fraud Detection &amp; Risk Telemetry</span>'
    "</div>",
    unsafe_allow_html=True,
)


@st.fragment
def theme_toggle():
    st.toggle("Theme", key="theme_toggle")


theme_toggle()

# Scroll-to-top + go to Overview script
try:
    st.html(SCROLL_TOP_JS, unsafe_allow_javascript=True)
except Exception:
    pass
try:
    components.html(SCROLL_TOP_JS, height=0)
except Exception:
    pass

# ---------------- Sidebar filters ----------------
with st.sidebar:
    st.markdown('<div class="side-title">Filters</div>', unsafe_allow_html=True)
    risk_sel = st.multiselect("Risk level", RISK_ORDER, default=RISK_ORDER)
    type_sel = st.multiselect("Transaction type", ALL_TYPES, default=ALL_TYPES)
    min_amount = st.number_input("Minimum amount", min_value=0.0, value=0.0, step=10000.0)

view = df[
    df["risk_level"].isin(risk_sel)
    & df["type"].isin(type_sel)
    & (df["amount"] >= min_amount)
]
high = view[view["risk_level"] == "High"]
medium = view[view["risk_level"] == "Medium"]


# ---------------- Fragments ----------------
@st.fragment
def score_tab():
    section(
        "Score a transaction",
        "Enter transaction details or load an example to calculate fraud probability and risk level.",
    )
    left, right = st.columns([1.35, 1], gap="large")

    with left:
        with st.container(key="card_score_form"):
            st.selectbox("Load an example", list(EXAMPLES), key="example", on_change=apply_example)

            r1a, r1b = st.columns(2)
            r1a.selectbox("Transaction type", TYPES, key="in_type")
            r1b.number_input("Hour of day (0-23)", min_value=0, max_value=23, step=1, key="in_hour")

            r2a, r2b = st.columns(2)
            r2a.number_input("Amount", min_value=0.0, step=1000.0, format="%.2f", key="in_amount")
            r2b.number_input("Sender balance before", min_value=0.0, step=1000.0, format="%.2f", key="in_old_org")

            r3a, r3b = st.columns(2)
            r3a.number_input("Sender balance after", min_value=0.0, step=1000.0, format="%.2f", key="in_new_org")
            r3b.number_input("Receiver balance before", min_value=0.0, step=1000.0, format="%.2f", key="in_old_dest")

            r4a, r4b = st.columns(2, vertical_alignment="bottom")
            r4a.number_input("Receiver balance after", min_value=0.0, step=1000.0, format="%.2f", key="in_new_dest")
            r4b.checkbox("Receiver is a merchant", key="in_merchant")

            if st.button("Score transaction", type="primary", key="score_btn"):
                s = st.session_state
                row = pd.DataFrame([{
                    "step": int(s["in_hour"]),
                    "type": s["in_type"],
                    "amount": s["in_amount"],
                    "oldbalanceOrg": s["in_old_org"],
                    "newbalanceOrig": s["in_new_org"],
                    "oldbalanceDest": s["in_old_dest"],
                    "newbalanceDest": s["in_new_dest"],
                    "nameDest": "M1" if s["in_merchant"] else "C1",
                }])
                X = build_features(row)[bundle["features"]]
                prob = float(bundle["model"].predict_proba(X)[0, 1])
                level = str(assign_risk_level([prob]).iloc[0])
                reasons = explain_row(
                    s["in_type"], s["in_amount"], s["in_old_org"],
                    s["in_new_org"], s["in_old_dest"], s["in_new_dest"],
                ) or ["No major red flags"]
                s["score_out"] = {"prob": prob, "level": level, "reasons": reasons}

    with right:
        out = st.session_state.get("score_out")
        if out:
            tone = {"Low": "good", "Medium": "medium", "High": "high"}.get(out["level"], "")
            alert_cls = f"alert-{out['level'].lower()}"
            items = "".join(f"<li>{esc(r)}</li>" for r in out["reasons"])
            st.markdown(
                f'<div class="result {alert_cls}"><div class="kpi-label">Fraud probability</div>'
                f'<div class="kpi-value {tone}">{out["prob"] * 100:.2f}%</div>'
                f'<span class="pill pill-{out["level"].lower()}">{out["level"]} risk</span>'
                f'<div class="why-title">Why this score</div><ul>{items}</ul></div>',
                unsafe_allow_html=True,
            )
        else:
            s = st.session_state
            st.markdown(
                f'<div class="result"><div class="kpi-label">Transaction telemetry</div>'
                f'<div class="kpi-value">{esc(s["in_type"])} · {s["in_amount"]:,.2f}</div>'
                f'<div class="why-title">Risk thresholds</div>'
                f'<ul><li><b>Low:</b> &lt; 30% probability</li>'
                f'<li><b>Medium:</b> 30% – 70% probability</li>'
                f'<li><b>High:</b> &gt; 70% probability</li></ul></div>',
                unsafe_allow_html=True,
            )


@st.fragment
def threshold_tab():
    section(
        "Threshold explorer",
        "Move the slider to see the trade-off between catching more fraud and raising more false alarms (held-out test set).",
    )
    threshold = st.slider(
        "Flag a transaction as fraud if probability is at least",
        0.05, 0.95, 0.50, 0.05, key="thr",
    )

    flagged = PROBS >= threshold
    tp = int((flagged & ACTUAL).sum())
    fp = int((flagged & ~ACTUAL).sum())
    fn = int((~flagged & ACTUAL).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0

    kpi_grid([
        ("Frauds caught", f"{tp:,}", "good"),
        ("Frauds missed", f"{fn:,}", "high"),
        ("False alarms", f"{fp:,}", "medium"),
        ("Precision", f"{precision:.2%}", ""),
        ("Recall", f"{recall:.2%}", ""),
    ])

    with st.container(key="card_curve"):
        fig = px.area(
            pr_curve(), x="Threshold", y="Score", color="Metric", markers=True,
            title="Precision and recall by threshold",
            color_discrete_map={"Precision": CYAN_NEON, "Recall": AREA_GREEN},
        )
        fig.add_vline(x=threshold, line_dash="dot", line_color="#98989D")
        fig.update_yaxes(range=[0, 1.02], tickformat=".0%", title_text="")
        show_chart(fig, height=320)

    st.caption("Lower threshold catches more fraud but creates more false alarms for analysts to review.")


# ---------------- Main area ----------------
kpi_grid([
    ("Transactions", f"{len(view):,}", ""),
    ("High risk", f"{len(high):,}", "high"),
    ("Medium risk", f"{len(medium):,}", "medium"),
    ("Amount at high risk", f"{high['amount'].sum():,.0f}", ""),
])

tab1, tab2, tab3, tab4 = st.tabs(
    ["Overview", "High-Risk Queue", "Score a Transaction", "Threshold Explorer"]
)

# ----- Overview -----
with tab1:
    if view.empty:
        hint("No transactions match the current filters.")
    else:
        left, right = st.columns([1.6, 1], gap="medium")

        fig2 = px.histogram(
            view, x="type", color="risk_level", color_discrete_map=RISK_COLORS,
            category_orders={"risk_level": RISK_ORDER}, title="Risk level by transaction type",
        )
        fig2.update_layout(xaxis_title="", yaxis_title="")
        with left:
            with st.container(key="card_type"):
                show_chart(fig2)

        counts = view["risk_level"].value_counts().reindex(RISK_ORDER).fillna(0).reset_index()
        counts.columns = ["risk_level", "count"]
        fig1 = px.bar(
            counts, x="risk_level", y="count", color="risk_level",
            color_discrete_map=RISK_COLORS, title="Transactions by risk level",
        )
        fig1.update_layout(showlegend=False, xaxis_title="", yaxis_title="")
        with right:
            with st.container(key="card_risk"):
                show_chart(fig1)

        fig3 = px.histogram(
            view, x="fraud_probability", nbins=40,
            title="Fraud probability distribution (log scale)", log_y=True,
        )
        fig3.update_traces(marker_color=CYAN_NEON)
        fig3.update_layout(showlegend=False, xaxis_title="", yaxis_title="")
        with st.container(key="card_prob"):
            show_chart(fig3, height=300)

# ----- High-Risk Queue -----
with tab2:
    section("High-risk transactions", "Sorted by fraud probability (top 200 shown)")
    queue = high.sort_values("fraud_probability", ascending=False)[
        ["txn_id", "type", "amount", "nameOrig", "nameDest",
         "fraud_probability", "risk_level", "reasons"]
    ]
    if queue.empty:
        hint("No high-risk transactions for the current filters.")
    else:
        display = queue.head(200).rename(columns={
            "txn_id": "Txn ID", "type": "Type", "amount": "Amount",
            "nameOrig": "Sender", "nameDest": "Receiver",
            "fraud_probability": "Fraud probability", "risk_level": "Risk",
            "reasons": "Why flagged",
        })
        render_table(
            display,
            formats={"Txn ID": lambda v: f"{int(v)}", "Amount": lambda v: f"{v:,.2f}"},
            bars=("Fraud probability",),
            pills=("Risk",),
            wrap_cols=("Why flagged",),
            max_height=460,
        )
        st.download_button(
            "Download CSV",
            queue.to_csv(index=False).encode("utf-8"),
            file_name="high_risk_transactions.csv",
            mime="text/csv",
            icon=":material/download:",
        )

# ----- Score a Transaction -----
with tab3:
    score_tab()

# ----- Threshold Explorer -----
with tab4:
    threshold_tab()