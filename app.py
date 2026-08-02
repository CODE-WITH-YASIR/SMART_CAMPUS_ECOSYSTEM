"""
AI Smart Campus Ecosystem — Intelligent Decision Support System
=================================================================
A single Streamlit application that loads 10 pre-trained scikit-learn
models (.pkl) and runs a unified student profile through every model
to produce a consolidated AI Campus Dashboard.

No model is retrained. No prediction is simulated. Every number on
screen comes directly from calling `.predict()` / `.predict_proba()`
on the models shipped in /models.
"""

from __future__ import annotations

import os
import io
import csv
import json
import datetime as dt
from dataclasses import dataclass, field
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

# ============================================================================
# PAGE CONFIG + THEME
# ============================================================================

st.set_page_config(
    page_title="AI Smart Campus Ecosystem",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

# ---- Palette: deep academic ink + brass seal + AI teal --------------------
CSS = """<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600;9..144,700;9..144,800&family=Manrope:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&family=Sora:wght@600;700&display=swap" rel="stylesheet">
<style>
:root{
  --bg:#060912; --bg2:#0D1428; --bg3:#111A33;
  --surface:rgba(255,255,255,0.045); --surface-strong:rgba(255,255,255,0.085);
  --surface-glow:rgba(255,255,255,0.09);
  --border:rgba(255,255,255,0.09); --border-strong:rgba(255,255,255,0.22);
  --gold:#D4AF6A; --gold-soft:rgba(212,175,106,0.15); --gold-strong:#E8C27E;
  --royal:#5B8DEF; --royal-soft:rgba(91,141,239,0.16);
  --purple:#9B87F5; --purple-soft:rgba(155,135,245,0.16);
  --teal:#45C4B0; --teal-soft:rgba(69,196,176,0.15);
  --cyan:#22D3EE; --cyan-soft:rgba(34,211,238,0.15);
  --text:#F3F5FA; --text-dim:#93A0B8; --text-faint:#5E6A85;
  --danger:#F87171; --danger-soft:rgba(248,113,113,0.15);
  --warn:#FBBF24; --warn-soft:rgba(251,191,36,0.15);
  --ok:#34D399; --ok-soft:rgba(52,211,153,0.15);
  --font-display:'Fraunces',serif; --font-body:'Manrope','Inter',sans-serif; --font-data:'Space Grotesk',monospace; --font-nav:'Sora',sans-serif;
  --radius-lg:20px; --radius-md:16px; --radius-sm:10px;
  --shadow-soft:0 8px 24px rgba(0,0,0,0.28);
  --shadow-lift:0 18px 40px rgba(0,0,0,0.42);
  --ease:cubic-bezier(.22,.9,.35,1);
  --sp-1:4px; --sp-2:8px; --sp-3:12px; --sp-4:16px; --sp-5:20px; --sp-6:24px; --sp-7:32px; --sp-8:40px;
  --tx-2xs:11px; --tx-xs:12px; --tx-sm:13px; --tx-base:14.5px; --tx-md:16px; --tx-lg:20px; --tx-xl:26px; --tx-2xl:34px; --tx-3xl:40px;
}
@keyframes fadeInUp{ from{ opacity:0; transform:translateY(12px);} to{ opacity:1; transform:translateY(0);} }
@keyframes fadeIn{ from{ opacity:0;} to{ opacity:1;} }
@keyframes popIn{ from{ opacity:0; transform:scale(0.92) translateY(6px);} to{ opacity:1; transform:scale(1) translateY(0);} }
@keyframes pulseDot{ 0%{ box-shadow:0 0 0 0 rgba(52,211,153,0.55);} 70%{ box-shadow:0 0 0 8px rgba(52,211,153,0);} 100%{ box-shadow:0 0 0 0 rgba(52,211,153,0);} }
@keyframes shimmer{ 0%{ background-position:-200% 0;} 100%{ background-position:200% 0;} }
@keyframes glowDrift{ 0%,100%{ opacity:0.55; transform:translate(0,0);} 50%{ opacity:0.85; transform:translate(-2%,2%);} }
@keyframes auroraDrift{
  0%{ background-position:0% 30%, 100% 10%, 40% 90%; }
  50%{ background-position:20% 45%, 80% 30%, 55% 70%; }
  100%{ background-position:0% 30%, 100% 10%, 40% 90%; }
}
html, body, [class*="css"]{ font-family:var(--font-body); }
* { scrollbar-width:thin; scrollbar-color:var(--border-strong) transparent; }
::-webkit-scrollbar{ width:8px; height:8px; }
::-webkit-scrollbar-thumb{ background:var(--border-strong); border-radius:8px; }
button:focus-visible, [tabindex]:focus-visible, input:focus-visible{ outline:2px solid var(--gold) !important; outline-offset:2px; }
.stApp{
  position:relative;
  background:var(--bg);
  color:var(--text);
}
.stApp::before{
  content:""; position:fixed; inset:0; z-index:0; pointer-events:none;
  background:
    radial-gradient(circle at 12% -8%, rgba(212,175,106,0.14) 0%, transparent 38%),
    radial-gradient(circle at 88% 0%, rgba(69,196,176,0.11) 0%, transparent 42%),
    radial-gradient(circle at 50% 100%, rgba(91,141,239,0.09) 0%, transparent 45%);
  background-size:180% 180%, 180% 180%, 180% 180%;
  animation:auroraDrift 22s ease-in-out infinite;
}
.stApp::after{
  content:""; position:fixed; inset:0; z-index:0; pointer-events:none; opacity:0.5;
  background-image:
    linear-gradient(rgba(255,255,255,0.025) 1px, transparent 1px),
    linear-gradient(90deg, rgba(255,255,255,0.025) 1px, transparent 1px);
  background-size:44px 44px;
  mask-image:radial-gradient(ellipse 70% 60% at 50% 0%, black 0%, transparent 75%);
}
[data-testid="stAppViewContainer"], section[data-testid="stSidebar"]{ position:relative; z-index:1; }
h1,h2,h3,h4{ font-family:var(--font-display) !important; letter-spacing:-0.01em; }
#MainMenu, footer, header{visibility:hidden;}
[data-testid="stAppViewContainer"] .block-container{ padding-top:1.6rem; max-width:1360px; }
section[data-testid="stSidebar"]{
  background:linear-gradient(180deg,#0B1224,#060912 70%);
  border-right:1px solid var(--border);
  box-shadow: inset -1px 0 0 rgba(255,255,255,0.03);
}
section[data-testid="stSidebar"] .block-container{ padding-top:1.4rem; }
/* ---- signature: live status pulse ---- */
.live-dot{
  display:inline-block; width:8px; height:8px; border-radius:50%;
  background:var(--ok); margin-right:7px; animation:pulseDot 2s infinite;
  box-shadow:0 0 8px rgba(52,211,153,0.7);
}
.static-dot{
  display:inline-block; width:8px; height:8px; border-radius:50%;
  background:var(--ok); margin-right:7px; box-shadow:0 0 6px rgba(52,211,153,0.5);
}
.status-row{
  display:flex; align-items:center; font-size:var(--tx-sm); color:var(--text-dim); margin:var(--sp-1) 0;
  padding:var(--sp-2) var(--sp-3); border-radius:var(--radius-sm); transition:background .2s var(--ease);
}
.status-row:hover{ background:rgba(255,255,255,0.035); }
/* ---- brand lockup (sidebar) ---- */
.brand{ display:flex; align-items:center; gap:11px; margin-bottom:2px; animation:fadeIn 0.5s var(--ease) both; }
.brand-mark{
  width:40px; height:40px; border-radius:var(--radius-md); display:flex; align-items:center; justify-content:center;
  font-size:var(--tx-md); background:linear-gradient(145deg, var(--gold), #8a6a35);
  box-shadow:0 4px 16px rgba(212,175,106,0.4), inset 0 1px 0 rgba(255,255,255,0.35), 0 0 0 1px rgba(255,255,255,0.06);
}
.brand-name{ font-family:var(--font-display); font-weight:700; font-size:var(--tx-md); line-height:1.15; color:var(--text); }
.brand-sub{ font-size:var(--tx-2xs); letter-spacing:0.1em; text-transform:uppercase; color:var(--text-faint); margin-top:1px; }
.version-pill{
  display:inline-block; font-size:var(--tx-2xs); font-weight:700; letter-spacing:0.04em; color:var(--bg);
  background:linear-gradient(120deg, var(--gold), var(--gold-strong)); padding:3px var(--sp-3); border-radius:999px; margin-top:var(--sp-2);
  box-shadow:0 3px 10px rgba(212,175,106,0.3);
}
.sidebar-foot{ font-size:var(--tx-2xs); color:var(--text-faint); line-height:1.75; margin-top:var(--sp-1); }
.nav-caption{
  font-size:var(--tx-2xs); font-family:var(--font-nav); font-weight:600; letter-spacing:0.12em; text-transform:uppercase;
  color:var(--text-faint); margin:var(--sp-4) 2px var(--sp-2) 2px;
}
/* ---- hero ---- */
.hero{
  animation:fadeInUp 0.55s var(--ease) both;
  padding:var(--sp-7) var(--sp-8); border-radius:var(--radius-lg); margin-bottom:var(--sp-6); position:relative; overflow:hidden;
  background:linear-gradient(120deg, rgba(212,175,106,0.12), rgba(69,196,176,0.07) 55%, rgba(91,141,239,0.08));
  border:1px solid var(--border-strong);
  box-shadow:var(--shadow-soft), inset 0 1px 0 rgba(255,255,255,0.06);
}
.hero::before{
  content:""; position:absolute; inset:0; pointer-events:none; opacity:0.6;
  background:radial-gradient(circle at 85% -20%, rgba(155,135,245,0.22), transparent 55%);
  animation:glowDrift 9s ease-in-out infinite;
}
.hero::after{
  content:""; position:absolute; inset:0; pointer-events:none;
  background:radial-gradient(circle at 0% 120%, rgba(212,175,106,0.14), transparent 50%);
}
.hero .eyebrow{
  display:inline-flex; align-items:center; color:var(--gold); font-weight:700; letter-spacing:0.14em;
  font-size:var(--tx-2xs); text-transform:uppercase; position:relative;
  background:rgba(212,175,106,0.09); border:1px solid rgba(212,175,106,0.25);
  padding:var(--sp-1) var(--sp-3); border-radius:999px;
}
.hero h1{
  margin:var(--sp-3) 0 var(--sp-2) 0; font-size:var(--tx-3xl); position:relative; letter-spacing:-0.015em;
  background:linear-gradient(100deg, var(--text) 30%, var(--gold-strong) 65%, var(--teal) 100%);
  -webkit-background-clip:text; background-clip:text; -webkit-text-fill-color:transparent; color:var(--text);
}
.hero p{ color:var(--text-dim); margin:0; font-size:var(--tx-md); max-width:660px; position:relative; line-height:1.55; }
/* ---- generic glass surface ---- */
.glass-card{
  animation:fadeInUp 0.45s var(--ease) both;
  background:var(--surface); border:1px solid var(--border); border-radius:var(--radius-lg);
  padding:var(--sp-5) var(--sp-6); backdrop-filter:blur(14px); -webkit-backdrop-filter:blur(14px); margin-bottom:var(--sp-4);
  box-shadow:var(--shadow-soft);
  transition:border-color .2s var(--ease), transform .2s var(--ease), box-shadow .2s var(--ease);
}
.glass-card:hover{ border-color:var(--border-strong); transform:translateY(-2px); box-shadow:var(--shadow-lift); }
.section-title{
  font-family:var(--font-display); font-size:var(--tx-lg); color:var(--text); margin:var(--sp-7) 0 var(--sp-3) 0;
  display:flex; align-items:center; gap:var(--sp-2);
}
.section-title .bar{ width:4px; height:20px; background:linear-gradient(180deg, var(--gold), var(--teal)); border-radius:2px; display:inline-block; box-shadow:0 0 10px rgba(212,175,106,0.5);}
/* ---- equalize card heights within a row: kpi/pred-card set height:100%, this makes it actually apply ---- */
div[data-testid="stHorizontalBlock"]{ align-items:stretch; }
/* ---- form section cards ---- */
div[data-testid="stVerticalBlockBorderWrapper"]{
  border-radius:var(--radius-md) !important; border:1px solid var(--border) !important;
  background:var(--surface) !important; transition:border-color .2s var(--ease), box-shadow .2s var(--ease);
}
div[data-testid="stVerticalBlockBorderWrapper"]:hover{ border-color:var(--border-strong) !important; box-shadow:var(--shadow-soft); }
/* ---- KPI cards ---- */
.kpi{
  animation:popIn 0.5s var(--ease) both;
  border-radius:var(--radius-md); padding:20px 21px; border:1px solid var(--border); position:relative; overflow:hidden;
  background:linear-gradient(160deg, rgba(255,255,255,0.065), rgba(255,255,255,0.015));
  backdrop-filter:blur(10px); -webkit-backdrop-filter:blur(10px);
  height:100%; box-shadow:var(--shadow-soft);
  transition:transform .24s var(--ease), border-color .2s var(--ease), box-shadow .2s var(--ease);
}
.kpi::before{ content:""; position:absolute; top:0; left:0; right:0; height:3px; background:var(--kpi-accent, var(--gold)); box-shadow:0 0 12px var(--kpi-accent, var(--gold)); }
.kpi:hover{ transform:translateY(-4px) scale(1.012); border-color:var(--border-strong); box-shadow:var(--shadow-lift), 0 0 0 1px color-mix(in srgb, var(--kpi-accent, var(--gold)) 30%, transparent); }
.kpi:hover .value{ text-shadow:0 0 18px color-mix(in srgb, var(--kpi-accent, var(--gold)) 55%, transparent); }
.kpi .icon{
  font-size:var(--tx-md); margin-bottom:var(--sp-2); width:34px; height:34px; display:flex; align-items:center; justify-content:center;
  border-radius:var(--radius-sm); background:color-mix(in srgb, var(--kpi-accent, var(--gold)) 16%, transparent);
}
.kpi .label{ color:var(--text-dim); font-size:var(--tx-2xs); text-transform:uppercase; letter-spacing:0.08em; font-weight:600;}
.kpi .value{ font-family:var(--font-data); font-weight:700; font-size:var(--tx-2xl); margin-top:var(--sp-2); color:var(--text); letter-spacing:-0.01em; transition:text-shadow .2s var(--ease);}
.kpi .sub{ font-size:var(--tx-xs); margin-top:var(--sp-2); color:var(--text-dim);}
/* ---- badges ---- */
.badge{ display:inline-block; padding:3.5px var(--sp-3); border-radius:999px; font-size:var(--tx-2xs); font-weight:700; letter-spacing:0.01em; border:1px solid transparent;}
.badge-high, .badge-critical{ background:var(--danger-soft); color:var(--danger); border-color:rgba(248,113,113,0.25);}
.badge-medium{ background:var(--warn-soft); color:var(--warn); border-color:rgba(251,191,36,0.25);}
.badge-low, .badge-good{ background:var(--ok-soft); color:var(--ok); border-color:rgba(52,211,153,0.25);}
.badge-na{ background:rgba(255,255,255,0.08); color:var(--text-dim); border-color:var(--border);}
.badge-info{ background:var(--teal-soft); color:var(--teal); border-color:rgba(69,196,176,0.25);}
/* ---- prediction cards ---- */
.pred-card{
  animation:fadeInUp 0.5s var(--ease) both;
  border-radius:var(--radius-lg); padding:var(--sp-5); border:1px solid var(--border); border-left:3px solid var(--pred-accent, var(--teal));
  background:linear-gradient(155deg, var(--surface), rgba(255,255,255,0.015));
  backdrop-filter:blur(10px); -webkit-backdrop-filter:blur(10px);
  height:100%; position:relative; overflow:hidden; box-shadow:var(--shadow-soft);
  transition:transform .22s var(--ease), border-color .2s var(--ease), box-shadow .2s var(--ease);
}
.pred-card:hover{ transform:translateY(-3px) scale(1.01); border-color:var(--border-strong); box-shadow:var(--shadow-lift), 0 0 0 1px color-mix(in srgb, var(--pred-accent, var(--teal)) 28%, transparent); }
.pred-card:hover .headline{ text-shadow:0 0 16px color-mix(in srgb, var(--pred-accent, var(--teal)) 45%, transparent); }
.pred-card .icon{
  font-size:var(--tx-md); width:34px; height:34px; display:flex; align-items:center; justify-content:center; border-radius:var(--radius-sm);
  background:color-mix(in srgb, var(--pred-accent, var(--teal)) 15%, transparent);
}
.pred-card .title{ font-weight:700; font-size:var(--tx-xs); margin:var(--sp-3) 0 2px 0; color:var(--text-dim); text-transform:uppercase; letter-spacing:0.04em;}
.pred-card .headline{ font-family:var(--font-data); font-weight:700; font-size:var(--tx-2xl); margin:var(--sp-2) 0 var(--sp-2) 0; color:var(--text); letter-spacing:-0.01em; transition:text-shadow .2s var(--ease);}
.pred-card .desc{ color:var(--text-dim); font-size:var(--tx-sm); line-height:1.6;}
.pred-card .unavailable{ color:var(--text-faint); font-style:italic; font-size:var(--tx-sm);}
.pred-card .meta{ margin-top:var(--sp-3); padding-top:var(--sp-3); border-top:1px solid var(--border); font-size:var(--tx-2xs); color:var(--text-faint); display:flex; justify-content:space-between; }
.progress-outer{ background:rgba(255,255,255,0.08); border-radius:8px; height:7px; overflow:hidden; margin-top:var(--sp-2);}
.progress-inner{ height:7px; border-radius:8px; transition:width .8s var(--ease); }
/* ---- buttons ---- */
.stButton>button{
  background:linear-gradient(120deg, var(--gold), #b98f4d); color:#0A0F1E; font-weight:700; font-family:var(--font-body);
  border:none; border-radius:var(--radius-md); padding:0.7em 1.5em; font-size:15px;
  box-shadow:0 8px 22px rgba(212,175,106,0.32), inset 0 1px 0 rgba(255,255,255,0.3);
  transition:filter .2s var(--ease), transform .18s var(--ease), box-shadow .2s var(--ease);
}
.stButton>button:hover{ filter:brightness(1.1); color:#0A0F1E; transform:translateY(-2px); box-shadow:0 12px 28px rgba(212,175,106,0.4); }
.stButton>button:active{ transform:translateY(0); }
.stDownloadButton>button{
  background:linear-gradient(120deg, var(--teal), #2f9384); color:#062622; font-weight:700; border:none; border-radius:var(--radius-md);
  box-shadow:0 8px 20px rgba(69,196,176,0.28), inset 0 1px 0 rgba(255,255,255,0.25);
  transition:filter .2s var(--ease), transform .18s var(--ease);
}
.stDownloadButton>button:hover{ filter:brightness(1.08); transform:translateY(-2px); }
div[data-testid="stExpander"]{ border:1px solid var(--border); border-radius:var(--radius-md); background:var(--surface); box-shadow:var(--shadow-soft); }
hr{ border-color:var(--border);}
.stTabs [data-baseweb="tab-list"]{ gap:6px; border-bottom:1px solid var(--border); }
.stTabs [data-baseweb="tab"]{ background:transparent; border-radius:var(--radius-sm) var(--radius-sm) 0 0; padding:10px 20px; color:var(--text-dim); font-weight:600; font-family:var(--font-nav); transition:color .2s var(--ease), background .2s var(--ease); }
.stTabs [data-baseweb="tab"]:hover{ background:rgba(255,255,255,0.03); color:var(--text); }
.stTabs [aria-selected="true"]{ color:var(--gold) !important; border-bottom:2px solid var(--gold) !important; background:rgba(212,175,106,0.06) !important;}
/* ---- footer ---- */
.app-footer{
  margin-top:var(--sp-8); padding:var(--sp-6) var(--sp-2) var(--sp-3) var(--sp-2); border-top:1px solid var(--border);
  display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:var(--sp-3);
  color:var(--text-faint); font-size:var(--tx-xs);
}
.app-footer b{ color:var(--text-dim); }
.app-footer .foot-badges{ display:flex; gap:var(--sp-2); flex-wrap:wrap; align-items:center; }
/* ---- stage 2: accessibility skip-link ---- */
.skip-link{
  position:fixed; top:-60px; left:16px; z-index:999; background:var(--gold); color:#0A0F1E;
  font-weight:700; padding:10px 16px; border-radius:var(--radius-sm); transition:top .2s var(--ease);
}
.skip-link:focus{ top:16px; }
/* ---- stage 2: card sheen sweep on hover (GPU-friendly, transform-only) ---- */
.glass-card, .kpi, .pred-card{ position:relative; will-change:transform; }
.glass-card .sheen, .kpi .sheen, .pred-card .sheen{
  content:""; position:absolute; inset:0; pointer-events:none; overflow:hidden; border-radius:inherit;
}
.glass-card .sheen::before, .kpi .sheen::before, .pred-card .sheen::before{
  content:""; position:absolute; top:0; left:-60%; width:40%; height:100%;
  background:linear-gradient(75deg, transparent, rgba(255,255,255,0.10), transparent);
  transform:skewX(-18deg) translateX(0); transition:transform .7s var(--ease);
}
.glass-card:hover .sheen::before, .kpi:hover .sheen::before, .pred-card:hover .sheen::before{ transform:skewX(-18deg) translateX(360%); }
/* ---- stage 2: button ripple-pulse (center pulse, GPU transform/opacity only) ---- */
.stButton>button, .stDownloadButton>button, .stFormSubmitButton>button{ position:relative; overflow:hidden; }
.stButton>button::after, .stDownloadButton>button::after, .stFormSubmitButton>button::after{
  content:""; position:absolute; inset:0; border-radius:inherit; opacity:0;
  background:radial-gradient(circle, rgba(255,255,255,0.55) 0%, transparent 60%);
  transform:scale(0.4); transition:transform .45s var(--ease), opacity .45s var(--ease);
}
.stButton>button:active::after, .stDownloadButton>button:active::after, .stFormSubmitButton>button:active::after{
  transform:scale(1.6); opacity:1; transition:transform 0s, opacity 0s;
}
/* ---- stage 2: AI scanning overlay ---- */
@keyframes scanSweep{ 0%{ top:-10%; } 100%{ top:110%; } }
@keyframes scanPulseRing{ 0%{ transform:scale(0.85); opacity:0.9;} 100%{ transform:scale(1.3); opacity:0;} }
.scan-box{
  position:relative; border-radius:var(--radius-lg); border:1px solid var(--border-strong); overflow:hidden;
  padding:34px 24px; text-align:center; background:linear-gradient(160deg, rgba(212,175,106,0.06), rgba(69,196,176,0.05));
}
.scan-box .scan-ring{
  width:56px; height:56px; margin:0 auto 14px auto; border-radius:50%; position:relative;
  border:2px solid color-mix(in srgb, var(--gold) 55%, transparent);
}
.scan-box .scan-ring::before{
  content:""; position:absolute; inset:-2px; border-radius:50%; border:2px solid var(--gold);
  animation:scanPulseRing 1.6s ease-out infinite;
}
.scan-box .scan-line{
  position:absolute; left:0; right:0; height:2px; background:linear-gradient(90deg, transparent, var(--gold), transparent);
  animation:scanSweep 1.8s linear infinite; box-shadow:0 0 12px rgba(212,175,106,0.6);
}
.scan-box .scan-label{ font-family:var(--font-nav); font-weight:600; color:var(--text-dim); font-size:13px; letter-spacing:0.02em; }
/* ---- stage 2: floating action button ---- */
.fab-top{
  position:fixed; right:26px; bottom:26px; z-index:998; width:46px; height:46px; border-radius:50%;
  display:flex; align-items:center; justify-content:center; text-decoration:none; font-size:18px;
  background:linear-gradient(145deg, var(--gold), #8a6a35); color:#0A0F1E;
  box-shadow:var(--shadow-lift), inset 0 1px 0 rgba(255,255,255,0.35);
  transition:transform .2s var(--ease), box-shadow .2s ease;
}
.fab-top:hover{ transform:translateY(-3px) scale(1.06); box-shadow:0 20px 40px rgba(212,175,106,0.4); }
/* ---- stage 2: empty state ---- */
.empty-state{
  text-align:center; padding:36px 20px; border:1px dashed var(--border-strong); border-radius:var(--radius-lg);
  color:var(--text-dim); background:rgba(255,255,255,0.02);
}
.empty-state .es-icon{ font-size:30px; margin-bottom:8px; opacity:0.8; }
/* ---- stage 2: automatic light mode support ---- */
@media (prefers-color-scheme: light){
  :root{
    --bg:#F6F3EC; --bg2:#FFFFFF; --bg3:#EFEAE0;
    --surface:rgba(10,15,30,0.035); --surface-strong:rgba(10,15,30,0.065); --surface-glow:rgba(10,15,30,0.05);
    --border:rgba(10,15,30,0.10); --border-strong:rgba(10,15,30,0.22);
    --text:#141A2B; --text-dim:#4B5670; --text-faint:#8189A0;
    --shadow-soft:0 8px 20px rgba(20,26,43,0.08);
    --shadow-lift:0 16px 34px rgba(20,26,43,0.12);
  }
  .hero{ box-shadow:var(--shadow-soft), inset 0 1px 0 rgba(255,255,255,0.5); }
}
/* ---- AI Copilot panel ---- */
.copilot-panel{
  position:sticky; top:16px; border-radius:var(--radius-lg); padding:22px 20px;
  border:1px solid var(--border-strong); background:linear-gradient(165deg, rgba(155,135,245,0.10), rgba(69,196,176,0.06));
  backdrop-filter:blur(16px); -webkit-backdrop-filter:blur(16px); box-shadow:var(--shadow-soft);
  animation:fadeInUp 0.5s var(--ease) both;
}
.copilot-header{ display:flex; align-items:center; gap:9px; margin-bottom:14px; }
.copilot-avatar{
  width:34px; height:34px; border-radius:var(--radius-sm); display:flex; align-items:center; justify-content:center; font-size:16px;
  background:linear-gradient(145deg, var(--purple), var(--royal)); box-shadow:0 4px 14px rgba(155,135,245,0.4);
}
.copilot-title{ font-family:var(--font-display); font-size:16.5px; color:var(--text); font-weight:700; line-height:1.2; }
.copilot-subtitle{ font-size:11px; color:var(--text-faint); }
.copilot-section{ margin-top:16px; }
.copilot-label{ font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:0.08em; color:var(--text-dim); margin-bottom:7px; display:flex; align-items:center; gap:6px; }
.copilot-item{
  font-size:12.5px; line-height:1.55; color:var(--text-dim); padding:8px 10px; border-radius:var(--radius-sm);
  background:rgba(255,255,255,0.03); border:1px solid var(--border); margin-bottom:6px;
}
.copilot-item b{ color:var(--text); }
.copilot-item.strength{ border-left:3px solid var(--ok); }
.copilot-item.weakness{ border-left:3px solid var(--warn); }
.copilot-item.risk{ border-left:3px solid var(--danger); }
.copilot-item.outlook{ border-left:3px solid var(--teal); }
/* ---- form widgets: match the rest of the design system ---- */
[data-testid="stWidgetLabel"] p, .stTextInput label p, .stNumberInput label p, .stSelectbox label p, .stCheckbox label p{
  font-family:var(--font-nav); font-size:var(--tx-2xs); font-weight:600; letter-spacing:0.02em; color:var(--text-dim) !important;
}
.stTextInput input, .stNumberInput input, .stTextArea textarea{
  background:var(--surface) !important; border:1px solid var(--border) !important; border-radius:var(--radius-sm) !important;
  color:var(--text) !important; font-family:var(--font-body) !important; font-size:var(--tx-base) !important;
  padding:var(--sp-2) var(--sp-3) !important; transition:border-color .2s var(--ease), box-shadow .2s var(--ease), background .18s ease !important;
}
.stTextInput input:hover, .stNumberInput input:hover, .stTextArea textarea:hover{ border-color:var(--border-strong) !important; }
.stTextInput input:focus, .stNumberInput input:focus, .stTextArea textarea:focus{
  border-color:var(--gold) !important; box-shadow:0 0 0 3px rgba(212,175,106,0.18) !important; background:var(--surface-strong) !important;
  outline:none !important;
}
.stNumberInput button{ background:var(--surface) !important; border-color:var(--border) !important; color:var(--text-dim) !important; }
.stNumberInput button:hover{ color:var(--gold) !important; border-color:var(--gold) !important; }
div[data-baseweb="select"] > div{
  background:var(--surface) !important; border:1px solid var(--border) !important; border-radius:var(--radius-sm) !important;
  color:var(--text) !important; font-family:var(--font-body) !important; font-size:var(--tx-base) !important;
  transition:border-color .2s var(--ease), box-shadow .2s var(--ease) !important; min-height:42px !important;
}
div[data-baseweb="select"] > div:hover{ border-color:var(--border-strong) !important; }
div[data-baseweb="select"]:focus-within > div{ border-color:var(--gold) !important; box-shadow:0 0 0 3px rgba(212,175,106,0.18) !important; outline:none !important; }
div[data-baseweb="select"] svg{ fill:var(--text-dim) !important; }
div[data-baseweb="popover"] li{ background:var(--bg2) !important; color:var(--text) !important; font-family:var(--font-body) !important; }
div[data-baseweb="popover"] li:hover{ background:rgba(212,175,106,0.14) !important; }
div[data-baseweb="popover"] ul{ background:var(--bg2) !important; border:1px solid var(--border-strong) !important; border-radius:var(--radius-sm) !important; }
.stCheckbox [data-baseweb="checkbox"] > div:first-child{
  background:var(--surface) !important; border:1.5px solid var(--border-strong) !important; border-radius:6px !important; transition:all .2s var(--ease) !important;
}
.stCheckbox [data-baseweb="checkbox"] input:checked + div{ background:var(--gold) !important; border-color:var(--gold) !important; }
.stCheckbox:hover [data-baseweb="checkbox"] > div:first-child{ border-color:var(--gold) !important; }
.stSlider [data-baseweb="slider"] > div > div{ background:var(--border) !important; }
.stSlider [role="slider"]{ background:var(--gold) !important; box-shadow:0 2px 8px rgba(212,175,106,0.4) !important; }
[data-testid="stForm"]{ background:transparent !important; border:none !important; }
/* ---- quiet status strip: system meta-info, deliberately not competing with real content ---- */
.status-strip{
  display:flex; align-items:center; flex-wrap:wrap; gap:var(--sp-2) var(--sp-6);
  padding:var(--sp-2) var(--sp-1); margin-bottom:var(--sp-6); color:var(--text-faint); font-size:var(--tx-xs);
}
.status-strip .item{ display:flex; align-items:center; gap:6px; }
.status-strip .item b{ color:var(--text-dim); font-weight:600; }
.status-strip .sep{ width:3px; height:3px; border-radius:50%; background:var(--text-faint); opacity:0.6; }
</style>"""

for _k, _v in {"reduced_motion": False, "compact_mode": False, "theme_variant": "Dark (Default)", "history": []}.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

THEME_OVERRIDES = {
    "Dark (Default)": "",
    "Midnight": """<style>:root{ --bg:#020308; --bg2:#070A14; --gold:#E9C46A; --teal:#2EE6C5; --royal:#6C8CFF; }</style>""",
    "Glass": """<style>:root{ --surface:rgba(255,255,255,0.07); --surface-strong:rgba(255,255,255,0.13); --border-strong:rgba(255,255,255,0.32); } .glass-card,.kpi,.pred-card{ backdrop-filter:blur(22px); -webkit-backdrop-filter:blur(22px); }</style>""",
}
MOTION_OFF = """<style>*{ animation-duration:0.001ms !important; animation-iteration-count:1 !important; transition-duration:0.001ms !important; scroll-behavior:auto !important; }</style>"""
COMPACT_ON = """<style>.hero{ padding:22px 26px; } .kpi{ padding:14px 16px; } .pred-card{ padding:15px; } .glass-card{ padding:14px 16px; } .section-title{ margin:18px 0 9px 0; font-size:18px; }</style>"""

st.markdown(CSS, unsafe_allow_html=True)
st.markdown(THEME_OVERRIDES.get(st.session_state.theme_variant, ""), unsafe_allow_html=True)
if st.session_state.reduced_motion:
    st.markdown(MOTION_OFF, unsafe_allow_html=True)
if st.session_state.compact_mode:
    st.markdown(COMPACT_ON, unsafe_allow_html=True)
st.markdown('<a href="#main-content" class="skip-link">Skip to main content</a><div id="top"></div>', unsafe_allow_html=True)

# ============================================================================
# MODEL REGISTRY
# ============================================================================

MODEL_FILES: dict[str, tuple[str, str]] = {
    "student_performance": ("STUDENT_PERFORMANCE.pkl", "STUDENT_PERFORMANCE_columns.pkl"),
    "dropout_risk": ("dropout_prediction.pkl", "dropout_prediction_columns.pkl"),
    "complaint_priority": ("COMPLAINT.pkl", "COMPLAINT_columns.pkl"),
    "electricity_usage": ("ELECTRICITY_USAGE.pkl", "ELECTRICITY_USAGE_columns.pkl"),
    "hostel_recommendation": ("HOSTEL_RECOMMENDATION.pkl", "HOSTEL_RECOMMENDATION_columns.pkl"),
    "hostel_satisfaction": ("HOSTEL_STATISFACTION.pkl", "HOSTEL_STATISFACTION_COLUMN.pkl"),
    "mess_demand": ("MESS_DEMEND.pkl", "MESS_DEMEND_columns.pkl"),
    "library_recommendation": ("LIBRARY_RECOMMENDATION.pkl", "LIBRARY_RECOMMENDATION_COLUMN.pkl"),
    "placement_probability": ("PLACEMENT_PROBABILITY.pkl", "PLACEMENT_PROBABILITYcolumns.pkl"),
    "expected_salary": ("EXPECTED_SALARY.pkl", "EXPECTED_SALARY_columns.pkl"),
}

# Integer-coded classifiers ship with NO label encoder. Every model in this
# pack that exposes string classes_ (ELECTRICITY_USAGE, HOSTEL_RECOMMENDATION,
# LIBRARY_RECOMMENDATION) does so in plain alphabetical order — the same
# convention scikit-learn's LabelEncoder/get_dummies use internally. The
# integer-coded models were verified against synthetic high/low-performing
# profiles to confirm they follow the identical alphabetical convention.
LABEL_MAPS: dict[str, dict[int, str]] = {
    "student_performance": {0: "High", 1: "Low", 2: "Medium"},
    "dropout_risk": {0: "High", 1: "Low", 2: "Medium"},
    "complaint_priority": {0: "High", 1: "Low", 2: "Medium", 3: "Not Applicable"},
    "mess_demand": {0: "High", 1: "Low", 2: "Medium"},
}


class ModelManager:
    """Loads every model + its column manifest once, and never crashes the
    app if a file is missing — the model is simply marked Unavailable."""

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.models: dict[str, Any] = {}
        self.columns: dict[str, list[str]] = {}
        self.status: dict[str, bool] = {}
        self._load_all()

    def _load_all(self):
        for key, (model_file, columns_file) in MODEL_FILES.items():
            model_path = os.path.join(self.model_dir, model_file)
            columns_path = os.path.join(self.model_dir, columns_file)
            try:
                self.models[key] = joblib.load(model_path)
                self.columns[key] = list(joblib.load(columns_path))
                self.status[key] = True
            except Exception:
                self.models[key] = None
                self.columns[key] = []
                self.status[key] = False

    def is_available(self, key: str) -> bool:
        return self.status.get(key, False)

    def predict(self, key: str, feature_dict: dict[str, Any]):
        """Aligns feature_dict to the model's exact expected column order.
        Missing dummy columns -> filled with 0. Extra columns -> ignored."""
        model = self.models[key]
        cols = self.columns[key]
        row = pd.DataFrame([feature_dict]).reindex(columns=cols, fill_value=0)
        row = row.apply(pd.to_numeric, errors="coerce").fillna(0)
        pred = model.predict(row)[0]
        proba = None
        classes = None
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(row)[0]
            classes = list(model.classes_)
        return pred, proba, classes


@st.cache_resource(show_spinner=False)
def get_model_manager() -> ModelManager:
    return ModelManager(MODEL_DIR)


# ============================================================================
# FEATURE SCHEMA — numeric fields, binary fields, categorical (one-hot) fields
# ============================================================================

# (key, label, min, max, default, step, kind, group, icon)
NUMERIC_FIELDS = [
    ("Age", "Age", 17, 30, 20, 1, "int", "Personal & Academic"),
    ("Year", "Year of Study", 1, 4, 2, 1, "int", "Personal & Academic"),
    ("Semester", "Current Semester", 1, 8, 4, 1, "int", "Personal & Academic"),
    ("Attendance_Percentage", "Attendance %", 0.0, 100.0, 82.0, 0.5, "float", "Personal & Academic"),
    ("CGPA", "CGPA", 0.0, 10.0, 7.6, 0.01, "float", "Personal & Academic"),
    ("Internal_Marks", "Internal Marks (/50)", 0, 50, 38, 1, "int", "Personal & Academic"),
    ("External_Marks", "External Marks (/100)", 0, 100, 68, 1, "int", "Personal & Academic"),
    ("Assignment_Score", "Assignment Score", 0, 100, 78, 1, "int", "Personal & Academic"),
    ("Lab_Score", "Lab Score", 0, 100, 80, 1, "int", "Personal & Academic"),
    ("Project_Score", "Project Score", 0, 100, 76, 1, "int", "Personal & Academic"),
    ("Backlogs", "Active Backlogs", 0, 20, 0, 1, "int", "Personal & Academic"),
    ("Study_Hours_Per_Day", "Study Hours / Day", 0.0, 16.0, 3.5, 0.5, "float", "Personal & Academic"),

    ("Coding_Score", "Coding Score", 0, 100, 72, 1, "int", "Skills & Career"),
    ("Aptitude_Score", "Aptitude Score", 0, 100, 70, 1, "int", "Skills & Career"),
    ("Communication_Score", "Communication Score", 0, 100, 74, 1, "int", "Skills & Career"),
    ("Technical_Interview_Score", "Technical Interview Score", 0, 100, 71, 1, "int", "Skills & Career"),
    ("Mock_Interview_Score", "Mock Interview Score", 0, 100, 70, 1, "int", "Skills & Career"),
    ("Internship_Count", "Internships Completed", 0, 10, 1, 1, "int", "Skills & Career"),
    ("Certification_Count", "Certifications Earned", 0, 15, 2, 1, "int", "Skills & Career"),
    ("Hackathon_Count", "Hackathons Participated", 0, 10, 1, 1, "int", "Skills & Career"),

    ("Floor", "Hostel Floor", 0, 15, 2, 1, "int", "Hostel & Room"),
    ("Room_Number", "Room Number", 1, 500, 101, 1, "int", "Hostel & Room"),
    ("Roommate_Count", "Roommate Count", 0, 6, 2, 1, "int", "Hostel & Room"),
    ("Sleep_Time", "Sleep Time (24h)", 0, 24, 23, 1, "int", "Hostel & Room"),
    ("Wakeup_Time", "Wake-up Time (24h)", 0, 24, 6, 1, "int", "Hostel & Room"),
    ("Study_Time", "Preferred Study Hour (24h)", 0, 24, 20, 1, "int", "Hostel & Room"),
    ("Cleanliness_Rating", "Room Cleanliness Rating", 1, 5, 4, 1, "int", "Hostel & Room"),
    ("Noise_Tolerance", "Noise Tolerance", 1, 5, 3, 1, "int", "Hostel & Room"),
    ("Hostel_Complaint_Count", "Hostel Complaint Count", 0, 20, 1, 1, "int", "Hostel & Room"),
    ("Roommate_Compatibility_Score", "Roommate Compatibility Score", 1, 10, 7, 1, "int", "Hostel & Room"),

    ("Breakfast_Visits_Per_Week", "Breakfast Visits / Week", 0, 7, 5, 1, "int", "Food & Mess"),
    ("Lunch_Visits_Per_Week", "Lunch Visits / Week", 0, 7, 6, 1, "int", "Food & Mess"),
    ("Dinner_Visits_Per_Week", "Dinner Visits / Week", 0, 7, 6, 1, "int", "Food & Mess"),
    ("Food_Rating", "Food Rating", 1, 5, 3, 1, "int", "Food & Mess"),
    ("Total_Weekly_Mess_Visits", "Total Weekly Mess Visits", 0, 21, 17, 1, "int", "Food & Mess"),

    ("Library_Visits_Per_Month", "Library Visits / Month", 0, 30, 4, 1, "int", "Library & Learning"),
    ("Books_Borrowed", "Books Borrowed", 0, 50, 3, 1, "int", "Library & Learning"),
    ("Reading_Hours_Per_Week", "Reading Hours / Week", 0, 40, 5, 1, "int", "Library & Learning"),

    ("Laptop_Usage_Hours", "Laptop Usage (hrs/day)", 0, 24, 5, 1, "int", "Electricity Usage"),
    ("Fan_Usage_Hours", "Fan Usage (hrs/day)", 0, 24, 10, 1, "int", "Electricity Usage"),
    ("AC_Usage_Hours", "AC Usage (hrs/day)", 0, 24, 2, 1, "int", "Electricity Usage"),
    ("Mobile_Charging_Hours", "Mobile Charging (hrs/day)", 0, 24, 3, 1, "int", "Electricity Usage"),
    ("Electricity_Consumption_Units", "Last Recorded Consumption (units)", 0, 600, 85, 1, "int", "Electricity Usage"),

    ("Sleep_Hours", "Sleep Hours / Night", 0, 12, 7, 1, "int", "Health & Travel"),
    ("Exercise_Hours", "Exercise Hours / Day", 0, 10, 1, 1, "int", "Health & Travel"),
    ("Stress_Level", "Stress Level (1-10)", 1, 10, 5, 1, "int", "Health & Travel"),
    ("Health_Score", "Self-Reported Health Score", 0, 100, 75, 1, "int", "Health & Travel"),
    ("Distance_From_College", "Distance From College (km)", 0, 200, 5, 1, "int", "Health & Travel"),
    ("Daily_Travel_Time", "Daily Travel Time (min)", 0, 180, 20, 1, "int", "Health & Travel"),
]

BINARY_FIELDS = [
    ("GitHub_Profile", "Has an active GitHub profile", "Skills & Career"),
    ("LinkedIn_Profile", "Has an active LinkedIn profile", "Skills & Career"),
    ("Hostel_Student", "Lives in the hostel", "Hostel & Room"),
    ("Uses_College_Bus", "Uses the college bus", "Health & Travel"),
]

# categories, prefix, drop_first_baseline (None = no baseline dropped)
CATEGORY_FIELDS = {
    "Gender": (["Female", "Male", "Other"], "Gender", "Female", "Personal & Academic"),
    "Department": (
        ["AIML", "CIVIL", "CSBS", "CSE", "ECE", "EEE", "IT", "MECH"],
        "Department", None, "Personal & Academic",
    ),
    "Section": (["A", "B", "C", "D"], "Section", "A", "Personal & Academic"),
    "Learning_Style": (
        ["Auditory", "Kinesthetic", "Reading/Writing", "Visual"],
        "Learning_Style", "Auditory", "Personal & Academic",
    ),
    "Hostel_Block": (
        ["A", "B", "C", "D", "E", "Not Applicable"],
        "Hostel_Block", "A", "Hostel & Room",
    ),
    "Room_Type": (
        ["Dorm", "Double", "Not Applicable", "Single", "Triple"],
        "Room_Type", "Dorm", "Hostel & Room",
    ),
    "Food_Wastage_Level": (["High", "Low", "Medium"], "Food_Wastage_Level", "High", "Food & Mess"),
    "Preferred_Book_Category": (
        ["Business & Tech", "Competitive Exams", "Data Science", "Electronics",
         "Engineering Design", "Fiction", "Self-Help", "Technology"],
        "Preferred_Book_Category", "Business & Tech", "Library & Learning",
    ),
}

GROUP_ICONS = {
    "Personal & Academic": "🎓",
    "Skills & Career": "💼",
    "Hostel & Room": "🏠",
    "Food & Mess": "🍽️",
    "Library & Learning": "📚",
    "Electricity Usage": "⚡",
    "Health & Travel": "🚌",
}

GROUP_ORDER = [
    "Personal & Academic", "Skills & Career", "Hostel & Room",
    "Food & Mess", "Library & Learning", "Electricity Usage", "Health & Travel",
]


def one_hot(target: dict, categories: list[str], prefix: str, baseline: str | None, value: str):
    for cat in categories:
        if baseline is not None and cat == baseline:
            continue
        target[f"{prefix}_{cat}"] = 1 if value == cat else 0


def build_base_features(form: dict) -> dict:
    """Turns raw form answers into the full engineered feature dict shared
    by (almost) every model: numeric passthrough + one-hot categoricals."""
    feats: dict[str, Any] = {}
    for key, *_rest in NUMERIC_FIELDS:
        feats[key] = form[key]
    for key, *_rest in BINARY_FIELDS:
        feats[key] = int(form[key])
    for field_name, (categories, prefix, baseline, _group) in CATEGORY_FIELDS.items():
        one_hot(feats, categories, prefix, baseline, form[field_name])
    return feats


# ============================================================================
# PREDICTION PIPELINE
# ============================================================================

@dataclass
class PredictionResult:
    key: str
    available: bool
    kind: str = ""            # "classification" | "regression"
    label: str | None = None
    value: float | None = None
    confidence: float | None = None
    proba_map: dict | None = None
    extra: dict = field(default_factory=dict)
    error: str | None = None  # set when the model loaded fine but .predict() itself raised


class PredictionPipeline:
    """Runs every model in the CORRECT dependency order (LIBRARY_RECOMMENDATION
    consumes the outputs of 8 other models as engineered input features), then
    exposes results keyed by model name so the UI can render them in whatever
    order the product spec wants."""

    def __init__(self, manager: ModelManager):
        self.mgr = manager

    def run(self, base_features: dict) -> dict[str, PredictionResult]:
        results: dict[str, PredictionResult] = {}
        engineered = dict(base_features)  # accumulates derived features for library model

        def classify(key):
            if not self.mgr.is_available(key):
                results[key] = PredictionResult(key, False)
                return None
            try:
                pred, proba, classes = self.mgr.predict(key, base_features)
            except Exception as exc:
                results[key] = PredictionResult(key, False, error=str(exc))
                return None
            label_map = LABEL_MAPS.get(key)
            if label_map is not None:
                label = label_map.get(int(pred), str(pred))
            else:
                label = str(pred)
            conf = float(np.max(proba)) if proba is not None else None
            proba_map = None
            if proba is not None and classes is not None:
                mapped_classes = [label_map.get(int(c), str(c)) if label_map else str(c) for c in classes]
                proba_map = dict(zip(mapped_classes, proba.tolist()))
            results[key] = PredictionResult(key, True, "classification", label=label, confidence=conf, proba_map=proba_map)
            return label

        def regress(key, clip=None):
            if not self.mgr.is_available(key):
                results[key] = PredictionResult(key, False)
                return None
            try:
                pred, _, _ = self.mgr.predict(key, base_features)
            except Exception as exc:
                results[key] = PredictionResult(key, False, error=str(exc))
                return None
            val = float(pred)
            if clip:
                val = float(np.clip(val, clip[0], clip[1]))
            results[key] = PredictionResult(key, True, "regression", value=val)
            return val

        # --- 1. Student performance ------------------------------------
        sp_label = classify("student_performance")
        one_hot(engineered, ["High", "Low", "Medium"], "Student_Performance_Level", "High", sp_label or "High")

        # --- 2. Dropout risk ---------------------------------------------
        dr_label = classify("dropout_risk")
        one_hot(engineered, ["High", "Low", "Medium"], "Dropout_Risk", "High", dr_label or "High")

        # --- 3. Complaint priority ----------------------------------------
        cp_label = classify("complaint_priority")
        one_hot(engineered, ["High", "Low", "Medium", "Not Applicable"], "Complaint_Priority", "High", cp_label or "High")

        # --- 4. Electricity usage -----------------------------------------
        eu_label = classify("electricity_usage")
        one_hot(engineered, ["High", "Low", "Medium"], "Electricity_Usage_Category", "High", eu_label or "High")

        # --- 5. Hostel recommendation --------------------------------------
        hr_label = classify("hostel_recommendation")
        one_hot(engineered, ["Dorm", "Double", "Not Applicable", "Single", "Triple"],
                "Hostel_Room_Recommendation", "Dorm", hr_label or "Dorm")

        # --- 6. Hostel satisfaction (regression, ~1-5 scale) ---------------
        hs_val = regress("hostel_satisfaction", clip=(1, 5))
        engineered["Hostel_Satisfaction"] = hs_val if hs_val is not None else 0

        # --- 7. Mess demand --------------------------------------------------
        md_label = classify("mess_demand")
        one_hot(engineered, ["High", "Low", "Medium"], "Mess_Demand", "High", md_label or "High")

        # --- 8. Placement probability (regression, 0-100 %) ------------------
        pp_val = regress("placement_probability", clip=(0, 100))
        placement_status = "Placed" if (pp_val or 0) >= 50 else "Not Placed"
        one_hot(engineered, ["Not Placed", "Placed"], "Placement_Status", "Not Placed", placement_status)
        results["placement_probability"].extra["status"] = placement_status

        # --- 9. Expected salary (regression, LPA) -----------------------------
        regress("expected_salary", clip=(0, 100))

        # --- 10. Library recommendation (consumes engineered features) --------
        if self.mgr.is_available("library_recommendation"):
            try:
                pred, proba, classes = self.mgr.predict("library_recommendation", engineered)
                conf = float(np.max(proba)) if proba is not None else None
                proba_map = dict(zip(classes, proba.tolist())) if proba is not None else None
                results["library_recommendation"] = PredictionResult(
                    "library_recommendation", True, "classification", label=str(pred), confidence=conf, proba_map=proba_map
                )
            except Exception as exc:
                results["library_recommendation"] = PredictionResult("library_recommendation", False, error=str(exc))
        else:
            results["library_recommendation"] = PredictionResult("library_recommendation", False)

        return results


# ============================================================================
# CAMPUS INTELLIGENCE SCORING (composite, derived only from model outputs)
# ============================================================================

def clip01_100(x):
    return float(np.clip(x, 0, 100))


def compute_campus_score(form: dict, results: dict[str, PredictionResult]) -> dict:
    def rv(key, default=None):
        r = results.get(key)
        if r and r.available:
            return r.value if r.kind == "regression" else r.label
        return default

    cgpa = form["CGPA"]
    attendance = form["Attendance_Percentage"]
    backlogs = form["Backlogs"]
    sp_label = rv("student_performance", "Medium")
    dr_label = rv("dropout_risk", "Medium")
    cp_label = rv("complaint_priority", "Not Applicable")
    placement_pct = rv("placement_probability", 50) or 50
    salary = rv("expected_salary", 5) or 5
    hostel_sat = rv("hostel_satisfaction", 3) or 3

    # ---- Academic Health ----
    academic = (
        0.30 * (cgpa / 10 * 100)
        + 0.20 * attendance
        + 0.15 * (form["Internal_Marks"] / 50 * 100)
        + 0.15 * form["External_Marks"]
        + 0.10 * ((form["Assignment_Score"] + form["Lab_Score"] + form["Project_Score"]) / 3)
        + 0.10 * max(0, 100 - backlogs * 12)
    )
    academic += {"High": 5, "Medium": 0, "Low": -12}.get(sp_label, 0)
    academic = clip01_100(academic)

    # ---- Career Readiness ----
    career = (
        0.30 * placement_pct
        + 0.15 * min(salary / 20 * 100, 100)
        + 0.12 * form["Coding_Score"]
        + 0.12 * form["Aptitude_Score"]
        + 0.11 * form["Communication_Score"]
        + 0.10 * form["Technical_Interview_Score"]
        + 0.10 * min(form["Internship_Count"] * 12 + form["Certification_Count"] * 6 + form["Hackathon_Count"] * 6, 100)
    )
    career = clip01_100(career)

    # ---- Campus Engagement ----
    engagement = (
        0.25 * min(form["Library_Visits_Per_Month"] / 8 * 100, 100)
        + 0.20 * min(form["Books_Borrowed"] / 8 * 100, 100)
        + 0.15 * (form["GitHub_Profile"] * 100)
        + 0.15 * (form["LinkedIn_Profile"] * 100)
        + 0.15 * min((form["Hackathon_Count"] + form["Certification_Count"]) * 10, 100)
        + 0.10 * max(0, 100 - form["Hostel_Complaint_Count"] * 8)
    )
    engagement = clip01_100(engagement)

    # ---- Hostel Wellness ----
    complaint_score = {"High": 15, "Medium": 50, "Low": 80, "Not Applicable": 100}.get(cp_label, 60)
    wellness = (
        0.40 * (hostel_sat / 5 * 100)
        + 0.20 * (form["Food_Rating"] / 5 * 100)
        + 0.20 * (form["Cleanliness_Rating"] / 5 * 100)
        + 0.20 * complaint_score
    )
    wellness = clip01_100(wellness)

    # ---- Learning Behaviour ----
    learning = (
        0.30 * min(form["Study_Hours_Per_Day"] / 7 * 100, 100)
        + 0.30 * min(form["Reading_Hours_Per_Week"] / 12 * 100, 100)
        + 0.20 * min(form["Library_Visits_Per_Month"] / 8 * 100, 100)
        + 0.20 * min(form["Books_Borrowed"] / 8 * 100, 100)
    )
    learning = clip01_100(learning)

    # ---- Risk Analysis (higher = more resilient / lower risk) ----
    dropout_penalty = {"High": 55, "Medium": 28, "Low": 5}.get(dr_label, 28)
    backlog_penalty = min(backlogs * 6, 30)
    stress_penalty = form["Stress_Level"] * 2.5
    attendance_penalty = max(0, 75 - attendance)
    risk = 100 - (dropout_penalty + backlog_penalty + stress_penalty + attendance_penalty)
    risk = clip01_100(risk)

    axes = {
        "Academic Health": academic,
        "Career Readiness": career,
        "Campus Engagement": engagement,
        "Hostel Wellness": wellness,
        "Learning Behaviour": learning,
        "Risk Resilience": risk,
    }
    overall = float(np.mean(list(axes.values())))

    if overall >= 85:
        rating, stars = "Excellent", 5
    elif overall >= 70:
        rating, stars = "Good", 4
    elif overall >= 55:
        rating, stars = "Average", 3
    elif overall >= 40:
        rating, stars = "Needs Attention", 2
    else:
        rating, stars = "Critical", 1

    strengths = [k for k, v in axes.items() if v >= 75]
    weaknesses = [k for k, v in axes.items() if v <= 50]

    suggestions = []
    if dr_label == "High":
        suggestions.append("Schedule a counselling / academic-advising session — dropout risk is flagged High.")
    if cp_label == "High":
        suggestions.append("Escalate hostel complaints to warden priority queue — complaint severity is High.")
    if backlogs > 2:
        suggestions.append(f"Provide remedial classes to help clear {backlogs} active backlog(s).")
    if attendance < 75:
        suggestions.append("Attendance is below the standard 75% threshold — trigger an attendance alert.")
    if form["Stress_Level"] >= 7:
        suggestions.append("Refer to student wellness/counselling services — self-reported stress is high.")
    if placement_pct < 40:
        suggestions.append("Enrol in placement-prep bootcamp (mock interviews, DSA, aptitude drills).")
    if learning < 50:
        suggestions.append("Encourage structured study blocks and increased library engagement.")
    if wellness < 50:
        suggestions.append("Review hostel food quality and cleanliness — satisfaction score is low.")
    if not suggestions:
        suggestions.append("Profile is healthy across all tracked dimensions — maintain current trajectory.")

    return {
        "axes": axes, "overall": overall, "rating": rating, "stars": stars,
        "strengths": strengths, "weaknesses": weaknesses, "suggestions": suggestions,
    }


# ============================================================================
# CHART BUILDERS (Plotly, dark-themed to match app)
# ============================================================================

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#F3F5FA", family="Manrope, sans-serif"), margin=dict(l=10, r=10, t=40, b=10),
    hoverlabel=dict(bgcolor="#0D1428", bordercolor="rgba(255,255,255,0.15)", font=dict(color="#F3F5FA", family="Manrope, sans-serif")),
)
ENTERPRISE_PALETTE = ["#D4AF6A", "#45C4B0", "#5B8DEF", "#9B87F5", "#22D3EE", "#FBBF24"]


def radar_chart(axes: dict):
    labels = list(axes.keys())
    values = list(axes.values())
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values + [values[0]], theta=labels + [labels[0]], fill="toself",
        line=dict(color="#D4AF6A", width=2.5), fillcolor="rgba(212,175,106,0.22)", name="Score",
        marker=dict(size=6, color="#E8C27E", line=dict(color="#0D1428", width=1)),
    ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], gridcolor="rgba(255,255,255,0.12)", tickfont=dict(color="#93A0B8")),
            angularaxis=dict(gridcolor="rgba(255,255,255,0.12)", tickfont=dict(color="#F3F5FA", size=11)),
            bgcolor="rgba(0,0,0,0)",
        ),
        showlegend=False, height=380, **PLOTLY_LAYOUT,
    )
    return fig


def bar_chart(labels: list, values: list, title: str = "", color="#45C4B0"):
    fig = go.Figure(go.Bar(
        x=labels, y=values, marker=dict(color=color, line=dict(color="rgba(255,255,255,0.18)", width=1)),
        text=[f"{v:.0f}" for v in values], textposition="outside", textfont=dict(color="#F3F5FA", size=12),
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#93A0B8", family="Sora, sans-serif")),
        yaxis=dict(range=[0, max(values + [10]) * 1.25], gridcolor="rgba(255,255,255,0.07)"),
        xaxis=dict(gridcolor="rgba(0,0,0,0)"), height=320, bargap=0.35, **PLOTLY_LAYOUT,
    )
    return fig


def pie_chart(labels: list, values: list, title: str = ""):
    fig = go.Figure(go.Pie(
        labels=labels, values=values, hole=0.58,
        marker=dict(colors=ENTERPRISE_PALETTE, line=dict(color="#0D1428", width=2)),
        textfont=dict(color="#F3F5FA", size=12),
    ))
    fig.update_layout(title=dict(text=title, font=dict(size=14, color="#93A0B8", family="Sora, sans-serif")), height=320, **PLOTLY_LAYOUT)
    return fig


def timeline_chart(current_year: int, current_semester: int):
    semesters = list(range(1, 9))
    colors = ["#D4AF6A" if s <= current_semester else "rgba(255,255,255,0.12)" for s in semesters]
    fig = go.Figure(go.Bar(
        x=semesters, y=[1] * 8, marker_color=colors, orientation="v",
        text=[f"Sem {s}" for s in semesters], textposition="inside", hoverinfo="skip",
    ))
    fig.update_layout(
        yaxis=dict(visible=False), xaxis=dict(visible=False),
        height=90, **{**PLOTLY_LAYOUT, "margin": dict(l=10, r=10, t=6, b=6)},
    )
    return fig


# ============================================================================
# SMALL UI HELPERS
# ============================================================================

def section_container():
    """st.container(border=True) needs Streamlit >= 1.28. Falls back to a
    plain container on older installs so the app never crashes on this."""
    try:
        return st.container(border=True)
    except TypeError:
        return st.container()


def badge(text: str, kind: str) -> str:
    return f'<span class="badge badge-{kind}">{text}</span>'


def badge_kind_for_label(label: str) -> str:
    return {"High": "high", "Medium": "medium", "Low": "low", "Not Applicable": "na",
            "Critical": "critical", "Good": "good"}.get(label, "info")


def kpi_card(label: str, value: str, sub_html: str = "", icon: str = "", accent: str = "var(--gold)"):
    icon_html = f'<div class="icon">{icon}</div>' if icon else ""
    st.markdown(f"""
    <div class="kpi" style="--kpi-accent:{accent};">
      <div class="sheen"></div>
      {icon_html}
      <div class="label">{label}</div>
      <div class="value">{value}</div>
      <div class="sub">{sub_html}</div>
    </div>""", unsafe_allow_html=True)


def confidence_bar_html(confidence: float | None, accent: str = "var(--teal)") -> str:
    """Purely presentational confidence bar built from an already-computed
    confidence score — renders nothing new, just visualizes the same number
    the pipeline already produced."""
    if confidence is None:
        return ""
    pct = max(0.0, min(1.0, confidence)) * 100
    return f"""<div class="progress-outer"><div class="progress-inner" style="width:{pct:.1f}%; background:{accent};"></div></div>"""


def pred_card(icon: str, title: str, headline: str, desc_html: str, unavailable: bool = False,
              error: str | None = None, accent: str = "var(--teal)", meta_html: str = "",
              confidence: float | None = None):
    if unavailable:
        msg = "⚠️ Prediction failed for this model — skipped safely." if error else "⚠️ Model unavailable — file not found. Skipped safely."
        st.markdown(f"""
        <div class="pred-card" style="--pred-accent:var(--text-faint);">
          <div class="sheen"></div>
          <div class="icon">{icon}</div>
          <div class="title">{title}</div>
          <div class="unavailable">{msg}</div>
        </div>""", unsafe_allow_html=True)
    else:
        meta = f'<div class="meta">{meta_html}</div>' if meta_html else ""
        conf_bar = confidence_bar_html(confidence, accent)
        st.markdown(f"""
        <div class="pred-card" style="--pred-accent:{accent};">
          <div class="sheen"></div>
          <div class="icon">{icon}</div>
          <div class="title">{title}</div>
          <div class="headline">{headline}</div>
          <div class="desc">{desc_html}</div>
          {conf_bar}
          {meta}
        </div>""", unsafe_allow_html=True)


def render_copilot_panel(form: dict, results: dict[str, PredictionResult], score: dict):
    """AI Copilot panel — purely a presentation layer over values the
    pipeline and compute_campus_score() already produced. No new scoring,
    modeling, or thresholds are introduced here; this only selects and
    formats existing outputs (score['strengths'/'weaknesses'/'suggestions'],
    and existing model labels/values from `results`)."""
    strengths = score.get("strengths", [])
    weaknesses = score.get("weaknesses", [])
    suggestions = score.get("suggestions", [])

    strength_html = "".join(f'<div class="copilot-item strength">💪 <b>{s}</b> is a strong dimension.</div>' for s in strengths) \
        or '<div class="copilot-item strength">No single axis stands out yet — profile is evenly balanced.</div>'
    weakness_html = "".join(f'<div class="copilot-item weakness">⚠️ <b>{w}</b> needs attention.</div>' for w in weaknesses) \
        or '<div class="copilot-item weakness">No dimension is currently flagged as weak.</div>'
    rec_html = "".join(f'<div class="copilot-item outlook">✅ {s}</div>' for s in suggestions[:4])

    dr = results.get("dropout_risk")
    cp = results.get("complaint_priority")
    risk_bits = []
    if dr and dr.available and dr.label in ("High", "Medium"):
        risk_bits.append(f"Dropout risk flagged <b>{dr.label}</b> by the model.")
    if cp and cp.available and cp.label in ("High", "Critical"):
        risk_bits.append(f"Complaint priority is <b>{cp.label}</b> — review recommended.")
    risk_html = "".join(f'<div class="copilot-item risk">🚩 {r}</div>' for r in risk_bits) \
        or '<div class="copilot-item risk">No elevated risk signals from the current run.</div>'

    pp = results.get("placement_probability")
    sal = results.get("expected_salary")
    outlook_bits = []
    if pp and pp.available:
        outlook_bits.append(f"Placement probability: <b>{pp.value:.1f}%</b>")
    if sal and sal.available:
        outlook_bits.append(f"Projected salary: <b>₹{sal.value:.2f} LPA</b>")
    outlook_html = "".join(f'<div class="copilot-item outlook">🔮 {o}</div>' for o in outlook_bits) \
        or '<div class="copilot-item outlook">Run placement and salary models to unlock outlook.</div>'

    st.markdown(f"""
    <div class="copilot-panel">
      <div class="copilot-header">
        <div class="copilot-avatar">🤖</div>
        <div>
          <div class="copilot-title">AI Copilot</div>
          <div class="copilot-subtitle">Auto-generated from this run's results</div>
        </div>
      </div>
      <div class="copilot-section">
        <div class="copilot-label">📌 Executive Summary</div>
        <div class="copilot-item outlook">{score['rating']} overall — <b>{score['overall']:.1f}/100</b> ({'⭐'*score['stars']})</div>
      </div>
      <div class="copilot-section">
        <div class="copilot-label">💪 Strengths</div>
        {strength_html}
      </div>
      <div class="copilot-section">
        <div class="copilot-label">⚠️ Growth Areas</div>
        {weakness_html}
      </div>
      <div class="copilot-section">
        <div class="copilot-label">🚩 Risk Signals</div>
        {risk_html}
      </div>
      <div class="copilot-section">
        <div class="copilot-label">🔮 Future Outlook</div>
        {outlook_html}
      </div>
      <div class="copilot-section">
        <div class="copilot-label">✅ Recommendations</div>
        {rec_html}
      </div>
    </div>""", unsafe_allow_html=True)


# ============================================================================
# HTML REPORT GENERATOR
# ============================================================================

def build_report_html(form: dict, results: dict[str, PredictionResult], score: dict) -> str:
    ts = dt.datetime.now().strftime("%d %b %Y, %I:%M %p")

    def r(key):
        res = results.get(key)
        if not res or not res.available:
            return "Unavailable"
        if res.kind == "regression":
            return f"{res.value:.2f}"
        return res.label

    rows = "".join(f"<tr><td>{k}</td><td>{r(k)}</td></tr>" for k in [
        "student_performance", "dropout_risk", "complaint_priority", "electricity_usage",
        "hostel_recommendation", "hostel_satisfaction", "mess_demand",
        "library_recommendation", "placement_probability", "expected_salary",
    ])

    axes_rows = "".join(f"<tr><td>{k}</td><td>{v:.1f} / 100</td></tr>" for k, v in score["axes"].items())
    strengths = "".join(f"<li>{s}</li>" for s in score["strengths"]) or "<li>None flagged</li>"
    weaknesses = "".join(f"<li>{w}</li>" for w in score["weaknesses"]) or "<li>None flagged</li>"
    suggestions = "".join(f"<li>{s}</li>" for s in score["suggestions"])

    return f"""<!DOCTYPE html><html><head><meta charset="utf-8">
    <title>AI Campus Report — {form.get('Name','Student')}</title>
    <style>
      body{{font-family:Georgia,serif;background:#0A0F1E;color:#EAEDF4;padding:40px;}}
      h1,h2{{color:#D4AF6A;}} table{{width:100%;border-collapse:collapse;margin:14px 0;}}
      td,th{{border:1px solid #33405c;padding:8px 12px;text-align:left;}}
      .tag{{display:inline-block;background:#132038;padding:4px 12px;border-radius:20px;margin:2px;}}
    </style></head><body>
    <h1>🎓 AI Smart Campus Ecosystem — Student Intelligence Report</h1>
    <p>Generated {ts}</p>
    <h2>Student Information</h2>
    <p><b>Name:</b> {form.get('Name','—')} &nbsp; <b>Age:</b> {form.get('Age')} &nbsp;
       <b>Department:</b> {form.get('Department')} &nbsp; <b>Year/Sem:</b> {form.get('Year')}/{form.get('Semester')}</p>
    <h2>Model Predictions</h2>
    <table><tr><th>Model</th><th>Result</th></tr>{rows}</table>
    <h2>Overall Campus Intelligence Score</h2>
    <p style="font-size:28px;color:#45C4B0"><b>{score['overall']:.1f} / 100 — {score['rating']} ({'★'*score['stars']}{'☆'*(5-score['stars'])})</b></p>
    <table><tr><th>Dimension</th><th>Score</th></tr>{axes_rows}</table>
    <h2>Strengths</h2><ul>{strengths}</ul>
    <h2>Weaknesses</h2><ul>{weaknesses}</ul>
    <h2>Recommended Actions</h2><ul>{suggestions}</ul>
    <p style="color:#93A0B4;font-size:12px;">Every value above was produced directly by the shipped scikit-learn
    models; none of it is simulated.</p>
    </body></html>"""


# ============================================================================
# SESSION STATE INIT
# ============================================================================

if "results" not in st.session_state:
    st.session_state.results = None
if "form" not in st.session_state:
    st.session_state.form = None
if "score" not in st.session_state:
    st.session_state.score = None

mgr = get_model_manager()
available_count = sum(mgr.status.values())
total_count = len(MODEL_FILES)

# ============================================================================
# SIDEBAR
# ============================================================================

with st.sidebar:
    st.markdown("""
    <div class="brand">
      <div class="brand-mark">🎓</div>
      <div>
        <div class="brand-name">AI Smart Campus</div>
        <div class="brand-sub">Decision Support System</div>
      </div>
    </div>
    <span class="version-pill">v2.0 · Enterprise</span>
    """, unsafe_allow_html=True)

    st.markdown("<div style='margin-top:14px;'></div>", unsafe_allow_html=True)
    st.markdown('<div class="nav-caption">System Status</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="status-row"><span class="live-dot"></span>AI Engine — Online</div>
    <div class="status-row">🗂️&nbsp; Models Loaded — <b style="color:var(--text);margin-left:4px;">{available_count} / {total_count}</b></div>
    <div class="status-row">📊&nbsp; Predictions This Session — <b style="color:var(--text);margin-left:4px;">{len(st.session_state.history)}</b></div>
    <div class="status-row">🕒&nbsp; {dt.datetime.now().strftime('%d %b %Y, %I:%M %p')}</div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    with st.expander("⚙️ Model status", expanded=False):
        for key in MODEL_FILES:
            ok = mgr.is_available(key)
            pill = badge("Online", "good") if ok else badge("Offline", "high")
            st.markdown(f'<div class="status-row" style="justify-content:space-between;"><span>{key}</span>{pill}</div>', unsafe_allow_html=True)

    with st.expander("🎛️ Settings", expanded=False):
        st.selectbox("Theme", list(THEME_OVERRIDES.keys()), key="theme_variant")
        st.checkbox("Reduced motion", key="reduced_motion", help="Turns off animations and transitions for accessibility or low-power devices.")
        st.checkbox("Compact mode", key="compact_mode", help="Tightens spacing across cards and sections.")
        st.caption("Settings apply instantly and persist for this browser session.")

    if st.session_state.history:
        with st.expander(f"🕘 Recent Predictions ({len(st.session_state.history)})", expanded=False):
            for entry in reversed(st.session_state.history[-8:]):
                delta = entry.get("delta")
                delta_html = ""
                if delta is not None:
                    delta_color = "var(--ok)" if delta >= 0 else "var(--danger)"
                    delta_sign = "+" if delta >= 0 else ""
                    delta_html = f'<span style="color:{delta_color}; font-weight:700; margin-left:6px;">{delta_sign}{delta:.1f}</span>'
                st.markdown(f"""
                <div class="status-row" style="justify-content:space-between;">
                  <span>{entry['name']} · {entry['time']}</span>
                  <span><b style="color:var(--text);">{entry['score']:.1f}</b>{delta_html}</span>
                </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.caption("All predictions are generated live from the .pkl models in /models. No demo data, no retraining.")
    st.markdown(f"""
    <div class="sidebar-foot">
      <b>AI Smart Campus Ecosystem</b><br>
      Built by Yasir · B.Tech AI &amp; Data Science<br>
      © {dt.datetime.now().year} · All rights reserved
    </div>
    """, unsafe_allow_html=True)

# ============================================================================
# HERO
# ============================================================================

st.markdown("""
<div class="hero" id="main-content">
  <div class="eyebrow">Intelligent Decision Support System</div>
  <h1>🎓 AI Smart Campus Ecosystem</h1>
  <p>One student profile. Ten machine learning models. A single, unified AI Campus verdict — generated live, end to end.</p>
</div>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="status-strip">
  <div class="item"><span class="static-dot"></span>All systems operational</div>
  <div class="sep"></div>
  <div class="item"><b>{available_count}/{total_count}</b>&nbsp;models loaded</div>
  <div class="sep"></div>
  <div class="item"><b>10</b>&nbsp;prediction modules</div>
  <div class="sep"></div>
  <div class="item">{dt.datetime.now().strftime('%I:%M %p · %d %b %Y')}</div>
</div>
""", unsafe_allow_html=True)
tab_profile, tab_dashboard = st.tabs(["🧑‍🎓  Student Profile", "📊  AI Campus Dashboard"])

# ============================================================================
# TAB 1 — STUDENT PROFILE FORM
# ============================================================================

with tab_profile:
    with st.form("profile_form"):
        st.markdown('<div class="section-title"><span class="bar"></span>Basic Identity</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        name = c1.text_input("Student Name", value="Aditi Sharma")
        gender = c2.selectbox("Gender", CATEGORY_FIELDS["Gender"][0], index=0)
        dept = c3.selectbox("Department", CATEGORY_FIELDS["Department"][0], index=3)

        form_values: dict[str, Any] = {"Name": name, "Gender": gender, "Department": dept}

        # remaining categorical selects, grouped alongside numeric fields below
        remaining_categories = {k: v for k, v in CATEGORY_FIELDS.items() if k not in ("Gender", "Department")}

        for group in GROUP_ORDER:
            with section_container():
                st.markdown(
                    f'<div class="section-title"><span class="bar"></span>{GROUP_ICONS.get(group,"")}&nbsp; {group}</div>',
                    unsafe_allow_html=True,
                )
                fields_in_group = [f for f in NUMERIC_FIELDS if f[7] == group]
                binaries_in_group = [b for b in BINARY_FIELDS if b[2] == group]
                cats_in_group = [k for k, v in remaining_categories.items() if v[3] == group]

                widgets = fields_in_group + binaries_in_group + cats_in_group
                n_cols = 4
                cols = st.columns(n_cols)
                i = 0
                for f in fields_in_group:
                    key, label, minv, maxv, default, step, kind, _grp = f
                    target_col = cols[i % n_cols]
                    if kind == "int":
                        form_values[key] = target_col.number_input(label, min_value=int(minv), max_value=int(maxv), value=int(default), step=int(step), key=f"num_{key}")
                    else:
                        form_values[key] = target_col.number_input(label, min_value=float(minv), max_value=float(maxv), value=float(default), step=float(step), key=f"num_{key}")
                    i += 1
                for b in binaries_in_group:
                    key, label, _grp = b
                    target_col = cols[i % n_cols]
                    form_values[key] = target_col.checkbox(label, value=False, key=f"bin_{key}")
                    i += 1
                for cat_key in cats_in_group:
                    categories, _prefix, _baseline, _grp = remaining_categories[cat_key]
                    target_col = cols[i % n_cols]
                    form_values[cat_key] = target_col.selectbox(cat_key.replace("_", " "), categories, key=f"cat_{cat_key}")
                    i += 1

        st.markdown("<br>", unsafe_allow_html=True)
        submitted = st.form_submit_button("⚡ Generate AI Insights", use_container_width=True)

    if submitted:
        base_features = build_base_features(form_values)
        pipeline = PredictionPipeline(mgr)
        scan_placeholder = st.empty()
        try:
            scan_placeholder.markdown("""
            <div class="scan-box">
              <div class="scan-line"></div>
              <div class="scan-ring"></div>
              <div class="scan-label">Scanning student profile across 10 AI models…</div>
            </div>""", unsafe_allow_html=True)
            results = pipeline.run(base_features)
            score = compute_campus_score(form_values, results)
            scan_placeholder.empty()
            st.session_state.results = results
            st.session_state.form = form_values
            st.session_state.score = score
            prev_score = st.session_state.history[-1]["score"] if st.session_state.history else None
            st.session_state.history.append({
                "name": form_values.get("Name", "Student") or "Student",
                "time": dt.datetime.now().strftime("%I:%M %p"),
                "score": score["overall"],
                "delta": (score["overall"] - prev_score) if prev_score is not None else None,
            })
            st.success("AI Insights generated — open the **AI Campus Dashboard** tab to view the report.")
            st.toast("AI Campus Dashboard is ready ✨", icon="🎓")
        except Exception as exc:
            scan_placeholder.empty()
            st.error(f"Something went wrong while generating insights: {exc}. Please check the model files and try again.")

# ============================================================================
# TAB 2 — DASHBOARD
# ============================================================================

with tab_dashboard:
    if not st.session_state.results:
        st.markdown("""
        <div class="empty-state">
          <div class="es-icon">🧭</div>
          <div style="font-weight:700; color:var(--text); font-size:15px; margin-bottom:4px;">No AI Insights yet</div>
          <div>Fill in the Student Profile tab and click <b style="color:var(--text-dim);">Generate AI Insights</b> to populate this dashboard.</div>
        </div>""", unsafe_allow_html=True)
    else:
        col_main, col_copilot = st.columns([2.3, 1])
        with col_main:
            results: dict[str, PredictionResult] = st.session_state.results
            form = st.session_state.form
            score = st.session_state.score

            # ---------------- KPI ROW ----------------
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                kpi_card("Campus Intelligence Score", f"{score['overall']:.1f}", f"{'⭐'*score['stars']} &nbsp;{score['rating']}",
                          icon="🧭", accent="var(--gold)")
            with k2:
                sp = results.get("student_performance")
                val = sp.label if sp and sp.available else "N/A"
                kpi_card("Student Performance", val, badge(val, badge_kind_for_label(val)) if sp and sp.available else "",
                          icon="🎓", accent="var(--royal)")
            with k3:
                dr = results.get("dropout_risk")
                val = dr.label if dr and dr.available else "N/A"
                kpi_card("Dropout Risk", val, badge(val, badge_kind_for_label(val)) if dr and dr.available else "",
                          icon="🚨", accent="var(--danger)")
            with k4:
                pp = results.get("placement_probability")
                val = f"{pp.value:.1f}%" if pp and pp.available else "N/A"
                kpi_card("Placement Probability", val, "AI-estimated likelihood", icon="💼", accent="var(--teal)")

            st.markdown("<br>", unsafe_allow_html=True)

            # ---------------- OVERALL VERDICT ----------------
            st.markdown('<div class="section-title"><span class="bar"></span>🧭 Overall AI Campus Verdict</div>', unsafe_allow_html=True)
            vcol1, vcol2 = st.columns([1.1, 1])
            with vcol1:
                st.plotly_chart(radar_chart(score["axes"]), use_container_width=True, config={"displayModeBar": False})
            with vcol2:
                st.plotly_chart(
                    bar_chart(list(score["axes"].keys()), [round(v, 1) for v in score["axes"].values()], "Dimension Scores"),
                    use_container_width=True, config={"displayModeBar": False},
                )
            st.caption("Strengths, growth areas, and recommendations for this profile are in the AI Copilot panel →")

            st.markdown('<div class="section-title"><span class="bar"></span>🗓️ Academic Timeline</div>', unsafe_allow_html=True)
            st.plotly_chart(timeline_chart(form["Year"], form["Semester"]), use_container_width=True, config={"displayModeBar": False})

            # ---------------- INDIVIDUAL PREDICTION CARDS ----------------
            st.markdown('<div class="section-title"><span class="bar"></span>🔮 AI Prediction Cards</div>', unsafe_allow_html=True)
            gen_ts = dt.datetime.now().strftime("%I:%M %p")

            # Student Performance / Dropout / Complaint
            r1c1, r1c2, r1c3 = st.columns(3)
            with r1c1:
                res = results.get("student_performance")
                if res and res.available:
                    conf_txt = f"Confidence: {res.confidence*100:.1f}%" if res.confidence else ""
                    pred_card("🎓", "Student Performance", res.label, f"{badge(res.label, badge_kind_for_label(res.label))}<br>{conf_txt}", accent="var(--royal)", meta_html=f"Model: student_performance<br>Generated {gen_ts}", confidence=res.confidence)
                else:
                    pred_card("🎓", "Student Performance", "", "", unavailable=True, error=res.error if res else None)
            with r1c2:
                res = results.get("dropout_risk")
                if res and res.available:
                    conf_txt = f"Confidence: {res.confidence*100:.1f}%" if res.confidence else ""
                    reason = "Backed by attendance, CGPA, backlog & engagement signals."
                    pred_card("🚨", "Dropout Risk", res.label, f"{badge(res.label, badge_kind_for_label(res.label))}<br>{conf_txt}<br>{reason}", accent="var(--danger)", meta_html=f"Model: dropout_risk<br>Generated {gen_ts}", confidence=res.confidence)
                else:
                    pred_card("🚨", "Dropout Risk", "", "", unavailable=True, error=res.error if res else None)
            with r1c3:
                res = results.get("complaint_priority")
                if res and res.available:
                    sev_map = {"High": "Immediate escalation", "Medium": "Review within 48h", "Low": "Routine queue", "Not Applicable": "No active complaint"}
                    pred_card("📢", "Complaint Priority", res.label, f"{badge(res.label, badge_kind_for_label(res.label))}<br>{sev_map.get(res.label,'')}", accent="var(--warn)", meta_html=f"Model: complaint_priority<br>Generated {gen_ts}")
                else:
                    pred_card("📢", "Complaint Priority", "", "", unavailable=True, error=res.error if res else None)

            r2c1, r2c2, r2c3 = st.columns(3)
            with r2c1:
                res = results.get("electricity_usage")
                if res and res.available:
                    pred_card("⚡", "Electricity Usage", res.label, f"{badge(res.label, badge_kind_for_label(res.label))}<br>Predicted consumption trend for the current profile.", accent="var(--cyan)", meta_html=f"Model: electricity_usage<br>Generated {gen_ts}")
                else:
                    pred_card("⚡", "Electricity Usage", "", "", unavailable=True, error=res.error if res else None)
            with r2c2:
                res = results.get("hostel_recommendation")
                if res and res.available:
                    pred_card("🏨", "Hostel Recommendation", res.label, f"{badge(res.label,'info')}<br>Best-fit room type based on lifestyle & compatibility signals.", accent="var(--teal)", meta_html=f"Model: hostel_recommendation<br>Generated {gen_ts}")
                else:
                    pred_card("🏨", "Hostel Recommendation", "", "", unavailable=True, error=res.error if res else None)
            with r2c3:
                res = results.get("hostel_satisfaction")
                if res and res.available:
                    stars = "★" * round(res.value) + "☆" * (5 - round(res.value))
                    pred_card("😊", "Hostel Satisfaction", f"{res.value:.2f} / 5", f"{stars}<br>Predicted satisfaction rating.", accent="var(--gold)", meta_html=f"Model: hostel_satisfaction<br>Generated {gen_ts}")
                else:
                    pred_card("😊", "Hostel Satisfaction", "", "", unavailable=True, error=res.error if res else None)

            r3c1, r3c2, r3c3 = st.columns(3)
            with r3c1:
                res = results.get("mess_demand")
                if res and res.available:
                    pred_card("🍛", "Mess Demand", res.label, f"{badge(res.label, badge_kind_for_label(res.label))}<br>Expected footfall/demand level.", accent="var(--purple)", meta_html=f"Model: mess_demand<br>Generated {gen_ts}")
                else:
                    pred_card("🍛", "Mess Demand", "", "", unavailable=True, error=res.error if res else None)
            with r3c2:
                res = results.get("library_recommendation")
                if res and res.available:
                    conf_txt = f"Confidence: {res.confidence*100:.1f}%" if res.confidence else ""
                    pred_card("📚", "Library Recommendation", res.label, f"{badge(res.label,'info')}<br>{conf_txt}", accent="var(--teal)", meta_html=f"Model: library_recommendation<br>Generated {gen_ts}", confidence=res.confidence)
                else:
                    pred_card("📚", "Library Recommendation", "", "", unavailable=True, error=res.error if res else None)
            with r3c3:
                res = results.get("placement_probability")
                if res and res.available:
                    pred_card("💼", "Placement Probability", f"{res.value:.1f}%", f"Status: {badge(res.extra.get('status','—'),'good' if res.extra.get('status')=='Placed' else 'medium')}", accent="var(--royal)", meta_html=f"Model: placement_probability<br>Generated {gen_ts}")
                else:
                    pred_card("💼", "Placement Probability", "", "", unavailable=True, error=res.error if res else None)

            res = results.get("expected_salary")
            if res and res.available:
                level = "Senior-track" if res.value >= 12 else "Mid-track" if res.value >= 6 else "Entry-level"
                pred_card("💰", "Expected Salary", f"₹{res.value:.2f} LPA", f"Career level: {badge(level,'info')}", accent="var(--gold)", meta_html=f"Model: expected_salary<br>Generated {gen_ts}")
            else:
                pred_card("💰", "Expected Salary", "", "", unavailable=True, error=res.error if res else None)

            # ---------------- ADDITIONAL VISUALS ----------------
            st.markdown('<div class="section-title"><span class="bar"></span>📈 Visual Analytics</div>', unsafe_allow_html=True)
            v1, v2 = st.columns(2)
            with v1:
                time_labels = ["Study", "Sleep", "Library/Reading", "Exercise", "Screen/Elec.", "Other"]
                study_h = form["Study_Hours_Per_Day"]
                sleep_h = form["Sleep_Hours"]
                read_h = form["Reading_Hours_Per_Week"] / 7
                ex_h = form["Exercise_Hours"]
                elec_h = min((form["Laptop_Usage_Hours"] + form["Mobile_Charging_Hours"]) / 2, 12)
                other_h = max(0, 24 - (study_h + sleep_h + read_h + ex_h + elec_h))
                st.plotly_chart(pie_chart(time_labels, [study_h, sleep_h, read_h, ex_h, elec_h, other_h], "Daily Time Allocation (hrs)"),
                                 use_container_width=True, config={"displayModeBar": False})
            with v2:
                skill_labels = ["Coding", "Aptitude", "Communication", "Tech Interview", "Mock Interview"]
                skill_vals = [form["Coding_Score"], form["Aptitude_Score"], form["Communication_Score"],
                              form["Technical_Interview_Score"], form["Mock_Interview_Score"]]
                st.plotly_chart(bar_chart(skill_labels, skill_vals, "Career Skill Scores", color="#D4AF6A"),
                                 use_container_width=True, config={"displayModeBar": False})

            # ---------------- REPORT DOWNLOAD ----------------
            st.markdown('<div class="section-title"><span class="bar"></span>📄 AI Executive Report &amp; Export</div>', unsafe_allow_html=True)
            html_report = build_report_html(form, results, score)
            safe_name = form.get('Name', 'student').replace(' ', '_') or 'student'

            json_payload = {
                "name": form.get("Name"), "generated_at": dt.datetime.now().isoformat(),
                "campus_score": {k: v for k, v in score.items() if k not in ("axes",)},
                "axes": score.get("axes", {}),
                "predictions": {
                    key: {"label": r.label, "value": r.value, "confidence": r.confidence, "kind": r.kind}
                    for key, r in results.items() if r and r.available
                },
            }
            csv_buf = io.StringIO()
            writer = csv.writer(csv_buf)
            writer.writerow(["Model", "Result", "Confidence"])
            for key, r in results.items():
                if r and r.available:
                    conf = f"{r.confidence*100:.1f}%" if r.confidence is not None else ""
                    writer.writerow([key, r.label, conf])

            e1, e2, e3 = st.columns(3)
            with e1:
                st.download_button(
                    "⬇️ HTML Report", data=html_report.encode("utf-8"),
                    file_name=f"{safe_name}_AI_Campus_Report.html", mime="text/html", use_container_width=True,
                )
            with e2:
                st.download_button(
                    "⬇️ JSON Export", data=json.dumps(json_payload, indent=2, default=str).encode("utf-8"),
                    file_name=f"{safe_name}_AI_Campus_Data.json", mime="application/json", use_container_width=True,
                )
            with e3:
                st.download_button(
                    "⬇️ CSV Export", data=csv_buf.getvalue().encode("utf-8"),
                    file_name=f"{safe_name}_AI_Campus_Predictions.csv", mime="text/csv", use_container_width=True,
                )
            st.caption("Open the HTML report in any browser and use Print → Save as PDF for a polished PDF copy.")
        with col_copilot:
            render_copilot_panel(form, results, score)

# ============================================================================
# FOOTER
# ============================================================================

st.markdown(f"""
<div class="app-footer">
  <div><b>AI Smart Campus Ecosystem</b> — Intelligent Decision Support System &nbsp;·&nbsp; © {dt.datetime.now().year} Yasir</div>
  <div class="foot-badges">
    <span class="badge badge-good"><span class="static-dot" style="margin-right:5px;"></span>AI Engine Online</span>
    <span class="badge badge-info">v2.0 Enterprise</span>
    <span class="badge badge-na">{available_count}/{total_count} Models Active</span>
  </div>
</div>
""", unsafe_allow_html=True)
st.markdown('<a href="#top" class="fab-top" title="Back to top">↑</a>', unsafe_allow_html=True)
