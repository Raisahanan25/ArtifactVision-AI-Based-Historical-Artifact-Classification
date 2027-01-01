from pathlib import Path
import base64
import hashlib
import json
import secrets
import difflib
from datetime import datetime
import html
import re

import joblib
import pandas as pd
import streamlit as st


# ------------------------------------------------------------
# ArtifactVision | Museum-style research interface
# Files expected next to this app.py:
#   statue.png                         (transparent cut-out, shown in the hero)
#   models/culture_classification_model.pkl
#   models/historical_period_model.pkl
#   models/geographical_classification_model.pkl
#   models/regional_classification_model.pkl
# ------------------------------------------------------------
HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent / "models"

st.set_page_config(
    page_title="ArtifactVision",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------- CONTENT ----------------------------
PERIODS = ["Ancient", "Medieval", "Early Modern", "Modern"]

# (period, region, fact). Editorial notes, separate from model output.
ARCHIVE_FACTS = [
    ("ANCIENT", "SOUTH ASIA", "The Dancing Girl of Mohenjo-daro is a bronze figurine about 10.5 cm tall, roughly 4,500 years old, cast by the lost-wax method."),
    ("ANCIENT", "NORTH AFRICA", "The Rosetta Stone, carved in 196 BCE, carries the same decree in three scripts, which allowed scholars to decipher Egyptian hieroglyphs in the 1820s."),
    ("ANCIENT", "EAST ASIA", "The Terracotta Army, buried with China's first emperor Qin Shi Huang around 210 BCE, comprises thousands of life-sized clay soldiers, and their faces vary from one figure to the next."),
    ("ANCIENT", "EUROPE", "Red-figure vase painting emerged in Athens around 520 BCE, reversing the earlier black-figure technique by leaving the figures in the colour of the clay."),
    ("MEDIEVAL", "SOUTH ASIA", "Chola bronzes of South India, made between the 9th and 13th centuries, were cast by the lost-wax process, a technique still practised today at Swamimalai."),
    ("MEDIEVAL", "EUROPE", "The Lewis chessmen, carved from walrus ivory in the 12th century, were found on the Isle of Lewis in Scotland in 1831."),
    ("MEDIEVAL", "EAST ASIA", "Paper money came into wide use in Song dynasty China around the 11th century."),
    ("EARLY MODERN", "EAST ASIA", "Japanese woodblock prints flourished in the Edo period, from 1603 to 1868, and were made by a team of artist, carver and printer."),
    ("EARLY MODERN", "EAST ASIA", "Blue-and-white porcelain from Jingdezhen was traded across Asia, the Middle East and Europe, and potters at Delft later imitated it."),
    ("EARLY MODERN", "SOUTH ASIA", "In the 1540s, Sher Shah Suri introduced a silver coin called the rupiya, the origin of the name 'rupee' still used today."),
    ("MODERN", "EUROPE", "Marcel Duchamp's Fountain, a porcelain urinal submitted to an exhibition in 1917, challenged the very definition of a work of art."),
    ("MODERN", "SOUTH ASIA", "In 1957, India adopted decimal coinage, dividing the rupee into 100 paise instead of 16 annas."),
]
SECONDS_PER_FACT = 8

MODEL_NOTES = [
    ("Culture", "TF-IDF + LinearSVC", "94.27%", "grouped test data"),
    ("Historical period", "Random Forest", "89.26%", "accuracy"),
    ("Broad geography", "Random Forest", "85.80%", "accuracy"),
    ("Detailed region", "TF-IDF + LinearSVC", "86.05%", "grouped validation"),
]

# session-state keys for the eight input fields
FIELDS = {
    "Object Name": "f_name",
    "Title": "f_title",
    "Medium": "f_medium",
    "Dimensions": "f_dims",
    "Classification": "f_class",
    "Department": "f_dept",
    "Object Date": "f_date",
    "Artist Nationality": "f_nat",
    "Culture": "f_culture",
}

PRESETS = {
    "greek": {
        "f_name": "Amphora", "f_title": "Terracotta neck-amphora", "f_medium": "Terracotta",
        "f_dims": "H. 32 cm", "f_class": "Vases", "f_dept": "Greek and Roman Art",
        "f_date": "ca. 520 B.C.", "f_nat": "",
    },
    "benin": {
        "f_name": "Plaque", "f_title": "Plaque with Portuguese Traders and Manillas", "f_medium": "Brass",
        "f_dims": "", "f_class": "Metal-Sculpture", "f_dept": "The Michael C. Rockefeller Wing",
        "f_date": "ca. 1540-70", "f_nat": "",
    },
}

# ----------------------------- CSS -----------------------------
CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@400;500;600;700&family=Cinzel+Decorative:wght@400;700&family=Cormorant+Garamond:ital,wght@0,400;0,500;0,600;1,400;1,500&family=Playfair+Display:ital,wght@0,500;1,500&family=Lato:wght@300;400;500;600;700&display=swap');

:root {
  --av-deep: #1B1C1D;
  --av-bg: #1E1F20;
  --av-graphite: #292A2B;
  --av-museum: #38393A;
  --av-stone: #B9B5AC;
  --av-ivory: #E9E5DC;
  --av-bronze: #A58A62;
  --av-weathered: #77736D;
  --av-hair: rgba(185,181,172,.22);
  --av-ease: cubic-bezier(.2,.7,.2,1);
}
html { scroll-behavior: smooth; }
.stApp {
  background: radial-gradient(ellipse at 50% 0%, #26272A 0%, var(--av-bg) 45%, var(--av-deep) 100%);
  color: var(--av-ivory);
  font-family: 'Lato', sans-serif;
  overflow-x: hidden;
}
.stApp:before {
  content: ""; position: fixed; inset: 0; pointer-events: none; z-index: 0; opacity: .06;
  background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 180 180' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.82' numOctaves='3' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)' opacity='.55'/%3E%3C/svg%3E");
}
.stApp:after {
  content: ""; position: fixed; inset: 0; pointer-events: none; z-index: 0;
  background: radial-gradient(ellipse at center, transparent 55%, rgba(0,0,0,.35) 100%);
}
header[data-testid="stHeader"], footer, #MainMenu,
div[data-testid="stToolbar"], div[data-testid="stDecoration"], div[data-testid="stStatusWidget"] { visibility: hidden; height: 0; }
.block-container { max-width: 1440px; padding: 1.1rem 4rem 3rem; position: relative; z-index: 1; }
h1,h2,h3,h4 { color: var(--av-ivory) !important; }

/* ------------- navigation ------------- */
.av-nav { display:flex; align-items:center; justify-content:space-between; padding: 8px 0 20px; border-bottom:1px solid var(--av-hair); animation: avUp .8s var(--av-ease) both; }
.av-brand { display:flex; align-items:center; gap:13px; color:var(--av-ivory); }
.av-brand-name { font-family:'Cinzel',serif; letter-spacing:.2em; font-size:15px; }
.av-brand-sub { color:var(--av-weathered); font-size:9px; letter-spacing:.24em; margin-top:4px; }
.av-links { display:flex; gap:34px; align-items:center; }
.av-links a { position:relative; color:var(--av-stone); text-decoration:none; font-size:11px; letter-spacing:.18em; text-transform:uppercase; padding:8px 0; transition:color .3s; }
.av-links a:after { content:""; position:absolute; left:0; bottom:0; height:1px; width:100%; background:var(--av-bronze); transform:scaleX(0); transform-origin:left; transition:transform .4s var(--av-ease); }
.av-links a:hover { color:var(--av-ivory); }
.av-links a:hover:after, .av-links a.on:after { transform:scaleX(1); }
.av-menu { width:42px; height:42px; background:var(--av-stone); display:grid; grid-template-columns:repeat(3,6px); gap:4px; align-content:center; justify-content:center; }
.av-menu i { width:6px; height:6px; background:#2a2b2c; display:block; transition:transform .4s var(--av-ease); }
.av-menu:hover i:nth-child(odd) { transform:translateY(-3px); }
.av-menu:hover i:nth-child(even) { transform:translateY(3px); }

/* ------------- hero ------------- */
.av-visual {
  position:relative; min-height:660px; display:flex; align-items:flex-end; justify-content:center; overflow:hidden;
  background:
    radial-gradient(ellipse at 50% 55%, rgba(165,138,98,.17), transparent 58%),
    repeating-linear-gradient(90deg, transparent 0, transparent 119px, rgba(185,181,172,.05) 119px, rgba(185,181,172,.05) 120px);
  animation: avFade 1.4s ease both;
}
.av-ring-svg { position:absolute; left:50%; top:46%; width:122%; transform:translate(-50%,-50%); animation: avSpin 95s linear infinite; z-index:1; }
.av-glow { position:absolute; left:50%; top:50%; width:62%; aspect-ratio:1; transform:translate(-50%,-50%); background:radial-gradient(circle, rgba(165,138,98,.26), transparent 66%); animation: avPulse 7s ease-in-out infinite; z-index:1; }
.av-statue { position:relative; z-index:3; height:min(640px, 78vh); width:auto; max-width:96%; object-fit:contain; filter: drop-shadow(0 28px 38px rgba(0,0,0,.55)); animation: avStatue 1.6s var(--av-ease) both; }
.av-statue-fallback { position:relative; z-index:3; width:58%; max-width:360px; margin-bottom:30px; }
.av-coin { position:absolute; z-index:4; width:22px; height:22px; border-radius:50%; border:1px solid var(--av-bronze); background:radial-gradient(circle at 35% 30%, rgba(233,229,220,.55), rgba(165,138,98,.35)); animation: avFloat 9s ease-in-out infinite; }
.av-coin:after { content:""; position:absolute; inset:4px; border:1px solid rgba(233,229,220,.5); border-radius:50%; }
.av-cross { position:absolute; z-index:2; opacity:.7; }
.av-vertical { position:absolute; left:6px; bottom:90px; z-index:5; writing-mode:vertical-rl; transform:rotate(180deg); font-size:9px; letter-spacing:.3em; color:var(--av-weathered); text-transform:uppercase; }
.av-hero-copy { padding:70px 0 20px; }
.av-kicker { color:var(--av-bronze); letter-spacing:.26em; font-size:10.5px; text-transform:uppercase; animation: avUp .9s var(--av-ease) .2s both; }
.av-hero-copy h1 { font-family:'Cinzel',serif; font-size:clamp(30px,3.4vw,50px); line-height:1.25; font-weight:400; letter-spacing:.1em; margin:20px 0 26px; text-transform:uppercase; color:var(--av-ivory) !important; }
.av-w { display:inline-block; overflow:hidden; vertical-align:top; margin-right:.3em; padding-bottom:.08em; }
.av-w span { display:inline-block; transform:translateY(112%); animation: avWord .9s var(--av-ease) forwards; }
.av-hero-copy p { color:var(--av-stone); max-width:540px; line-height:1.95; font-size:14.5px; margin:0; animation: avUp .9s var(--av-ease) .9s both; }
.av-actions { display:flex; gap:14px; margin-top:32px; flex-wrap:wrap; animation: avUp .9s var(--av-ease) 1.05s both; }
.av-btn { position:relative; display:inline-flex; align-items:center; gap:10px; padding:15px 24px; text-decoration:none; text-transform:uppercase; letter-spacing:.18em; font-size:10.5px; font-weight:600; overflow:hidden; transition:transform .35s var(--av-ease), color .35s; }
.av-btn.primary { background:var(--av-ivory); color:#222324; }
.av-btn.primary:before { content:""; position:absolute; inset:0; background:var(--av-bronze); transform:translateX(-101%); transition:transform .5s var(--av-ease); z-index:0; }
.av-btn.primary:hover:before { transform:translateX(0); }
.av-btn.primary > * { position:relative; z-index:1; }
.av-btn .arr { display:inline-block; transition:transform .35s var(--av-ease); }
.av-btn:hover .arr { transform:translateX(6px); }
.av-btn:hover { transform:translateY(-2px); }
.av-btn.ghost { color:var(--av-ivory); border:1px solid rgba(165,138,98,.55); background:transparent; }
.av-btn.ghost:hover { border-color:var(--av-ivory); background:rgba(233,229,220,.06); }
.av-list { margin-top:40px; max-width:520px; border-top:1px solid var(--av-hair); animation: avUp .9s var(--av-ease) 1.2s both; }
.av-row { display:flex; gap:18px; padding:14px 0; border-bottom:1px solid var(--av-hair); color:var(--av-stone); font-size:11px; letter-spacing:.2em; text-transform:uppercase; transition:transform .35s var(--av-ease), color .3s, border-color .3s; }
.av-row b { color:var(--av-weathered); font-weight:400; transition:color .3s; }
.av-row:hover { transform:translateX(8px); color:var(--av-ivory); border-color:var(--av-bronze); }
.av-row:hover b { color:var(--av-bronze); }

/* ------------- archive band ------------- */
.av-band { position:relative; border:1px solid var(--av-hair); border-radius:6px; padding:30px 34px; margin:10px 0 80px; display:grid; grid-template-columns:150px 1fr 90px; gap:34px; align-items:center; background:rgba(41,42,43,.55); transition:border-color .4s, transform .4s var(--av-ease); }
.av-band:hover { border-color:rgba(165,138,98,.6); transform:translateY(-2px); }
.av-band:hover .av-slide { animation-play-state: paused; }
.av-band-icon { width:130px; height:130px; animation: avSpin 120s linear infinite; }
.av-band-label { color:var(--av-bronze); font-size:10px; letter-spacing:.28em; text-transform:uppercase; margin-bottom:14px; }
.av-slides { display:grid; min-height:132px; }
.av-slide { grid-area:1/1; opacity:0; align-self:center; }
.av-slide small { display:inline-block; font-size:9.5px; letter-spacing:.22em; color:var(--av-stone); border:1px solid rgba(185,181,172,.3); padding:5px 11px; margin-bottom:14px; }
.av-slide p { font-family:'Cormorant Garamond',serif; font-style:italic; font-size:clamp(20px,2.1vw,29px); line-height:1.38; color:var(--av-ivory); margin:0; max-width:900px; }
.av-band-count { font-size:9.5px; letter-spacing:.22em; color:var(--av-weathered); text-transform:uppercase; text-align:right; line-height:1.9; }
.av-band-count b { display:block; font-family:'Cinzel',serif; font-weight:400; font-size:26px; color:var(--av-bronze); letter-spacing:.05em; }

/* ------------- sections ------------- */
.av-section { padding:20px 0 40px; scroll-margin-top:24px; }
.av-title { font-family:'Cinzel',serif; font-size:clamp(24px,3vw,38px); font-weight:400; letter-spacing:.14em; margin:10px 0 0; color:var(--av-ivory); }
.av-sub { font-family:'Cormorant Garamond',serif; font-style:italic; color:var(--av-stone); font-size:21px; margin:12px 0 0; }
.av-rule { height:1px; background:var(--av-hair); margin:22px 0 30px; }
.av-panel-title { font-family:'Cinzel',serif; color:var(--av-ivory); font-size:15px; letter-spacing:.2em; }
.av-panel-sub { color:var(--av-weathered); font-size:10px; letter-spacing:.18em; text-transform:uppercase; margin:6px 0 22px; }
.av-mini { color:var(--av-bronze); font-size:10px; letter-spacing:.24em; text-transform:uppercase; margin:2px 0 10px; }

/* keyed panels: specimen card + report */
.st-key-specimen_card, .st-key-report_panel {
  position:relative; background:rgba(41,42,43,.72); border:1px solid var(--av-hair); border-radius:6px;
  padding:30px 30px 26px !important; transition:border-color .4s, transform .4s var(--av-ease); overflow:hidden;
}
.st-key-specimen_card:hover, .st-key-report_panel:hover { border-color:rgba(165,138,98,.55); }
.st-key-specimen_card:before, .st-key-report_panel:before { content:""; position:absolute; top:-1px; left:-1px; width:16px; height:16px; border-top:1px solid var(--av-bronze); border-left:1px solid var(--av-bronze); }
.st-key-specimen_card:after, .st-key-report_panel:after { content:""; position:absolute; bottom:-1px; right:-1px; width:16px; height:16px; border-bottom:1px solid var(--av-bronze); border-right:1px solid var(--av-bronze); }
.st-key-report_panel { min-height:560px; }

/* ------------- results ------------- */
.av-scan { position:absolute; left:0; right:0; top:0; height:90px; background:linear-gradient(180deg, transparent, rgba(165,138,98,.22), transparent); border-bottom:1px solid rgba(165,138,98,.55); transform:translateY(-100px); animation: avScan 1.6s ease-in-out .1s 1 both; pointer-events:none; }
.av-grid { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
.av-card { border:1px solid var(--av-hair); border-radius:4px; padding:20px 20px 22px; background:rgba(30,31,32,.55); animation: avUp .8s var(--av-ease) both; transition:border-color .35s, transform .35s var(--av-ease); }
.av-card:hover { border-color:rgba(165,138,98,.6); transform:translateY(-2px); }
.av-card-no { color:var(--av-bronze); font-size:10px; letter-spacing:.24em; }
.av-card-label { color:var(--av-weathered); font-size:9.5px; letter-spacing:.22em; text-transform:uppercase; margin:8px 0 14px; }
.av-card-value { font-family:'Cinzel',serif; font-size:clamp(17px,1.7vw,23px); letter-spacing:.06em; line-height:1.35; color:var(--av-ivory); word-break:break-word; }
.av-tl-wrap { margin-top:26px; animation: avUp .8s var(--av-ease) 1.3s both; }
.av-tl { position:relative; display:grid; grid-template-columns:repeat(4,1fr); padding-top:6px; }
.av-tl:before { content:""; position:absolute; left:12.5%; right:12.5%; top:11px; height:1px; background:var(--av-hair); }
.av-tl-fill { position:absolute; left:12.5%; top:11px; height:1px; background:var(--av-bronze); width:0; animation: avGrow 1.3s var(--av-ease) 1.6s forwards; }
.av-tl div.n { position:relative; text-align:center; font-size:9.5px; letter-spacing:.2em; text-transform:uppercase; color:var(--av-weathered); }
.av-tl div.n i { display:block; width:11px; height:11px; border-radius:50%; border:1px solid var(--av-weathered); background:var(--av-deep); margin:0 auto 12px; position:relative; z-index:1; }
.av-tl div.n.on { color:var(--av-ivory); }
.av-tl div.n.on i { background:var(--av-bronze); border-color:var(--av-bronze); box-shadow:0 0 0 5px rgba(165,138,98,.18); animation: avPulse 3s ease-in-out infinite; }
.av-fact-line { margin-top:26px; padding-top:20px; border-top:1px solid var(--av-hair); animation: avUp .8s var(--av-ease) 1.6s both; }
.av-fact-line small { color:var(--av-bronze); font-size:9.5px; letter-spacing:.24em; text-transform:uppercase; }
.av-fact-line p { font-family:'Cormorant Garamond',serif; font-style:italic; font-size:20px; line-height:1.45; color:var(--av-ivory); margin:8px 0 0; }
.av-disclaimer { margin-top:20px; color:var(--av-weathered); font-size:11px; line-height:1.7; letter-spacing:.03em; }
.av-read { margin-top:24px; animation: avUp .8s var(--av-ease) 1.4s both; }
.av-read ul { margin:8px 0 0; padding-left:18px; color:var(--av-stone); font-size:12.5px; line-height:1.8; }
.av-read li b { color:var(--av-ivory); font-weight:600; }
.av-empty { min-height:430px; display:flex; flex-direction:column; align-items:center; justify-content:center; text-align:center; }
.av-empty-ring { width:150px; height:150px; border:1px solid rgba(165,138,98,.38); border-radius:50%; margin-bottom:28px; position:relative; animation: avSpin 70s linear infinite; }
.av-empty-ring:before { content:""; position:absolute; inset:14px; border:1px solid rgba(165,138,98,.22); border-radius:50%; }
.av-empty-ring:after { content:""; position:absolute; top:16px; left:30px; width:7px; height:7px; border-radius:50%; background:var(--av-bronze); }
.av-empty small { color:var(--av-bronze); font-size:10px; letter-spacing:.26em; text-transform:uppercase; }
.av-empty p { font-family:'Cormorant Garamond',serif; font-style:italic; color:var(--av-stone); font-size:22px; margin:12px 0 0; }

/* ------------- model notes ------------- */
.av-notes { display:grid; grid-template-columns:repeat(4,1fr); border-top:1px solid var(--av-hair); margin-top:34px; }
.av-note { padding:20px 22px 6px 0; }
.av-note + .av-note { padding-left:22px; border-left:1px solid rgba(185,181,172,.12); }
.av-note .t { color:var(--av-bronze); font-size:11px; letter-spacing:.2em; text-transform:uppercase; }
.av-note .m { color:var(--av-ivory); font-size:13px; margin-top:8px; letter-spacing:.04em; }
.av-note .a { font-family:'Cormorant Garamond',serif; font-style:italic; font-size:24px; color:var(--av-ivory); margin-top:6px; }
.av-note .a small { font-family:'Lato',sans-serif; font-style:normal; font-size:10px; letter-spacing:.14em; text-transform:uppercase; color:var(--av-weathered); margin-left:8px; }

/* ------------- archive index / research / about ------------- */
.av-index-item { padding:18px 0 20px; border-bottom:1px solid rgba(185,181,172,.15); transition:transform .35s var(--av-ease); }
.av-index-item:hover { transform:translateX(6px); }
.av-index-item small { color:var(--av-bronze); font-size:9.5px; letter-spacing:.22em; }
.av-index-item p { font-family:'Cormorant Garamond',serif; font-size:21px; line-height:1.45; color:var(--av-ivory); margin:8px 0 0; }
.av-box { background:rgba(41,42,43,.6); border:1px solid var(--av-hair); border-radius:6px; padding:28px; height:100%; transition:border-color .4s, transform .4s var(--av-ease); }
.av-box:hover { border-color:rgba(165,138,98,.55); transform:translateY(-2px); }
.av-box p { color:var(--av-stone); line-height:1.9; font-size:13.5px; margin:0; }
.av-about { max-width:860px; color:var(--av-stone); line-height:1.95; font-size:14px; }
.av-footer { border-top:1px solid var(--av-hair); padding:24px 0 6px; margin-top:50px; display:flex; justify-content:space-between; color:var(--av-weathered); font-size:10px; letter-spacing:.14em; text-transform:uppercase; gap:20px; flex-wrap:wrap; }

/* ------------- Streamlit widgets ------------- */
label[data-testid="stWidgetLabel"], label[data-testid="stWidgetLabel"] *, div[data-testid="stWidgetLabel"] * { color:var(--av-stone) !important; font-size:10px !important; letter-spacing:.2em; text-transform:uppercase; font-family:'Lato',sans-serif !important; }
div[data-testid="stTextInputRootElement"], div[data-baseweb="input"], div[data-baseweb="base-input"], div[data-baseweb="textarea"] { background:#202122 !important; background-color:#202122 !important; border-radius:3px !important; }
div[data-testid="stTextInputRootElement"], div[data-baseweb="input"] { border:1px solid rgba(185,181,172,.28) !important; transition:border-color .3s, box-shadow .3s; }
div[data-testid="stTextInputRootElement"] div[data-baseweb="base-input"], div[data-baseweb="input"] div[data-baseweb="base-input"] { border:0 !important; }
div[data-testid="stTextInputRootElement"]:hover, div[data-baseweb="input"]:hover { border-color:rgba(165,138,98,.6) !important; }
div[data-testid="stTextInputRootElement"]:focus-within, div[data-baseweb="input"]:focus-within { border-color:var(--av-bronze) !important; box-shadow:0 0 0 1px var(--av-bronze) !important; }
div[data-testid="stTextInputRootElement"] input, div[data-baseweb="input"] input { background:transparent !important; color:var(--av-ivory) !important; -webkit-text-fill-color:var(--av-ivory) !important; caret-color:var(--av-bronze); font-size:14px; }
div[data-testid="stTextInputRootElement"] input::placeholder, div[data-baseweb="input"] input::placeholder { color:rgba(185,181,172,.55) !important; -webkit-text-fill-color:rgba(185,181,172,.55) !important; }
div[data-testid="InputInstructions"] { display:none; }
div[data-testid="stForm"] { border:0 !important; padding:0 !important; background:transparent !important; }
div[data-baseweb="select"] > div { background:#202122 !important; color:var(--av-ivory) !important; border-color:rgba(185,181,172,.28) !important; }
div[data-testid="stSelectbox"] div[data-baseweb="select"] > div { background:#202122 !important; background-color:#202122 !important; border:1px solid rgba(185,181,172,.28) !important; border-radius:3px !important; min-height:42px; transition:border-color .3s; }
div[data-testid="stSelectbox"] div[data-baseweb="select"] > div:hover { border-color:rgba(165,138,98,.6) !important; }
div[data-testid="stSelectbox"] div[data-baseweb="select"] * { background-color:transparent !important; color:var(--av-ivory) !important; -webkit-text-fill-color:var(--av-ivory) !important; font-size:14px; }
div[data-testid="stSelectbox"] svg { fill:var(--av-stone) !important; }
div[data-baseweb="popover"], div[data-baseweb="popover"] > div, div[data-baseweb="menu"], div[data-baseweb="popover"] ul { background:#292A2B !important; background-color:#292A2B !important; }
div[data-baseweb="popover"] li, div[data-baseweb="popover"] li * { color:var(--av-ivory) !important; background:transparent !important; }
div[data-baseweb="popover"] li:hover, div[data-baseweb="popover"] li[aria-selected="true"] { background:#38393A !important; }
div[data-testid="stSelectbox"] > div > div { background:#202122 !important; background-color:#202122 !important; border:1px solid rgba(185,181,172,.28) !important; border-radius:3px !important; min-height:42px; transition:border-color .3s, box-shadow .3s; }
div[data-testid="stSelectbox"] > div > div:hover { border-color:rgba(165,138,98,.6) !important; }
div[data-testid="stSelectbox"] > div > div:focus-within { border-color:var(--av-bronze) !important; box-shadow:0 0 0 1px var(--av-bronze) !important; }
div[data-testid="stSelectbox"] input { background:transparent !important; color:var(--av-ivory) !important; -webkit-text-fill-color:var(--av-ivory) !important; caret-color:var(--av-bronze); font-size:14px; }
div[data-testid="stSelectbox"] button, div[data-testid="stSelectbox"] button svg { background:transparent !important; color:var(--av-stone) !important; fill:var(--av-stone) !important; }
div[data-testid="stSelectboxVirtualDropdown"] { background:#292A2B !important; background-color:#292A2B !important; border:1px solid rgba(185,181,172,.22); border-radius:4px; }
div[data-testid="stSelectboxVirtualDropdown"] [role="option"], div[data-testid="stSelectboxVirtualDropdown"] [role="option"] * { color:var(--av-ivory) !important; -webkit-text-fill-color:var(--av-ivory) !important; background:transparent !important; font-size:13.5px; }
div[data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover, div[data-testid="stSelectboxVirtualDropdown"] [role="option"][aria-selected="true"] { background:#38393A !important; }
div[data-baseweb="popover"] ul, div[data-baseweb="popover"] div[role="listbox"] { background:var(--av-graphite) !important; }
div[data-baseweb="popover"] li { color:var(--av-ivory) !important; }
div[data-baseweb="popover"] li:hover { background:var(--av-museum) !important; }

div[data-testid="stButton"], div[data-testid="stFormSubmitButton"], div[data-testid="stElementContainer"]:has(> div[data-testid="stButton"]), div[data-testid="stElementContainer"]:has(> div[data-testid="stFormSubmitButton"]) { width:100% !important; }
div[data-testid="stButton"] button, div[data-testid="stFormSubmitButton"] button { width:100% !important; }
.st-key-specimen_card div[data-testid="stElementContainer"], div[data-testid="stForm"] div[data-testid="stElementContainer"] { width:100% !important; }
div[data-testid="stFormSubmitButton"] button {
  background:linear-gradient(var(--av-bronze), var(--av-bronze)) no-repeat left center / 0% 100%, var(--av-ivory) !important;
  border:1px solid var(--av-ivory) !important; border-radius:2px !important; padding:14px 22px !important; min-height:48px;
  transition:background-size .55s var(--av-ease), transform .3s var(--av-ease), box-shadow .3s !important;
}
div[data-testid="stFormSubmitButton"] button p { color:#222324 !important; text-transform:uppercase; letter-spacing:.2em; font-size:11px !important; font-weight:700; font-family:'Lato',sans-serif; }
div[data-testid="stFormSubmitButton"] button:hover { background-size:100% 100% !important; transform:translateY(-2px); box-shadow:0 10px 26px rgba(0,0,0,.35); border-color:var(--av-bronze) !important; }
div[data-testid="stFormSubmitButton"] button:active { transform:scale(.98); }
.st-key-presets div[data-testid="stButton"] button, .st-key-clear_wrap div[data-testid="stButton"] button {
  background:transparent !important; border:1px solid rgba(165,138,98,.5) !important; border-radius:2px !important; padding:9px 10px !important; min-height:40px;
  transition:border-color .3s, background .3s, transform .3s var(--av-ease) !important;
}
.st-key-presets div[data-testid="stButton"] button p, .st-key-clear_wrap div[data-testid="stButton"] button p {
  color:var(--av-ivory) !important; text-transform:uppercase; letter-spacing:.14em; font-size:10.5px !important; white-space:nowrap; font-family:'Lato',sans-serif; font-weight:600;
}
.st-key-presets div[data-testid="stButton"] button:hover, .st-key-clear_wrap div[data-testid="stButton"] button:hover { border-color:var(--av-ivory) !important; background:rgba(233,229,220,.06) !important; transform:translateY(-2px); }
.st-key-clear_wrap { margin-top:10px; }
div[data-testid="stAlert"] { background:var(--av-graphite) !important; border:1px solid rgba(165,138,98,.5) !important; border-radius:4px; }
div[data-testid="stAlert"] * { color:var(--av-ivory) !important; }
div[data-testid="stSpinner"] * { color:var(--av-stone) !important; }
div[data-testid="stCaptionContainer"] { color:var(--av-weathered) !important; }

/* ------------- keyframes ------------- */
@keyframes avUp { from { opacity:0; transform:translateY(18px); } to { opacity:1; transform:none; } }
@keyframes avFade { from { opacity:0; } to { opacity:1; } }
@keyframes avStatue { from { opacity:0; transform:scale(1.04) translateY(14px); } to { opacity:1; transform:none; } }
@keyframes avWord { to { transform:translateY(0); } }
@keyframes avSpin { to { transform:translate(var(--tx,0), var(--ty,0)) rotate(360deg); } }
@keyframes avPulse { 0%,100% { opacity:.75; } 50% { opacity:1; } }
@keyframes avFloat { 0%,100% { transform:translateY(0) rotate(0); } 50% { transform:translateY(-22px) rotate(14deg); } }
@keyframes avScan { from { transform:translateY(-100px); } to { transform:translateY(660px); } }
@keyframes avGrow { to { width:var(--fill,0%); } }
.av-ring-svg { --tx:-50%; --ty:-50%; }

/* ------------- responsive ------------- */
@media (max-width:900px) {
  .block-container { padding:1rem 1.3rem 2.5rem; }
  .av-visual { min-height:480px; }
  .av-statue { height:430px; }
  .av-hero-copy { padding:20px 0; }
  .av-links { gap:16px; flex-wrap:wrap; justify-content:flex-end; }
  .av-menu { display:none; }
  .av-band { grid-template-columns:1fr; gap:18px; padding:24px; }
  .av-band-icon, .av-band-count { display:none; }
  .av-grid { grid-template-columns:1fr; }
  .av-notes { grid-template-columns:1fr 1fr; }
  .av-note + .av-note { border-left:0; padding-left:0; }
}
@media (max-width:560px) {
  .av-nav { flex-direction:column; align-items:flex-start; gap:14px; }
  .av-notes { grid-template-columns:1fr; }
}
@media (prefers-reduced-motion:reduce) {
  *, *:before, *:after { animation-duration:.01ms !important; animation-iteration-count:1 !important; scroll-behavior:auto !important; transition:none !important; }
  .av-slide { animation:none !important; }
  .av-slide:first-child { opacity:1; }
  .av-w span { transform:none; }
}
/* ------------- pages ------------- */
.av-hero-copy { padding:10px 0; }
.av-hero-copy h1 { font-family:'Cormorant Garamond',serif; font-weight:600; font-size:clamp(40px,4.8vw,70px); line-height:1.08; letter-spacing:.01em; text-transform:none; margin:14px 0 18px; }
.av-visual { min-height:calc(100vh - 210px); }
.av-statue { height:min(600px, calc(100vh - 230px)); }
.av-list { margin-top:20px; }
.av-row { padding:9px 0; }
.av-band { margin-bottom:18px; }
.st-key-nav { border-bottom:1px solid var(--av-hair); padding-bottom:10px; }
.st-key-nav button, .st-key-actions button, .st-key-pager button, .st-key-more button, .st-key-guest button { background:transparent !important; border:1px solid rgba(165,138,98,.45) !important; border-radius:2px !important; }
.st-key-nav button p, .st-key-actions button p, .st-key-pager button p, .st-key-more button p, .st-key-guest button p { color:var(--av-ivory) !important; font-size:12px !important; letter-spacing:.08em; }
.st-key-nav button[kind="primary"], .st-key-actions button[kind="primary"] { background:var(--av-ivory) !important; }
.st-key-nav button[kind="primary"] p, .st-key-actions button[kind="primary"] p { color:#222324 !important; }
.st-key-pager { margin-top:18px; }
.av-login { text-align:center; padding-top:8vh; }
/* ------------- sign-in ------------- */
.av-arch { height:78vh; min-height:420px; display:flex; align-items:flex-end; justify-content:center; overflow:hidden;
  border:1px solid rgba(165,138,98,.55); outline:1px solid rgba(165,138,98,.25); outline-offset:9px; border-radius:999px 999px 2px 2px;
  background:radial-gradient(circle at 50% 35%, rgba(165,138,98,.28), transparent 68%); }
.av-arch img { max-height:92%; max-width:88%; object-fit:contain; filter:drop-shadow(0 18px 28px rgba(0,0,0,.55)); }
.av-login { padding-top:0; }
.av-login h1 { font-family:'Cormorant Garamond',serif; font-weight:600; font-size:clamp(38px,4.4vw,62px); color:var(--av-ivory); margin:0; }
.av-login p { font-family:'Cormorant Garamond',serif; font-style:italic; font-size:20px; color:var(--av-ivory); opacity:.8; margin:4px 0 22px; }
.st-key-guest { margin-top:6px; }
[data-testid="stForm"] { border:1px solid rgba(165,138,98,.45); border-radius:2px; padding:22px; }
[data-testid="stForm"]:has(input[type="password"]) [data-testid="stFormSubmitButton"] button { background:var(--av-ivory); border-radius:2px; }
[data-testid="stForm"]:has(input[type="password"]) [data-testid="stFormSubmitButton"] button p { color:#222324; }

.av-gallery { display:flex; justify-content:center; }
.av-gallery img { display:block; max-width:100%; max-height:84vh; width:auto; }
.av-hero-copy h1 { font-family:'Playfair Display',serif; font-weight:500; }
.av-hero-copy h1 .av-w:nth-child(n+5) { font-style:italic; color:#C9AD7A; }
"""





def fact_rotation_css():
    """Pure-CSS rotation: every fact is visible for SECONDS_PER_FACT seconds in a loop."""
    slot = 100.0 / len(ARCHIVE_FACTS)
    fade_in = round(slot * 0.12, 3)
    hold = round(slot * 0.88, 3)
    slot = round(slot, 3)
    total = len(ARCHIVE_FACTS) * SECONDS_PER_FACT
    return (
        "@keyframes avFact{0%{opacity:0;transform:translateY(10px)}"
        + f"{fade_in}%{{opacity:1;transform:none}}{hold}%{{opacity:1;transform:none}}"
        + f"{slot}%{{opacity:0;transform:translateY(-6px)}}100%{{opacity:0}}}}"
        + f".av-slide{{animation:avFact {total}s linear infinite}}"
    )


# --------------------------- HELPERS ---------------------------
def clean_html(markup):
    """Strip indentation and blank lines so Markdown never turns HTML into a code block."""
    return "\n".join(line.strip() for line in markup.strip().splitlines() if line.strip())


def render(markup):
    st.markdown(clean_html(markup), unsafe_allow_html=True)


NOT_SURE = "Not sure"

# Region model: use the revised v2 file if present, otherwise the older one.
MODEL_FILES = {
    "culture": ["culture_classification_model.pkl"],
    "period": ["historical_period_model.pkl"],
    # Out-of-fold SVM: 84.3% end to end with predicted culture, versus 67.0% for the Random Forest.
    "geography": ["geographical_classification_model_svm_oof.pkl", "geographical_classification_model.pkl"],
    "region": ["regional_classification_model_v2.pkl", "regional_classification_model.pkl"],
}


def model_path(filename):
    for candidate in (MODEL_DIR / filename, HERE / filename, HERE.parent / filename):
        if candidate.is_file():
            return candidate
    return None


@st.cache_resource(show_spinner=False)
def load_models():
    loaded, files_used, missing = {}, {}, []
    for key, names in MODEL_FILES.items():
        path = next((p for p in (model_path(n) for n in names) if p is not None), None)
        if path is None:
            missing.append(key)
            continue
        loaded[key] = joblib.load(path)
        files_used[key] = path.name
    if missing:
        raise FileNotFoundError(

            "Could not locate model files for: " + ", ".join(missing)
            + ". Looked in: " + str(MODEL_DIR)
        )
    loaded["_files"] = files_used
    return loaded


# ------------------------------------------------------------------
# The period and geography models are Random Forests built on exact category
# values (one-hot encoding). Text the visitor types is therefore matched to the
# values the model was trained on. Nothing here changes a model.
# ------------------------------------------------------------------
def _tokens(text):
    return set(re.findall(r"[a-z0-9]+", text.casefold()))


class Vocab:
    def __init__(self, values):
        self.values = sorted({str(v) for v in values if str(v).strip() and str(v).lower() != "nan"})
        self.lower = {v.casefold(): v for v in self.values}
        self.token_sets = [(v, _tokens(v)) for v in self.values]
        self.unknown = next((v for v in self.values if v.casefold() == "unknown"), "")

    def snap(self, text):
        """Return (value_used, how) where how is blank, exact, token, fuzzy or none."""
        typed = (text or "").strip()
        if not typed or typed == NOT_SURE:
            return self.unknown, "blank"
        key = typed.casefold()
        if key in self.lower:
            return self.lower[key], "exact"
        user_tokens = _tokens(typed)
        if user_tokens:
            # a) every word of a known value appears in what was typed ("Terracotta neck-amphora" -> "Terracotta")
            inside = [(len(vt), len(v), v) for v, vt in self.token_sets if vt and vt <= user_tokens]
            if inside:
                return max(inside)[2], "token"
            # b) what was typed is a part of a known value ("Woodblock print" -> "Woodblock print; ink and color on paper")
            contains = [(len(v), v) for v, vt in self.token_sets if vt and user_tokens <= vt]
            if contains:
                return min(contains)[1], "token"
            # c) strongest word overlap
            best, best_score = None, 0.0
            for value, value_tokens in self.token_sets:
                overlap = len(user_tokens & value_tokens)
                if not overlap:
                    continue
                score = overlap / len(user_tokens | value_tokens)
                if score > best_score:
                    best, best_score = value, score
            if best is not None and best_score >= 0.5:
                return best, "token"
        close = difflib.get_close_matches(key, list(self.lower), n=1, cutoff=0.82)
        if close:
            return self.lower[close[0]], "fuzzy"
        return self.unknown, "none"


def _encoder_categories(pipeline):
    """{column: [known values]} read from the pipeline's one-hot encoder."""
    found = {}
    step = pipeline.steps[0][1]
    for _name, transformer, columns in getattr(step, "transformers_", []):
        encoder = transformer if hasattr(transformer, "categories_") else getattr(transformer, "steps", [[None, None]])[-1][1]
        if encoder is not None and hasattr(encoder, "categories_"):
            for column, cats in zip(list(columns), encoder.categories_):
                found[column] = list(cats)
    return found


@st.cache_resource(show_spinner=False)
def build_vocabs():
    models = load_models()
    return {
        "period": {c: Vocab(v) for c, v in _encoder_categories(models["period"]).items()},
        "geography": {c: Vocab(v) for c, v in _encoder_categories(models["geography"]).items()},
    }


def predict_artifact(models, artifact):
    vocabs = build_vocabs()
    notes = []   # how typed text was read by the two category-based models

    def use(model_key, column, typed):
        vocab = vocabs[model_key].get(column)
        if vocab is None:
            return typed
        value, how = vocab.snap(typed)
        if typed.strip() and typed.strip() != NOT_SURE and (how != "exact" or value != typed.strip()):
            notes.append((column, typed.strip(), value, how))
        return value

    # 1) Culture: TF-IDF + LinearSVC text pipeline (free text, as trained).
    culture_text = (
        "Object Name: " + artifact["Object Name"]
        + " Title: " + artifact["Title"]
        + " Medium: " + artifact["Medium"]
        + " Dimensions: " + artifact["Dimensions"]
        + " Classification: " + artifact["Classification"]
        + " Department: " + artifact["Department"]
        + " Object Date: " + artifact["Object Date"]
    )
    culture_given = bool(artifact.get("Culture", "").strip())
    culture = artifact["Culture"].strip() if culture_given else str(models["culture"].predict([culture_text])[0])

    # 2) Historical period: Random Forest on exact category values.
    period_input = pd.DataFrame([{
        "Object Name": use("period", "Object Name", artifact["Object Name"]),
        "Medium": use("period", "Medium", artifact["Medium"]),
        "Classification": use("period", "Classification", artifact["Classification"]),
        "Department": use("period", "Department", artifact["Department"]),
        "Culture": use("period", "Culture", culture),
        "Artist Nationality": use("period", "Artist Nationality", artifact["Artist Nationality"]),
    }])
    period = str(models["period"].predict(period_input)[0])

    # 3) Broad geography: Random Forest on Culture (predicted) + object details.
    geography_input = pd.DataFrame([{
        "Culture": use("geography", "Culture", culture),
        "Object Name": use("geography", "Object Name", artifact["Object Name"]),
        "Medium": use("geography", "Medium", artifact["Medium"]),
        "Classification": use("geography", "Classification", artifact["Classification"]),
    }])
    geography = str(models["geography"].predict(geography_input)[0])

    # 4) Detailed region: TF-IDF text built from the fields the model was trained on
    #    (Object Name, Title, Medium, Department, Period, Culture, Object Date).
    region_text = " ".join(
        part for part in [
            artifact["Object Name"], artifact["Title"], artifact["Medium"],
            artifact["Department"], period, culture, artifact["Object Date"],
        ] if part
    )
    region = str(models["region"].predict([region_text])[0])

    # keep one note per column, latest wins
    unique_notes = {}
    for column, typed, used, how in notes:
        if column in ("Culture",):
            continue
        unique_notes[column] = (column, typed, used, how)
    return {
        "Culture": culture,
        "Historical Period": period,
        "Broad Geographical Area": geography,
        "Detailed Region": region,
        "_culture_given": culture_given,
        "_notes": list(unique_notes.values()),
        "_files": models.get("_files", {}),
    }


def statue_markup():
    for candidate in (HERE / "statue.png", HERE / "assets" / "statue.png", HERE.parent / "statue.png", HERE.parent / "assets" / "statue.png"):
        if candidate.is_file():
            encoded = base64.b64encode(candidate.read_bytes()).decode("ascii")
            return f'<img class="av-statue" alt="Baroque marble sculpture" src="data:image/png;base64,{encoded}">'
    # Faceless line-art Ionic column, used only if statue.png is missing.
    return """
    <svg class="av-statue-fallback" viewBox="0 0 300 520" role="img" aria-label="Ionic column line drawing" xmlns="http://www.w3.org/2000/svg">
    <g fill="none" stroke="#B9B5AC" stroke-width="1.3" opacity=".85">
    <path d="M60 500h180M72 484h156M84 468h132"/>
    <path d="M98 468V150M122 468V150M146 468V150M170 468V150M194 468V150M202 468V150"/>
    <path d="M70 150h160M64 136h172M70 120h160"/>
    <path d="M70 120c-34 0-46 34-24 50 18 12 38-2 30-18"/>
    <path d="M230 120c34 0 46 34 24 50-18 12-38-2-30-18"/>
    <circle cx="58" cy="150" r="9"/><circle cx="242" cy="150" r="9"/>
    </g>
    <g fill="none" stroke="#A58A62" stroke-width="1" opacity=".55"><path d="M150 40v58M121 69h58"/><circle cx="150" cy="69" r="34"/></g>
    </svg>
    """


def hero_visual_html():
    rings = """
    <svg class="av-ring-svg" viewBox="0 0 600 600" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
    <g fill="none" stroke="#A58A62" stroke-width="1">
    <ellipse cx="300" cy="300" rx="286" ry="150" transform="rotate(-24 300 300)" opacity=".42"/>
    <ellipse cx="300" cy="300" rx="274" ry="118" transform="rotate(36 300 300)" opacity=".3"/>
    <ellipse cx="300" cy="300" rx="236" ry="236" opacity=".2"/>
    </g>
    <circle cx="58" cy="244" r="4" fill="#A58A62" opacity=".8"/>
    <circle cx="516" cy="150" r="3" fill="#E9E5DC" opacity=".6"/>
    </svg>
    """
    cross = (
        '<svg class="av-cross" style="left:7%;top:12%" width="46" height="46" viewBox="0 0 46 46" fill="none" stroke="#A58A62" stroke-width="1">'
        '<circle cx="23" cy="23" r="14"/><path d="M23 2v42M2 23h42M8 8l30 30M38 8L8 38" opacity=".6"/></svg>'
        '<svg class="av-cross" style="right:8%;top:30%" width="30" height="30" viewBox="0 0 30 30" fill="none" stroke="#B9B5AC" stroke-width="1">'
        '<path d="M15 1v28M1 15h28"/><circle cx="15" cy="15" r="6"/></svg>'
    )
    coins = (
        '<span class="av-coin" style="left:12%;top:26%;animation-duration:9s"></span>'
        '<span class="av-coin" style="left:78%;top:18%;width:16px;height:16px;animation-duration:11s;animation-delay:-3s"></span>'
        '<span class="av-coin" style="left:20%;top:58%;width:13px;height:13px;animation-duration:7s;animation-delay:-2s"></span>'
        '<span class="av-coin" style="left:84%;top:52%;width:19px;height:19px;animation-duration:13s;animation-delay:-5s"></span>'
        '<span class="av-coin" style="left:62%;top:8%;width:11px;height:11px;animation-duration:8s;animation-delay:-1s"></span>'
    )
    return (
        '<div class="av-visual"><div class="av-glow"></div>' + clean_html(rings) + cross + coins
        + '<div class="av-vertical">EST. MMXXV &nbsp;/&nbsp; ARCHIVE &nbsp;/&nbsp; WORLD COLLECTIONS</div>'
        + clean_html(statue_markup()) + '</div>'
    )


def headline_html(text):
    words = []
    for i, word in enumerate(text.split()):
        words.append(f'<span class="av-w"><span style="animation-delay:{0.35 + i * 0.12:.2f}s">{html.escape(word)}</span></span> ')
    return "".join(words)


def archive_band_html():
    slides = []
    for i, (period, region, fact) in enumerate(ARCHIVE_FACTS):
        slides.append(
            f'<div class="av-slide" style="animation-delay:{i * SECONDS_PER_FACT}s">'
            f'<small>{html.escape(period)} &nbsp;/&nbsp; {html.escape(region)}</small>'
            f'<p>{html.escape(fact)}</p></div>'
        )
    icon = """
    <svg class="av-band-icon" viewBox="0 0 100 100" fill="none" aria-hidden="true">
    <circle cx="50" cy="50" r="38" stroke="#A58A62" stroke-width="1.2"/>
    <circle cx="50" cy="50" r="31" stroke="#B9B5AC" stroke-width=".7"/>
    <path d="M50 23l17 17 7 10-7 10-17 17-17-17-7-10 7-10z" stroke="#A58A62" stroke-width="1"/>
    <circle cx="50" cy="50" r="5" stroke="#E9E5DC"/>
    </svg>
    """
    return (
        '<div class="av-band">' + clean_html(icon)
        + '<div><div class="av-band-label">From the archive</div><div class="av-slides">' + "".join(slides) + '</div></div>'
        + f'<div class="av-band-count"><b>{len(ARCHIVE_FACTS)}</b>archive<br>notes</div></div>'
    )


def related_fact(period, geography):
    period_key = period.strip().upper()
    matches = [f for f in ARCHIVE_FACTS if f[0] == period_key]
    if not matches:
        return None
    geo_key = geography.strip().upper()
    for fact in matches:
        if fact[1] in geo_key or geo_key in fact[1]:
            return fact
    return matches[0]


def results_html(results):
    cards = []
    order = [
        ("01", "Culture", "Culture"),
        ("02", "Historical period", "Historical Period"),
        ("03", "Broad geography", "Broad Geographical Area"),
        ("04", "Detailed region", "Detailed Region"),
    ]
    for i, (no, label, key) in enumerate(order):
        value_text = str(results[key])
        extra = ""
        if key == "Culture" and results.get("_culture_given"):
            label = "Culture · entered by you"
        if "insufficient" in value_text.lower():
            value_text = "Not available"
            extra = '<div class="av-disclaimer" style="margin-top:10px">The detailed-region model has limited coverage and found too little geographical evidence for this object.</div>'
        cards.append(
            f'<div class="av-card" style="animation-delay:{0.7 + i * 0.18:.2f}s">'
            f'<div class="av-card-no">{no}</div><div class="av-card-label">{label}</div>'
            f'<div class="av-card-value">{html.escape(value_text)}</div>{extra}</div>'
        )
    period = str(results["Historical Period"]).strip()
    lowered = [p.lower() for p in PERIODS]
    idx = lowered.index(period.lower()) if period.lower() in lowered else None
    nodes = []
    for i, name in enumerate(PERIODS):
        nodes.append(f'<div class="n{" on" if i == idx else ""}"><i></i>{html.escape(name)}</div>')
    fill = f"{(idx or 0) * 25}%"
    timeline = (
        '<div class="av-tl-wrap"><div class="av-mini">Position on the timeline</div>'
        f'<div class="av-tl"><span class="av-tl-fill" style="--fill:{fill}"></span>' + "".join(nodes) + '</div></div>'
    )
    fact = related_fact(period, str(results["Broad Geographical Area"]))
    fact_block = ""
    if fact:
        fact_block = (
            '<div class="av-fact-line"><small>Related note / ' + html.escape(fact[0]) + ' / ' + html.escape(fact[1]) + '</small>'
            '<p>' + html.escape(fact[2]) + '</p></div>'
        )
    read_block = ""
    notes = results.get("_notes") or []
    if notes:
        items = []
        for column, typed, used, how in notes:
            if how == "none" or not used:
                items.append(f"<li><b>{html.escape(column)}</b>: &ldquo;{html.escape(typed)}&rdquo; was not found among the values the models were trained on, so it was left out.</li>")
            else:
                items.append(f"<li><b>{html.escape(column)}</b>: &ldquo;{html.escape(typed)}&rdquo; was read as &ldquo;{html.escape(used)}&rdquo;.</li>")
        read_block = '<div class="av-read"><div class="av-mini">How your input was read</div><ul>' + "".join(items) + '</ul></div>'
    files = results.get("_files") or {}
    files_line = ""
    if files:
        files_line = '<div class="av-disclaimer">Models used: ' + html.escape(" · ".join(f"{k}: {v}" for k, v in files.items())) + '</div>'
    disclaimer = (
        '<div class="av-disclaimer">Culture is estimated first. It feeds the period and geography models, and the period feeds the detailed-region model. '
        'These are model predictions, not verified provenance or definitive historical attribution.</div>'
    )
    return (
        '<div class="av-scan"></div>'
        '<div class="av-panel-title">EXAMINATION REPORT</div>'
        '<div class="av-panel-sub">Model-generated classification</div>'
        '<div class="av-grid">' + "".join(cards) + '</div>' + timeline + read_block + fact_block + disclaimer + files_line
    )


EMPTY_HTML = """
<div class="av-panel-title">EXAMINATION REPORT</div>
<div class="av-panel-sub">Awaiting specimen</div>
<div class="av-empty">
<div class="av-empty-ring"></div>
<small>No analysis submitted</small>
<p>The examination report will appear here.</p>
</div>
"""


def apply_preset(name):
    for key, value in PRESETS[name].items():
        st.session_state[key] = value
    if st.session_state.get("_select_mode"):
        try:
            vocabs = build_vocabs()
            for key, column in (("f_class", "Classification"), ("f_dept", "Department")):
                value, how = vocabs["period"][column].snap(st.session_state[key])
                st.session_state[key] = value if how in ("exact", "token", "fuzzy") else NOT_SURE
        except Exception:
            st.session_state["f_class"] = st.session_state["f_dept"] = NOT_SURE
    st.session_state.pop("last_prediction", None)


def clear_fields():
    for key in FIELDS.values():
        st.session_state[key] = NOT_SURE if (st.session_state.get("_select_mode") and key in ("f_class", "f_dept")) else ""
    st.session_state.pop("last_prediction", None)


# ---------------------------- STATE ----------------------------
for _key in FIELDS.values():
    st.session_state[_key] = st.session_state.get(_key, "")

st.markdown("<style>" + CSS + fact_rotation_css() + "</style>", unsafe_allow_html=True)

# ----------------------------- SIGN-IN -----------------------------
# Accounts are saved locally in users.json, with passwords stored only as salted hashes.
USERS_FILE = Path(__file__).parent / "users.json"


def load_users():
    return json.loads(USERS_FILE.read_text(encoding="utf-8")) if USERS_FILE.exists() else {}


def hash_password(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 200_000).hex()


HISTORY_FILE = Path(__file__).parent / "history.json"


def load_history():
    return json.loads(HISTORY_FILE.read_text(encoding="utf-8")) if HISTORY_FILE.exists() else {}


def save_history(user, artifact, result):
    history = load_history()
    row = {"When": datetime.now().strftime("%d %b %Y, %H:%M"),
           "Object": artifact["Title"] or artifact["Object Name"], "Medium": artifact["Medium"]}
    row.update({k: v for k, v in result.items() if not k.startswith("_")})
    history.setdefault(user, []).insert(0, row)
    HISTORY_FILE.write_text(json.dumps(history), encoding="utf-8")


PAGES = ["Home", "Predict", "Archive", "Research", "About"]


def go(page):
    st.session_state["page"] = page


def sign_out():
    clear_fields()
    st.session_state.pop("role", None)
    st.session_state.pop("user", None)
    go("Home")


if "role" not in st.session_state:
    artwork = Path(__file__).parent / "faces.png"
    art, mid = st.columns([1.15, 1], gap="large", vertical_alignment="center")
    with art:
        if artwork.exists():
            data = base64.b64encode(artwork.read_bytes()).decode()
            st.markdown('<div class="av-gallery"><img alt="Four sculpted busts and figures" src="data:image/jpeg;base64,' + data + '"></div>', unsafe_allow_html=True)
    with mid:
        st.markdown('<div class="av-login"><h1>ArtifactVision</h1><p>Read the age, origin and story held in an artefact.</p></div>', unsafe_allow_html=True)
        users = load_users()
        in_tab, up_tab = st.tabs(["Sign in", "Create account"], default="Sign in" if users else "Create account")
        with in_tab, st.form("login"):
            name = st.text_input("Username").strip().lower()
            password = st.text_input("Password", type="password")
            if st.form_submit_button("Sign in", use_container_width=True):
                user = users.get(name)
                if not name or not password:
                    st.info("Enter your username and password.")
                elif not user:
                    st.info("No account with that username yet. Use Create account.")
                elif hash_password(password, user["salt"]) != user["hash"]:
                    st.error("Incorrect password.")
                else:
                    st.session_state.update(role=user["role"], user=name, page="Home")
                    st.rerun()
        with up_tab, st.form("signup"):
            if not users:
                st.caption("The first account created here is the Admin.")
            new_name = st.text_input("Choose a username").strip().lower()
            new_password = st.text_input("Choose a password (6+ characters)", type="password")
            if st.form_submit_button("Create account", use_container_width=True):
                if not new_name or len(new_password) < 6:
                    st.info("Enter a username and a password of at least 6 characters.")
                elif new_name in users:
                    st.info("That username is taken.")
                else:
                    salt = secrets.token_hex(16)
                    role = "Researcher" if users else "Admin"
                    users[new_name] = {"salt": salt, "hash": hash_password(new_password, salt), "role": role}
                    USERS_FILE.write_text(json.dumps(users), encoding="utf-8")
                    st.session_state.update(role=role, user=new_name, page="Home")
                    st.rerun()
        with st.container(key="guest"):
            st.button("Continue as guest", use_container_width=True, on_click=lambda: st.session_state.update(role="Guest", page="Home"))
    st.stop()

ROLE = st.session_state["role"]
GUEST = ROLE == "Guest"
PAGE = st.session_state.setdefault("page", "Home")

# ----------------------------- NAV -----------------------------
with st.container(key="nav"):
    cols = st.columns([2.2, 1, 1, 1, 1, 1, 1.3])
    cols[0].markdown('<div class="av-brand-name">ARTIFACTVISION</div>', unsafe_allow_html=True)
    for col, name in zip(cols[1:], PAGES):
        col.button(name, key="nav_" + name, type="primary" if name == PAGE else "secondary", on_click=go, args=(name,))
    cols[6].button("Sign in" if GUEST else "Sign out", key="nav_out", on_click=sign_out)

def home_page():
    hero_left, hero_right = st.columns([1.0, 1.0], gap="large")
    with hero_left:
        st.markdown(hero_visual_html(), unsafe_allow_html=True)
    with hero_right:
        render(
            '<div class="av-hero-copy">'
            '<div class="av-kicker">A digital archive of material history</div>'
            '<h1>' + headline_html("Read the story of every artefact") + '</h1>'
            '<p>Describe an object by its name, material and classification. ArtifactVision compares it with museum records to estimate its culture, historical period and geographical region.</p>'
        )
        with st.container(key="actions"):
            x, y = st.columns(2)
            x.button("Begin analysis", type="primary", on_click=go, args=("Predict",))
            y.button("View the archive", on_click=go, args=("Archive",))
        render(
            '<div class="av-list">'
            '<div class="av-row"><b>01</b>Culture</div>'
            '<div class="av-row"><b>02</b>Historical period</div>'
            '<div class="av-row"><b>03</b>Broad geography</div>'
            '<div class="av-row"><b>04</b>Detailed region</div>'
            '</div></div>'
        )


def predict_page():
    render('<div id="predict" class="av-section"></div>')
    render("""
    <div class="av-kicker" style="animation:none">Object classification</div>
    <div class="av-title">THE EXAMINATION ROOM</div>
    <div class="av-sub">Tell us what you know. We will estimate the rest.</div>
    <div class="av-rule"></div>
    """)

    input_col, output_col = st.columns([0.92, 1.08], gap="large")

    with input_col:
        if GUEST:
            st.info("Guest mode: pick a sample specimen. Sign in as a researcher to enter your own.")
        with st.container(key="specimen_card"):
            render(
                '<div class="av-panel-title">SPECIMEN CARD</div>'
                '<div class="av-panel-sub">Enter known object information</div>'
                '<div class="av-mini">Try a specimen</div>'
            )
            with st.container(key="presets"):
                p1, p2 = st.columns(2)
                p1.button("Greek vase", key="preset_greek", on_click=apply_preset, args=("greek",))
                p2.button("Plaque with Portuguese Traders and Manillas", key="preset_benin", on_click=apply_preset, args=("benin",))

            class_options = dept_options = None
            try:
                with st.spinner("Loading the trained models..."):
                    _vocabs = build_vocabs()
                class_options = [NOT_SURE] + _vocabs["period"]["Classification"].values
                dept_options = [NOT_SURE] + _vocabs["period"]["Department"].values
            except Exception:
                class_options = dept_options = None
            st.session_state["_select_mode"] = bool(class_options)
            if class_options:
                for _k, _opts in (("f_class", class_options), ("f_dept", dept_options)):
                    if st.session_state.get(_k) not in _opts:
                        st.session_state[_k] = NOT_SURE

            with st.form("artifact_form", clear_on_submit=False, border=False):
                st.text_input("Object name", key="f_name", placeholder="e.g. Amphora, Figure, Bowl", disabled=GUEST)
                st.text_input("Title · optional", key="f_title", placeholder="Museum title or short description", disabled=GUEST)
                c1, c2 = st.columns(2)
                c1.text_input("Medium / material", key="f_medium", placeholder="e.g. Bronze, terracotta", disabled=GUEST)
                c2.text_input("Dimensions · optional", key="f_dims", placeholder="e.g. H. 12 cm; W. 8 cm", disabled=GUEST)
                c3, c4 = st.columns(2)
                if class_options:
                    c3.selectbox("Classification", class_options, key="f_class", disabled=GUEST)
                    c4.selectbox("Department", dept_options, key="f_dept", disabled=GUEST,
                                 format_func=lambda v: re.sub("(?i)ancient (?=west asia)", "", v))
                else:
                    c3.text_input("Classification", key="f_class", placeholder="e.g. Sculpture, Vases", disabled=GUEST)
                    c4.text_input("Department", key="f_dept", placeholder="e.g. Asian Art", disabled=GUEST)
                st.text_input("Culture · optional", key="f_culture", placeholder="Only if you know it, e.g. Egyptian, Greek, Japan. Leave blank to let the model predict it", disabled=GUEST)
                c5, c6 = st.columns(2)
                c5.text_input("Object date · optional", key="f_date", placeholder="e.g. 5th century B.C.", disabled=GUEST)
                c6.text_input("Artist nationality · optional", key="f_nat", placeholder="Leave blank if unknown", disabled=GUEST)
                submitted = st.form_submit_button("Analyse artefact")

            with st.container(key="clear_wrap"):
                st.button("Clear specimen fields", key="clear_btn", on_click=clear_fields)

            if submitted:
                artifact = {label: ("" if st.session_state[key].strip() == NOT_SURE else st.session_state[key].strip()) for label, key in FIELDS.items()}
                if not any(artifact.values()):
                    st.warning("Enter at least one descriptive field before analysis.")
                else:
                    try:
                        with st.spinner("Examining the specimen against museum records..."):
                            loaded_models = load_models()
                            st.session_state["last_prediction"] = predict_artifact(loaded_models, artifact)
                        if not GUEST:
                            save_history(st.session_state["user"], artifact, st.session_state["last_prediction"])
                    except Exception as exc:
                        st.session_state.pop("last_prediction", None)
                        st.error("The prediction could not be completed. Check that all four trained model files are present and compatible.")
                        st.exception(exc)
                        if ROLE == "Admin":
                            st.caption(f"Technical detail: {type(exc).__name__}: {exc}")

    with output_col:
        with st.container(key="report_panel"):
            if st.session_state.get("last_prediction"):
                pred = st.session_state["last_prediction"]
                render(results_html(pred if ROLE == "Admin" else {**pred, "_files": {}}))
            else:
                render(EMPTY_HTML)

    if not GUEST:
        rows = load_history().get(st.session_state["user"], [])
        with st.expander(f"My previous analyses ({len(rows)})"):
            if rows:
                st.dataframe(pd.DataFrame(rows), hide_index=True)
            else:
                st.write("Your analyses will appear here.")

    if ROLE == "Admin":
        with st.expander("Admin: model file status"):
            for key, names in MODEL_FILES.items():
                found = next((n for n in names if model_path(n)), None)
                st.write(f"{key}: {found or 'missing (' + names[-1] + ')'}")


def archive_page():
    render(archive_band_html())
    start = st.session_state.get("note_start", 0)
    cols = st.columns(2, gap="large")
    for i, (period, region, fact) in enumerate(ARCHIVE_FACTS[start:start + 4]):
        with cols[i % 2]:
            render('<div class="av-index-item"><small>' + html.escape(period) + ' &nbsp;/&nbsp; ' + html.escape(region)
                   + '</small><p>' + html.escape(fact) + '</p></div>')
    with st.container(key="more"):
        st.button(f"More notes ({start // 4 + 1} of 3)", on_click=lambda: st.session_state.update(note_start=(start + 4) % len(ARCHIVE_FACTS)))


def research_page():
    render('<div id="research" class="av-section"></div>')
    render("""
    <div class="av-kicker" style="animation:none">Method and scope</div>
    <div class="av-title">RESEARCH &amp; METHODOLOGY</div>
    <div class="av-rule"></div>
    """)
    research_left, research_right = st.columns(2, gap="large")
    with research_left:
        render(
            '<div class="av-box"><div class="av-panel-title">THE DATA</div>'
            '<div class="av-panel-sub">Museum metadata as a research source</div>'
            '<p>ArtifactVision uses descriptive metadata fields such as object name, title, medium, dimensions, classification, department and object date. The models learn patterns from labelled museum records.</p></div>'
        )
    with research_right:
        render(
            '<div class="av-box"><div class="av-panel-title">FOUR CLASSIFICATION MODELS</div>'
            '<div class="av-panel-sub">Separate outputs in a connected sequence</div>'
            '<p>Culture is estimated first. Its predicted label is then supplied to the historical-period and broad-geography models. The predicted historical period is supplied to the detailed-region model. These outputs are estimates and should be reviewed against primary evidence.</p></div>'
        )

    notes = "".join(
        f'<div class="av-note"><div class="t">{html.escape(t)}</div><div class="m">{html.escape(m)}</div>'
        f'<div class="a">{html.escape(a)}<small>{html.escape(n)}</small></div></div>'
        for t, m, a, n in MODEL_NOTES
    )
    render('<div class="av-notes">' + notes + '</div>')


def about_page():
    render('<div id="about" class="av-section"></div>')
    render("""
    <div class="av-kicker" style="animation:none">About the project</div>
    <div class="av-title">ARTIFACTVISION</div>
    <div class="av-rule"></div>
    <p class="av-about">ArtifactVision is a machine-learning project exploring how structured museum metadata can support the study and preliminary classification of historical artefacts. It is designed as a research aid: predictions are starting points for investigation, not substitutes for curatorial expertise, provenance research or scholarly verification.</p>
    """)

    render("""
    <div class="av-footer">
    <span>ArtifactVision · a historical artefact classification project</span>
    <span>Research interface</span>
    </div>
    """)


PAGE_VIEWS = {"Home": home_page, "Predict": predict_page, "Archive": archive_page, "Research": research_page, "About": about_page}
PAGE_VIEWS[PAGE]()

# Previous / next, so the site can be read page after page
i = PAGES.index(PAGE)
with st.container(key="pager"):
    left, _, right = st.columns([1, 3, 1])
    if i > 0:
        left.button("Previous: " + PAGES[i - 1], on_click=go, args=(PAGES[i - 1],))
    if 0 < i < len(PAGES) - 1:
        right.button("Next: " + PAGES[i + 1], on_click=go, args=(PAGES[i + 1],))