"""
app.py
======
Interactive, modern Uber-style web interface for the Uber Demand Prediction ML project.

Launch with:
    streamlit run app.py
"""

from importlib import import_module
import json
import math
from pathlib import Path
import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Reuse our shared ML modules (keeps training & web UI 100% consistent)
features_mod = import_module("2_features")
predict_mod = import_module("4_predict")

FEATURE_COLUMNS = features_mod.FEATURE_COLUMNS
add_time_features = features_mod.add_time_features
estimate_historical_lags = predict_mod.estimate_historical_lags
surge_label = predict_mod.surge_label

# =====================================================================
# 1. PATHS & PAGE CONFIG
# =====================================================================
PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "data" / "uber_demand.csv"
MODEL_FILE = PROJECT_DIR / "models" / "uber_demand_model.joblib"
METRICS_FILE = PROJECT_DIR / "models" / "metrics.json"

st.set_page_config(
    page_title="Uber AI — City Demand Command",
    page_icon="U",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Display-friendly names & stylized (x, y) map positions for our 6 city zones
ZONE_META = {
    "Downtown": {"label": "Downtown", "icon": "DT", "x": 210, "y": 135, "desc": "Business & dining hub"},
    "Airport": {"label": "Airport", "icon": "AP", "x": 385, "y": 62, "desc": "24/7 flight arrivals"},
    "Tech_Park": {"label": "Tech Park", "icon": "TP", "x": 355, "y": 195, "desc": "Weekday office corridor"},
    "Nightlife_District": {"label": "Nightlife", "icon": "NL", "x": 145, "y": 212, "desc": "Bars, clubs & concerts"},
    "Suburbs": {"label": "Suburbs", "icon": "SB", "x": 72, "y": 78, "desc": "Residential commute ring"},
    "University": {"label": "University", "icon": "UN", "x": 238, "y": 55, "desc": "Campus & student life"},
}

WEATHER_OPTIONS = ["Clear", "Cloudy", "Rain", "Storm"]
WEATHER_EMOJI = {"Clear": "☀ Clear", "Cloudy": "☁ Cloudy", "Rain": "🌧 Rain", "Storm": "⛈ Storm"}

FEATURE_EXPLANATIONS = {
    "lag_168h": "Same hour exactly 1 week ago (captures weekly habits like Mon 9 AM rush)",
    "lag_1h": "Ride demand 1 hour earlier (captures active momentum & ongoing surges)",
    "weather": "Rain and storms shift walkers & cyclists into ride requests",
    "zone": "Each neighborhood has its own unique demand personality",
    "rolling_mean_24h": "Average demand over the previous 24 hours (recent baseline level)",
    "lag_24h": "Same hour yesterday (captures daily routine)",
    "hour_cos": "Cyclical time-of-day signal (keeps 11 PM next to midnight)",
    "hour_sin": "Cyclical time-of-day signal (morning vs evening phase)",
    "rolling_mean_3h": "Short-term trend over the previous 3 hours",
    "day_of_week": "Monday through Sunday behavioral differences",
    "hour": "Raw hour of day (0-23)",
    "dow_cos": "Cyclical day-of-week signal",
    "dow_sin": "Cyclical day-of-week signal",
    "is_weekend": "Saturday/Sunday flag (flips Tech Park & Nightlife demand)",
    "special_event": "Concert, match, or festival spike",
    "is_holiday": "Public holiday demand shift",
    "temperature_c": "Extreme heat or cold slightly increases rides",
    "month": "Seasonal month index",
}

PRESET_SCENARIOS = {
    "Rainy Sat Nightlife": {
        "zone": "Nightlife_District",
        "date": "2026-05-02",
        "hour": 23,
        "weather": "Rain",
        "temp": 18.0,
        "holiday": False,
        "event": True,
    },
    "Mon Tech Rush": {
        "zone": "Tech_Park",
        "date": "2026-05-04",
        "hour": 9,
        "weather": "Clear",
        "temp": 22.0,
        "holiday": False,
        "event": False,
    },
    "Airport Storm": {
        "zone": "Airport",
        "date": "2026-05-01",
        "hour": 19,
        "weather": "Storm",
        "temp": 16.5,
        "holiday": False,
        "event": False,
    },
    "Calm Sunday Suburbs": {
        "zone": "Suburbs",
        "date": "2026-05-03",
        "hour": 6,
        "weather": "Clear",
        "temp": 19.0,
        "holiday": False,
        "event": False,
    },
}


# =====================================================================
# 2. CUSTOM WEB PAGE CSS (Full-bleed dark Uber-inspired design system)
# =====================================================================
def inject_css() -> None:
    st.html(
        """
<style>
/* Hide default Streamlit chrome so it reads like a real web app */
[data-testid="stSidebar"],
[data-testid="collapsedControl"],
#MainMenu,
footer,
[data-testid="stDecoration"] {
    display: none !important;
}

header[data-testid="stHeader"] {
    background: transparent !important;
    height: 0 !important;
    min-height: 0 !important;
    overflow: hidden !important;
}

/* Global canvas & typography */
html, body, [data-testid="stAppViewContainer"] {
    background:
        radial-gradient(900px 480px at 82% -8%, rgba(0, 208, 132, 0.14), transparent 60%),
        radial-gradient(700px 420px at 10% 8%, rgba(56, 189, 248, 0.08), transparent 55%),
        #090a0f !important;
    color: #f3f4f6 !important;
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
}

.block-container {
    max-width: 1280px !important;
    padding-top: 1.25rem !important;
    padding-bottom: 3rem !important;
    padding-left: 1.5rem !important;
    padding-right: 1.5rem !important;
}

/* Brand top navigation bar */
.top-nav {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.9rem 1.35rem;
    background: rgba(17, 19, 26, 0.82);
    backdrop-filter: blur(14px);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 16px;
    margin-bottom: 1.15rem;
    flex-wrap: wrap;
    gap: 0.75rem;
}

.brand-wrap {
    display: flex;
    align-items: center;
    gap: 0.75rem;
}

.brand-logo {
    width: 38px;
    height: 38px;
    border-radius: 10px;
    background: linear-gradient(135deg, #ffffff 0%, #d1fae5 100%);
    color: #090a0f;
    font-weight: 900;
    font-size: 1.2rem;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    letter-spacing: -0.04em;
    box-shadow: 0 0 24px rgba(0, 208, 132, 0.25);
}

.brand-title {
    font-size: 1.08rem;
    font-weight: 800;
    color: #ffffff;
    letter-spacing: -0.02em;
    line-height: 1.1;
}

.brand-sub {
    font-size: 0.72rem;
    color: #9ca3af;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}

.nav-status {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.36rem 0.8rem;
    border-radius: 999px;
    background: rgba(0, 208, 132, 0.12);
    border: 1px solid rgba(0, 208, 132, 0.35);
    color: #6ee7b7;
    font-size: 0.76rem;
    font-weight: 600;
}

.pulse-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #00d084;
    box-shadow: 0 0 0 0 rgba(0, 208, 132, 0.7);
    animation: pulseRing 2s infinite;
}

@keyframes pulseRing {
    0% { box-shadow: 0 0 0 0 rgba(0, 208, 132, 0.75); }
    70% { box-shadow: 0 0 0 8px rgba(0, 208, 132, 0); }
    100% { box-shadow: 0 0 0 0 rgba(0, 208, 132, 0); }
}

@keyframes mapPulse {
    0% { opacity: 0.55; transform: scale(1); }
    70% { opacity: 0.0; transform: scale(1.75); }
    100% { opacity: 0.0; transform: scale(1.75); }
}

.hero-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #00d084;
    margin-bottom: 0.45rem;
}

.hero-headline {
    font-size: 2.35rem;
    font-weight: 800;
    line-height: 1.08;
    letter-spacing: -0.035em;
    color: #ffffff;
    margin: 0 0 0.55rem 0;
}

.hero-desc {
    color: #9ca3af;
    font-size: 0.98rem;
    line-height: 1.5;
    margin: 0 0 1rem 0;
}

/* Surface cards */
.glass-card {
    background: linear-gradient(180deg, rgba(22, 25, 34, 0.96) 0%, rgba(14, 16, 22, 0.98) 100%);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 18px;
    padding: 1.35rem 1.45rem;
    box-shadow: 0 16px 40px rgba(0, 0, 0, 0.35);
}

.hero-result-card {
    background:
        radial-gradient(420px 240px at 90% 10%, rgba(0, 208, 132, 0.16), transparent 65%),
        linear-gradient(160deg, #171a23 0%, #0e1017 100%);
    border: 1px solid rgba(255, 255, 255, 0.11);
    border-radius: 20px;
    padding: 1.4rem 1.55rem;
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.48);
    height: 100%;
}

.big-metric {
    font-size: 3.7rem;
    font-weight: 900;
    letter-spacing: -0.05em;
    line-height: 0.96;
    color: #ffffff;
    margin: 0.25rem 0;
}

.metric-unit {
    font-size: 1.05rem;
    font-weight: 500;
    color: #9ca3af;
    margin-left: 0.25rem;
}

.badge-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.32rem 0.78rem;
    border-radius: 999px;
    font-size: 0.73rem;
    font-weight: 800;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}

.badge-low { background: rgba(0, 208, 132, 0.15); color: #34d399; border: 1px solid rgba(52, 211, 153, 0.4); }
.badge-mod { background: rgba(56, 189, 248, 0.15); color: #7dd3fc; border: 1px solid rgba(125, 211, 252, 0.4); }
.badge-high { background: rgba(245, 158, 11, 0.16); color: #fcd34d; border: 1px solid rgba(251, 191, 36, 0.42); }
.badge-surge { background: rgba(244, 63, 94, 0.18); color: #fda4af; border: 1px solid rgba(251, 113, 133, 0.48); }

.mini-stats-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.7rem;
    margin-top: 1rem;
}

.mini-stat {
    background: rgba(255, 255, 255, 0.035);
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 12px;
    padding: 0.65rem 0.78rem;
}

.mini-stat-label {
    font-size: 0.69rem;
    color: #9ca3af;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

.mini-stat-value {
    font-size: 1.18rem;
    font-weight: 800;
    color: #f9fafb;
    margin-top: 0.1rem;
}

.demand-bar-track {
    width: 100%;
    height: 8px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.08);
    overflow: hidden;
    margin-top: 0.85rem;
}

.demand-bar-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.35s ease;
}

.section-heading {
    font-size: 1.25rem;
    font-weight: 750;
    letter-spacing: -0.02em;
    color: #ffffff;
    margin: 0.35rem 0 0.15rem 0;
}

.section-sub {
    font-size: 0.86rem;
    color: #9ca3af;
    margin-bottom: 0.85rem;
}

.zone-card {
    background: rgba(19, 22, 30, 0.92);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 14px;
    padding: 0.95rem 1rem;
    transition: border-color 0.2s ease, transform 0.2s ease;
    margin-bottom: 0.45rem;
}

.zone-card.active {
    border-color: rgba(0, 208, 132, 0.65);
    background: linear-gradient(160deg, rgba(0, 208, 132, 0.12), rgba(19, 22, 30, 0.96));
    box-shadow: 0 0 24px rgba(0, 208, 132, 0.12);
}

.kpi-tile {
    background: rgba(18, 21, 29, 0.95);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 16px;
    padding: 1.05rem 1.2rem;
}

.kpi-tile-label {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #9ca3af;
}

.kpi-tile-val {
    font-size: 1.9rem;
    font-weight: 850;
    color: #ffffff;
    letter-spacing: -0.03em;
    margin: 0.2rem 0 0.1rem 0;
}

.kpi-tile-sub {
    font-size: 0.78rem;
    color: #6ee7b7;
}

.pipeline-row {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 0.75rem;
    margin: 1rem 0 1.25rem 0;
}

.pipe-step {
    background: rgba(19, 22, 31, 0.95);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-top: 3px solid #00d084;
    border-radius: 14px;
    padding: 0.95rem 1rem;
}

.pipe-num {
    font-size: 0.68rem;
    font-weight: 800;
    letter-spacing: 0.08em;
    color: #00d084;
    text-transform: uppercase;
}

.pipe-title {
    font-size: 0.95rem;
    font-weight: 750;
    color: #ffffff;
    margin: 0.2rem 0 0.3rem 0;
}

.pipe-desc {
    font-size: 0.79rem;
    color: #9ca3af;
    line-height: 1.4;
}

.map-shell {
    background: #0b0e14;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 14px;
    padding: 0.55rem;
    margin-top: 0.95rem;
}

.app-footer {
    margin-top: 2.5rem;
    padding-top: 1.25rem;
    border-top: 1px solid rgba(255, 255, 255, 0.08);
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
    font-size: 0.78rem;
    color: #6b7280;
}

/* Restyle native Streamlit widgets to harmonize with dark Uber theme */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(17, 20, 28, 0.88) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 18px !important;
    padding: 1.15rem !important;
}

div.stButton > button {
    background: rgba(255, 255, 255, 0.05) !important;
    color: #e5e7eb !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.8rem !important;
    padding: 0.42rem 0.75rem !important;
    transition: all 0.18s ease !important;
}

div.stButton > button:hover {
    border-color: #00d084 !important;
    color: #ffffff !important;
    background: rgba(0, 208, 132, 0.12) !important;
}

button[kind="primary"] {
    background: #00d084 !important;
    color: #062116 !important;
    border: none !important;
    font-weight: 800 !important;
}

button[data-testid="stBaseButton-segmented_control"],
button[data-testid="stBaseButton-segmented_controlActive"],
button[data-testid="stBaseButton-pills"],
button[data-testid="stBaseButton-pillsActive"] {
    border-radius: 999px !important;
    font-weight: 650 !important;
}

div[data-testid="stMarkdownContainer"] p {
    color: #d1d5db;
}

label, .stSlider label, .stDateInput label {
    color: #d1d5db !important;
    font-weight: 600 !important;
    font-size: 0.82rem !important;
}

/* Force crisp full-width Altair dark frame */
[data-testid="stAltairChart"] {
    background: rgba(15, 18, 25, 0.65);
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 14px;
    padding: 0.55rem 0.5rem 0.25rem 0.5rem;
}
</style>
        """
    )


# =====================================================================
# 3. CACHED DATA, MODEL & FAST BATCH PREDICTOR
# =====================================================================
@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)


@st.cache_data
def load_data_and_metrics():
    df = pd.read_csv(DATA_FILE, parse_dates=["timestamp"])
    metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
    return df, metrics


@st.cache_data
def build_lag_lookup_table(df: pd.DataFrame) -> dict[tuple[str, int, int], float]:
    """Precomputes recent average demand for every (zone, day_of_week, hour) for instant UI speed."""
    tmp = df.copy()
    tmp["hour"] = tmp["timestamp"].dt.hour
    tmp["dow"] = tmp["timestamp"].dt.dayofweek
    lookup = {}
    for (zone, dow, hour), grp in tmp.groupby(["zone", "dow", "hour"]):
        lookup[(str(zone), int(dow), int(hour))] = float(grp["demand"].tail(4).mean())
    return lookup


def get_fast_lags(
    lag_lookup: dict[tuple[str, int, int], float],
    zone: str,
    target_ts: pd.Timestamp,
    zone_avg: float,
) -> dict[str, float]:
    def val_at(hours_back: int) -> float:
        ts_b = target_ts - pd.Timedelta(hours=hours_back)
        return round(lag_lookup.get((zone, ts_b.dayofweek, ts_b.hour), zone_avg), 2)

    recent_3 = [val_at(h) for h in (1, 2, 3)]
    recent_24 = [val_at(h) for h in range(1, 25)]
    return {
        "lag_1h": val_at(1),
        "lag_24h": val_at(24),
        "lag_168h": val_at(168),
        "rolling_mean_3h": round(sum(recent_3) / 3.0, 2),
        "rolling_mean_24h": round(sum(recent_24) / 24.0, 2),
    }


def predict_batch(
    model,
    lag_lookup: dict,
    zone_avgs: dict[str, float],
    scenarios: list[dict],
) -> np.ndarray:
    """Runs many scenarios through the ML model in ONE fast vectorized call."""
    rows = []
    for s in scenarios:
        ts = pd.to_datetime(s["timestamp"])
        lags = get_fast_lags(lag_lookup, s["zone"], ts, zone_avgs[s["zone"]])
        rows.append({
            "timestamp": ts,
            "zone": s["zone"],
            "weather": s["weather"],
            "temperature_c": float(s["temperature_c"]),
            "is_holiday": int(s["is_holiday"]),
            "special_event": int(s["special_event"]),
            **lags,
        })
    batch_df = add_time_features(pd.DataFrame(rows))
    preds = np.clip(model.predict(batch_df[FEATURE_COLUMNS]), 0.0, None)
    return preds


def surge_style(level: str) -> tuple[str, str, str]:
    """Returns (badge_css_class, hex_color, short_wait_time) for a surge tier."""
    if level == "LOW":
        return "badge-low", "#00d084", "2–4 min"
    if level == "MODERATE":
        return "badge-mod", "#38bdf8", "4–6 min"
    if level == "HIGH":
        return "badge-high", "#f59e0b", "6–10 min"
    return "badge-surge", "#f43f5e", "10–15 min"


def style_dark_chart(chart: alt.Chart) -> alt.Chart:
    """Applies a clean dark transparent theme across every Altair chart."""
    return (
        chart.configure(background="transparent")
        .configure_view(strokeOpacity=0)
        .configure_axis(
            labelColor="#9ca3af",
            titleColor="#d1d5db",
            gridColor="#1f2430",
            domainColor="#2a303c",
            tickColor="#2a303c",
            labelFontSize=11,
            titleFontSize=12,
        )
        .configure_legend(
            labelColor="#d1d5db",
            titleColor="#9ca3af",
            orient="top",
            symbolType="circle",
        )
    )


def render_city_map_svg(zone_predictions: dict[str, float], zone_avgs: dict[str, float], selected_zone: str) -> str:
    """Builds a sleek dark SVG city map with live glowing radar markers for all 6 zones."""
    roads = [
        (72, 78, 210, 135),
        (210, 135, 355, 195),
        (210, 135, 238, 55),
        (238, 55, 385, 62),
        (210, 135, 145, 212),
        (72, 78, 145, 212),
        (145, 212, 355, 195),
        (385, 62, 355, 195),
        (72, 78, 238, 55),
    ]
    road_svg = "".join(
        f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#1f2937" stroke-width="2" stroke-dasharray="4 4"/>'
        for x1, y1, x2, y2 in roads
    )

    nodes_svg = []
    for z, meta in ZONE_META.items():
        pred = zone_predictions[z]
        avg = zone_avgs[z]
        level, _ = surge_label(pred, avg)
        _, color, _ = surge_style(level)
        x, y = meta["x"], meta["y"]
        radius = max(10, min(26, 8 + pred * 0.19))
        is_sel = z == selected_zone
        ring = (
            f'<circle cx="{x}" cy="{y}" r="{radius + 7:.1f}" fill="none" stroke="{color}" stroke-width="2" opacity="0.9">'
            f'<animate attributeName="r" values="{radius + 2:.1f};{radius + 17:.1f}" dur="2.0s" repeatCount="indefinite"/>'
            f'<animate attributeName="opacity" values="0.85;0" dur="2.0s" repeatCount="indefinite"/>'
            f'</circle>'
            if is_sel or level == "SURGE ALERT"
            else ""
        )
        stroke_col = "#ffffff" if is_sel else color
        stroke_w = "2.5" if is_sel else "1.4"
        nodes_svg.append(
            f'<g>'
            f'{ring}'
            f'<circle cx="{x}" cy="{y}" r="{radius:.1f}" fill="{color}" fill-opacity="{"0.34" if is_sel else "0.20"}" stroke="{stroke_col}" stroke-width="{stroke_w}"/>'
            f'<circle cx="{x}" cy="{y}" r="4.5" fill="{color}"/>'
            f'<rect x="{x - 36}" y="{y + radius + 4:.1f}" width="72" height="18" rx="6" fill="#0f131c" fill-opacity="0.92" stroke="{"rgba(255,255,255,0.28)" if is_sel else "rgba(255,255,255,0.08)"}"/>'
            f'<text x="{x}" y="{y + radius + 16:.1f}" text-anchor="middle" fill="#f9fafb" font-size="9.5" font-weight="700" font-family="Inter,sans-serif">{meta["label"]} · {round(pred)}</text>'
            f'</g>'
        )

    return f"""
<div class="map-shell">
  <div style="display:flex;justify-content:space-between;align-items:center;padding:0.15rem 0.4rem 0.35rem 0.4rem;">
    <span style="font-size:0.72rem;font-weight:700;letter-spacing:0.06em;text-transform:uppercase;color:#9ca3af;">Live City Demand Radar (All 6 Zones)</span>
    <span style="font-size:0.68rem;color:#6b7280;">Marker size = predicted rides/hr</span>
  </div>
  <svg viewBox="0 0 460 270" width="100%" style="display:block;border-radius:10px;background:radial-gradient(circle at 46% 50%, #131926 0%, #090c12 100%);">
    <defs>
      <pattern id="grid" width="28" height="28" patternUnits="userSpaceOnUse">
        <path d="M 28 0 L 0 0 0 28" fill="none" stroke="rgba(255,255,255,0.035)" stroke-width="1"/>
      </pattern>
    </defs>
    <rect width="460" height="270" fill="url(#grid)"/>
    {road_svg}
    {"".join(nodes_svg)}
  </svg>
</div>
"""


def render_cyclical_clock_svg(hour: int) -> str:
    """Visualizes how cyclical sin/cos encoding keeps Hour 23 right next to Hour 0."""
    cx, cy, r = 135, 130, 88
    dots = []
    for h in range(24):
        angle = 2 * math.pi * h / 24.0 - math.pi / 2
        px = cx + r * math.cos(angle)
        py = cy + r * math.sin(angle)
        is_sel = h == hour
        if is_sel:
            dots.append(f'<line x1="{cx}" y1="{cy}" x2="{px:.1f}" y2="{py:.1f}" stroke="#00d084" stroke-width="2.5"/>')
            dots.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="9" fill="#00d084"/>')
        elif h in (0, 6, 12, 18):
            dots.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.5" fill="#6b7280"/>')
        else:
            dots.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2" fill="#374151"/>')
        if h in (0, 6, 12, 18, 23):
            lx = cx + (r + 22) * math.cos(angle)
            ly = cy + (r + 22) * math.sin(angle) + 3.5
            fill = "#00d084" if is_sel else "#d1d5db"
            dots.append(f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="middle" fill="{fill}" font-size="11" font-weight="700" font-family="Inter,sans-serif">{h:02d}h</text>')

    h_sin = math.sin(2 * math.pi * hour / 24.0)
    h_cos = math.cos(2 * math.pi * hour / 24.0)
    return f"""
<div style="display:flex;align-items:center;gap:1.25rem;flex-wrap:wrap;background:rgba(15,18,25,0.85);border:1px solid rgba(255,255,255,0.08);border-radius:14px;padding:1rem;">
  <svg viewBox="0 0 270 260" width="215" style="flex-shrink:0;">
    <circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="#1f2937" stroke-width="2"/>
    <line x1="{cx - r - 8}" y1="{cy}" x2="{cx + r + 8}" y2="{cy}" stroke="rgba(255,255,255,0.06)" stroke-dasharray="3 3"/>
    <line x1="{cx}" y1="{cy - r - 8}" x2="{cx}" y2="{cy + r + 8}" stroke="rgba(255,255,255,0.06)" stroke-dasharray="3 3"/>
    {"".join(dots)}
    <circle cx="{cx}" cy="{cy}" r="3.5" fill="#ffffff"/>
  </svg>
  <div style="flex:1;min-width:180px;">
    <div style="font-size:0.72rem;font-weight:700;letter-spacing:0.06em;color:#00d084;text-transform:uppercase;">Live Encoding for {hour:02d}:00</div>
    <div style="font-size:1.35rem;font-weight:800;color:#fff;margin:0.25rem 0 0.45rem 0;">
      sin = <span style="color:#38bdf8;">{h_sin:+.3f}</span> &nbsp;|&nbsp; cos = <span style="color:#34d399;">{h_cos:+.3f}</span>
    </div>
    <div style="font-size:0.84rem;color:#9ca3af;line-height:1.5;">
      Notice how <b style="color:#f3f4f6;">23h</b> and <b style="color:#f3f4f6;">00h</b> sit right next to each other on the circle!
      If we fed raw numbers <code>23</code> and <code>0</code>, a linear model would think midnight is 23 hours away from 11 PM.
    </div>
  </div>
</div>
"""


# =====================================================================
# 4. SESSION STATE & CALLBACKS (Instant Interactive Presets)
# =====================================================================
def init_state(default_zone: str = "Downtown") -> None:
    defaults = {
        "zone_select": default_zone,
        "date_select": pd.to_datetime("2026-05-01").date(),
        "hour_slider": 18,
        "weather_select": "Clear",
        "temp_slider": 22.0,
        "holiday_toggle": False,
        "event_toggle": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def apply_preset(preset_name: str) -> None:
    cfg = PRESET_SCENARIOS[preset_name]
    st.session_state["zone_select"] = cfg["zone"]
    st.session_state["date_select"] = pd.to_datetime(cfg["date"]).date()
    st.session_state["hour_slider"] = cfg["hour"]
    st.session_state["weather_select"] = cfg["weather"]
    st.session_state["temp_slider"] = cfg["temp"]
    st.session_state["holiday_toggle"] = cfg["holiday"]
    st.session_state["event_toggle"] = cfg["event"]


def select_zone_callback(zone_name: str) -> None:
    st.session_state["zone_select"] = zone_name


# =====================================================================
# 5. MAIN APP RENDER
# =====================================================================
inject_css()
model = load_model()
hist_df, metrics = load_data_and_metrics()
lag_lookup = build_lag_lookup_table(hist_df)
zones = sorted(hist_df["zone"].unique().tolist())
zone_avgs = {z: float(hist_df[hist_df["zone"] == z]["demand"].mean()) for z in zones}
best_row = min(metrics["model_comparison"], key=lambda r: r["mae"])
baseline_row = next(r for r in metrics["model_comparison"] if "Baseline" in r["model"])
error_reduction_pct = (1.0 - best_row["mae"] / baseline_row["mae"]) * 100.0

init_state("Downtown")

# ---- TOP NAVIGATION BAR ----
st.html(
    f"""
<div class="top-nav">
  <div class="brand-wrap">
    <div class="brand-logo">U</div>
    <div>
      <div class="brand-title">Uber AI &nbsp;·&nbsp; Demand Command</div>
      <div class="brand-sub">Spatio-Temporal ML Forecast Engine</div>
    </div>
  </div>
  <div style="display:flex;align-items:center;gap:0.65rem;flex-wrap:wrap;">
    <span style="font-size:0.78rem;color:#9ca3af;">Model: <b style="color:#f3f4f6;">{metrics['best_model']}</b></span>
    <span style="font-size:0.78rem;color:#9ca3af;">R²: <b style="color:#34d399;">{best_row['r2']*100:.1f}%</b></span>
    <span class="nav-status"><span class="pulse-dot"></span> LIVE INFERENCE READY</span>
  </div>
</div>
    """
)

# Page switcher styled as clean web-app nav pills
active_page = st.segmented_control(
    "Navigation",
    options=["Live Forecast", "City Heatmap & Patterns", "AI Analytics", "How It Works"],
    default="Live Forecast",
    label_visibility="collapsed",
)
if active_page is None:
    active_page = "Live Forecast"

st.html('<div style="height:0.55rem;"></div>')

# Read current state for pages that need it
cur_zone = st.session_state["zone_select"]
cur_date = st.session_state["date_select"]
cur_hour = st.session_state["hour_slider"]
cur_weather = st.session_state["weather_select"]
cur_temp = st.session_state["temp_slider"]
cur_holiday = int(st.session_state["holiday_toggle"])
cur_event = int(st.session_state["event_toggle"])


# =====================================================================
# PAGE 1: LIVE FORECAST (Hero Split + City Radar + 24h Curve)
# =====================================================================
if active_page == "Live Forecast":
    st.html(
        f"""
<div style="margin-bottom:0.85rem;">
  <div class="hero-eyebrow">● Real-Time What-If Simulator</div>
  <h1 class="hero-headline">Predict ride demand before the surge hits.</h1>
  <p class="hero-desc">
    Adjust location, time, weather, and city events — our trained <b>{metrics['best_model']}</b> model forecasts hourly requests across all 6 neighborhoods instantaneously.
  </p>
</div>
        """
    )

    # Quick scenario preset buttons
    p_cols = st.columns([1.3, 1.3, 1.15, 1.45, 2.2])
    for idx, (label, _) in enumerate(PRESET_SCENARIOS.items()):
        p_cols[idx].button(
            label,
            key=f"preset_{idx}",
            on_click=apply_preset,
            args=(label,),
            width="stretch",
        )
    p_cols[4].html(
        '<div style="font-size:0.74rem;color:#6b7280;text-align:right;padding-top:0.55rem;">Click any preset to simulate a real city scenario →</div>'
    )

    st.html('<div style="height:0.35rem;"></div>')

    left_col, right_col = st.columns([1.0, 1.25], gap="large")

    # ---- LEFT: INTERACTIVE SIMULATOR CONTROLS ----
    with left_col:
        with st.container(border=True):
            st.html('<div style="font-size:0.82rem;font-weight:800;letter-spacing:0.06em;text-transform:uppercase;color:#9ca3af;margin-bottom:0.4rem;">Configure Trip Scenario</div>')

            st.pills(
                "City Zone",
                options=zones,
                format_func=lambda z: ZONE_META[z]["label"],
                key="zone_select",
                selection_mode="single",
            )

            c_date, c_hour = st.columns([1, 1.35])
            with c_date:
                st.date_input("Date", key="date_select")
            with c_hour:
                st.slider("Hour of Day (0–23h)", 0, 23, key="hour_slider")

            st.pills(
                "Weather Condition",
                options=WEATHER_OPTIONS,
                format_func=lambda w: WEATHER_EMOJI[w],
                key="weather_select",
                selection_mode="single",
            )

            st.slider("Temperature (°C)", 5.0, 40.0, step=0.5, key="temp_slider")

            t1, t2 = st.columns(2)
            with t1:
                st.toggle("Public Holiday", key="holiday_toggle")
            with t2:
                st.toggle("Concert / Sports Event", key="event_toggle")

            # Fallback protection if user clicks active pill to deselect
            zone = st.session_state["zone_select"] or "Downtown"
            weather = st.session_state["weather_select"] or "Clear"
            date_val = st.session_state["date_select"]
            hour_val = st.session_state["hour_slider"]
            temp_c = st.session_state["temp_slider"]
            is_holiday = int(st.session_state["holiday_toggle"])
            special_event = int(st.session_state["event_toggle"])

            ts_str = f"{date_val} {hour_val:02d}:00"
            target_ts = pd.to_datetime(ts_str)
            lags_preview = get_fast_lags(lag_lookup, zone, target_ts, zone_avgs[zone])

            st.html(
                f"""
<div style="margin-top:0.75rem;padding-top:0.75rem;border-top:1px solid rgba(255,255,255,0.08);display:flex;justify-content:space-between;flex-wrap:wrap;gap:0.4rem;font-size:0.74rem;color:#9ca3af;">
  <span>lag_1h: <b style="color:#e5e7eb;">{lags_preview['lag_1h']:.0f}</b></span>
  <span>lag_24h: <b style="color:#e5e7eb;">{lags_preview['lag_24h']:.0f}</b></span>
  <span>lag_168h: <b style="color:#00d084;">{lags_preview['lag_168h']:.0f}</b></span>
  <span>roll_24h: <b style="color:#e5e7eb;">{lags_preview['rolling_mean_24h']:.0f}</b></span>
</div>
                """
            )

    # ---- Compute ALL predictions fast in one single vectorized batch ----
    all_zone_scenarios = [
        {
            "zone": z,
            "timestamp": ts_str,
            "weather": weather,
            "temperature_c": temp_c,
            "is_holiday": is_holiday,
            "special_event": special_event if z == zone else 0,
        }
        for z in zones
    ]
    all_zone_preds_arr = predict_batch(model, lag_lookup, zone_avgs, all_zone_scenarios)
    zone_predictions = {z: float(p) for z, p in zip(zones, all_zone_preds_arr)}

    pred_val = zone_predictions[zone]
    zone_avg = zone_avgs[zone]
    ratio = pred_val / max(zone_avg, 1.0)
    delta_pct = (ratio - 1.0) * 100.0
    level, surge_text = surge_label(pred_val, zone_avg)
    badge_cls, accent_hex, est_wait = surge_style(level)
    est_drivers = max(2, int(math.ceil(pred_val / 3.5)))
    fill_pct = min(100, int(round((pred_val / 130.0) * 100)))

    # ---- RIGHT: LIVE PREDICTION HERO CARD + SVG CITY RADAR ----
    with right_col:
        delta_color = "#34d399" if delta_pct <= 15 else ("#fcd34d" if delta_pct <= 60 else "#fda4af")
        event_tag = " · 🎉 Event Active" if special_event else ""
        holiday_tag = " · Holiday" if is_holiday else ""
        st.html(
            f"""
<div class="hero-result-card">
  <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:0.75rem;flex-wrap:wrap;">
    <div>
      <div style="font-size:0.76rem;color:#9ca3af;font-weight:600;">
        {ZONE_META[zone]['label']} · {target_ts.strftime('%a, %b %d · %H:00')} · {weather} ({temp_c:.1f}°C){holiday_tag}{event_tag}
      </div>
      <div class="big-metric">{round(pred_val)}<span class="metric-unit">rides / hr</span></div>
    </div>
    <div style="text-align:right;">
      <span class="badge-pill {badge_cls}">● {level}</span>
      <div style="font-size:0.76rem;color:#9ca3af;margin-top:0.35rem;">{surge_text}</div>
    </div>
  </div>

  <div class="demand-bar-track">
    <div class="demand-bar-fill" style="width:{fill_pct}%;background:linear-gradient(90deg, #00d084 0%, {accent_hex} 100%);"></div>
  </div>

  <div class="mini-stats-grid">
    <div class="mini-stat">
      <div class="mini-stat-label">vs. Zone Avg ({zone_avg:.0f})</div>
      <div class="mini-stat-value" style="color:{delta_color};">{delta_pct:+.0f}%</div>
    </div>
    <div class="mini-stat">
      <div class="mini-stat-label">Drivers Needed</div>
      <div class="mini-stat-value">{est_drivers} <span style="font-size:0.76rem;color:#9ca3af;font-weight:500;">cars</span></div>
    </div>
    <div class="mini-stat">
      <div class="mini-stat-label">Est. Rider Wait</div>
      <div class="mini-stat-value">{est_wait}</div>
    </div>
  </div>

  {render_city_map_svg(zone_predictions, zone_avgs, zone)}
</div>
            """
        )

    # ---- ALL 6 ZONES LIVE SWITCHER STRIP ----
    st.html(
        '<div class="section-heading" style="margin-top:1.35rem;">All City Zones Right Now</div>'
        '<div class="section-sub">Click <b>Inspect</b> on any neighborhood to update the simulator and forecast curve.</div>'
    )
    z_cols = st.columns(6)
    for idx, z in enumerate(zones):
        p = zone_predictions[z]
        lvl, _ = surge_label(p, zone_avgs[z])
        _, col_hex, _ = surge_style(lvl)
        active_cls = "active" if z == zone else ""
        with z_cols[idx]:
            st.html(
                f"""
<div class="zone-card {active_cls}">
  <div style="display:flex;justify-content:space-between;align-items:center;">
    <span style="font-size:0.78rem;font-weight:750;color:#e5e7eb;">{ZONE_META[z]['label']}</span>
    <span style="width:8px;height:8px;border-radius:50%;background:{col_hex};"></span>
  </div>
  <div style="font-size:1.55rem;font-weight:850;color:#fff;margin:0.15rem 0 0.05rem 0;">{round(p)}<span style="font-size:0.72rem;color:#9ca3af;font-weight:500;">/hr</span></div>
  <div style="font-size:0.68rem;color:{col_hex};font-weight:700;letter-spacing:0.04em;">{lvl}</div>
</div>
                """
            )
            st.button(
                "Selected" if z == zone else "Inspect",
                key=f"pick_zone_{z}",
                on_click=select_zone_callback,
                args=(z,),
                width="stretch",
                type="primary" if z == zone else "secondary",
            )

    # ---- 24-HOUR CURVE + WEATHER IMPACT ----
    st.html('<div style="height:0.65rem;"></div>')
    c_curve, c_weather = st.columns([1.65, 1.0], gap="large")

    with c_curve:
        st.html(
            f'<div class="section-heading">24-Hour Demand Forecast — {ZONE_META[zone]["label"]}</div>'
            f'<div class="section-sub">{date_val} · {weather} · Active hour highlighted in coral</div>'
        )
        hourly_scenarios = [
            {
                "zone": zone,
                "timestamp": f"{date_val} {h:02d}:00",
                "weather": weather,
                "temperature_c": temp_c,
                "is_holiday": is_holiday,
                "special_event": special_event if h == hour_val else 0,
            }
            for h in range(24)
        ]
        hourly_preds = predict_batch(model, lag_lookup, zone_avgs, hourly_scenarios)
        curve_df = pd.DataFrame({"hour": list(range(24)), "rides": np.round(hourly_preds, 1)})
        peak_h = int(curve_df.loc[curve_df["rides"].idxmax(), "hour"])
        peak_v = float(curve_df["rides"].max())

        area = (
            alt.Chart(curve_df)
            .mark_area(
                line={"color": "#00d084", "strokeWidth": 3},
                color=alt.Gradient(
                    gradient="linear",
                    stops=[
                        alt.GradientStop(color="rgba(0,208,132,0.42)", offset=0),
                        alt.GradientStop(color="rgba(0,208,132,0.02)", offset=1),
                    ],
                    x1=1, x2=1, y1=0, y2=1,
                ),
            )
            .encode(
                x=alt.X("hour:Q", title="Hour of Day (0–23)", scale=alt.Scale(domain=[0, 23])),
                y=alt.Y("rides:Q", title="Predicted Rides / Hr"),
                tooltip=[alt.Tooltip("hour:Q", title="Hour"), alt.Tooltip("rides:Q", title="Predicted Rides")],
            )
            .properties(height=285)
        )
        selected_pt = (
            alt.Chart(pd.DataFrame([{"hour": hour_val, "rides": round(pred_val, 1)}]))
            .mark_circle(color="#f43f5e", size=170, stroke="#ffffff", strokeWidth=2)
            .encode(x="hour:Q", y="rides:Q", tooltip=["hour", "rides"])
        )
        st.altair_chart(style_dark_chart(area + selected_pt), width="stretch")
        st.html(
            f'<div style="font-size:0.79rem;color:#9ca3af;margin-top:-0.35rem;">'
            f'Peak forecast for this day: <b style="color:#34d399;">{peak_v:.0f} rides/hr at {peak_h:02d}:00</b>'
            f'</div>'
        )

    with c_weather:
        st.html(
            '<div class="section-heading">Weather Impact Test</div>'
            f'<div class="section-sub">Same time ({hour_val:02d}:00) across all 4 weather states</div>'
        )
        w_scenarios = [
            {
                "zone": zone,
                "timestamp": ts_str,
                "weather": w,
                "temperature_c": temp_c,
                "is_holiday": is_holiday,
                "special_event": special_event,
            }
            for w in WEATHER_OPTIONS
        ]
        w_preds = predict_batch(model, lag_lookup, zone_avgs, w_scenarios)
        w_df = pd.DataFrame({
            "Weather": WEATHER_OPTIONS,
            "Rides": np.round(w_preds, 1),
            "Selected": ["Active" if w == weather else "Other" for w in WEATHER_OPTIONS],
        })
        w_chart = (
            alt.Chart(w_df)
            .mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8)
            .encode(
                x=alt.X("Weather:N", sort=WEATHER_OPTIONS, title=None),
                y=alt.Y("Rides:Q", title="Predicted Rides / Hr"),
                color=alt.Color(
                    "Selected:N",
                    scale=alt.Scale(domain=["Active", "Other"], range=["#00d084", "#2f3847"]),
                    legend=None,
                ),
                tooltip=["Weather", "Rides"],
            )
            .properties(height=285)
        )
        st.altair_chart(style_dark_chart(w_chart), width="stretch")
        storm_lift = ((float(w_preds[3]) / max(float(w_preds[0]), 1.0)) - 1.0) * 100.0
        st.html(
            f'<div style="font-size:0.79rem;color:#9ca3af;margin-top:-0.35rem;">'
            f'Storm vs Clear lift: <b style="color:#fcd34d;">{storm_lift:+.0f}% demand</b>'
            f'</div>'
        )


# =====================================================================
# PAGE 2: CITY HEATMAP & PATTERNS
# =====================================================================
elif active_page == "City Heatmap & Patterns":
    st.html(
        '<div class="hero-eyebrow">● Historical Demand Explorer</div>'
        '<h1 class="hero-headline" style="font-size:1.95rem;">Discover when & where riders need cars.</h1>'
        '<p class="hero-desc">Explore real patterns across 17,280 hourly observations — notice how Tech Park empties on weekends while Nightlife surges past midnight.</p>'
    )

    h_zone = st.pills("Choose Neighborhood", options=zones, format_func=lambda z: ZONE_META[z]["label"], default=cur_zone)
    if h_zone is None:
        h_zone = cur_zone

    z_hist = hist_df[hist_df["zone"] == h_zone].copy()
    z_hist["hour"] = z_hist["timestamp"].dt.hour
    z_hist["dow_num"] = z_hist["timestamp"].dt.dayofweek
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    z_hist["day"] = z_hist["dow_num"].map(lambda i: day_names[i])
    z_hist["day_type"] = np.where(z_hist["dow_num"] >= 5, "Weekend", "Weekday")

    heat_df = z_hist.groupby(["day", "hour"], as_index=False)["demand"].mean()
    heat_df["demand"] = heat_df["demand"].round(1)

    st.html(f'<div class="section-heading">Hour × Day Demand Heatmap — {ZONE_META[h_zone]["label"]}</div>')
    heatmap = (
        alt.Chart(heat_df)
        .mark_rect(cornerRadius=4)
        .encode(
            x=alt.X("hour:O", title="Hour of Day (0–23)"),
            y=alt.Y("day:O", sort=day_names, title=None),
            color=alt.Color(
                "demand:Q",
                title="Avg Rides/Hr",
                scale=alt.Scale(range=["#111827", "#065f46", "#00d084", "#f59e0b", "#f43f5e"]),
            ),
            tooltip=["day", "hour", alt.Tooltip("demand:Q", title="Avg Rides/Hr")],
        )
        .properties(height=300)
    )
    st.altair_chart(style_dark_chart(heatmap), width="stretch")

    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        st.html(f'<div class="section-heading">Weekday vs Weekend — {ZONE_META[h_zone]["label"]}</div>')
        ww_df = z_hist.groupby(["day_type", "hour"], as_index=False)["demand"].mean()
        ww_chart = (
            alt.Chart(ww_df)
            .mark_line(strokeWidth=3, point=True)
            .encode(
                x=alt.X("hour:Q", title="Hour of Day", scale=alt.Scale(domain=[0, 23])),
                y=alt.Y("demand:Q", title="Avg Rides / Hr"),
                color=alt.Color("day_type:N", scale=alt.Scale(domain=["Weekday", "Weekend"], range=["#38bdf8", "#f43f5e"]), title=None),
                tooltip=["day_type", "hour", alt.Tooltip("demand:Q", format=".1f")],
            )
            .properties(height=280)
        )
        st.altair_chart(style_dark_chart(ww_chart), width="stretch")

    with col_b:
        st.html('<div class="section-heading">All 6 Zones Compared (24-Hr Profile)</div>')
        all_tmp = hist_df.copy()
        all_tmp["hour"] = all_tmp["timestamp"].dt.hour
        all_prof = all_tmp.groupby(["zone", "hour"], as_index=False)["demand"].mean()
        prof_chart = (
            alt.Chart(all_prof)
            .mark_line(strokeWidth=2.5)
            .encode(
                x=alt.X("hour:Q", title="Hour of Day", scale=alt.Scale(domain=[0, 23])),
                y=alt.Y("demand:Q", title="Avg Rides / Hr"),
                color=alt.Color("zone:N", title=None),
                tooltip=["zone", "hour", alt.Tooltip("demand:Q", format=".1f")],
            )
            .properties(height=280)
        )
        st.altair_chart(style_dark_chart(prof_chart), width="stretch")


# =====================================================================
# PAGE 3: AI ANALYTICS (Evaluation, Actual vs Predicted, Feature Imp.)
# =====================================================================
elif active_page == "AI Analytics":
    st.html(
        '<div class="hero-eyebrow">● Model Evaluation & Explainability</div>'
        '<h1 class="hero-headline" style="font-size:1.95rem;">Proof the AI actually learned real patterns.</h1>'
        f'<p class="hero-desc">Evaluated strictly on <b>{metrics["test_rows"]:,} unseen future hours</b> ({metrics["test_range"][0]} → {metrics["test_range"][1]}) — zero future data leakage.</p>'
    )

    # KPI Hero Row
    k1, k2, k3, k4 = st.columns(4)
    kpi_items = [
        (k1, "Winning Model", "HGB", metrics["best_model"]),
        (k2, "Test MAE (Avg Error)", f"{best_row['mae']:.2f}", "rides / hour off on average"),
        (k3, "R² Accuracy Score", f"{best_row['r2']*100:.1f}%", "of variance explained"),
        (k4, "Error Reduction", f"-{error_reduction_pct:.0f}%", "vs Mean Baseline"),
    ]
    for col, lbl, val, sub in kpi_items:
        with col:
            st.html(
                f"""
<div class="kpi-tile">
  <div class="kpi-tile-label">{lbl}</div>
  <div class="kpi-tile-val">{val}</div>
  <div class="kpi-tile-sub">{sub}</div>
</div>
                """
            )

    st.html('<div style="height:0.9rem;"></div>')

    m_left, m_right = st.columns([1.1, 1.15], gap="large")
    with m_left:
        st.html('<div class="section-heading">Model Leaderboard (Lower MAE = Better)</div>')
        comp_df = pd.DataFrame(metrics["model_comparison"])
        comp_bar = (
            alt.Chart(comp_df)
            .mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8)
            .encode(
                x=alt.X("model:N", sort="-y", title=None),
                y=alt.Y("mae:Q", title="MAE (rides/hr)"),
                color=alt.Color(
                    "model:N",
                    scale=alt.Scale(
                        domain=["Baseline (Mean)", "Ridge Regression", "Random Forest", "Gradient Boosting"],
                        range=["#4b5563", "#38bdf8", "#f59e0b", "#00d084"],
                    ),
                    legend=None,
                ),
                tooltip=["model", "mae", "rmse", "r2"],
            )
            .properties(height=275)
        )
        st.altair_chart(style_dark_chart(comp_bar), width="stretch")
        st.dataframe(comp_df, width="stretch", hide_index=True)

    with m_right:
        st.html('<div class="section-heading">Top Features (Permutation Importance)</div>')
        imp_df = pd.DataFrame(metrics["feature_importance"]).head(10)
        imp_df["meaning"] = imp_df["feature"].map(lambda f: FEATURE_EXPLANATIONS.get(f, ""))
        imp_chart = (
            alt.Chart(imp_df)
            .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, color="#00d084")
            .encode(
                x=alt.X("importance:Q", title="MAE Increase When Shuffled (rides/hr)"),
                y=alt.Y("feature:N", sort="-x", title=None),
                tooltip=["feature", "importance", "meaning"],
            )
            .properties(height=360)
        )
        st.altair_chart(style_dark_chart(imp_chart), width="stretch")

    st.html('<div class="section-heading" style="margin-top:0.85rem;">Actual vs Predicted — Unseen Future Week</div>')
    eval_zone = st.pills("Filter Test Chart by Zone", options=zones, format_func=lambda z: ZONE_META[z]["label"], default=cur_zone, key="eval_zone_pills")
    if eval_zone is None:
        eval_zone = cur_zone

    sample_df = pd.DataFrame(metrics["sample_predictions"])
    sample_df["timestamp"] = pd.to_datetime(sample_df["timestamp"])
    z_eval = sample_df[sample_df["zone"] == eval_zone].copy()
    z_melted = z_eval.melt(id_vars=["timestamp"], value_vars=["demand", "predicted"], var_name="Series", value_name="Rides")
    z_melted["Series"] = z_melted["Series"].map({"demand": "Actual Rides", "predicted": "AI Prediction"})

    avp_chart = (
        alt.Chart(z_melted)
        .mark_line(strokeWidth=2.5)
        .encode(
            x=alt.X("timestamp:T", title=None),
            y=alt.Y("Rides:Q", title="Rides / Hour"),
            color=alt.Color("Series:N", scale=alt.Scale(domain=["Actual Rides", "AI Prediction"], range=["#e5e7eb", "#00d084"]), title=None),
            strokeDash=alt.StrokeDash("Series:N", scale=alt.Scale(domain=["Actual Rides", "AI Prediction"], range=[[1, 0], [5, 3]]), legend=None),
            tooltip=["timestamp:T", "Series", alt.Tooltip("Rides:Q", format=".1f")],
        )
        .properties(height=320)
    )
    st.altair_chart(style_dark_chart(avp_chart), width="stretch")


# =====================================================================
# PAGE 4: HOW IT WORKS (Interactive Visual Learning Studio)
# =====================================================================
else:
    st.html(
        '<div class="hero-eyebrow">● Learn Every Line & Concept</div>'
        '<h1 class="hero-headline" style="font-size:1.95rem;">How this AI works under the hood.</h1>'
        '<p class="hero-desc">Follow the exact 6-step journey from raw timestamps to live city-wide Uber demand forecasts.</p>'
    )

    st.html(
        """
<div class="pipeline-row">
  <div class="pipe-step">
    <div class="pipe-num">Step 01</div>
    <div class="pipe-title">1_generate_data.py</div>
    <div class="pipe-desc">Creates 17,280 realistic hourly rows across 6 zones using rush-hour bell curves, sticky weather & Poisson ride counts.</div>
  </div>
  <div class="pipe-step">
    <div class="pipe-num">Step 02</div>
    <div class="pipe-title">2_features.py</div>
    <div class="pipe-desc">Converts timestamps into cyclical sin/cos pairs and builds leak-free lag memory (1h, 24h, 168h) & rolling means.</div>
  </div>
  <div class="pipe-step">
    <div class="pipe-num">Step 03</div>
    <div class="pipe-title">Time-Based Split</div>
    <div class="pipe-desc">Trains strictly on the past 80% (Jan–Apr 8) and tests on the unseen future 20% (Apr 8–30). Never shuffled!</div>
  </div>
  <div class="pipe-step">
    <div class="pipe-num">Step 04</div>
    <div class="pipe-title">scikit-learn Pipeline</div>
    <div class="pipe-desc">Bundles StandardScaler + OneHotEncoder + Model so preprocessing never leaks test statistics.</div>
  </div>
  <div class="pipe-step">
    <div class="pipe-num">Step 05</div>
    <div class="pipe-title">Gradient Boosting</div>
    <div class="pipe-desc">250 sequential trees where each new tree fixes the mistakes of the previous trees (MAE 4.67, R² 91.0%).</div>
  </div>
  <div class="pipe-step">
    <div class="pipe-num">Step 06</div>
    <div class="pipe-title">joblib + Web UI</div>
    <div class="pipe-desc">Saves the trained Pipeline to disk and runs fast batch predictions powering every map marker & chart.</div>
  </div>
</div>
        """
    )

    learn_left, learn_right = st.columns([1.05, 1.0], gap="large")
    with learn_left:
        st.html('<div class="section-heading">Interactive Cyclical Time Encoder</div>')
        demo_hour = st.slider("Slide to see how sin / cos encodes each hour:", 0, 23, cur_hour, key="learn_hour")
        st.html(render_cyclical_clock_svg(demo_hour))

    with learn_right:
        st.html('<div class="section-heading">Why <code>.shift(1)</code> Stops Data Leakage</div>')
        st.html(
            """
<div class="glass-card">
  <div style="font-size:0.84rem;color:#d1d5db;line-height:1.55;margin-bottom:0.85rem;">
    When predicting <b style="color:#00d084;">6:00 PM</b> demand, the model is only allowed to read past hours (5 PM, 4 PM, 3 PM…).
  </div>
  <div style="padding:0.75rem;border-radius:10px;background:rgba(244,63,94,0.12);border:1px solid rgba(244,63,94,0.35);margin-bottom:0.65rem;font-size:0.8rem;">
    <b style="color:#fda4af;">WRONG (Cheating / Leakage):</b> <code>demand.rolling(3).mean()</code><br/>
    <span style="color:#9ca3af;">Includes 6:00 PM itself — fake 99% accuracy in training, terrible in production!</span>
  </div>
  <div style="padding:0.75rem;border-radius:10px;background:rgba(0,208,132,0.12);border:1px solid rgba(0,208,132,0.35);font-size:0.8rem;">
    <b style="color:#6ee7b7;">CORRECT (Safe):</b> <code>demand.shift(1).rolling(3).mean()</code><br/>
    <span style="color:#9ca3af;">Uses strictly 3 PM, 4 PM, and 5 PM — zero peeking at the future!</span>
  </div>
</div>
            """
        )

    st.html('<div class="section-heading" style="margin-top:1rem;">Full Library Stack</div>')
    libs_data = [
        ("numpy", "Math, sin/cos cyclical encoding, Gaussian rush-hour curves, Poisson noise & clipping."),
        ("pandas", "DataFrames, date parsing, zone grouping, lag shifting & rolling averages."),
        ("scikit-learn", "StandardScaler, OneHotEncoder, Pipeline, 4 ML models, MAE/RMSE/R² & permutation importance."),
        ("joblib", "Saves the trained Pipeline to disk so the web app predicts instantaneously."),
        ("streamlit + altair", "Powers this dark interactive web UI, state callbacks, SVG radar & hoverable charts."),
    ]
    l_cols = st.columns(len(libs_data))
    for col, (lib, desc) in zip(l_cols, libs_data):
        with col:
            st.html(
                f"""
<div class="kpi-tile" style="height:100%;">
  <div style="font-size:0.85rem;font-weight:800;color:#00d084;margin-bottom:0.35rem;">{lib}</div>
  <div style="font-size:0.77rem;color:#9ca3af;line-height:1.42;">{desc}</div>
</div>
                """
            )


# ---- WEB FOOTER ----
st.html(
    f"""
<div class="app-footer">
  <span><b>Uber AI Demand Command</b> · Built with Python, scikit-learn, Streamlit & Altair</span>
  <span>Synthetic learning dataset (17,280 hourly rows · 6 city zones) · Full guide in <code>LEARNING_GUIDE.md</code></span>
</div>
    """
)
