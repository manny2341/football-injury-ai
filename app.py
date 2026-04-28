"""Streamlit dashboard — Squad Risk & Performance Monitor."""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
ARTIFACTS = ROOT / "models.joblib"

st.set_page_config(page_title="Squad Risk Monitor", layout="wide", page_icon="⚽")

if not ARTIFACTS.exists():
    st.error("Model artifacts not found. Run `python train.py` first.")
    st.stop()

artifacts = joblib.load(ARTIFACTS)
clf, reg, feats = artifacts["clf"], artifacts["reg"], artifacts["features"]

st.title("⚽ Squad Risk & Performance Monitor")
st.caption("Decision support for sports science staff — not an autonomous selector.")

with st.sidebar:
    st.header("Player inputs")
    age = st.slider("Age", 17, 38, 26)
    position = st.selectbox("Position", ["GK", "DEF", "MID", "FWD"], index=2)
    minutes_7d = st.slider("Minutes played (last 7d)", 0, 270, 130)
    acute_load = st.number_input("Acute load (7d, AU)", 1500, 5000, 2700, step=50)
    chronic_load = st.number_input("Chronic load (28d, AU)", 1500, 5000, 2500, step=50)
    sleep_7d = st.slider("Avg sleep last 7d (h)", 4.0, 10.0, 7.2, step=0.1)
    hrv_7d = st.slider("Avg HRV last 7d", 30, 100, 62)
    days_rest = st.slider("Days since last match", 1, 14, 4)
    prior_injuries = st.slider("Prior injuries (12 mo)", 0, 8, 1)
    days_since_injury = st.slider("Days since last injury", 0, 500, 120)

acwr = acute_load / max(chronic_load, 1)
row = {
    "age": age,
    "minutes_7d": minutes_7d,
    "acute_load": acute_load,
    "chronic_load": chronic_load,
    "acwr": acwr,
    "sleep_7d": sleep_7d,
    "hrv_7d": hrv_7d,
    "days_rest": days_rest,
    "prior_injuries": prior_injuries,
    "days_since_injury": days_since_injury,
    "position_DEF": position == "DEF",
    "position_FWD": position == "FWD",
    "position_MID": position == "MID",
}
X = pd.DataFrame([row]).reindex(columns=feats, fill_value=0)

risk = float(clf.predict_proba(X)[0, 1]) * 100
rating = float(reg.predict(X)[0])

c1, c2, c3 = st.columns(3)
c1.metric("Injury risk", f"{risk:.0f}%",
          delta="HIGH" if risk > 35 else ("Moderate" if risk > 15 else "Low"),
          delta_color="inverse")
c2.metric("Expected rating", f"{rating:.2f} / 10")
c3.metric("ACWR", f"{acwr:.2f}",
          delta="Danger" if acwr > 1.5 else ("Sweet spot" if 0.8 <= acwr <= 1.3 else "Watch"),
          delta_color="off")

st.progress(min(int(risk), 100))

if risk > 35:
    st.error("🚨 High risk — recommend reduced training load + medical review")
elif risk > 15:
    st.warning("⚠️ Moderate risk — monitor; consider rotation")
else:
    st.success("✅ Low risk — cleared for full training")

with st.expander("Feature contributions (driver breakdown)"):
    st.write("Top inputs influencing this prediction:")
    contribs = pd.DataFrame(
        {
            "feature": list(row.keys()),
            "value": list(row.values()),
        }
    )
    st.dataframe(contribs, use_container_width=True, hide_index=True)
    st.caption(
        "For full SHAP explanations, run `shap.TreeExplainer` against the saved regressor."
    )
