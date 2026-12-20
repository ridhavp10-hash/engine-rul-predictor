import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Engine RUL Predictor", layout="wide")

@st.cache_resource
def load_models():
    return joblib.load("rul_models.joblib")

@st.cache_data
def load_data():
    return pd.read_csv("app_data.csv")

bundle = load_models()
data = load_data()
f = bundle["features"]

st.title("Jet Engine Remaining Useful Life")
st.caption("NASA C-MAPSS FD001 (simulated data). XGBoost with 80% prediction intervals.")

unit = st.sidebar.selectbox("Engine", sorted(data["unit"].unique()))
eng = data[data["unit"] == unit].reset_index(drop=True)
max_c = int(eng["cycle"].max())
cycle = st.sidebar.slider("Flight cycle", int(eng["cycle"].min()), max_c, max_c)
threshold = st.sidebar.slider("Service when predicted RUL <=", 5, 60, 15)

hist = eng[eng["cycle"] <= cycle]
X = hist[f]
pred = np.clip(bundle["point"].predict(X), 0, 125)
low = np.minimum(np.clip(bundle["low"].predict(X), 0, 125), pred)
high = np.maximum(np.clip(bundle["high"].predict(X), 0, 125), pred)

c1, c2, c3 = st.columns(3)
c1.metric("Predicted RUL", f"{pred[-1]:.0f} cycles")
c2.metric("80% range", f"{low[-1]:.0f} to {high[-1]:.0f}")
c3.metric("Cycle", f"{cycle} / {max_c}")

if pred[-1] <= threshold:
    st.error("SERVICE NOW: predicted RUL is at or below the threshold.")
elif low[-1] <= threshold:
    st.warning("Plan service soon: the lower bound is already below the threshold.")
else:
    st.success("Healthy: keep flying.")

st.caption("RUL is capped at 125, so a value of 125 means 125 cycles or more.")

fig, ax = plt.subplots(figsize=(8, 3.5))
ax.plot(hist["cycle"], pred, label="Predicted RUL")
ax.fill_between(hist["cycle"], low, high, alpha=0.25, label="80% range")
ax.axhline(threshold, color="red", linestyle="--", label="Service threshold")
ax.set_xlabel("Cycle")
ax.set_ylabel("RUL (cycles)")
ax.legend()
st.pyplot(fig)

st.subheader("Sensor trends")
sensor = st.selectbox("Sensor", ["s11", "s12", "s4", "s7", "s15", "s21"])
st.line_chart(hist.set_index("cycle")[sensor])
