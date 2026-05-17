# app/streamlit_app.py

import streamlit as st
import sys
sys.path.append("src")
from predict import predict_failure
from db import init_db, log_reading, log_prediction

init_db()

st.set_page_config(page_title="Gearbox Predictive Maintenance", page_icon="⚙️", layout="wide")

st.title("⚙️ Gearbox Predictive Maintenance System")
st.markdown("*Enter live sensor readings to predict gearbox health.*")

col1, col2, col3 = st.columns(3)

with col1:
    temperature       = st.slider("Temperature (°C)",       30.0, 150.0, 75.0)
    vibration         = st.slider("Vibration (mm/s RMS)",   0.05,   5.0,  0.5)
    pressure          = st.slider("Oil Pressure (bar)",      1.0,  10.0,  4.5)
    stress            = st.slider("Von Mises Stress (MPa)", 20.0, 450.0, 120.0)

with col2:
    rpm               = st.slider("RPM",                   500.0, 3000.0, 1450.0)
    torque            = st.slider("Torque (Nm)",            50.0,  600.0,  250.0)
    load              = st.slider("Load (%)",               10.0,  100.0,   70.0)

with col3:
    operating_hours   = st.slider("Operating Hours",           0.0, 10000.0, 4000.0)
    lubrication_level = st.slider("Lubrication Level (%)",    10.0,  100.0,   75.0)

if st.button("🔍 Predict Failure Probability", use_container_width=True):
    readings = {
        "temperature": temperature, "vibration": vibration,
        "pressure": pressure, "stress": stress, "rpm": rpm,
        "torque": torque, "load": load,
        "operating_hours": operating_hours,
        "lubrication_level": lubrication_level,
    }

    result = predict_failure(readings)
    rid = log_reading(readings)
    log_prediction(rid, result)

    prob = result["failure_prob"]
    color = {"HEALTHY": "green", "CAUTION": "blue",
             "WARNING": "orange", "CRITICAL": "red"}[result["alert_level"]]

    st.markdown(f"### {result['status_message']}")
    st.progress(prob)
    st.metric("Failure Probability", f"{prob:.1%}")

    with st.expander("View raw prediction details"):
        st.json(result)

st.markdown("---")
st.subheader("Prediction History")
try:
    from db import get_prediction_history
    st.dataframe(get_prediction_history(20), use_container_width=True)
except Exception as e:
    st.info("No predictions logged yet.")