import re

import pandas as pd
import streamlit as st

from agent.core_agent import IndustrialAIAgent


st.set_page_config(page_title="AI Digital Twin Agent", page_icon="🔧", layout="wide")
st.title("🔧 Elix Node's Digital_Twin Dashboard")
st.subheader("Real-time Predictive Maintenance")

DEFAULT_SENSOR_DATA = {
    "vibration": 0.6,
    "bearing_temp": 68.0,
    "load": 72.0,
    "current": 118.0,
    "acoustic": 46.0,
}

RISKY_SENSOR_DATA = {
    "vibration": 1.9,
    "bearing_temp": 95.0,
    "load": 88.0,
    "current": 148.0,
    "acoustic": 72.0,
}


def parse_plain_english(query: str, base_data: dict) -> dict:
    data = base_data.copy()
    query_lower = query.lower()

    if "normal" in query_lower:
        return DEFAULT_SENSOR_DATA.copy()

    if "risky" in query_lower or "critical" in query_lower:
        return RISKY_SENSOR_DATA.copy()

    if "high vibration" in query_lower:
        data["vibration"] = max(data["vibration"], 1.9)
    if "high temp" in query_lower or "high temperature" in query_lower:
        data["bearing_temp"] = max(data["bearing_temp"], 95.0)

    if "bearing" in query_lower and any(char.isdigit() for char in query):
        numbers = re.findall(r"\d+\.?\d*", query)
        if numbers:
            data["bearing_temp"] = float(numbers[0])
            return data

    if "vibration" in query_lower and any(char.isdigit() for char in query):
        numbers = re.findall(r"\d+\.?\d*", query)
        if numbers:
            data["vibration"] = float(numbers[0])

    return data


@st.cache_resource
def load_agent() -> IndustrialAIAgent:
    return IndustrialAIAgent()


if "sensor_data" not in st.session_state:
    st.session_state.sensor_data = DEFAULT_SENSOR_DATA.copy()

with st.spinner("Loading AI Agent..."):
    agent = load_agent()

st.divider()
st.subheader("📋 Current Sensor Readings")

col1, col2 = st.columns([1, 2])

with col1:
    vibration = st.number_input(
        "Vibration",
        value=float(st.session_state.sensor_data["vibration"]),
        step=0.1,
    )
    bearing_temp = st.number_input(
        "Bearing Temperature (°C)",
        value=float(st.session_state.sensor_data["bearing_temp"]),
        step=1.0,
    )
    load = st.number_input(
        "Load (%)",
        value=float(st.session_state.sensor_data["load"]),
        step=1.0,
    )
    current = st.number_input(
        "Current (A)",
        value=float(st.session_state.sensor_data["current"]),
        step=1.0,
    )
    acoustic = st.number_input(
        "Acoustic (dB)",
        value=float(st.session_state.sensor_data["acoustic"]),
        step=1.0,
    )

sensor_data = {
    "vibration": vibration,
    "bearing_temp": bearing_temp,
    "load": load,
    "current": current,
    "acoustic": acoustic,
}
st.session_state.sensor_data = sensor_data.copy()

with col2:
    sensor_df = pd.DataFrame([sensor_data]).T
    sensor_df.columns = ["Value"]
    st.table(sensor_df.style.format({"Value": "{:.2f}"}))

st.divider()
st.subheader("💬 Ask AI Agent in Plain English")

query = st.text_input(
    "Type your request here and press Enter",
    placeholder=(
        "e.g. bearing temperature is 95, high vibration, "
        "normal condition, risky scenario"
    ),
)

analysis_data = sensor_data.copy()

if query:
    analysis_data = parse_plain_english(query, sensor_data)
    st.info("Plain-English query applied to the current scenario.")

run_analysis = st.button("Analyze Current Condition", use_container_width=True)

if query or run_analysis:
    with st.spinner("AI Agent is analyzing..."):
        result = agent.process_data(analysis_data)

    st.success("✅ AI Agent Result")

    result_data = {
        "Metric": [
            "Safety Score",
            "Anomaly Detected",
            "Fingerprint Deviation",
            "Bearing Risk",
            "Recommendation",
            "Action",
        ],
        "Value": [
            f"{result['safety_score']}/100",
            "Yes" if result["anomaly_detected"] else "No",
            f"{result['fingerprint_deviation']:.4f}",
            f"{result['bearing_risk']:.3f}",
            result["recommendation"],
            result["action"],
        ],
    }

    result_df = pd.DataFrame(result_data)
    st.table(result_df)

    score = result["safety_score"]
    if score >= 80:
        st.markdown(
            "<h2 style='color:green; text-align:center;'>✅ NORMAL OPERATION</h2>",
            unsafe_allow_html=True,
        )
    elif score >= 60:
        st.markdown(
            "<h2 style='color:orange; text-align:center;'>⚠️ WARNING - Monitor Closely</h2>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<h2 style='color:red; text-align:center;'>🔴 CRITICAL - Emergency Action Required</h2>",
            unsafe_allow_html=True,
        )

st.divider()
st.subheader("Quick Test Buttons")

col_a, col_b = st.columns(2)
with col_a:
    if st.button("🟢 Normal Condition", use_container_width=True):
        st.session_state.sensor_data = DEFAULT_SENSOR_DATA.copy()
        st.rerun()
with col_b:
    if st.button("🔴 Risky / Critical Condition", use_container_width=True):
        st.session_state.sensor_data = RISKY_SENSOR_DATA.copy()
        st.rerun()

st.caption("Elix Node's Digital_Twin | Predictive Maintenance | Easy Tabular Interface")
