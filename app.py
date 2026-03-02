import streamlit as st
import numpy as np
import joblib
import plotly.graph_objects as go

# ===============================
# Page Configuration
# ===============================
st.set_page_config(
    page_title="Healthcare Stress Monitoring System",
    layout="wide"
)

# ===============================
# Custom Professional Styling
# ===============================
st.markdown("""
<style>
body {
    background-color: #f4f6f9;
}
.main-title {
    font-size: 34px;
    font-weight: 600;
    text-align: center;
    margin-bottom: 5px;
}
.sub-title {
    text-align: center;
    font-size: 16px;
    color: #555;
    margin-bottom: 30px;
}
.section-header {
    font-size: 20px;
    font-weight: 600;
    margin-top: 20px;
    margin-bottom: 10px;
}
.footer {
    text-align: center;
    font-size: 14px;
    color: gray;
    margin-top: 40px;
}
</style>
""", unsafe_allow_html=True)

# ===============================
# Load Model
# ===============================
model = joblib.load("models/stress_model.pkl")
scaler = joblib.load("models/scaler.pkl")

# ===============================
# Header
# ===============================
st.markdown("<div class='main-title'>Healthcare Stress Monitoring System</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-title'>AI-Based Physiological Signal Analysis for Stress Detection</div>", unsafe_allow_html=True)
st.markdown("<hr>", unsafe_allow_html=True)

# ===============================
# Sidebar Input Panel
# ===============================
st.sidebar.header("Patient Physiological Parameters")

HR = st.sidebar.number_input("Heart Rate (bpm)", 40.0, 180.0, 75.0)
RMSSD = st.sidebar.number_input("RMSSD", 0.0, 200.0, 50.0)
SDRR = st.sidebar.number_input("SDRR", 0.0, 200.0, 60.0)
LF = st.sidebar.number_input("Low Frequency (LF)", 0.0, 5000.0, 1200.0)
HF = st.sidebar.number_input("High Frequency (HF)", 0.0, 5000.0, 800.0)
LF_HF = st.sidebar.number_input("LF/HF Ratio", 0.0, 10.0, 1.5)
pNN50 = st.sidebar.number_input("pNN50 (%)", 0.0, 100.0, 20.0)
SD1 = st.sidebar.number_input("SD1", 0.0, 200.0, 40.0)
SD2 = st.sidebar.number_input("SD2", 0.0, 300.0, 100.0)

# ===============================
# Prediction Logic
# ===============================
if st.sidebar.button("Run Stress Analysis"):

    input_data = np.array([[HR, RMSSD, SDRR, LF, HF, LF_HF, pNN50, SD1, SD2]])
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]

    stress_map = {
        0: "Interruption Stress",
        1: "No Stress",
        2: "Time Pressure Stress"
    }

    result = stress_map[prediction]

    # ===============================
    # Stress Summary Section
    # ===============================
    st.markdown("<div class='section-header'>Stress Assessment Summary</div>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    col1.metric("Detected Condition", result)
    col2.metric("Heart Rate", f"{HR} bpm")
    col3.metric("LF/HF Ratio", f"{LF_HF}")

    st.markdown("<hr>", unsafe_allow_html=True)

    # ===============================
    # Detailed Physiological Metrics
    # ===============================
    st.markdown("<div class='section-header'>Physiological Metrics Overview</div>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    with c1:
        st.write(f"RMSSD: {RMSSD}")
        st.write(f"SDRR: {SDRR}")
        st.write(f"pNN50: {pNN50}")

    with c2:
        st.write(f"Low Frequency (LF): {LF}")
        st.write(f"High Frequency (HF): {HF}")
        st.write(f"SD1: {SD1}")

    with c3:
        st.write(f"SD2: {SD2}")

    st.markdown("<hr>", unsafe_allow_html=True)

    # ===============================
    # Stress Severity Gauge
    # ===============================
    stress_score = [25, 10, 75][prediction]

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=stress_score,
        title={'text': "Stress Severity Index"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "#1f77b4"},
            'steps': [
                {'range': [0, 33], 'color': "#d4edda"},
                {'range': [33, 66], 'color': "#fff3cd"},
                {'range': [66, 100], 'color': "#f8d7da"}
            ],
        }
    ))

    fig.update_layout(height=280)

    st.plotly_chart(fig, use_container_width=True)

    st.success("Stress analysis completed successfully.")

# ===============================
# Footer
# ===============================
st.markdown("<div class='footer'>AI-Driven Mental Health Monitoring System | Final Year Engineering Project</div>", unsafe_allow_html=True)