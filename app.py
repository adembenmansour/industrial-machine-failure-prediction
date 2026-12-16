
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from datetime import datetime

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Industrial AI Dashboard",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. LOAD MODEL
# ==========================================

model = joblib.load("random_forest_model.pkl")
model_columns = joblib.load("model_columns.pkl")

THRESHOLD = 0.30

# ==========================================
# 3. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #0B1120;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

[data-testid="stSidebar"] {
    background-color: #111C30;
    border-right: 1px solid #26364F;
}

[data-testid="stMetric"] {
    background-color: #151F32;
    border: 1px solid #26364F;
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stMetricLabel"] {
    color: #A8B8CC;
}

[data-testid="stMetricValue"] {
    color: #F1F5F9;
}

h1, h2, h3 {
    color: #F1F5F9;
}

div.stButton > button {
    background: linear-gradient(90deg, #087EAA, #00C8FF);
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: bold;
    padding: 0.6rem 1rem;
}

div.stButton > button:hover {
    border: 1px solid #00C8FF;
    color: white;
}

div[data-testid="stProgress"] > div > div {
    background-color: #00C8FF;
}

hr {
    border-color: #26364F;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# 4. SESSION STATE
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []

# ==========================================
# 5. SIDEBAR
# ==========================================

st.sidebar.markdown("## ⚙️ Machine Configuration")
st.sidebar.caption("Configure machine sensor parameters")

st.sidebar.markdown("---")

st.sidebar.markdown("### 🌡️ Temperature")

air_temp = st.sidebar.number_input(
    "Air Temperature (K)",
    min_value=290.0,
    max_value=310.0,
    value=300.0,
    step=0.1
)

process_temp = st.sidebar.number_input(
    "Process Temperature (K)",
    min_value=300.0,
    max_value=320.0,
    value=310.0,
    step=0.1
)

st.sidebar.markdown("### ⚙️ Mechanical Parameters")

rotational_speed = st.sidebar.number_input(
    "Rotational Speed (RPM)",
    min_value=1000,
    max_value=3000,
    value=1500
)

torque = st.sidebar.number_input(
    "Torque (Nm)",
    min_value=0.0,
    max_value=100.0,
    value=40.0,
    step=0.1
)

tool_wear = st.sidebar.number_input(
    "Tool Wear (min)",
    min_value=0,
    max_value=300,
    value=100
)

machine_type = st.sidebar.selectbox(
    "Machine Type",
    ["H", "L", "M"]
)

st.sidebar.markdown("---")

predict = st.sidebar.button(
    "🔍 ANALYZE MACHINE",
    type="primary",
    use_container_width=True
)

st.sidebar.caption("AI Engine: Random Forest")
st.sidebar.caption("Dataset: AI4I 2020 Predictive Maintenance")

# ==========================================
# 6. HEADER
# ==========================================

st.markdown("""
<div style="
    background: linear-gradient(120deg, #14243B, #102F4A);
    padding: 30px;
    border-radius: 16px;
    border: 1px solid #244968;
    margin-bottom: 25px;
">
    <h1 style="margin:0; color:#F1F5F9;">
        🏭 Industrial AI Dashboard
    </h1>
    <p style="color:#9DB6CE; margin-top:10px; font-size:16px;">
        Intelligent Machine Monitoring & Predictive Maintenance
    </p>
    <span style="
        background:#123D3B;
        color:#40E0B0;
        padding:6px 12px;
        border-radius:20px;
        font-size:12px;
    ">
        ● AI SYSTEM ACTIVE
    </span>
</div>
""", unsafe_allow_html=True)

# ==========================================
# 7. SENSOR DATA
# ==========================================

sensor_data = {
    "Air Temperature": air_temp,
    "Process Temperature": process_temp,
    "Rotational Speed": rotational_speed,
    "Torque": torque,
    "Tool Wear": tool_wear
}

# ==========================================
# 8. AI PREDICTION
# ==========================================

if predict:

    new_machine = pd.DataFrame([{
        "Air temperature": air_temp,
        "Process temperature": process_temp,
        "Rotational speed": rotational_speed,
        "Torque": torque,
        "Tool wear": tool_wear,
        "Type_H": int(machine_type == "H"),
        "Type_L": int(machine_type == "L"),
        "Type_M": int(machine_type == "M")
    }])

    new_machine = new_machine[model_columns]

    probability = model.predict_proba(new_machine)[0][1]

    prediction = (
        "FAILURE RISK"
        if probability >= THRESHOLD
        else "NORMAL"
    )

    st.session_state.history.append({
        "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Machine Type": machine_type,
        "Probability": round(probability * 100, 2),
        "Prediction": prediction,
        **sensor_data
    })

# ==========================================
# 9. PERFORMANCE ANALYTICS
# ==========================================

st.markdown("## 📊 Performance Analytics")

history_df = pd.DataFrame(st.session_state.history)

total = len(history_df)

if total > 0:
    normal_count = (history_df["Prediction"] == "NORMAL").sum()
    failure_count = (history_df["Prediction"] == "FAILURE RISK").sum()
    average_probability = history_df["Probability"].mean()
else:
    normal_count = 0
    failure_count = 0
    average_probability = 0

failure_rate = (
    failure_count / total * 100
    if total > 0 else 0
)

k1, k2, k3, k4, k5 = st.columns(5)

k1.metric("Total Predictions", total)
k2.metric("Normal", normal_count)
k3.metric("Failure Risk", failure_count)
k4.metric("Average Risk", f"{average_probability:.2f}%")
k5.metric("Failure Rate", f"{failure_rate:.2f}%")

st.markdown("---")

# ==========================================
# 10. CURRENT MACHINE SENSORS
# ==========================================

st.markdown("## 🌡️ Current Machine Sensors")

s1, s2, s3, s4, s5 = st.columns(5)

s1.metric("Air Temperature", f"{air_temp:.1f} K")
s2.metric("Process Temperature", f"{process_temp:.1f} K")
s3.metric("Rotational Speed", f"{rotational_speed} RPM")
s4.metric("Torque", f"{torque:.1f} Nm")
s5.metric("Tool Wear", f"{tool_wear} min")

st.markdown("---")

# ==========================================
# 11. LATEST AI PREDICTION
# ==========================================

st.markdown("## 🤖 AI Prediction & Machine Health")

if total > 0:

    latest = history_df.iloc[-1]
    risk = float(latest["Probability"])

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("### Failure Probability")
        st.metric("Predicted Risk", f"{risk:.2f}%")
        st.progress(min(risk / 100, 1.0))
        st.caption("Decision threshold: 30%")

    with col2:
        st.markdown("### Machine Status")

        if risk >= THRESHOLD * 100:
            st.error("🔴 FAILURE RISK DETECTED")
            st.write("The model predicts an elevated failure risk.")
            st.warning("Inspection is recommended.")
        else:
            st.success("🟢 NORMAL OPERATION")
            st.write("The model predicts a low failure risk.")
            st.info("No elevated failure risk detected.")

else:
    st.info("Configure the machine parameters and click ANALYZE MACHINE.")

st.markdown("---")


# ==========================================
# 12. FAILURE PROBABILITY CHART
# ==========================================

st.markdown("## 📈 Failure Probability Analysis")

if total > 0:

    chart_df = history_df.copy()
    chart_df["Test"] = range(1, total + 1)

    fig = px.bar(
        chart_df,
        x="Test",
        y="Probability",
        color="Prediction",
        text="Probability",
        color_discrete_map={
            "NORMAL": "#00C8FF",
            "FAILURE RISK": "#FF4B6E"
        }
    )

    fig.add_hline(
        y=30,
        line_dash="dash",
        line_color="#FFB84D",
        annotation_text="30% Threshold"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0B1120",
        plot_bgcolor="#151F32",
        font_color="#E2E8F0",
        yaxis_range=[0, 100]
    )

    st.plotly_chart(fig, use_container_width=True)

else:
    st.info("The chart will appear after your first prediction.")

st.markdown("---")


# ==========================================
# 13. FEATURE IMPORTANCE ANALYSIS
# ==========================================

st.markdown("## 🔬 Feature Importance Analysis")

importance_df = pd.DataFrame({
    "Feature": model_columns,
    "Importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=True
)

fig_importance = px.bar(
    importance_df,
    x="Importance",
    y="Feature",
    orientation="h",
    text=importance_df["Importance"].map(
        lambda x: f"{x * 100:.2f}%"
    ),
    title="Random Forest - Sensor Feature Importance",
    color="Importance",
    color_continuous_scale="Blues"
)

fig_importance.update_layout(
    template="plotly_dark",
    paper_bgcolor="#0B1120",
    plot_bgcolor="#151F32",
    font_color="#F1F5F9",
    xaxis_title="Importance Score",
    yaxis_title="Sensor Features",
    title_x=0.5
)

st.plotly_chart(fig_importance, use_container_width=True)

st.info(
    "Feature importance indicates how much each feature contributes "
    "to the Random Forest model's decision process. "
    "It does not prove a causal relationship."
)

st.markdown("---")


# ==========================================
# 13. ADVANCED SENSOR ANALYSIS
# ==========================================

# ==========================================
# MODEL PERFORMANCE
# ==========================================

st.markdown("## 🎯 Random Forest Model Performance")

st.caption("Evaluation results using the selected decision threshold of 30%.")

m1, m2, m3, m4 = st.columns(4)

m1.metric("Accuracy", "94.50%")
m2.metric("Precision", "36.18%")
m3.metric("Recall", "80.88%")
m4.metric("F1-Score", "50.00%")

st.markdown("### Confusion Matrix")

matrix_df = pd.DataFrame(
    [[1835, 97], [13, 55]],
    index=["Actual Normal", "Actual Failure"],
    columns=["Predicted Normal", "Predicted Failure"]
)

st.dataframe(matrix_df, use_container_width=True)

# Confusion Matrix Heatmap

fig_matrix = px.imshow(
    matrix_df,
    text_auto=True,
    color_continuous_scale="Blues",
    labels={
        "x": "Predicted Class",
        "y": "Actual Class",
        "color": "Number of Predictions"
    },
    title="Random Forest - Confusion Matrix"
)

fig_matrix.update_layout(
    template="plotly_dark",
    paper_bgcolor="#0B1120",
    plot_bgcolor="#151F32",
    font_color="#F1F5F9",
    title_x=0.5
)

st.plotly_chart(fig_matrix, use_container_width=True)


st.info(
    "The model prioritizes detecting failures (Recall: 80.88%). "
    "However, some normal machines are incorrectly classified as risky."
)

st.caption(
    "These are experimental evaluation results from the held-out test set. "
    "The threshold was selected during experimentation, so an independent "
    "validation set would be preferable for a final evaluation."
)

st.markdown("---")


# ==========================================
# MODEL COMPARISON
# ==========================================

st.markdown("## ⚖️ Model Comparison")
st.caption("Random Forest vs Logistic Regression")

comparison_data = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1-Score"],
    "Random Forest": [94.50, 36.18, 80.88, 50.00],
    "Logistic Regression": [92.05, 25.41, 69.12, 37.15]
})

fig_comparison = px.bar(
    comparison_data,
    x="Metric",
    y=["Random Forest", "Logistic Regression"],
    barmode="group",
    title="Performance Comparison Between ML Models",
    labels={
        "value": "Score (%)",
        "variable": "Machine Learning Model"
    },
    color_discrete_map={
        "Random Forest": "#00C8FF",
        "Logistic Regression": "#FFB84D"
    },
    text_auto=".2f"
)

fig_comparison.update_layout(
    template="plotly_dark",
    paper_bgcolor="#0B1120",
    plot_bgcolor="#151F32",
    font_color="#F1F5F9",
    yaxis_range=[0, 100],
    title_x=0.5
)

st.plotly_chart(fig_comparison, use_container_width=True)

st.markdown("### 🏆 Selected Model")

st.success(
    "Random Forest achieved better results across all four "
    "evaluation metrics in our experiments."
)

st.info(
    "Random Forest was selected because it achieved a higher "
    "Recall (80.88%) and F1-Score (50.00%). "
    "Both models were evaluated using their selected decision thresholds."
)

st.caption(
    "Experimental results on the test set. The thresholds were selected "
    "during experimentation; independent validation is recommended "
    "for a final unbiased comparison."
)

st.markdown("---")

# ==========================================
# 14. PREDICTION HISTORY
# ==========================================

st.markdown("## 📜 Prediction History")

if total > 0:

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    csv = history_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "📥 Download Prediction History",
        data=csv,
        file_name="prediction_history.csv",
        mime="text/csv"
    )

    if st.button("🗑️ Clear History"):
        st.session_state.history = []
        st.rerun()

else:
    st.info("No predictions available yet.")

# ==========================================
# 15. FOOTER
# ==========================================

st.markdown("---")

st.markdown("""
<div style="text-align:center; padding:15px; color:#718096;">
    <p><b>Industrial AI Dashboard</b></p>
    <p>Powered by Random Forest | Streamlit | Python</p>
    <p>Predictive Maintenance Project - AI4I 2020 Dataset</p>
</div>
""", unsafe_allow_html=True)
