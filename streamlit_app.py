import streamlit as st
import numpy as np
import joblib
import pandas as pd
from tensorflow.keras.models import load_model
from math import floor

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered"
)

page_bg = """
<style>
[data-testid="stAppViewContainer"] {
    background-image: url("https://images.unsplash.com/photo-1529070538774-1843cb3265df");
    background-size: cover;
    background-position: center;
}
[data-testid="stHeader"] {
    background: rgba(0,0,0,0) !important;
    box-shadow: none !important;
}
</style>
"""
st.markdown(page_bg, unsafe_allow_html=True)

st.sidebar.title("📘 Navigation")
page = st.sidebar.radio("", ["Home", "Predict"])
st.sidebar.markdown("---")
st.sidebar.markdown("### 🔗 Useful Links")
st.sidebar.write("[GitHub Repo](https://github.com/EngMoazHany/student-performance-predictor)")
st.sidebar.write("[Kaggle Dataset](https://www.kaggle.com/)")

@st.cache_resource
def load_assets():
    scaler = joblib.load("scaler.pkl")
    try:
        model = load_model("final_best_model.keras", compile=False)
        model.compile(optimizer="adam", loss="mse", metrics=["mae"])
        model_type = "keras"
    except:
        model = joblib.load("final_best_model.pkl")
        model_type = "sklearn"
    return model, scaler, model_type

model, scaler, model_type = load_assets()

if page == "Home":
    st.markdown(
        """
        <div style='
            background:rgba(255,255,255,0.92);
            padding:40px 55px;
            border-radius:25px;
            max-width:900px;
            margin:auto;
            margin-top:80px;
            box-shadow:0 6px 20px rgba(0,0,0,0.3);
            font-family:Arial;
        '>

        <h2 style='color:#4a90e2;'>📌 About the Project</h2>

        <p style='font-size:17px; color:#333;'>
            This interactive ML tool predicts a student's academic 
            <b>Performance Index</b> using a Kaggle dataset and neural networks.
        </p>

        <p style='font-size:17px; color:#333;'>
            The model analyzes various factors such as:
        </p>

        <ul style='font-size:17px; color:#333; line-height:1.7;'>
            <li>Daily study hours</li>
            <li>Previous academic performance</li>
            <li>Sleep duration & quality</li>
            <li>Extracurricular activities</li>
            <li>Number of practiced sample papers</li>
        </ul>

        <h2 style='color:#4a90e2;'>🔧 Technologies Used</h2>

        <ul style='font-size:17px; color:#333; line-height:1.7;'>
            <li>Neural Networks (TensorFlow Keras)</li>
            <li>Streamlit for Web UI</li>
            <li>Scikit-Learn StandardScaler</li>
            <li>Python • Numpy • Pandas • Joblib</li>
            <li>EarlyStopping • Dropout • LR Scheduler</li>
            <li>ModelCheckpoint (best model saving)</li>
        </ul>

        </div>
        """,
        unsafe_allow_html=True
    )

if page == "Predict":

    st.markdown("""
    <h1 style='text-align:center; color:white; text-shadow:2px 2px 5px black'>
        🔮 Predict Student Performance
    </h1>""", unsafe_allow_html=True)

    st.markdown("""
    <style>
        input, select {
            background-color: rgba(0,0,0,0.65) !important;
            color: white !important;
            border: 1.5px solid #4a90e2 !important;
            padding: 10px !important;
            border-radius: 10px !important;
        }
        label {
            color: white !important;
            font-size: 18px !important;
            font-weight: 700 !important;
        }
    </style>
    """, unsafe_allow_html=True)

    hours = st.number_input("📘 Hours Studied", 0.0, 24.0, 5.0)
    prev = st.number_input("📊 Previous Scores (%)", 0.0, 100.0, 80.0)
    extra = st.selectbox("🎭 Extracurricular Activities", ["Yes", "No"])
    sleep = st.number_input("😴 Sleep Hours", 0.0, 12.0, 7.0)
    papers = st.number_input("📄 Sample Papers Practiced", 0, 20, 3)

    extra_value = 1 if extra == "Yes" else 0

    if st.button("🎓 Predict Now!", use_container_width=True):
        X = np.array([[hours, prev, extra_value, sleep, papers]])
        try:
            X_scaled = scaler.transform(X)
            if model_type == "keras":
                pred = model.predict(X_scaled)[0][0]
            else:
                pred = model.predict(X_scaled)[0]
            #st.success(f"✅ Predicted Performance Index: **{floor(pred)}**")
            st.success(f"✅ Predicted Performance Index: **{pred:.2f}**")
        except Exception as e:
            st.error("❌ Error: Input shape does not match model or scaler.")
            st.code(str(e))

st.markdown("""
    <br><br>
    <div style='text-align:center; color:white; text-shadow:1px 1px 3px black;'>
        © 2025 — Developed by <b>M.A.M.A Team</b> 💙🔥
    </div>
""", unsafe_allow_html=True)
