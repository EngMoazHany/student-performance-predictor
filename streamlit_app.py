import streamlit as st
import numpy as np
import joblib
from tensorflow.keras.models import load_model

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
st.sidebar.write("- GitHub Repo")
st.sidebar.write("- Project Report")
st.sidebar.write("- Dataset Source")

model = load_model("student_nn_model.keras", compile=False)
model.compile(optimizer="adam", loss="mse", metrics=["mae"])

scaler = joblib.load("scaler.pkl")

if page == "Home":
    st.markdown(
        """
        <div style='
            background:rgba(255,255,255,0.92);
            padding:40px 55px;
            border-radius:25px;
            width:100%;
            max-width:900px;
            margin:auto;
            margin-top:80px;
            box-shadow:0 6px 20px rgba(0,0,0,0.3);
            font-family:Arial;
        '>

        <h2 style='color:#4a90e2; margin-bottom:15px;'>📌 About the Project</h2>

        <p style='font-size:17px; color:#333;'>
            This interactive tool predicts a student's academic 
            <b>Performance Index</b> using Machine Learning and Neural Networks.  
            It analyzes multiple behavioral and academic factors, including:
        </p>

        <ul style='font-size:17px; color:#333; line-height:1.7;'>
            <li>Daily study hours</li>
            <li>Previous academic performance</li>
            <li>Sleep duration & quality</li>
            <li>Engagement in extracurricular activities</li>
            <li>Number of practiced sample papers</li>
        </ul>

        <p style='font-size:17px; color:#333;'>
            The goal of this tool is to provide students with smart,
            <b>data-driven insights</b> to help them improve their
            study effectiveness and academic outcomes.
        </p>

        <h2 style='color:#4a90e2; margin-top:25px;'>🔧 Technologies Used</h2>

        <ul style='font-size:17px; color:#333; line-height:1.7;'>
            <li>Neural Networks (TensorFlow Keras)</li>
            <li>Streamlit UI Components</li>
            <li>Scikit-Learn StandardScaler</li>
            <li>Python • Numpy • Pandas • Joblib</li>
            <li>Optimizers: Adam • RMSProp • SGD</li>
            <li>Model Enhancements:
                Dropout • EarlyStopping • LR Scheduler
            </li>
            <li>Model Saving in .keras format</li>
        </ul>

        </div>
        """,
        unsafe_allow_html=True
    )

if page == "Predict":

    st.markdown("""
    <h1 style='text-align:center; color:white; text-shadow:2px 2px 5px black'>
        🔮 Predict Student Performance
    </h1><br>
    """, unsafe_allow_html=True)

    with st.container():
        st.markdown(
            """
           <style>

input, select, textarea {
    background-color: rgba(0,0,0,0.65) !important;
    color: white !important;
    border: 1.5px solid #4a90e2 !important;
    padding: 10px !important;
    border-radius: 10px !important;
}

div[data-baseweb="select"] > div {
    background-color: rgba(0,0,0,0.65) !important;
    color: white !important;
    border-radius: 10px !important;
    border: 1.5px solid #4a90e2 !important;
}

label {
    color: #ffffff !important;
    font-size: 20px !important;
    font-weight: 700 !important;
    margin-bottom: 8px !important;
}

input, select {
    font-size: 18px !important;
    font-weight: 600 !important;
    background-color: rgba(0,0,0,0.55) !important;
    color: white !important;
    border: 2px solid #4a90e2 !important;
    border-radius: 10px !important;
    padding: 10px !important;
}

div[data-baseweb="select"] * {
    background-color: rgba(0,0,0,0.55) !important;
    color: white !important;
    font-size: 18px !important;
    border-radius: 10px !important;
}
</style>
            """,
            unsafe_allow_html=True
        )

        hours = st.number_input("📘 Hours Studied", 0.0, 24.0, 5.0)
        prev = st.number_input("📊 Previous Scores (%)", 0.0, 100.0, 80.0)
        papers = st.number_input("📄 Sample Papers Practiced", 0, 20, 3)
        extra = st.selectbox("🎭 Extracurricular Activities", ["Yes", "No"])
        sleep = st.number_input("😴 Sleep Hours", 0.0, 12.0, 7.0)

        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    extra_value = 1 if extra == "Yes" else 0

    if st.button("🎓 Predict Now!", use_container_width=True):
        X = np.array([[hours, prev, extra_value, sleep, papers]])
        X_scaled = scaler.transform(X)
        pred = model.predict(X_scaled)[0][0]
        st.success(f"✅ Predicted Performance Index: **{pred:.2f}**")

st.markdown("""
    <br><br>
    <div style='text-align:center; color:white; text-shadow:1px 1px 3px black;'>
        © 2025 — Developed by <b>M.A.M.A team</b> 💙🔥
    </div>
""", unsafe_allow_html=True)
