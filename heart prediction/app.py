from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Heart disease ML demo", page_icon="❤️")

BASE = Path(__file__).resolve().parent


@st.cache_resource
def load_models():
    # Load only pickle files you created or otherwise trust.
    return (
        joblib.load(BASE / "KNN_heart.pkl"),
        joblib.load(BASE / "scaler.pkl"),
        joblib.load(BASE / "columns.pkl"),
    )


st.title("Heart disease ML demo")
st.warning("Educational model demonstration only. It cannot diagnose heart disease.")

try:
    model, scaler, saved_columns = load_models()
except Exception as exc:
    st.error(f"Could not load the model files. Keep all three .pkl files beside app.py. Details: {exc}")
    st.stop()

columns = list(saved_columns)
numeric_columns = list(getattr(scaler, "feature_names_in_", []))
expected_numeric = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]
if numeric_columns != expected_numeric:
    st.error("The scaler columns differ from the five reported training columns.")
    st.stop()
if len(columns) != 15 or len(set(columns)) != 15 or "HeartDisease" in columns:
    st.error("columns.pkl must contain the 15 unique input columns, excluding HeartDisease.")
    st.stop()
if getattr(model, "n_features_in_", None) != len(columns):
    st.error("The model feature count does not match columns.pkl.")
    st.stop()

with st.form("heart_inputs"):
    age = st.number_input("Age", min_value=1, max_value=120, value=40)
    sex = st.selectbox("Sex (dataset category)", ["M", "F"])
    chestpain = st.selectbox("Chest pain type", ["ASY", "ATA", "NAP", "TA"])
    rbp = st.number_input("Resting blood pressure (mm Hg)", min_value=0, value=120)
    chol = st.number_input("Cholesterol (mg/dL)", min_value=0, value=200)
    fastingbs = st.selectbox("Fasting blood sugar above 120 mg/dL?", [0, 1],
                             format_func=lambda x: "Yes" if x else "No")
    ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
    maxhr = st.number_input("Maximum heart rate achieved", min_value=0, value=150)
    angina = st.selectbox("Exercise-induced angina", ["N", "Y"])
    oldpeak = st.number_input("Oldpeak (ST depression)", value=1.0, step=0.1)
    slope = st.selectbox("ST slope", ["Up", "Flat", "Down"])
    submitted = st.form_submit_button("Predict")

if submitted:
    values = {
        "Age": age, "RestingBP": rbp, "Cholesterol": chol,
        "FastingBS": fastingbs, "MaxHR": maxhr, "Oldpeak": oldpeak,
        "Sex_M": int(sex == "M"),
        "ChestPainType_ATA": int(chestpain == "ATA"),
        "ChestPainType_NAP": int(chestpain == "NAP"),
        "ChestPainType_TA": int(chestpain == "TA"),
        "RestingECG_Normal": int(ecg == "Normal"),
        "RestingECG_ST": int(ecg == "ST"),
        "ExerciseAngina_Y": int(angina == "Y"),
        "ST_Slope_Flat": int(slope == "Flat"),
        "ST_Slope_Up": int(slope == "Up"),
    }
    if set(columns) != set(values):
        st.error("Saved columns do not match the expected encoded features.")
        st.stop()
    # Preserve columns.pkl order and scale only the five numeric features.
    raw = pd.DataFrame([values], columns=columns)
    prepared = raw.astype(float)
    prepared[numeric_columns] = scaler.transform(raw[numeric_columns])
    model_names = getattr(model, "feature_names_in_", None)
    if model_names is not None and list(model_names) != columns:
        st.error("Model feature order differs from columns.pkl.")
        st.stop()
    model_input = prepared if model_names is not None else prepared.to_numpy()
    prediction = model.predict(model_input)[0]
    st.write(f"Model predicted class: {prediction}")
    st.caption("Assuming the training labels were 1 = heart disease and 0 = no heart disease.")
    st.info("This result is not a medical diagnosis.")
    with st.expander("View encoded input"):
        st.dataframe(raw)
