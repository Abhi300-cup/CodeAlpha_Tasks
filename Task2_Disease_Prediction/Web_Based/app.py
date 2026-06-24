import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -----------------------------
# Load Model Files
# -----------------------------
model = joblib.load("../heart_disease_model.pkl")
scaler = joblib.load("../scaler.pkl")
model_columns = joblib.load("../model_columns.pkl")

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

st.title("❤️ Heart Disease Prediction System")
st.markdown("Predict whether a person is at risk of heart disease.")

# -----------------------------
# User Inputs
# -----------------------------

st.sidebar.header("Patient Information")

age = st.sidebar.slider("Age", 20, 100, 50)

sex = st.sidebar.selectbox(
    "Sex",
    ["Female", "Male"]
)

chest_pain_type = st.sidebar.selectbox(
    "Chest Pain Type",
    ["ATA", "NAP", "ASY", "TA"]
)

resting_bp = st.sidebar.number_input(
    "Resting Blood Pressure",
    min_value=80,
    max_value=250,
    value=120
)

cholesterol = st.sidebar.number_input(
    "Cholesterol",
    min_value=0,
    max_value=700,
    value=200
)

fasting_blood_sugar = st.sidebar.selectbox(
    "Fasting Blood Sugar > 120 mg/dl",
    ["No", "Yes"]
)

rest_ecg = st.sidebar.selectbox(
    "Rest ECG",
    ["Normal", "ST", "LVH"]
)

max_heart_rate = st.sidebar.number_input(
    "Maximum Heart Rate",
    min_value=50,
    max_value=250,
    value=150
)

exercise_induced_angina = st.sidebar.selectbox(
    "Exercise Induced Angina",
    ["No", "Yes"]
)

oldpeak = st.sidebar.number_input(
    "Old Peak",
    min_value=0.0,
    max_value=10.0,
    value=1.0
)

slope = st.sidebar.selectbox(
    "Slope",
    ["Up", "Flat", "Down"]
)

vessels = st.sidebar.selectbox(
    "Colored Vessels",
    ["0", "1", "2", "3"]
)

thalassemia = st.sidebar.selectbox(
    "Thalassemia",
    ["Normal", "Fixed Defect", "Reversible Defect"]
)

# -----------------------------
# Prepare Input Data
# -----------------------------

input_dict = {
    "age": age,
    "resting_blood_pressure": resting_bp,
    "cholesterol": cholesterol,
    "max_heart_rate_achieved": max_heart_rate,
    "oldpeak": oldpeak,
    "sex": 1 if sex == "Male" else 0,
    "fasting_blood_sugar": 1 if fasting_blood_sugar == "Yes" else 0,
    "exercise_induced_angina": 1 if exercise_induced_angina == "Yes" else 0,
}

input_df = pd.DataFrame([input_dict])

# -----------------------------
# One Hot Encoding
# -----------------------------

categorical_values = {
    "chest_pain_type": chest_pain_type,
    "rest_ecg": rest_ecg,
    "slope": slope,
    "vessels_colored_by_flourosopy": vessels,
    "thalassemia": thalassemia
}

for feature, value in categorical_values.items():
    col_name = f"{feature}_{value}"
    input_df[col_name] = 1

# Match training columns
for col in model_columns:
    if col not in input_df.columns:
        input_df[col] = 0

input_df = input_df[model_columns]

# Scale Data
scaled_input = scaler.transform(input_df)

# -----------------------------
# Prediction
# -----------------------------

if st.button("Predict"):

    prediction = model.predict(scaled_input)[0]
    probability = model.predict_proba(scaled_input)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠️ High Risk of Heart Disease")
    else:
        st.success("✅ Low Risk of Heart Disease")

    st.write(f"### Probability: {probability:.2%}")

    st.progress(float(probability))

# -----------------------------
# Footer
# -----------------------------

st.markdown("---")
st.markdown(
    "Developed using Streamlit, Scikit-Learn and Machine Learning"
)
