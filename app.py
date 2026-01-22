import streamlit as st
import joblib
import numpy as np

# Load the trained model
model = joblib.load('heart_disease_model.pkl')

# Page configuration
st.set_page_config(page_title="Heart Disease Predictor", layout="centered")

# Title and Description
st.title("❤️ Heart Disease Prediction Pro")
st.write("Enter the patient's clinical parameters below to predict the risk of heart disease.")

# Create two columns for inputs
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=1, max_value=120, value=50)
    sex = st.selectbox("Sex", options=[(1, "Male"), (0, "Female")], format_func=lambda x: x[1])[0]
    cp = st.selectbox("Chest Pain Type", options=[0, 1, 2, 3], help="0: Typical Angina, 1: Atypical Angina, 2: Non-anginal Pain, 3: Asymptomatic")
    trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=50, max_value=250, value=120)
    chol = st.number_input("Serum Cholestoral (mg/dl)", min_value=100, max_value=600, value=200)
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", options=[(1, "True"), (0, "False")], format_func=lambda x: x[1])[0]

with col2:
    restecg = st.selectbox("Resting ECG Results", options=[0, 1, 2])
    thalach = st.number_input("Maximum Heart Rate Achieved", min_value=50, max_value=250, value=150)
    exang = st.selectbox("Exercise Induced Angina", options=[(1, "Yes"), (0, "No")], format_func=lambda x: x[1])[0]
    oldpeak = st.number_input("ST Depression (Oldpeak)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
    slope = st.selectbox("Slope of Peak Exercise ST", options=[0, 1, 2])
    ca = st.selectbox("Number of Major Vessels (0-3)", options=[0, 1, 2, 3])
    thal = st.selectbox("Thalassemia (Thal)", options=[1, 2, 3], help="1: Normal, 2: Fixed Defect, 3: Reversable Defect")

# Prediction Logic
if st.button("Predict Results", use_container_width=True):
    # Arrange features in the exact order the model expects
    features = np.array([age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]).reshape(1, -1)
    
    # Make prediction
    prediction = model.predict(features)
    probability = model.predict_proba(features)

    st.divider()

    if prediction[0] == 1:
        st.error(f"### Result: High Risk of Heart Disease")
        st.write(f"The model is **{np.max(probability)*100:.2f}%** confident in this prediction.")
    else:
        st.success(f"### Result: Low Risk / Healthy")
        st.write(f"The model is **{np.max(probability)*100:.2f}%** confident in this prediction.")

    # Health Tip
    st.info("Note: This is a machine learning demo and should not be used for actual medical diagnosis.")