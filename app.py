import streamlit as st
import pandas as pd
import pickle

model = pickle.load(open('knn_heart_model.pkl','rb'))
scaler = pickle.load(open('heart_scaler.pkl','rb'))
columns = pickle.load(open('heart_columns.pkl','rb'))

st.title("Heart Disease Prediction App")
st.write("Enter patient details to predict heart disease risk")

age = st.number_input("Age", 20, 100, 50)
sex = st.selectbox("Sex", ["M","F"])
chest_pain = st.selectbox("Chest Pain Type", ["ATA","NAP","ASY","TA"])
resting_bp = st.number_input("Resting BP", 80, 200, 120)
cholesterol = st.number_input("Cholesterol", 100, 600, 200)
fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0,1])
resting_ecg = st.selectbox("Resting ECG", ["Normal","ST","LVH"])
max_hr = st.number_input("Max Heart Rate", 60, 220, 150)
exercise_angina = st.selectbox("Exercise Induced Angina", ["Y","N"])
oldpeak = st.number_input("Oldpeak", 0.0, 10.0, 1.0)
st_slope = st.selectbox("ST Slope", ["Up","Flat","Down"])

if st.button("Predict"):
    input_df = pd.DataFrame([[age, sex, chest_pain, resting_bp, cholesterol,
                               fasting_bs, resting_ecg, max_hr, exercise_angina,
                               oldpeak, st_slope]],
        columns=['Age','Sex','ChestPainType','RestingBP','Cholesterol','FastingBS',
                  'RestingECG','MaxHR','ExerciseAngina','Oldpeak','ST_Slope'])

    input_encoded = pd.get_dummies(input_df)
    input_encoded = input_encoded.reindex(columns=columns, fill_value=0)
    input_scaled = scaler.transform(input_encoded)

    prediction = model.predict(input_scaled)
    result = "⚠️ Heart Disease Detected" if prediction[0]==1 else "✅ No Heart Disease Detected"
    st.subheader(result)