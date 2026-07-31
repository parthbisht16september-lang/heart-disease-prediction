# Heart Disease Prediction App

A machine learning web app that predicts the likelihood of heart disease based on patient clinical data, built end-to-end from data exploration to a deployed interactive interface.

## Overview
This project uses the Heart Failure Prediction Dataset (918 patient records, 12 clinical features) to train a K-Nearest Neighbors classifier, then deploys it as an interactive Streamlit web application where users can input patient details and get an instant prediction.

## Dataset
- **Source:** [Heart Failure Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction) (Kaggle)
- 918 records, 12 features including Age, Sex, Chest Pain Type, Resting BP, Cholesterol, Fasting Blood Sugar, Resting ECG, Max Heart Rate, Exercise-Induced Angina, Oldpeak, and ST Slope

## Approach
1. **Exploratory Data Analysis** — distribution analysis, correlation heatmaps, and class balance checks
2. **Preprocessing** — categorical feature encoding (one-hot encoding), feature scaling with StandardScaler
3. **Model Training** — K-Nearest Neighbors classifier trained on an 80/20 train-test split
4. **Deployment** — trained model, scaler, and feature columns serialized with Pickle and served through a Streamlit interface

## Tech Stack
- Python, Pandas, NumPy
- scikit-learn (KNN, preprocessing, evaluation)
- Streamlit (deployment/UI)
- Matplotlib, Seaborn (visualization)

## How to Run
```bash
pip install streamlit pandas scikit-learn
streamlit run app.py
```

## Project Files
- `HeartDiseasePrediction.ipynb` — full EDA, preprocessing, and model training
- `app.py` — Streamlit web application
- `knn_heart_model.pkl`, `heart_scaler.pkl`, `heart_columns.pkl` — serialized model artifacts
