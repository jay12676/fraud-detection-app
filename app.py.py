import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load trained model
model = joblib.load("model.pkl")

st.title("💳 Credit Card Fraud Detection System")

# --- Single transaction input ---
st.header("🔹 Predict a Single Transaction")

# Ask user for feature input
input_features = []
for col in range(30):  # Assuming V1...V28 + Amount + Time
    val = st.text_input(f"Feature {col+1}", "0.0")  # User types value directly
    try:
        val = float(val)
    except ValueError:
        val = 0.0  # default if user leaves blank or types invalid
    input_features.append(val)


if st.button("Predict Transaction"):
    transaction = np.array(input_features).reshape(1, -1)
    pred = model.predict(transaction)[0]
    prob = model.predict_proba(transaction)[0][1]

    st.write("Prediction:", "Fraud ❌" if pred == 1 else "Not Fraud ✅")
    st.write("Fraud Probability:", round(prob, 4))

# --- CSV file upload ---
st.header("📂 Batch Prediction with CSV")

uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.write("Uploaded Data Preview:")
    st.write(data.head())

    if st.button("Predict from CSV"):
        predictions = model.predict(data)
        data["Prediction"] = ["Fraud ❌" if p==1 else "Not Fraud ✅" for p in predictions]
        st.write("Results:")
        st.write(data)
        st.download_button("Download Predictions", data.to_csv(index=False), "predictions.csv")
