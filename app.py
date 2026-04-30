import streamlit as st
import numpy as np
import pickle

# Load model
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.title("Customer Segmentation App")

st.write("Enter customer details:")

# Inputs
income = st.number_input("Annual Income")
purchase = st.number_input("Purchase Amount")
frequency = st.number_input("Purchase Frequency")
loyalty = st.number_input("Loyalty Score")

if st.button("Predict Cluster"):
    data = np.array([[income, purchase, frequency, loyalty]])
    data_scaled = scaler.transform(data)

    prediction = model.predict(data_scaled)

    st.success(f"Customer belongs to Cluster: {prediction[0]}")