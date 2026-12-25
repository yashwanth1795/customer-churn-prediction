
import streamlit as st
import pandas as pd
import joblib

model = joblib.load("simple_churn_model.pkl")

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="👤",
    layout="centered"
)

st.title("👤 Customer Churn Prediction")
st.write("Find out whether a customer is likely to leave.")

st.divider()

st.subheader("Customer Details")

senior = st.selectbox(
    "Is the customer a senior citizen?",
    ["No", "Yes"]
)

tenure = st.slider(
    "How many months has the customer stayed?",
    0, 72, 12
)

monthly = st.number_input(
    "Monthly bill amount",
    min_value=0.0,
    value=70.0
)

contract = st.selectbox(
    "Contract type",
    ["Month-to-month", "One year", "Two year"]
)

internet = st.selectbox(
    "Internet service",
    ["DSL", "Fiber optic", "No"]
)

support = st.selectbox(
    "Does the customer have technical support?",
    ["Yes", "No", "No internet service"]
)

st.divider()

if st.button("🔍 Predict Customer Churn", use_container_width=True):

    customer = pd.DataFrame([{
        "SeniorCitizen": 1 if senior == "Yes" else 0,
        "tenure": tenure,
        "MonthlyCharges": monthly,
        "Contract": contract,
        "InternetService": internet,
        "TechSupport": support
    }])

    prediction = model.predict(customer)[0]
    probability = model.predict_proba(customer)[0][1]

    st.subheader("Prediction Result")

    st.metric("Churn Probability", f"{probability * 100:.2f}%")

    if prediction == 1:
        st.error("⚠️ Customer is likely to leave!")
    else:
        st.success("✅ Customer is likely to stay!")

    st.progress(float(probability))
