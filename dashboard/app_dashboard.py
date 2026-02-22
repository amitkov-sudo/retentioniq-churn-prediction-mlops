import json
import requests
import streamlit as st
import os
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Subscriber Churn Monitoring Dashboard", layout="wide")
st.title("RetentionIQ")

st.sidebar.header("API Status")

try:
    info = requests.get(f"{API_URL}/model-info", timeout=2).json()
    st.sidebar.success("API reachable")
    st.sidebar.write("**Model:**", info["model_path"])
    st.sidebar.write("**Baseline:**", info["baseline_path"])
    st.sidebar.write("**# Features:**", info["n_features"])
except Exception as e:
    st.sidebar.error("API NOT reachable")
    st.sidebar.write(str(e))
    st.stop()

st.divider()

st.subheader("Run an Inquiry")

with st.form("predict_form"):
    c1, c2, c3 = st.columns(3)

    tenure = c1.number_input("Tenure (months)", min_value=0.0, value=12.0)
    MonthlyCharges = c2.number_input("Monthly Charges ($)", min_value=0.0, value=70.35)
    TotalCharges = c3.number_input("Total Charges ($)", min_value=0.0, value=844.2)

    gender = c1.selectbox("Gender", ["Male", "Female"])

    SeniorCitizen_display = c2.selectbox("Senior Citizen", ["No", "Yes"])
    SeniorCitizen = 1 if SeniorCitizen_display == "Yes" else 0

    Partner = c3.selectbox("Partner", ["Yes", "No"])
    Dependents = c1.selectbox("Dependents", ["Yes", "No"])
    PhoneService = c2.selectbox("Phone Service", ["Yes", "No"])
    MultipleLines = c3.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])

    InternetService = c1.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    OnlineSecurity = c2.selectbox("Online Security", ["Yes", "No", "No internet service"])
    OnlineBackup = c3.selectbox("Online Backup", ["Yes", "No", "No internet service"])

    DeviceProtection = c1.selectbox("Device Protection", ["Yes", "No", "No internet service"])
    TechSupport = c2.selectbox("Tech Support", ["Yes", "No", "No internet service"])
    StreamingTV = c3.selectbox("Streaming TV", ["Yes", "No", "No internet service"])

    StreamingMovies = c1.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
    Contract = c2.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    PaperlessBilling = c3.selectbox("Paperless Billing", ["Yes", "No"])

    PaymentMethod = c1.selectbox(
        "Payment Method",
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    )

    submitted = st.form_submit_button("Predict")

payload = {
    "tenure": tenure,
    "MonthlyCharges": MonthlyCharges,
    "TotalCharges": TotalCharges,
    "gender": gender,
    "SeniorCitizen": SeniorCitizen,
    "Partner": Partner,
    "Dependents": Dependents,
    "PhoneService": PhoneService,
    "MultipleLines": MultipleLines,
    "InternetService": InternetService,
    "OnlineSecurity": OnlineSecurity,
    "OnlineBackup": OnlineBackup,
    "DeviceProtection": DeviceProtection,
    "TechSupport": TechSupport,
    "StreamingTV": StreamingTV,
    "StreamingMovies": StreamingMovies,
    "Contract": Contract,
    "PaperlessBilling": PaperlessBilling,
    "PaymentMethod": PaymentMethod,
}

pretty_payload = {
    "Tenure (months)": tenure,
    "Monthly Charges ($)": MonthlyCharges,
    "Total Charges ($)": TotalCharges,
    "Gender": gender,
    "Senior Citizen": SeniorCitizen_display,
    "Partner": Partner,
    "Dependents": Dependents,
    "Phone Service": PhoneService,
    "Multiple Lines": MultipleLines,
    "Internet Service": InternetService,
    "Online Security": OnlineSecurity,
    "Online Backup": OnlineBackup,
    "Device Protection": DeviceProtection,
    "Tech Support": TechSupport,
    "Streaming TV": StreamingTV,
    "Streaming Movies": StreamingMovies,
    "Contract Type": Contract,
    "Paperless Billing": PaperlessBilling,
    "Payment Method": PaymentMethod,
}

if submitted:
    try:
        resp = requests.post(f"{API_URL}/predict", json=payload, timeout=5)
        resp.raise_for_status()
        out = resp.json()

        left, right = st.columns(2)

        with left:
            st.metric("Churn Probability", f"{out['churn_probability']:.3f}")
            pred = int(out["churn_prediction"])
            if pred == 1:
                label = "Churn Likely"
                delta_color = "inverse"
            else:
                label = "Retention Likely"
                delta_color = "normal"
            st.metric("RetentionIQ Evaluation", label, delta=None)

        with right:
            st.subheader("DriftAlertIQ")
            alerts = out.get("drift_alerts", [])
            if alerts:
                st.warning("\n".join(alerts))
            else:
                st.success("No drift alerts")

        st.divider()

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("User Input")
            st.json(pretty_payload)

        with col2:
            st.subheader("Actual JSON Request Sent")
            st.json(payload)

    except Exception as e:
        st.error(f"Prediction failed: {e}")