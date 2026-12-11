import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Telco Customer Churn & Revenue Retention Intelligence",
    page_icon="📊",
    layout="wide"
)

# Load assets
@st.cache_resource
def load_model():
    return joblib.load("telco_churn_best_model.joblib")

@st.cache_data
def load_targets():
    return pd.read_csv("top_100_retention_targets.csv")

try:
    model = load_model()
    targets_df = load_targets()
except Exception as e:
    st.error(f"Error loading model or data artifacts: {e}")
    st.stop()

st.title("📡 Telco Customer Churn & Revenue Retention Intelligence")
st.markdown("This interactive DSS dashboard allows customer success teams to predict real-time customer churn risks, quantify annualized revenue-at-risk, and explore high-priority retention targets.")

tab1, tab2 = st.tabs(["🔮 Real-Time Churn Predictor", "🎯 Top Retention Targets (Revenue-at-Risk)"])

with tab1:
    st.subheader("Customer Demographics & Services")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        SeniorCitizen = st.selectbox("Senior Citizen (1=Yes, 0=No)", [0, 1])
        Partner = st.selectbox("Has Partner", ["Yes", "No"])
        Dependents = st.selectbox("Has Dependents", ["Yes", "No"])
        tenure = st.slider("Tenure (Months)", min_value=1, max_value=72, value=12)

    with col2:
        PhoneService = st.selectbox("Phone Service", ["Yes", "No"])
        MultipleLines = st.selectbox("Multiple Lines", ["No phone service", "No", "Yes"])
        InternetService = st.selectbox("Internet Service Type", ["Fiber optic", "DSL", "No"])
        OnlineSecurity = st.selectbox("Online Security Service", ["No", "Yes", "No internet service"])
        OnlineBackup = st.selectbox("Online Backup Service", ["No", "Yes", "No internet service"])
        DeviceProtection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])

    with col3:
        TechSupport = st.selectbox("Tech Support Plan", ["No", "Yes", "No internet service"])
        StreamingTV = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        StreamingMovies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
        Contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        PaperlessBilling = st.selectbox("Paperless Billing", ["Yes", "No"])
        PaymentMethod = st.selectbox("Payment Method", [
            "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
        ])
        
    st.subheader("Financial Inputs")
    col_fin1, col_fin2 = st.columns(2)
    with col_fin1:
        MonthlyCharges = st.number_input("Monthly Charges ($)", min_value=10.0, max_value=150.0, value=70.0, step=1.0)
    with col_fin2:
        TotalCharges = st.number_input("Total Charges ($)", min_value=10.0, max_value=10000.0, value=840.0, step=10.0)

    AnnualizedRevenue = MonthlyCharges * 12
    
    def tenure_band(x):
        if x <= 6:
            return "0-6 Months"
        elif x <= 12:
            return "7-12 Months"
        elif x <= 24:
            return "13-24 Months"
        elif x <= 48:
            return "25-48 Months"
        return "49+ Months"
    
    TenureBand = tenure_band(tenure)

    input_data = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": SeniorCitizen,
        "Partner": Partner,
        "Dependents": Dependents,
        "tenure": tenure,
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
        "MonthlyCharges": MonthlyCharges,
        "TotalCharges": TotalCharges,
        "AnnualizedRevenue": AnnualizedRevenue,
        "TenureBand": TenureBand
    }])

    if st.button("Run Churn Diagnosis", use_container_width=True):
        prob = model.predict_proba(input_data)[0][1]
        
        if prob >= 0.75:
            risk_band = "Critical"
            color = "#ea4335"
        elif prob >= 0.50:
            risk_band = "High"
            color = "#fbbc05"
        elif prob >= 0.25:
            risk_band = "Medium"
            color = "#4285f4"
        else:
            risk_band = "Low"
            color = "#34a853"

        annual_risk = AnnualizedRevenue if risk_band in ["Critical", "High"] else 0.0
        retention_priority = prob * MonthlyCharges

        st.markdown("--- ")
        st.subheader("Analysis Diagnostics")
        
        res1, res2, res3 = st.columns(3)
        with res1:
            st.metric(label="Predicted Churn Probability", value=f"{prob:.1%}")
        with res2:
            st.markdown(f"### Risk Band: <span style='color:{color}; font-weight:bold;'>{risk_band}</span>", unsafe_allow_html=True)
        with res3:
            st.metric(label="Annualized Revenue at Risk", value=f"${annual_risk:,.2f}")

        st.metric(label="Retention Priority Score (Higher = More Urgent Target)", value=f"{retention_priority:.2f}")

with tab2:
    st.subheader("High-Value Customers Scheduled for Direct Customer Success Outreach")
    st.markdown("This lists the top 100 strategic customers generated by the retention prioritize score.")
    
    search_query = st.text_input("Filter targets by Customer ID:")
    
    filtered_targets = targets_df
    if search_query:
        filtered_targets = targets_df[targets_df["customerID"].str.contains(search_query, case=False, na=False)]
        
    st.dataframe(filtered_targets, use_container_width=True)
