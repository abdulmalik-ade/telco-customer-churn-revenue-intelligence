import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(
    page_title="Telco Customer Churn & Revenue Retention Intelligence",
    page_icon="📊",
    layout="wide",
)

MODEL_PATH = "telco_churn_best_model.joblib"
TARGETS_PATH = "top_100_retention_targets.csv"


@st.cache_resource(show_spinner="Loading churn model into memory...")
def load_model(path: str):
    return joblib.load(path)


@st.cache_data(show_spinner="Loading retention targets...")
def load_targets(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def predict_churn_cached(_model, payload_dict: dict) -> float:
    df_input = pd.DataFrame([payload_dict])
    proba = _model.predict_proba(df_input)
    return float(proba[0][1])


def tenure_band(months: int) -> str:
    if months <= 6:
        return "0-6 Months"
    elif months <= 12:
        return "7-12 Months"
    elif months <= 24:
        return "13-24 Months"
    elif months <= 48:
        return "25-48 Months"
    return "49+ Months"


def classify_risk(prob: float):
    if prob >= 0.75:
        return "Critical", "#ef4444", "Immediate outreach: high probability of churning soon."
    elif prob >= 0.50:
        return "High", "#f59e0b", "Priority follow-up: strong churn risk; review contract or support."
    elif prob >= 0.25:
        return "Medium", "#3b82f6", "Monitor & engage: moderate risk; check service fit and billing."
    return "Low", "#10b981", "Healthy account: low predicted churn risk under current profile."


try:
    model = load_model(MODEL_PATH)
    targets_df = load_targets(TARGETS_PATH)
except Exception as e:
    st.error(f"Error loading model or data artifacts: {e}")
    st.stop()

# Header
st.title("📡 Telco Customer Churn & Revenue Retention Intelligence")
st.caption(
    "Interactive decision-support dashboard for real-time churn scoring, annualized revenue-at-risk estimation, and retention target prioritization."
)

# Quick top-level summary strip from retention dataset
top_col1, top_col2, top_col3 = st.columns(3)
top_col1.metric("Retention Target List", f"{len(targets_df):,} Customers")
if "MonthlyCharges" in targets_df.columns:
    top_col2.metric("Target Monthly Revenue", f"${targets_df['MonthlyCharges'].sum():,.2f}")
    top_col3.metric("Target Annualized Revenue", f"${(targets_df['MonthlyCharges'].sum() * 12):,.2f}")
else:
    top_col2.metric("Model Status", "Cached & Ready")
    top_col3.metric("Risk Tiers", "4 Bands")

st.divider()

tab1, tab2 = st.tabs([
    "🔮 Real-Time Churn Predictor",
    "🎯 Top Retention Targets (Revenue-at-Risk)",
])

# =============================================================================
# TAB 1: REAL-TIME CHURN PREDICTOR & INTERACTIVE VISUALS
# =============================================================================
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
        PaymentMethod = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )

    st.subheader("Financial Inputs")
    col_fin1, col_fin2, col_fin3 = st.columns(3)
    with col_fin1:
        MonthlyCharges = st.number_input("Monthly Charges ($)", min_value=10.0, max_value=150.0, value=70.0, step=1.0)
    with col_fin2:
        TotalCharges = st.number_input("Total Charges ($)", min_value=10.0, max_value=10000.0, value=840.0, step=10.0)
    with col_fin3:
        AnnualizedRevenue = MonthlyCharges * 12
        st.metric("Projected Annualized Revenue", f"${AnnualizedRevenue:,.2f}")

    TenureBand = tenure_band(tenure)

    payload = {
        "gender": gender,
        "SeniorCitizen": int(SeniorCitizen),
        "Partner": Partner,
        "Dependents": Dependents,
        "tenure": int(tenure),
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
        "MonthlyCharges": float(MonthlyCharges),
        "TotalCharges": float(TotalCharges),
        "AnnualizedRevenue": float(AnnualizedRevenue),
        "TenureBand": TenureBand,
    }

    run_clicked = st.button("Run Churn Diagnosis", type="primary", use_container_width=True)

    if run_clicked:
        st.session_state["last_prediction"] = predict_churn_cached(model, payload)
        st.session_state["last_payload"] = payload

    if "last_prediction" in st.session_state:
        prob = st.session_state["last_prediction"]
        snap = st.session_state["last_payload"]
        risk_band, color, action_note = classify_risk(prob)
        snap_annual_rev = snap["AnnualizedRevenue"]
        annual_risk = snap_annual_rev if risk_band in ["Critical", "High"] else 0.0
        retention_priority = prob * snap["MonthlyCharges"]

        st.divider()
        st.subheader("Analysis Diagnostics")

        res1, res2, res3, res4 = st.columns(4)
        res1.metric("Predicted Churn Probability", f"{prob:.1%}")
        res2.metric("Risk Band", risk_band)
        res3.metric("Annualized Revenue at Risk", f"${annual_risk:,.2f}")
        res4.metric("Retention Priority Score", f"{retention_priority:.2f}")

        st.info(f"**Recommended Action ({risk_band}):** {action_note}")

        # Interactive Gauge + Revenue Breakdown Charts
        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=round(prob * 100, 1),
                    number={"suffix": "%"},
                    title={"text": "Churn Probability Meter"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": color},
                        "steps": [
                            {"range": [0, 25], "color": "rgba(16, 185, 129, 0.15)"},
                            {"range": [25, 50], "color": "rgba(59, 130, 246, 0.15)"},
                            {"range": [50, 75], "color": "rgba(245, 158, 11, 0.18)"},
                            {"range": [75, 100], "color": "rgba(239, 68, 68, 0.22)"},
                        ],
                    },
                )
            )
            fig_gauge.update_layout(height=300, margin=dict(t=40, b=10, l=20, r=20))
            st.plotly_chart(fig_gauge, use_container_width=True)

        with chart_col2:
            rev_df = pd.DataFrame({
                "Metric": ["Monthly Charges", "Annualized Revenue", "Annualized Revenue at Risk"],
                "Amount ($)": [snap["MonthlyCharges"], snap_annual_rev, annual_risk],
            })
            fig_rev = px.bar(
                rev_df,
                x="Metric",
                y="Amount ($)",
                color="Metric",
                text_auto="$.2f",
                title="Customer Value vs. Annualized Revenue at Risk",
            )
            fig_rev.update_layout(showlegend=False, height=300, margin=dict(t=40, b=20, l=20, r=20))
            st.plotly_chart(fig_rev, use_container_width=True)

# =============================================================================
# TAB 2: TOP RETENTION TARGETS & PORTFOLIO CHARTS
# =============================================================================
with tab2:
    st.subheader("High-Value Customers Scheduled for Direct Customer Success Outreach")
    st.markdown("Top 100 strategic customers ranked by retention priority.")

    search_query = st.text_input("Filter targets by Customer ID:")

    filtered_targets = targets_df.copy()
    if search_query and "customerID" in filtered_targets.columns:
        filtered_targets = filtered_targets[
            filtered_targets["customerID"].astype(str).str.contains(search_query, case=False, na=False)
        ]

    # Optional interactive chart if numeric columns exist in top_100_retention_targets.csv
    numeric_cols = [c for c in ["MonthlyCharges", "tenure", "TotalCharges"] if c in filtered_targets.columns]
    if "customerID" in filtered_targets.columns and "MonthlyCharges" in filtered_targets.columns and not filtered_targets.empty:
        top_chart_df = filtered_targets.head(15)
        fig_targets = px.bar(
            top_chart_df,
            x="customerID",
            y="MonthlyCharges",
            title="Top 15 Filtered Retention Targets by Monthly Charges ($)",
            labels={"customerID": "Customer ID", "MonthlyCharges": "Monthly Charges ($)"},
        )
        fig_targets.update_layout(height=320, margin=dict(t=40, b=20, l=20, r=20))
        st.plotly_chart(fig_targets, use_container_width=True)

    st.dataframe(filtered_targets, use_container_width=True)
