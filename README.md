# 📡 Telco Customer Churn & Revenue Retention Intelligence Dashboard

An interactive Decision Support System (DSS) built with Streamlit and Scikit-Learn to predict customer churn risk, visualize metrics, and prioritize customer retention strategies for customer success teams.

## 🚀 Project Overview

This application helps telco operators identify at-risk customers, calculate potential annualized revenue-at-risk, and access a curated lists of high-priority retention targets based on custom ML models.

## 📁 System Directory Structure

```
deploy_app/
├── app.py                            # Streamlit Dashboard App
├── telco_churn_best_model.joblib      # Serialized Logistic Regression Model
├── top_100_retention_targets.csv      # Top 100 high-value retention targets
├── requirements.txt                  # Python dependency list
├── runtime.txt                       # Target Python environment specification
├── .gitignore                        # Standard Git ignore configurations
└── README.md                         # Project documentation (this file)
```

## 🛠️ Local Installation & Setup

To run this dashboard locally, follow these steps:

1. **Clone or navigate** to the deployment directory:
   ```bash
   cd deploy_app
   ```

2. **Create a virtual environment** and activate it:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows, use `venv\\Scripts\\activate`
   ```

3. **Install the required packages**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the Streamlit dashboard**:
   ```bash
   streamlit run app.py
   ```

## ☁️ Deployment on Render

This codebase is optimized for seamless deployment as a **Web Service** on [Render](https://render.com/):

- **Build Command**: `pip install -r requirements.txt`
- **Start Command**: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
- **Environment Runtime**: `Python` (using version specified in `runtime.txt`)
