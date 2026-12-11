# Telco Customer Churn and Revenue Retention Intelligence Dashboard

An interactive decision support dashboard built with Streamlit, Plotly, and Scikit-Learn to estimate customer churn risk, quantify annualized revenue at risk, and prioritize retention outreach for customer success teams.

## Diagnostics Preview

![Telco Customer Churn Diagnostics](ANALYSIS.png)

## Project Overview

This application helps telecom operators identify customers likely to churn, estimate potential annualized revenue at risk, and review a ranked list of high-priority retention targets. It combines real-time customer profile scoring with interactive probability and revenue visuals alongside a searchable list of top retention targets.

## Key Features

* Real-time churn probability scoring across customer demographics, services, contract terms, and billing inputs.
* Risk band classification (`Critical`, `High`, `Medium`, `Low`) with recommended follow-up guidance.
* Annualized revenue at risk and retention priority score calculations (`churn_probability * monthly_charges`).
* Interactive Plotly gauge and revenue comparison charts in the diagnostics view.
* Searchable table and chart for the top 100 high-value retention targets.

## Repository Structure

```text
deploy_app/
├── ANALYSIS.png
├── app.py
├── telco_churn_best_model.joblib
├── top_100_retention_targets.csv
├── requirements.txt
├── runtime.txt
├── .gitignore
└── README.md
