Data Analysis Key Findings
Deployment Directory Setup: Constructed a clean, production-ready directory (deploy_app) containing all essential files including app.py for the interactive dashboard, the serialized model telco_churn_best_model.joblib, and a pre-computed outreach file top_100_retention_targets.csv.
Robust Core Dashboard (app.py): Built an interactive Streamlit application supporting real-time manual inputs (sliders and dropdowns) for churn predictions, batch risk calculations, and visualizations displaying key revenue metrics and risk distributions.
Production Dependencies & Runtime: Configured clean dependency files utilizing exact versioning targets, specifically utilizing requirements.txt (including Streamlit, Scikit-Learn, Pandas, Numpy, Joblib, and Plotly) and runtime.txt specifying Python version 3.10.12.
Standardized Repository Hygiene: Created a Git configuration with a .gitignore template to restrict system-specific files, python cache directories, and virtual environments from leaking into public repositories.
Insights or Next Steps
Integrate Real-Time Feedback Loop: Connect the application's interactive prediction outputs directly to a customer relationship management (CRM) database to automatically trigger retention workflows for high-risk customers.
Model Monitoring: Implement logging in the production Streamlit app to track prediction requests and monitor for data drift over time, signaling when the underlying serialized model needs to be retrained.
