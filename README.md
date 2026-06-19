# Telco Churn Prediction (XGBoost)
# cha

This project trains an XGBoost model to predict customer churn for a telecommunications company using a public "Telco Customer Churn" dataset.

Features:
- Data download + loader
- Preprocessing pipeline (encoding + scaling)
- XGBoost training with model + preprocessor saving
- Evaluation (classification report, ROC AUC)
- SHAP explainability

Quick start

1. Create a virtual environment and install dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

2. Train the model (downloads dataset automatically):

```bash
python run_train.py --data-url "https://raw.githubusercontent.com/blastchar/telco-churn/master/WA_Fn-UseC_-Telco-Customer-Churn.csv"
```

3. After training, the model and preprocessor will be saved to `models/`.

Notes and next steps
- Add hyperparameter search (GridSearchCV or Optuna)
- Add a small Flask/FastAPI wrapper for predictions
- Add CI and Dockerfile for reproducibility

License: MIT
