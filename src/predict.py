from joblib import load
import pandas as pd
from pathlib import Path


def load_model_and_preprocessor(models_dir: str):
    model = load(Path(models_dir) / "xgb_model.joblib")
    pre = load(Path(models_dir) / "preprocessor.joblib")
    return model, pre


def predict(models_dir: str, raw_df: pd.DataFrame):
    model, pre = load_model_and_preprocessor(models_dir)
    X_trans = pre.transform(raw_df)
    proba = model.predict_proba(X_trans)[:, 1]
    return proba


if __name__ == "__main__":
    print("Use predict.predict(models_dir, df) to get churn probabilities")