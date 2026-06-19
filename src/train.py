from pathlib import Path
from joblib import dump
import json
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from xgboost import XGBClassifier


def train_and_save(preprocessor, X, y, output_dir: str, test_size=0.2, random_state=42):
    """Train an XGBoost classifier, save model and preprocessor, and return evaluation metrics."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Transform features
    X_trans = preprocessor.transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_trans, y, test_size=test_size, random_state=random_state, stratify=y
    )

    model = XGBClassifier(use_label_encoder=False, eval_metric="logloss", n_jobs=4)
    model.fit(X_train, y_train)

    # predictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }

    # Save model and metrics
    dump(model, Path(output_dir) / "xgb_model.joblib")
    dump(preprocessor, Path(output_dir) / "preprocessor.joblib")

    with open(Path(output_dir) / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    from data import load_data, download_data, DEFAULT_URL
    from features import preprocess_dataframe, save_preprocessor

    data_path = "data/telco_churn.csv"
    download_data(DEFAULT_URL, data_path)
    df = load_data(data_path)
    X, y, pre = preprocess_dataframe(df)
    metrics = train_and_save(pre, X, y, output_dir="models")
    print("Training complete. Metrics:\n", metrics)
