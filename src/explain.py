from joblib import load
import shap
from pathlib import Path
import matplotlib.pyplot as plt


def plot_shap_summary(models_dir: str, background_sample=100):
    model = load(Path(models_dir) / "xgb_model.joblib")
    pre = load(Path(models_dir) / "preprocessor.joblib")

    # We need original features to compute shap values; assume that a sample is saved or provide user instructions.
    raise NotImplementedError(
        "This helper expects a dataset to compute SHAP values; call shap explainer with sample features." 
    )


if __name__ == "__main__":
    print("See module docstring for usage")