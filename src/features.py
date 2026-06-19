import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from joblib import dump
from pathlib import Path


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean common issues in the Telco dataset.

    - strip whitespace from object columns
    - normalize special values like 'No internet service' -> 'No'
    - convert TotalCharges to numeric
    - map binary Yes/No columns to 1/0 where appropriate
    - ensure consistent dtypes
    """
    df = df.copy()

    # Strip whitespace in string columns
    obj_cols = df.select_dtypes(include=["object"]).columns.tolist()
    for c in obj_cols:
        df[c] = df[c].astype(str).str.strip()

    # Replace empty strings and explicit spaces with NA
    df.replace({"": pd.NA, " ": pd.NA}, inplace=True)

    # For specific service columns, map 'No internet service' / 'No phone service' to 'No'
    replace_cols = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "MultipleLines",
    ]
    for c in replace_cols:
        if c in df.columns:
            df[c] = df[c].replace({"No internet service": "No", "No phone service": "No"})

    # TotalCharges may be stored as object with spaces; coerce to numeric
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Map Yes/No object columns to 1/0 (leave others intact)
    for c in df.select_dtypes(include=["object"]).columns.tolist():
        # collect non-null unique values (as strings)
        uniques = [str(x).strip() for x in df[c].dropna().unique()]
        s = set(uniques)
        if s <= {"Yes", "No"}:
            df[c] = df[c].map({"Yes": 1, "No": 0})

    return df


def preprocess_dataframe(df: pd.DataFrame):
    """Preprocess the Telco churn dataframe and return X, y and a fitted preprocessor.

    Calls `clean_dataframe` first, then builds a ColumnTransformer that imputes numeric
    features and OneHot-encodes categorical features.
    """
    df = clean_dataframe(df)

    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    if "Churn" not in df.columns:
        raise ValueError("Expected 'Churn' column in dataframe")

    # Ensure target is numeric 0/1
    if df["Churn"].dtype == object:
        y = df["Churn"].str.strip().map({"Yes": 1, "No": 0})
    else:
        y = df["Churn"].astype(int)

    X = df.drop(columns=["Churn"])  # features

    # Heuristics for numerical vs categorical
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

    # Build transformers
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    def _make_onehot():
        # sklearn changed the OneHotEncoder kwarg name from `sparse` to `sparse_output`.
        # Use whichever is supported by the installed sklearn.
        try:
            return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        except TypeError:
            return OneHotEncoder(handle_unknown="ignore", sparse=False)

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", _make_onehot()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
    )

    # Fit preprocessor
    preprocessor.fit(X)

    return X, y, preprocessor


def save_preprocessor(preprocessor, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    dump(preprocessor, path)


if __name__ == "__main__":
    import pandas as pd
    from data import load_data, download_data, DEFAULT_URL

    data_path = "data/telco_churn.csv"
    download_data(DEFAULT_URL, data_path)
    df = load_data(data_path)
    X, y, pre = preprocess_dataframe(df)
    save_preprocessor(pre, "models/preprocessor.joblib")
    print("Saved preprocessor to models/preprocessor.joblib")