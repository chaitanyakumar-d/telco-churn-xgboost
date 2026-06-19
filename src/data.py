import os
import requests
import pandas as pd
from pathlib import Path

# Use a raw CSV mirror by default so `download_data` fetches a CSV file directly.
DEFAULT_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
)


def download_data(url: str, dest_path: str) -> str:
    """Download CSV from url and save to dest_path (returns local path)."""
    Path(dest_path).parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(url)
    r.raise_for_status()
    with open(dest_path, "wb") as f:
        f.write(r.content)
    return dest_path


def load_data(path: str) -> pd.DataFrame:
    """Load CSV into a DataFrame."""
    df = pd.read_csv(path)
    return df


if __name__ == "__main__":
    out = "data/telco_churn.csv"
    print("Downloading dataset to:", out)
    download_data(DEFAULT_URL, out)
    print("Done")