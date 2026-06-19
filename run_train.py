import argparse
from data import download_data, load_data, DEFAULT_URL
from features import preprocess_dataframe, save_preprocessor
from train import train_and_save


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-url", default=DEFAULT_URL, help="URL to CSV dataset")
    parser.add_argument("--data-path", default="data/telco_churn.csv", help="Local path to save dataset")
    parser.add_argument("--models-dir", default="models", help="Directory to save model and artifacts")
    args = parser.parse_args()

    print("Downloading dataset...")
    download_data(args.data_url, args.data_path)
    df = load_data(args.data_path)
    print("Preprocessing...")
    X, y, pre = preprocess_dataframe(df)
    save_preprocessor(pre, f"{args.models_dir}/preprocessor.joblib")
    print("Training model...")
    metrics = train_and_save(pre, X, y, output_dir=args.models_dir)
    print("Training complete. Metrics saved to", args.models_dir)


if __name__ == "__main__":
    main()