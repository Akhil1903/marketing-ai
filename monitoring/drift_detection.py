import pandas as pd
import numpy as np
from scipy.stats import ks_2samp

# ---------------------------
# Configuration
# ---------------------------
DATA_PATH = "data/amazon_processed.csv"

NUMERIC_FEATURES = [
    "actual_price",
    "rating",
    "rating_count"
]

DRIFT_PVALUE_THRESHOLD = 0.05


def simulate_new_data(df, frac=0.3):
    """
    Simulate incoming data by sampling and perturbing prices.
    """
    new_df = df.sample(frac=frac, random_state=42).copy()

    # Simulate market shift: price inflation
    new_df["actual_price"] *= np.random.uniform(1.1, 1.3, size=len(new_df))

    return new_df


def detect_drift(train_df, new_df):
    drift_report = {}

    for feature in NUMERIC_FEATURES:
        train_values = train_df[feature].dropna()
        new_values = new_df[feature].dropna()

        stat, p_value = ks_2samp(train_values, new_values)

        drift_report[feature] = {
            "p_value": round(p_value, 5),
            "drift_detected": p_value < DRIFT_PVALUE_THRESHOLD
        }

    return drift_report


def main():
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)

    # Split historical vs simulated incoming data
    train_df = df.sample(frac=0.7, random_state=1)
    new_df = simulate_new_data(df)

    print("Running drift detection...\n")
    report = detect_drift(train_df, new_df)

    drift_found = False
    for feature, result in report.items():
        status = "DRIFT" if result["drift_detected"] else "NO DRIFT"
        print(f"{feature:15} | {status} | p-value = {result['p_value']}")

        if result["drift_detected"]:
            drift_found = True

    if drift_found:
        print("\n⚠️ Simulated drift detected. Model retraining is recommended.")
    else:
        print("\n✅ No significant drift detected.")


if __name__ == "__main__":
    main()
