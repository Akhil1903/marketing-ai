import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from features import build_preprocessor

DATA_PATH = "data/amazon_sales.csv"
MODEL_PATH = "ml/baseline_model.joblib"

def main():
    df = pd.read_csv(DATA_PATH)

    X = df[
        [
            "actual_price",
            "rating",
            "rating_count",
            "category"
        ]
    ]

    y = df["discount_percentage"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    preprocessor = build_preprocessor()

    baseline_model = LinearRegression()

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", baseline_model)
        ]
    )

    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)

    rmse = mean_squared_error(y_test, preds, squared=False)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    print("Baseline Linear Regression Results")
    print("--------------------------------")
    print(f"RMSE: {rmse:.2f}")
    print(f"MAE : {mae:.2f}")
    print(f"R²  : {r2:.2f}")

    joblib.dump(pipeline, MODEL_PATH)
    print(f"\nSaved baseline model to {MODEL_PATH}")

if __name__ == "__main__":
    main()
