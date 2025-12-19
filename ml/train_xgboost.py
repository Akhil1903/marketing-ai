import pandas as pd
import joblib
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor



import numpy as np



from features import build_preprocessor

DATA_PATH = "data/amazon_sales.csv"
MODEL_PATH = "ml/xgboost_model.joblib"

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

    xgb_model = XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", xgb_model)
        ]
    )

    with mlflow.start_run(run_name="xgboost_discount_prediction"):
        pipeline.fit(X_train, y_train)

        preds = pipeline.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)

        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)

        joblib.dump(pipeline, MODEL_PATH)

        print("XGBoost Results")
        print("----------------")
        print(f"RMSE: {rmse:.2f}")
        print(f"MAE : {mae:.2f}")
        print(f"R²  : {r2:.2f}")

        print(f"\nModel saved to {MODEL_PATH}")

if __name__ == "__main__":
    main()
