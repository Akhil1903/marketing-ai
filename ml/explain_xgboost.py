import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt

from features import build_preprocessor

DATA_PATH = "data/amazon_sales.csv"
MODEL_PATH = "ml/xgboost_model.joblib"

def main():
    # Load data
    df = pd.read_csv(DATA_PATH)

    X = df[
        [
            "actual_price",
            "rating",
            "rating_count",
            "category"
        ]
    ]

    # Load trained pipeline
    pipeline = joblib.load(MODEL_PATH)

    # Split pipeline
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    # Transform features
    # Transform features
    X_transformed = preprocessor.transform(X)

    # Convert sparse to dense
    if hasattr(X_transformed, "toarray"):
        X_transformed = X_transformed.toarray()

    feature_names = preprocessor.get_feature_names_out()

    # SHAP explainer
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_transformed)

    # shap_values = explainer(X_transformed)

    # 1️⃣ Global feature importance
    shap.summary_plot(
    shap_values,
    X_transformed,
    feature_names=feature_names,
    show=False
    )

    plt.tight_layout()
    plt.savefig("ml/shap_summary.png")
    plt.close()

    # 2️⃣ Dependence plot for actual_price
    shap.dependence_plot(
    "num__actual_price",
    shap_values,
    X_transformed,
    feature_names=feature_names,
    show=False
    )

    plt.tight_layout()
    plt.savefig("ml/shap_price_dependence.png")
    plt.close()

    print("SHAP plots saved:")
    print("- ml/shap_summary.png")
    print("- ml/shap_price_dependence.png")

if __name__ == "__main__":
    main()
