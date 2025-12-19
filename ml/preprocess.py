import pandas as pd
import numpy as np
import re

def clean_rating(col):
    def parse_rating(x):
        if pd.isna(x):
            return np.nan
        
        x = str(x).strip()

        # Accept integers or decimals like 4 or 4.2
        if re.match(r"^\d(\.\d)?$", x):
            return float(x)
        
        return np.nan

    return col.apply(parse_rating)

RAW_PATH = "data/amazon.csv"
OUT_PATH = "data/amazon_sales.csv"

def clean_price(col):
    return (
        col.astype(str)
           .str.replace("₹", "", regex=False)
           .str.replace(",", "", regex=False)
           .astype(float)
    )

def clean_percentage(col):
    return (
        col.astype(str)
           .str.replace("%", "", regex=False)
           .astype(float)
    )

def main():
    df = pd.read_csv(RAW_PATH)

    # Keep only ML-relevant columns
    df = df[
        [
            "actual_price",
            "discount_percentage",
            "rating",
            "rating_count",
            "category"
        ]
    ]

    # Clean numeric columns
    df["actual_price"] = clean_price(df["actual_price"])
    df["discount_percentage"] = clean_percentage(df["discount_percentage"])
    df["rating"] = clean_rating(df["rating"])

    df["rating_count"] = (
    df["rating_count"]
    .astype(str)
    .str.replace(",", "", regex=False)
    .replace("nan", None)
    .astype(float)
    )

    # Drop rows where target is missing
    df = df.dropna(subset=["discount_percentage"])

    df.to_csv(OUT_PATH, index=False)
    print(f"Saved cleaned data to {OUT_PATH}")
    print(df.info())

if __name__ == "__main__":
    main()
