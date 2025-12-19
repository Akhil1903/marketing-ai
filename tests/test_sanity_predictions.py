import joblib
import pandas as pd

MODEL_PATH = "ml/xgboost_model.joblib"

model = joblib.load(MODEL_PATH)

def predict(payload):
    df = pd.DataFrame([payload])
    return float(model.predict(df)[0])


def test_low_price_accessory_high_discount():
    """
    Cheap accessories historically have high % discounts.
    """
    payload = {
        "actual_price": 299,
        "rating": 3.8,
        "rating_count": 120,
        "category": "Computers&Accessories|Accessories&Peripherals|Cables&Accessories|Cables|USBCables"
    }

    pred = predict(payload)

    assert pred >= 40, f"Expected high discount, got {pred}"



def test_mid_range_electronics_reasonable_discount():
    """
    Mid/high electronics should have moderate discounts.
    """
    payload = {
        "actual_price": 24999,
        "rating": 4.4,
        "rating_count": 2150,
        "category": "Electronics|HomeTheater,TV&Video|Televisions|SmartTelevisions"
    }

    pred = predict(payload)

    assert 20 <= pred <= 50, f"Unexpected discount value: {pred}"
