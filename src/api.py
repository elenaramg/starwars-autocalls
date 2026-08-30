from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
import json

app = FastAPI(title="STARWARS_AUTOCALLS API")

model = joblib.load("models/random_forest_model.pkl")
with open("models/feature_columns.json") as f:
    FEATURE_COLUMNS = json.load(f)


class RFQInput(BaseModel):
    autocall_barrier_pct: float
    protection_barrier_pct: float
    no_call_period_months: int
    observation_frequency_months: float
    quoted_implied_vol: float
    vol_mean: float
    vol_min: float
    vol_max: float
    structural_vol_mean: float
    n_underlyings: int
    notional_credits: float
    nominal_maturity_months: float
    product_type: str
    basket_type: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(rfq: RFQInput):
    data = rfq.model_dump()

    product_type = data.pop("product_type")
    basket_type = data.pop("basket_type")

    df = pd.DataFrame([data])
    df[f"product_type_{product_type}"] = 1
    df[f"basket_type_{basket_type}"] = 1

    df = df.reindex(columns=FEATURE_COLUMNS, fill_value=0)

    pred = model.predict(df)
    return {"avg_duration_months": float(pred[0])}