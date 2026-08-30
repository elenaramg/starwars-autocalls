import json
import os
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib

from src.preprocessing import load_rfqs, load_daily_volatility, load_underlyings_reference
from src.integration import build_dataset


def add_features(train_df: pd.DataFrame) -> pd.DataFrame:
    train_df = train_df.copy()
    train_df["nominal_maturity_months"] = (
        (train_df["end_date"] - train_df["start_date"]).dt.days / 30
    )
    return train_df


def main():
    rfqs = load_rfqs("data/raw/rfqs.csv")
    vol = load_daily_volatility("data/raw/daily_volatility.csv")
    ref = load_underlyings_reference("data/raw/underlyings_reference.csv")

    dataset = build_dataset(rfqs, vol, ref)

    train_df = dataset[dataset["executed"] == True].copy()
    train_df = add_features(train_df)

    feature_cols_numeric = [
        "autocall_barrier_pct", "protection_barrier_pct", "no_call_period_months",
        "observation_frequency_months", "quoted_implied_vol",
        "vol_mean", "vol_min", "vol_max", "structural_vol_mean",
        "n_underlyings", "notional_credits", "nominal_maturity_months",
    ]
    feature_cols_categorical = ["product_type", "basket_type"]

    X = train_df[feature_cols_numeric + feature_cols_categorical].copy()
    y = train_df["avg_duration_months"].copy()
    X = pd.get_dummies(X, columns=feature_cols_categorical, drop_first=False)

    train_df_sorted = train_df.sort_values("requested_date")
    cutoff = train_df_sorted["requested_date"].quantile(0.8)
    train_mask = train_df_sorted["requested_date"] <= cutoff
    test_mask = ~train_mask

    X_sorted = X.loc[train_df_sorted.index]
    y_sorted = y.loc[train_df_sorted.index]

    X_train, X_test = X_sorted[train_mask.values], X_sorted[test_mask.values]
    y_train, y_test = y_sorted[train_mask.values], y_sorted[test_mask.values]

    model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, pred)
    rmse = mean_squared_error(y_test, pred) ** 0.5
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/random_forest_model.pkl")
    with open("models/feature_columns.json", "w") as f:
        json.dump(X_train.columns.tolist(), f)
    print("Modelo guardado en models/random_forest_model.pkl")


if __name__ == "__main__":
    main()