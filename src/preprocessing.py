import pandas as pd

FREQ_MAP = {
    "1D": 1/30, "Monthly": 1, "1M": 1, "M": 1, "mensual": 1, "1 month": 1,
    "2M": 2,
    "3 months": 3, "3M": 3, "Q": 3, "Quarterly": 3, "trimestral": 3,
    "6M": 6,
    "1Y": 12, "12M": 12, "Y": 12, "Annual": 12, "anual": 12,
}

def load_rfqs(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in ["requested_date", "start_date", "end_date"]:
        df[col] = pd.to_datetime(df[col], errors="coerce")
    df["n_underlyings"] = df["underlyings"].str.split("|").str.len()
    df["observation_frequency_months"] = df["observation_frequency"].map(FREQ_MAP)
    return df

def load_daily_volatility(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df

def load_underlyings_reference(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

rfqs = load_rfqs("data/raw/rfqs.csv")
print(rfqs["observation_frequency_months"].isnull().sum())