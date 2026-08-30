import pandas as pd
def explode_underlyings(rfqs: pd.DataFrame) -> pd.DataFrame:
    df = rfqs.copy()
    df["underlying"] = df["underlyings"].str.split("|")
    df = df.explode("underlying")
    return df

def join_reference(exploded: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    return exploded.merge(ref, on="underlying", how="left")

def join_volatility(df: pd.DataFrame, vol: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("requested_date")
    vol = vol.sort_values("date")
    
    merged = pd.merge_asof(
        df,
        vol,
        left_on="requested_date",
        right_on="date",
        by="underlying",
        direction="backward",
    )
    return merged

def aggregate_to_rfq_level(df: pd.DataFrame) -> pd.DataFrame:
    agg = df.groupby("rfq_id").agg(
        vol_mean=("realized_vol_63d", "mean"),
        vol_min=("realized_vol_63d", "min"),
        vol_max=("realized_vol_63d", "max"),
        structural_vol_mean=("structural_base_vol", "mean"),
    ).reset_index()
    return agg

def build_dataset(rfqs, vol, ref) -> pd.DataFrame:
    exploded = explode_underlyings(rfqs)
    exploded = join_reference(exploded, ref)
    exploded = join_volatility(exploded, vol)
    agg = aggregate_to_rfq_level(exploded)
    return rfqs.merge(agg, on="rfq_id", how="left")