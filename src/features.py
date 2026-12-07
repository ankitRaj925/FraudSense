import pandas as pd

TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["amount"] = df["amount"]
    out["oldbalanceOrg"] = df["oldbalanceOrg"]
    out["newbalanceOrig"] = df["newbalanceOrig"]
    out["oldbalanceDest"] = df["oldbalanceDest"]
    out["newbalanceDest"] = df["newbalanceDest"]

    out["origin_error"] = df["oldbalanceOrg"] - df["amount"] - df["newbalanceOrig"]
    out["dest_error"] = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
    out["is_emptied"] = (
        (df["amount"] == df["oldbalanceOrg"]) & (df["oldbalanceOrg"] > 0)
    ).astype(int)
    out["hour"] = df["step"] % 24
    out["dest_is_merchant"] = df["nameDest"].str.startswith("M").astype(int)

    for t in TYPES:
        out[f"type_{t}"] = (df["type"] == t).astype(int)

    return out