import pandas as pd

RISKY_TYPES = ("TRANSFER", "CASH_OUT")
TOLERANCE = 0.01
LARGE_AMOUNT = 1_000_000


def explain_row(txn_type, amount, old_org, new_org, old_dest, new_dest) -> list:
    reasons = []

    if txn_type in RISKY_TYPES:
        reasons.append(f"High-risk transaction type ({txn_type})")
        if old_org > 0 and amount == old_org:
            reasons.append("Sender account fully emptied")
        if abs(old_dest + amount - new_dest) > TOLERANCE:
            reasons.append("Receiver balance does not reconcile")

    expected_new = old_org + amount if txn_type == "CASH_IN" else old_org - amount
    if abs(expected_new - new_org) > TOLERANCE:
        reasons.append("Sender balance does not reconcile")

    if amount >= LARGE_AMOUNT:
        reasons.append("Large amount (1M or more)")

    return reasons


def generate_reasons(df: pd.DataFrame) -> pd.Series:
    texts = [
        "; ".join(explain_row(t, a, oo, no, od, nd)) or "No major red flags"
        for t, a, oo, no, od, nd in zip(
            df["type"],
            df["amount"],
            df["oldbalanceOrg"],
            df["newbalanceOrig"],
            df["oldbalanceDest"],
            df["newbalanceDest"],
        )
    ]
    return pd.Series(texts, index=df.index)