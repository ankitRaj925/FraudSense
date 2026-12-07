import pandas as pd

MEDIUM_THRESHOLD = 0.30
HIGH_THRESHOLD = 0.70


def assign_risk_level(probabilities) -> pd.Series:
    levels = pd.cut(
        pd.Series(probabilities),
        bins=[-0.01, MEDIUM_THRESHOLD, HIGH_THRESHOLD, 1.0],
        labels=["Low", "Medium", "High"],
    )
    return levels.astype(str)