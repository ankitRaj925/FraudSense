from pathlib import Path
import sqlite3

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = BASE_DIR / "data" / "raw" / "transactions.csv"
DB_PATH = BASE_DIR / "data" / "processed" / "fraudsense.db"

NON_FRAUD_SAMPLE = 200_000
RANDOM_STATE = 42


def load_and_sample() -> pd.DataFrame:
    df = pd.read_csv(RAW_PATH)
    print(f"Raw rows: {len(df):,}")

    fraud = df[df["isFraud"] == 1]
    non_fraud = df[df["isFraud"] == 0].sample(
        n=NON_FRAUD_SAMPLE, random_state=RANDOM_STATE
    )

    sample = (
        pd.concat([fraud, non_fraud])
        .sample(frac=1, random_state=RANDOM_STATE)
        .reset_index(drop=True)
    )
    sample.insert(0, "txn_id", sample.index + 1)
    return sample


def save_to_sqlite(df: pd.DataFrame) -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        df.to_sql("transactions", conn, if_exists="replace", index=False)
    print(f"Saved {len(df):,} rows to {DB_PATH}")


if __name__ == "__main__":
    data = load_and_sample()
    print(f"Fraud rows: {int(data['isFraud'].sum()):,}")
    print(f"Fraud rate: {data['isFraud'].mean():.2%}")
    save_to_sqlite(data)