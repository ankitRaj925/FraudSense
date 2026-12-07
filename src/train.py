import json
import sqlite3
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from features import build_features
from risk_scoring import assign_risk_level
from explain import generate_reasons

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "processed" / "fraudsense.db"
MODEL_PATH = BASE_DIR / "models" / "fraud_rf.pkl"
REPORTS_DIR = BASE_DIR / "reports"
RANDOM_STATE = 42


def main():
    MODEL_PATH.parent.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql("SELECT * FROM transactions", conn)

    X = build_features(df)
    y = df["isFraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Train: {len(X_train):,} | Test: {len(X_test):,}")

    # Baseline: Isolation Forest (unsupervised anomaly detection)
    iso = IsolationForest(
        n_estimators=100, contamination=0.04, random_state=RANDOM_STATE, n_jobs=-1
    )
    iso.fit(X_train)
    iso_pred = (iso.predict(X_test) == -1).astype(int)
    iso_scores = -iso.score_samples(X_test)
    p, r, f, _ = precision_recall_fscore_support(
        y_test, iso_pred, average="binary", zero_division=0
    )
    iso_metrics = {
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f, 4),
        "roc_auc": round(roc_auc_score(y_test, iso_scores), 4),
    }
    print("\nIsolation Forest:", iso_metrics)

    # Main model: Random Forest (supervised)
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    rf.fit(X_train, y_train)
    proba = rf.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)

    print("\nRandom Forest report:")
    print(classification_report(y_test, pred, digits=4))
    cm = confusion_matrix(y_test, pred)
    print("Confusion matrix:\n", cm)

    p, r, f, _ = precision_recall_fscore_support(
        y_test, pred, average="binary", zero_division=0
    )
    rf_metrics = {
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f, 4),
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
        "pr_auc": round(average_precision_score(y_test, proba), 4),
    }
    print("\nRandom Forest:", rf_metrics)

    # Save model and metrics
    joblib.dump({"model": rf, "features": list(X.columns)}, MODEL_PATH)
    with open(REPORTS_DIR / "metrics.json", "w") as fh:
        json.dump(
            {
                "isolation_forest": iso_metrics,
                "random_forest": rf_metrics,
                "confusion_matrix": cm.tolist(),
                "train_rows": len(X_train),
                "test_rows": len(X_test),
            },
            fh,
            indent=2,
        )

    # Feature importance chart
    imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values()
    plt.figure(figsize=(8, 6))
    imp.plot(kind="barh")
    plt.title("FraudSense - Feature Importance")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "feature_importance.png", dpi=150)
    plt.close()

    # Risk-score the test set and save for the dashboard
    test_rows = df.loc[X_test.index]
    scored = test_rows[
        ["txn_id", "step", "type", "amount", "nameOrig", "nameDest", "isFraud"]
    ].copy()
    scored["fraud_probability"] = proba.round(4)
    scored["risk_level"] = assign_risk_level(scored["fraud_probability"]).values
    scored["reasons"] = generate_reasons(test_rows).values
    with sqlite3.connect(DB_PATH) as conn:
        scored.to_sql("scored_transactions", conn, if_exists="replace", index=False)

    print("\nRisk level counts (test set):")
    print(scored["risk_level"].value_counts())
    print("\nSaved model, metrics, chart and scored_transactions table.")


if __name__ == "__main__":
    main()