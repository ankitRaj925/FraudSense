# 🛡️ FraudSense — Transaction Fraud Detection & Risk Telemetry

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-3.1-150458?logo=pandas&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-3-003B57?logo=sqlite&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-7.2-3F4F75?logo=plotly&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68-FF4B4B?logo=streamlit&logoColor=white)

> *“From raw financial ledgers to explainable risk scoring — powered by accounting reconciliation signals and ensemble ML.”*

**An end-to-end transaction fraud detection pipeline and interactive risk telemetry dashboard built with Python, SQLite, Scikit-Learn, Plotly, and Streamlit.** It ingests PaySim-style mobile money transaction logs, runs SQL data-quality and fraud-pattern audits, engineers double-entry ledger discrepancy features, benchmarks unsupervised anomaly detection against a class-weighted Random Forest classifier, and surfaces risk tiers (`Low`, `Medium`, `High`) with human-readable audit reasons.

---

## 🧭 Table of Contents

- [✨ Features](#features)
- [🖼️ Screenshots](#screenshots)
- [🏗️ Architecture](#architecture)
- [🚦 Risk Scoring Lifecycle](#risk-scoring-lifecycle)
- [🔎 Key Findings](#key-findings)
- [📊 Model Evaluation](#model-evaluation)
- [🧰 Technology Stack](#technology-stack)
- [📁 Project Structure](#project-structure)
- [🚀 Getting Started](#getting-started)
- [🔍 SQL Audit Queries](#sql-audit-queries)
- [🛣️ Future Improvements](#future-improvements)
- [📄 License](#license)
- [👤 Author](#author)

---

<a id="features"></a>

## ✨ Features

### 🛡️ Fraud detection & ML pipeline

- Fraud-preserving sampling: all fraud records plus `200,000` randomly sampled legitimate transactions are loaded from the raw ledger CSV into SQLite (`transactions` table).
- Domain-driven ledger reconciliation features: `origin_error`, `dest_error`, `is_emptied`, hour-of-day, `dest_is_merchant`, and one-hot transaction types.
- Side-by-side evaluation of an unsupervised **Isolation Forest** baseline against a supervised, class-weighted **Random Forest Classifier**.
- Batch scoring of the held-out test split (`41,643` transactions), persisted into SQLite (`scored_transactions` table).

### 🔍 Deterministic audit explainability

The rule-based explanation engine (`src/explain.py`) generates plain-English flags for every transaction:

- *High-risk transaction type (`TRANSFER` / `CASH_OUT`)*
- *Sender account fully emptied*
- *Sender / receiver balance does not reconcile*
- *Large amount (`1M` or more)*

### 🖥️ Interactive telemetry dashboard

Sidebar filters (`Risk level`, `Transaction type`, `Minimum amount`) and dark/light telemetry themes apply across the dashboard.

- **Overview:** KPI cards (`Transactions`, `High risk`, `Medium risk`, `Amount at high risk`), risk-by-type stacked histograms, risk-tier breakdown, and a log-scale probability distribution.
- **High-Risk Queue:** Ranked table of the top high-risk transactions with probability bars, risk pills, audit reasons, and one-click CSV export.
- **Score a Transaction:** Live single-transaction inference form with preset scenarios (*Normal payment*, *Suspicious transfer*, *Large cash-out*) and instant explainability cards.
- **Threshold Explorer:** Interactive probability-threshold slider (`0.05` – `0.95`) that computes live Precision, Recall, Frauds Caught, Frauds Missed, and False Alarms.

---

<a id="screenshots"></a>

## 🖼️ Screenshots

### 1. Overview Dashboard — Telemetry View

![FraudSense Overview Dashboard](assets/01-overview-dashboard.png)

### 2. High-Risk Transaction Queue

![FraudSense High-Risk Transaction Queue](assets/02-high-risk-queue.png)

### 3. Live Transaction Scoring & Explainability

![FraudSense Live Transaction Scoring](assets/03-live-transaction-scoring.png)

<details>
<summary><strong>More screenshots</strong></summary>

#### 4. Precision–Recall Threshold Explorer

![FraudSense Threshold Explorer](assets/04-threshold-explorer.png)

#### 5. Random Forest Feature Importance

![FraudSense Feature Importance](reports/feature_importance.png)

</details>

---

<a id="architecture"></a>

## 🏗️ Architecture

The pipeline separates offline data ingestion, SQL auditing, feature engineering, and model training from the interactive Streamlit inference and analytics layer, using SQLite as the shared local store.

### 1. 🧩 End-to-end data & inference pipeline

```mermaid
flowchart TB
    raw[("Raw Ledger CSV<br/>data/raw/transactions.csv")]
    loader["Data Loader and Sampler<br/>src/data_loader.py"]
    db[("SQLite Database<br/>data/processed/fraudsense.db")]

    subgraph sql["SQL Audits and Exploration"]
        dq["Data Quality Checks<br/>sql/data_quality.sql"]
        rq["Fraud Pattern Queries<br/>sql/risk_queries.sql"]
        eda["Exploratory Notebook<br/>notebooks/01_eda.ipynb"]
    end

    subgraph ml["Feature Engineering and Modeling"]
        feat["Feature Builder<br/>src/features.py"]
        train["Model Trainer and Evaluator<br/>src/train.py"]
        iso["Isolation Forest Baseline"]
        rf["Random Forest Classifier"]
        score["Risk Tiering and Explainability<br/>src/risk_scoring.py · src/explain.py"]
    end

    artifact["Model Bundle<br/>models/fraud_rf.pkl"]
    metrics["Metrics and Importance Plot<br/>reports/metrics.json · feature_importance.png"]
    ui["Streamlit Telemetry Dashboard<br/>app/streamlit_app.py"]

    raw --> loader
    loader -->|write transactions table| db
    db --> dq
    db --> rq
    db --> eda
    db --> feat
    feat --> train
    train --> iso
    train --> rf
    rf --> artifact
    train --> metrics
    rf --> score
    score -->|write scored_transactions table| db
    artifact --> ui
    db --> ui
```

| Component | Responsibility |
|---|---|
| `src/data_loader.py` | Reads raw CSV transactions, samples 200,000 non-fraud rows plus all fraud rows, assigns `txn_id`, and writes `transactions` to SQLite. |
| `sql/*.sql` | Audits row counts, nulls, duplicates, invalid amounts, balance mismatches, and fraud distributions by type, bucket, and hour. |
| `src/features.py` | Computes double-entry ledger errors (`origin_error`, `dest_error`), account-drain flags, hour-of-day, merchant flags, and one-hot transaction types. |
| `src/train.py` | Trains Isolation Forest and Random Forest (80/20 stratified split), exports `models/fraud_rf.pkl` and `reports/`, and writes `scored_transactions` to SQLite. |
| `src/risk_scoring.py` & `src/explain.py` | Maps probabilities into Low / Medium / High tiers and generates deterministic audit reasons. |
| `app/streamlit_app.py` | Serves the interactive 4-tab dashboard with cached SQLite queries, live single-row inference, CSV export, and threshold simulation. |

### 2. 📨 Live transaction scoring flow

```mermaid
sequenceDiagram
    autonumber
    actor Analyst as Risk Analyst
    participant UI as Streamlit Dashboard
    participant Feat as build_features
    participant Model as Random Forest
    participant Tier as assign_risk_level
    participant Exp as explain_row

    Analyst->>UI: Enter transaction details or load preset
    Analyst->>UI: Click Score transaction
    UI->>Feat: Transform raw inputs into 15 model features
    Feat-->>UI: Feature vector X
    UI->>Model: predict_proba(X)
    Model-->>UI: Fraud probability p
    UI->>Tier: Map probability p to risk tier
    Tier-->>UI: Low / Medium / High
    UI->>Exp: Evaluate ledger and amount rules
    Exp-->>UI: Human-readable audit reasons
    UI-->>Analyst: Render probability, risk pill, and Why this score
```

---

<a id="risk-scoring-lifecycle"></a>

## 🚦 Risk Scoring Lifecycle

Predicted fraud probabilities `p` (between 0 and 1) are bucketed into three operational queues in `src/risk_scoring.py`:

| Risk Tier | Probability Range | Operational Meaning |
|---|---|---|
| 🟢 **Low** | `p ≤ 0.30` | Normal transaction behavior; cleared without alert. |
| 🟡 **Medium** | `0.30 < p ≤ 0.70` | Moderate anomaly signals; routed to secondary monitoring. |
| 🔴 **High** | `p > 0.70` | Strong fraud indicators; routed to the High-Risk Queue. |

---

<a id="key-findings"></a>

## 🔎 Key Findings

- Fraud occurred only in `TRANSFER` and `CASH_OUT` transactions; `PAYMENT`, `DEBIT` and `CASH_IN` had none in the sampled data.
- 8,018 of the 8,213 fraud cases (97.6%) fully emptied the sender's account.
- 57.37% of sampled rows had a sender balance that did not reconcile with the transaction amount.

---

<a id="model-evaluation"></a>

## 📊 Model Evaluation

Evaluated on a stratified held-out test set of **41,643** transactions (166,570 training rows; `random_state = 42`):

| Model | Type | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|
| Isolation Forest | Unsupervised baseline | 0.2872 | 0.2958 | 0.2915 | 0.9403 | — |
| Random Forest Classifier | Supervised (`class_weight="balanced"`) | 0.9994 | 0.9963 | 0.9979 | 0.9994 | 0.9984 |

### Random Forest confusion matrix (threshold = 0.50)

| | Predicted Legitimate (0) | Predicted Fraud (1) |
|---|---:|---:|
| **Actual Legitimate (0)** | 39,999 (True Negatives) | 1 (False Positive) |
| **Actual Fraud (1)** | 6 (False Negatives) | 1,637 (True Positives) |

> **Note on dataset characteristics:** These metrics come from a sampled PaySim dataset (all fraud rows plus 200,000 random legitimate rows), so fraud is about 3.9% of the data versus roughly 0.13% in the full log, and real-world precision would be lower. Fraudulent `TRANSFER` and `CASH_OUT` transactions also show strong balance-reconciliation signatures (`origin_error`, `is_emptied`), which makes this synthetic data easier than production traffic. Real-world use requires periodic retraining and threshold calibration.

---

<a id="technology-stack"></a>

## 🧰 Technology Stack

<p align="center">
  <img src="https://skillicons.dev/icons?i=python&theme=dark" width="48" height="48" alt="Python" />
  <img src="https://skillicons.dev/icons?i=scikitlearn&theme=dark" width="48" height="48" alt="Scikit-Learn" />
  <img src="https://skillicons.dev/icons?i=sqlite&theme=dark" width="48" height="48" alt="SQLite" />
  <img src="https://cdn.simpleicons.org/pandas/8B75FF" width="48" height="48" alt="Pandas" />
  <img src="https://cdn.simpleicons.org/numpy/4DABCF" width="48" height="48" alt="NumPy" />
</p>
<p align="center">
  <img src="https://cdn.simpleicons.org/plotly/636EFA" width="48" height="48" alt="Plotly" />
  <img src="https://cdn.simpleicons.org/streamlit/FF4B4B" width="48" height="48" alt="Streamlit" />
  <img src="https://cdn.simpleicons.org/jupyter/F37626" width="48" height="48" alt="Jupyter" />
  <img src="https://skillicons.dev/icons?i=git&theme=dark" width="48" height="48" alt="Git" />
  <img src="https://skillicons.dev/icons?i=github&theme=dark" width="48" height="48" alt="GitHub" />
</p>

<details>
<summary><strong>Technology details</strong></summary>

| Technology | Area | Role |
|---|---|---|
| Python 3.11+ | Core language | Data pipeline, feature engineering, modeling, and UI |
| Scikit-Learn, Joblib | Machine learning | Isolation Forest, Random Forest, evaluation, and model serialization |
| SQLite 3 | Database & SQL | Local analytical storage (`transactions` and `scored_transactions`) |
| Pandas | Data manipulation | Tabular transformations, sampling, and threshold metrics |
| NumPy | Numerical computing | Array operations and numeric feature calculations |
| Plotly Express, Matplotlib | Visualization | Interactive telemetry charts and static feature-importance plots |
| Streamlit | Web interface | Multi-tab risk dashboard with custom CSS theming |
| Jupyter Notebook | Exploration | Exploratory data analysis (`notebooks/01_eda.ipynb`) |
| Git | Version control | Source control and change history |
| GitHub | Repository hosting | Public code hosting and project showcase |

</details>

---

<a id="project-structure"></a>

## 📁 Project Structure

```text
FraudSense/
├── .streamlit/
│   └── config.toml                     # Streamlit dark theme & minimal toolbar config
├── app/
│   └── streamlit_app.py                # 4-tab interactive risk telemetry dashboard
├── assets/
│   ├── 01-overview-dashboard.png       # Overview KPIs & distribution charts screenshot
│   ├── 02-high-risk-queue.png          # Flagged transactions queue screenshot
│   ├── 03-live-transaction-scoring.png # Single-transaction scorer screenshot
│   └── 04-threshold-explorer.png       # Precision-recall threshold explorer screenshot
├── data/                               # Ignored in Git (.gitignore)
│   ├── raw/
│   │   └── transactions.csv            # Raw input dataset (place locally)
│   └── processed/
│       └── fraudsense.db               # Generated SQLite database
├── models/
│   └── fraud_rf.pkl                    # Serialized Random Forest model & feature list
├── notebooks/
│   └── 01_eda.ipynb                    # Exploratory data analysis notebook
├── reports/
│   ├── feature_importance.png          # Random Forest feature importance chart
│   └── metrics.json                    # Baseline & production evaluation metrics
├── sql/
│   ├── data_quality.sql                # Null, duplicate, and ledger mismatch audits
│   └── risk_queries.sql                # Fraud rate by type, bucket, and hour queries
├── src/
│   ├── __init__.py
│   ├── data_loader.py                  # CSV sampling & SQLite loader
│   ├── explain.py                      # Rule-based transaction audit explanations
│   ├── features.py                     # Accounting error & behavioral feature builder
│   ├── risk_scoring.py                 # Probability-to-risk-tier assignment
│   └── train.py                        # Training, evaluation, and batch scoring script
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

---

<a id="getting-started"></a>

## 🚀 Getting Started

### Prerequisites

- Git
- Python 3.11 or newer
- PowerShell on Windows, or Bash on Linux/macOS
- PaySim / synthetic financial transactions dataset placed at `data/raw/transactions.csv` (excluded from Git due to file size)

### 1. Clone the repository

```bash
git clone https://github.com/ankitRaj925/FraudSense.git
cd FraudSense
```

### 2. Create and activate a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Build the SQLite database and train the model

Place the raw dataset at `data/raw/transactions.csv`, then run the ingestion and training pipeline:

```bash
python src/data_loader.py
python src/train.py
```

This creates `data/processed/fraudsense.db` (with the `transactions` and `scored_transactions` tables), updates `models/fraud_rf.pkl`, and regenerates `reports/metrics.json` and `reports/feature_importance.png`.

### 5. Launch the dashboard

```bash
streamlit run app/streamlit_app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

<a id="sql-audit-queries"></a>

## 🔍 SQL Audit Queries

The `sql/` directory contains standalone analytical queries used for data validation and pattern discovery.

### `sql/data_quality.sql`

- `total_rows` and `null_check` across `amount`, `type`, `nameOrig`, and `nameDest`.
- `duplicate_check`, grouped by `(step, type, amount, nameOrig, nameDest)`.
- `invalid_amount`, flagging rows where `amount <= 0`.
- `origin_balance_mismatch` and `destination_balance_mismatch`, detecting ledger discrepancies greater than `0.01`.

### `sql/risk_queries.sql`

- `fraud_by_type` and `account_emptied_pattern` (`amount == oldbalanceOrg` on `TRANSFER` / `CASH_OUT`).
- `fraud_by_amount_bucket` (`< 10K`, `10K–100K`, `100K–1M`, `> 1M`).
- `fraud_by_hour_of_day` (`step % 24`).
- `top_10_largest_transactions`.

---

<a id="future-improvements"></a>

## 🛣️ Future Improvements

- 🔌 Expose a dedicated FastAPI inference endpoint (`POST /score`) alongside the Streamlit dashboard for microservice integration.
- 📈 Add SHAP values for per-feature local attribution alongside the deterministic rule explanations.
- 🧪 Add `pytest` unit tests covering feature reconciliation edge cases, risk thresholds, and explanation rules.
- 🐳 Containerize the application with a `Dockerfile` for one-command deployment.

---

<a id="license"></a>

## 📄 License

This project is licensed under the [MIT License](LICENSE).

<a id="author"></a>

## 👤 Author

**Ankit Raj** · [GitHub Profile](https://github.com/ankitRaj925)