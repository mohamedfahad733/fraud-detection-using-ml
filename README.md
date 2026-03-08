# 🛡️ Fraud Detection System

A production-ready, local ML-powered fraud detection system built with XGBoost, SMOTE, and Streamlit.

---

## 📁 Project Structure

```
fraud-detection/
├── .github/workflows/ci.yml   # GitHub Actions CI pipeline
├── data/
│   ├── raw/                    # Original CSVs (immutable)
│   ├── processed/              # Cleaned, feature-engineered data
│   ├── external/               # Third-party data
│   └── generate_data.py        # Synthetic data generator
├── models/                     # Saved model artifacts (.pkl)
├── notebooks/                  # EDA and R&D Jupyter notebooks
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # CSV / config loading
│   ├── features.py             # Feature engineering (SMOTE, scaling)
│   ├── model_train.py          # Training + evaluation pipeline
│   └── inference.py            # Live transaction scoring
├── app/
│   ├── assets/style.css        # Custom Streamlit theme
│   ├── components/charts.py    # Reusable Plotly chart widgets
│   └── main.py                 # Streamlit dashboard entry point
├── tests/
│   ├── test_features.py
│   └── test_inference.py
├── config.yaml                 # All thresholds, paths, model config
├── requirements.txt
└── README.md
```

---

## ⚡ Quick Start

### 1. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Generate synthetic training data

```bash
python data/generate_data.py
```

Output: `data/raw/synthetic_data.csv` (1,000 rows, ~5–8% fraud rate)

### 4. Train the model

```bash
python src/model_train.py
```

Saves:
- `models/fraud_model.pkl` — trained XGBoost classifier
- `models/scaler.pkl` — fitted StandardScaler
- `models/eval_results.pkl` — ROC/AUC evaluation artifacts

### 5. Launch the Streamlit dashboard

```bash
streamlit run app/main.py
```

Open: [http://localhost:8501](http://localhost:8501)

---

## 🧪 Running Tests

```bash
pytest tests/ -v --cov=src
```

---

## ⚙️ Configuration

All system parameters live in `config.yaml`:

| Key | Description |
|---|---|
| `data.raw_path` | Path to input CSV |
| `inference.fraud_threshold` | Probability cutoff (default: 0.5) |
| `model.version` | Model version string |
| `model.params` | XGBoost hyperparameters |
| `features.apply_smote` | Toggle SMOTE oversampling |

---

## 🏗️ Architecture

```
Raw CSV → DataLoader → FeatureEngineering (SMOTE + Scale) → XGBClassifier
                                                                    ↓
                                                          models/fraud_model.pkl
                                                                    ↓
                                              Live Transaction → Inference → Fraud Score
                                                                    ↓
                                                         Streamlit Dashboard
```

---

## 📊 Dashboard Tabs

| Tab | Description |
|---|---|
| **Overview** | Dataset summary, fraud rate, class distribution |
| **Batch Predict** | Upload CSV → run bulk inference → download results |
| **Live Predict** | Enter a single transaction → get fraud probability |
| **Model Performance** | ROC curve, confusion matrix, feature importance |

---

## 📦 Tech Stack

- **ML**: XGBoost, scikit-learn, imbalanced-learn (SMOTE)
- **Explainability**: SHAP
- **UI**: Streamlit + Plotly
- **Config**: PyYAML
- **Testing**: pytest + pytest-cov
- **CI/CD**: GitHub Actions
