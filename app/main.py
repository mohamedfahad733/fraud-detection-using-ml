"""
app/main.py — Streamlit dashboard entry point for the Fraud Detection System.

Tabs:
  1. Overview       — Dataset summary, fraud rate, class distribution
  2. Batch Predict  — Upload CSV → bulk inference → downloadable results
  3. Live Predict   — Manual transaction form → single fraud score
  4. Model Performance — ROC curve, confusion matrix, feature importance

Run:
    streamlit run app/main.py
"""

import sys
import os
from pathlib import Path

# ── Path fix: allow app/ to import from src/ ─────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.data_loader import load_config, load_raw_data
from src.inference import load_model, predict_transaction, predict_batch
from app.components.charts import (
    fraud_gauge,
    class_distribution_bar,
    roc_curve_chart,
    confusion_matrix_heatmap,
    feature_importance_bar,
    amount_distribution,
)

# ── Page Config ───────────────────────────────────────────────────────────────
CONFIG_PATH = ROOT_DIR / "config.yaml"
config = load_config(str(CONFIG_PATH))
app_cfg = config.get("app", {})

st.set_page_config(
    page_title=app_cfg.get("title", "Fraud Detection"),
    page_icon=app_cfg.get("page_icon", "🛡️"),
    layout=app_cfg.get("layout", "wide"),
    initial_sidebar_state="expanded",
)

# ── Inject Custom CSS ─────────────────────────────────────────────────────────
css_path = ROOT_DIR / "app" / "assets" / "style.css"
if css_path.exists():
    with open(css_path, encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ── Session State Defaults ────────────────────────────────────────────────────
if "model" not in st.session_state:
    st.session_state.model = None
if "scaler" not in st.session_state:
    st.session_state.scaler = None
if "eval_results" not in st.session_state:
    st.session_state.eval_results = None


# ── Cached Loaders ────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model artifacts…")
def _load_model_cached():
    return load_model(config)


@st.cache_resource(show_spinner="Loading eval results…")
def _load_eval_cached():
    eval_path = Path(config["model"]["eval_path"])
    if eval_path.exists():
        return joblib.load(str(eval_path))
    return None


@st.cache_data(show_spinner="Loading dataset…")
def _load_data_cached():
    try:
        return load_raw_data(config)
    except FileNotFoundError:
        return None


# ─────────────────────────────────────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛡️ Fraud Detector")
    st.markdown("---")

    # Model status
    model_path = Path(config["model"]["model_path"])
    if model_path.exists():
        st.success(f"**Model v{config['model']['version']}** loaded")
        model, scaler = _load_model_cached()
        st.session_state.model = model
        st.session_state.scaler = scaler
        eval_results = _load_eval_cached()
        st.session_state.eval_results = eval_results
    else:
        st.warning("⚠️ Model not trained yet.")
        st.code("python src/model_train.py", language="bash")

    st.markdown("---")

    # Threshold slider
    threshold = st.slider(
        "Fraud Threshold",
        min_value=0.1,
        max_value=0.9,
        value=float(config["inference"]["fraud_threshold"]),
        step=0.05,
        help="Probability above this value is classified as fraud",
    )
    config["inference"]["fraud_threshold"] = threshold

    st.markdown("---")
    st.caption(f"Algorithm: `{config['model']['algorithm'].upper()}`")
    st.caption(f"Target col: `{config['features']['target']}`")


# ─────────────────────────────────────────────────────────────────────────────
#  HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    "<h1 style='text-align:center;background:linear-gradient(90deg,#7C3AED,#3B82F6);"
    "-webkit-background-clip:text;-webkit-text-fill-color:transparent;margin-bottom:0'>"
    "🛡️ Fraud Detection System</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='text-align:center;color:#94A3B8;margin-top:0.3rem'>"
    "Local ML · XGBoost · Real-time Scoring</p>",
    unsafe_allow_html=True,
)
st.markdown("---")


# ─────────────────────────────────────────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Overview",
    "📁 Batch Predict",
    "⚡ Live Predict",
    "📈 Model Performance",
])


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Dataset Overview")

    df = _load_data_cached()
    if df is None:
        st.error(
            "No data found. Run `python data/generate_data.py` to create the dataset."
        )
    else:
        fraud_count = int(df["isFraud"].sum())
        legit_count = len(df) - fraud_count
        fraud_rate = fraud_count / len(df) * 100

        # ── KPI Cards ──────────────────────────────────────────
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Transactions", f"{len(df):,}")
        c2.metric("Fraudulent", f"{fraud_count:,}", f"{fraud_rate:.1f}%")
        c3.metric("Legitimate", f"{legit_count:,}")
        c4.metric(
            "Avg Amount",
            f"${df['amount'].mean():,.0f}",
            f"${df[df['isFraud']==1]['amount'].mean():,.0f} (fraud)",
        )

        st.markdown("---")

        # ── Charts ─────────────────────────────────────────────
        col_a, col_b = st.columns(2)
        with col_a:
            st.plotly_chart(
                class_distribution_bar(df),
                use_container_width=True,
            )
        with col_b:
            st.plotly_chart(
                amount_distribution(df),
                use_container_width=True,
            )

        # ── Fraud by Type ───────────────────────────────────────
        st.markdown("#### Fraud Rate by Transaction Type")
        by_type = (
            df.groupby("type")["isFraud"]
            .agg(["sum", "count"])
            .rename(columns={"sum": "Fraud", "count": "Total"})
        )
        by_type["Fraud Rate (%)"] = (by_type["Fraud"] / by_type["Total"] * 100).round(2)
        st.dataframe(by_type.style.format({"Fraud Rate (%)": "{:.2f}%"}), use_container_width=True)

        st.markdown("#### Raw Data Sample")
        st.dataframe(df.head(50), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 2 — BATCH PREDICT
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Batch Fraud Prediction")
    st.caption("Upload a CSV with columns: `type`, `amount`, `oldbalanceOrg`, `newbalanceOrig`")

    if st.session_state.model is None:
        st.warning("⚠️ Train the model first (`python src/model_train.py`).")
    else:
        uploaded = st.file_uploader(
            "Upload Transaction CSV",
            type=["csv"],
            key="batch_uploader",
        )

        # Run on the synthetic data sample by default
        use_sample = st.checkbox("Use synthetic dataset sample instead", value=True)

        source_df = None
        if uploaded is not None:
            source_df = pd.read_csv(uploaded, encoding="utf-8")
        elif use_sample:
            source_df = _load_data_cached()
            if source_df is not None:
                st.info(f"Using `{config['data']['raw_path']}` ({len(source_df):,} rows)")

        if source_df is not None and st.button("🔍 Run Batch Prediction", key="batch_run"):
            with st.spinner("Scoring transactions…"):
                try:
                    results = predict_batch(
                        source_df,
                        st.session_state.model,
                        st.session_state.scaler,
                        config,
                    )

                    fraud_found = results["is_fraud"].sum()
                    st.success(
                        f"✅ Scored {len(results):,} transactions — "
                        f"**{fraud_found}** flagged as fraud ({fraud_found/len(results)*100:.1f}%)"
                    )

                    # Colour the label column
                    st.dataframe(
                        results.style.apply(
                            lambda row: [
                                "color: #FF4B4B" if row["is_fraud"] else "color: #00C9A7"
                            ] * len(row),
                            axis=1,
                        ),
                        use_container_width=True,
                        height=400,
                    )

                    # Download button
                    csv_out = results.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="⬇️ Download Results CSV",
                        data=csv_out,
                        file_name="fraud_predictions.csv",
                        mime="text/csv",
                    )
                except Exception as e:
                    st.error(f"Prediction failed: {e}")


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 3 — LIVE PREDICT
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("⚡ Live Transaction Scorer")
    st.caption("Enter a single transaction to get an instant fraud probability.")

    if st.session_state.model is None:
        st.warning("⚠️ Train the model first (`python src/model_train.py`).")
    else:
        with st.form("live_predict_form"):
            col1, col2 = st.columns(2)
            with col1:
                tx_type = st.selectbox(
                    "Transaction Type",
                    config["features"]["transaction_types"],
                    index=1,
                )
                amount = st.number_input(
                    "Amount ($)",
                    min_value=0.0,
                    max_value=1_000_000.0,
                    value=15_000.0,
                    step=100.0,
                )
            with col2:
                old_balance = st.number_input(
                    "Old Balance Orig ($)",
                    min_value=0.0,
                    max_value=1_000_000.0,
                    value=15_000.0,
                    step=100.0,
                )
                new_balance = st.number_input(
                    "New Balance Orig ($)",
                    min_value=0.0,
                    max_value=1_000_000.0,
                    value=0.0,
                    step=100.0,
                )

            submitted = st.form_submit_button("🔍 Predict", use_container_width=True)

        if submitted:
            tx = {
                "type": tx_type,
                "amount": amount,
                "oldbalanceOrg": old_balance,
                "newbalanceOrig": new_balance,
            }
            with st.spinner("Scoring transaction…"):
                try:
                    result = predict_transaction(
                        tx,
                        st.session_state.model,
                        st.session_state.scaler,
                        config,
                    )

                    st.markdown("---")
                    rc1, rc2 = st.columns([1, 1])

                    with rc1:
                        st.plotly_chart(
                            fraud_gauge(
                                result["fraud_probability"],
                                config["inference"]["fraud_threshold"],
                            ),
                            use_container_width=True,
                        )

                    with rc2:
                        if result["is_fraud"]:
                            st.error(f"## {result['label']}")
                            st.markdown(
                                f"**Probability:** `{result['fraud_probability']*100:.1f}%`\n\n"
                                "This transaction exceeds the fraud threshold and has been "
                                "flagged for review."
                            )
                        else:
                            st.success(f"## {result['label']}")
                            st.markdown(
                                f"**Probability:** `{result['fraud_probability']*100:.1f}%`\n\n"
                                "This transaction appears legitimate."
                            )

                        st.markdown("**Transaction Summary:**")
                        st.json(tx)

                except Exception as e:
                    st.error(f"Prediction error: {e}")


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 4 — MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.subheader("Model Performance Metrics")

    eval_r = st.session_state.eval_results
    if eval_r is None:
        st.warning(
            "⚠️ No evaluation results found. "
            "Run `python src/model_train.py` to train and evaluate the model."
        )
    else:
        # ── AUC Banner ─────────────────────────────────────────
        auc_val = eval_r.get("roc_auc", 0)
        st.metric("ROC-AUC Score", f"{auc_val:.4f}", delta="vs 0.5 random")

        st.markdown("---")

        # ── Classification Report ───────────────────────────────
        with st.expander("📋 Full Classification Report", expanded=False):
            st.code(eval_r.get("report", "N/A"), language="text")

        # ── Charts ─────────────────────────────────────────────
        pc1, pc2 = st.columns(2)
        with pc1:
            st.plotly_chart(
                roc_curve_chart(
                    eval_r["fpr"],
                    eval_r["tpr"],
                    eval_r["roc_auc"],
                ),
                use_container_width=True,
            )
        with pc2:
            st.plotly_chart(
                confusion_matrix_heatmap(eval_r["confusion_matrix"]),
                use_container_width=True,
            )

        # ── Feature Importance ──────────────────────────────────
        if "feature_names" in eval_r and "feature_importances" in eval_r:
            st.plotly_chart(
                feature_importance_bar(
                    eval_r["feature_names"],
                    eval_r["feature_importances"],
                ),
                use_container_width=True,
            )
