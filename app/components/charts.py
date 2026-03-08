"""
charts.py — Reusable Plotly chart widgets for the Streamlit dashboard.

Each function returns a Plotly Figure that can be rendered with
st.plotly_chart(fig, use_container_width=True).
"""

import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from typing import Optional


# ─── Color Palette ───────────────────────────────────────────────────────────
COLORS = {
    "fraud": "#FF4B4B",
    "legit": "#00C9A7",
    "primary": "#7C3AED",
    "secondary": "#3B82F6",
    "bg": "#0F172A",
    "card": "#1E293B",
    "text": "#F1F5F9",
    "muted": "#94A3B8",
}


def fraud_gauge(probability: float, threshold: float = 0.5) -> go.Figure:
    """
    Render a gauge chart showing fraud probability.

    Args:
        probability: Fraud probability (0–1).
        threshold: Decision threshold line position.

    Returns:
        Plotly Figure.
    """
    color = COLORS["fraud"] if probability >= threshold else COLORS["legit"]

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=round(probability * 100, 1),
            number={"suffix": "%", "font": {"size": 40, "color": color}},
            delta={"reference": threshold * 100, "valueformat": ".1f"},
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%"},
                "bar": {"color": color},
                "bgcolor": COLORS["card"],
                "steps": [
                    {"range": [0, threshold * 100], "color": "#14532D"},
                    {"range": [threshold * 100, 100], "color": "#7F1D1D"},
                ],
                "threshold": {
                    "line": {"color": "white", "width": 3},
                    "thickness": 0.85,
                    "value": threshold * 100,
                },
            },
            title={"text": "Fraud Probability", "font": {"size": 18, "color": COLORS["text"]}},
        )
    )
    fig.update_layout(
        paper_bgcolor=COLORS["bg"],
        font_color=COLORS["text"],
        height=260,
        margin=dict(t=40, b=0, l=20, r=20),
    )
    return fig


def class_distribution_bar(df: pd.DataFrame, label_col: str = "isFraud") -> go.Figure:
    """
    Bar chart of class distribution (Legit vs Fraud).

    Args:
        df: DataFrame with a boolean/binary label column.
        label_col: Column name for the target variable.

    Returns:
        Plotly Figure.
    """
    counts = df[label_col].value_counts().rename(index={0: "✅ Legit", 1: "🚨 Fraud"})
    fig = go.Figure(
        go.Bar(
            x=list(counts.index),
            y=list(counts.values),
            marker_color=[COLORS["legit"], COLORS["fraud"]],
            text=list(counts.values),
            textposition="auto",
        )
    )
    fig.update_layout(
        title="Class Distribution",
        paper_bgcolor=COLORS["bg"],
        plot_bgcolor=COLORS["card"],
        font_color=COLORS["text"],
        height=320,
        margin=dict(t=50, b=20, l=20, r=20),
        xaxis=dict(title="Class"),
        yaxis=dict(title="Count", gridcolor="#334155"),
    )
    return fig


def roc_curve_chart(fpr: np.ndarray, tpr: np.ndarray, auc: float) -> go.Figure:
    """
    Plot the ROC curve with AUC annotation.

    Args:
        fpr: False positive rate array.
        tpr: True positive rate array.
        auc: Area under the ROC curve.

    Returns:
        Plotly Figure.
    """
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name=f"ROC (AUC = {auc:.3f})",
            line=dict(color=COLORS["primary"], width=2.5),
            fill="tozeroy",
            fillcolor="rgba(124, 58, 237, 0.15)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Classifier",
            line=dict(color=COLORS["muted"], dash="dash", width=1.5),
        )
    )
    fig.update_layout(
        title=f"ROC Curve  (AUC = {auc:.4f})",
        paper_bgcolor=COLORS["bg"],
        plot_bgcolor=COLORS["card"],
        font_color=COLORS["text"],
        height=380,
        margin=dict(t=50, b=40, l=50, r=20),
        xaxis=dict(title="False Positive Rate", gridcolor="#334155", range=[0, 1]),
        yaxis=dict(title="True Positive Rate", gridcolor="#334155", range=[0, 1.02]),
        legend=dict(bgcolor=COLORS["card"], bordercolor="#334155", borderwidth=1),
    )
    return fig


def confusion_matrix_heatmap(cm: np.ndarray) -> go.Figure:
    """
    Render the confusion matrix as a labelled heatmap.

    Args:
        cm: 2×2 confusion matrix array [[TN, FP], [FN, TP]].

    Returns:
        Plotly Figure.
    """
    labels = ["✅ Legit", "🚨 Fraud"]
    annotations = []
    for i in range(2):
        for j in range(2):
            annotations.append(
                dict(
                    x=labels[j],
                    y=labels[i],
                    text=str(cm[i, j]),
                    font=dict(size=20, color="white"),
                    showarrow=False,
                )
            )

    fig = go.Figure(
        go.Heatmap(
            z=cm,
            x=labels,
            y=labels,
            colorscale=[
                [0.0, COLORS["card"]],
                [0.5, "#312E81"],
                [1.0, COLORS["primary"]],
            ],
            showscale=False,
        )
    )
    fig.update_layout(
        title="Confusion Matrix",
        annotations=annotations,
        paper_bgcolor=COLORS["bg"],
        plot_bgcolor=COLORS["card"],
        font_color=COLORS["text"],
        height=360,
        margin=dict(t=50, b=40, l=80, r=20),
        xaxis=dict(title="Predicted", side="bottom"),
        yaxis=dict(title="Actual", autorange="reversed"),
    )
    return fig


def feature_importance_bar(
    feature_names: list,
    importances: np.ndarray,
    top_n: int = 12,
) -> go.Figure:
    """
    Horizontal bar chart of top-N feature importances.

    Args:
        feature_names: List of feature column names.
        importances: Array of importance scores from the model.
        top_n: Number of top features to display.

    Returns:
        Plotly Figure.
    """
    pairs = sorted(zip(feature_names, importances), key=lambda x: x[1])
    pairs = pairs[-top_n:]  # keep top N

    names, scores = zip(*pairs)
    fig = go.Figure(
        go.Bar(
            x=list(scores),
            y=list(names),
            orientation="h",
            marker=dict(
                color=list(scores),
                colorscale="Purples",
                showscale=False,
            ),
        )
    )
    fig.update_layout(
        title=f"Top {top_n} Feature Importances",
        paper_bgcolor=COLORS["bg"],
        plot_bgcolor=COLORS["card"],
        font_color=COLORS["text"],
        height=max(300, top_n * 30),
        margin=dict(t=50, b=40, l=160, r=20),
        xaxis=dict(title="Importance Score", gridcolor="#334155"),
        yaxis=dict(title="", gridcolor="#334155"),
    )
    return fig


def amount_distribution(df: pd.DataFrame) -> go.Figure:
    """
    Overlapping histogram of transaction amounts for Legit vs Fraud.

    Args:
        df: DataFrame with 'amount' and 'isFraud' columns.

    Returns:
        Plotly Figure.
    """
    legit = df[df["isFraud"] == 0]["amount"]
    fraud = df[df["isFraud"] == 1]["amount"]

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=legit,
            name="✅ Legit",
            opacity=0.65,
            marker_color=COLORS["legit"],
            nbinsx=40,
        )
    )
    fig.add_trace(
        go.Histogram(
            x=fraud,
            name="🚨 Fraud",
            opacity=0.75,
            marker_color=COLORS["fraud"],
            nbinsx=40,
        )
    )
    fig.update_layout(
        barmode="overlay",
        title="Transaction Amount Distribution",
        paper_bgcolor=COLORS["bg"],
        plot_bgcolor=COLORS["card"],
        font_color=COLORS["text"],
        height=340,
        margin=dict(t=50, b=40, l=50, r=20),
        xaxis=dict(title="Amount ($)", gridcolor="#334155"),
        yaxis=dict(title="Count", gridcolor="#334155"),
        legend=dict(bgcolor=COLORS["card"]),
    )
    return fig
