import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from src.pipeline import feature_importance

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
metadata_path = MODEL_DIR / "training_metadata.json"

st.title("Model insights")
st.caption(
    "Evaluation results for the disclosed proxies, model behavior, and limitations."
)

if not metadata_path.is_file():
    st.info("Run `python train.py` to generate model evaluation metrics.")
    st.stop()

metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

with st.container(horizontal=True):
    st.metric(
        "Training listings",
        f"{metadata['rows_train']:,}",
        border=True,
    )
    st.metric(
        "Test listings",
        f"{metadata['rows_test']:,}",
        border=True,
    )
    st.metric(
        "Scenario horizon",
        f"{metadata['forecast_years']} years",
        border=True,
    )

classification = metadata["classification_metrics"]
regression = metadata["regression_metrics"]

classification_tab, regression_tab = st.tabs(
    ["Investment classifier", "Five-year scenario"]
)

with classification_tab:
    metric_row = st.columns(4)
    for column, (label, key) in zip(
        metric_row,
        [
            ("Accuracy", "accuracy"),
            ("Precision", "precision"),
            ("Recall", "recall"),
            ("ROC AUC", "roc_auc"),
        ],
    ):
        column.metric(label, f"{classification[key]:.1%}", border=True)

    left, right = st.columns(2)
    with left:
        st.subheader("Confusion matrix")
        confusion = pd.DataFrame(
            metadata["classification_confusion_matrix"],
            index=["Actual: caution", "Actual: proxy-good"],
            columns=["Predicted: caution", "Predicted: proxy-good"],
        )
        st.dataframe(confusion, width="stretch")
    with right:
        st.subheader("Model limitation")
        st.info(
            "Classification quality measures agreement with the market-median "
            "proxy. It does not predict actual investment returns.",
            title="Read with care",
        )

    try:
        classifier = joblib.load(MODEL_DIR / "classifier.joblib")
        importance = feature_importance(classifier)
        figure = px.bar(
            importance,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Largest classifier coefficient magnitudes",
        ).update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(figure, width="stretch")
    except (OSError, ValueError, KeyError) as error:
        st.warning(f"Could not load model explanation: {error}")

with regression_tab:
    left, middle, right = st.columns(3)
    left.metric("RMSE", f"{regression['rmse']:.2f} lakh", border=True)
    middle.metric("MAE", f"{regression['mae']:.2f} lakh", border=True)
    right.metric("R-squared", f"{regression['r2']:.3f}", border=True)

    st.warning(
        "The five-year target is derived from the asking price and a fixed "
        "growth scenario. It is not a realized-price forecast.",
        title="Scenario-derived estimate",
    )
    st.caption(
        f"Training scenario: {metadata['annual_growth_rate']:.0%} per year "
        f"for {metadata['forecast_years']} years."
    )
