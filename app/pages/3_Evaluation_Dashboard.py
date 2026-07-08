"""Evaluation dashboard — displays the SBERT model's exported test-set metrics."""
import os

import pandas as pd
import streamlit as st

import absa_app

st.set_page_config(page_title="Evaluation Dashboard", page_icon="📈", layout="wide")
st.title("📈 Evaluation dashboard")
st.caption("Held-out test-set performance of the fine-tuned SBERT + sparse-attention model.")

RD = absa_app.REPORTS_DIR
metrics_p = os.path.join(RD, "metrics.csv")
report_p = os.path.join(RD, "classification_report.txt")
cm_p = os.path.join(RD, "confusion_matrix.png")
err_p = os.path.join(RD, "error_analysis.csv")

if not os.path.exists(report_p):
    st.warning(
        f"No SBERT evaluation artifacts found in `{RD}`.\n\n"
        "Run **absa_notebook_twitter.ipynb** (section *Export evaluation artifacts*) to generate them."
    )
    st.stop()

if os.path.exists(metrics_p):
    m = pd.read_csv(metrics_p).iloc[0]
    c1, c2 = st.columns(2)
    c1.metric("Accuracy", f"{m['accuracy']:.3f}")
    c2.metric("Macro F1", f"{m['macro_F1']:.3f}")

left, right = st.columns(2)
with left:
    st.subheader("Confusion matrix")
    if os.path.exists(cm_p):
        st.image(cm_p, use_container_width=True)
    else:
        st.caption("confusion_matrix.png not found.")
with right:
    st.subheader("Classification report")
    with open(report_p) as f:
        st.code(f.read())

if os.path.exists(err_p):
    st.subheader("Error analysis — misclassified test examples")
    st.dataframe(pd.read_csv(err_p), use_container_width=True, hide_index=True)
