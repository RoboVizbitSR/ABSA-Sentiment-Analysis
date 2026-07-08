"""ABSA Streamlit app — Guide / Home page.

Run locally from the project root:
    streamlit run app/app.py
"""
from pathlib import Path

import streamlit as st

_ROOT = Path(__file__).resolve().parent.parent   # app/ -> project root

st.set_page_config(page_title="ABSA — US Airline Tweets", page_icon="✈️", layout="wide")

st.title("✈️ Aspect-Based Sentiment Analysis — US Airline Tweets")
st.caption("Fine-tuned SBERT + sparse-attention model · reimplementation of Marutho et al. (2024)")

st.markdown(
    """
## Guide

This app predicts the **sentiment toward specific aspects** of an airline tweet — not just an
overall positive/negative, but per aspect (e.g. *baggage → negative*, *staff → positive*).

### Pages (sidebar)
- **📝 Input** — paste a tweet and choose which aspects to analyze.
- **📊 Result analysis** — the aspect / sentiment / confidence table and chart for your last input.
- **📈 Evaluation dashboard** — the SBERT model's test-set metrics (accuracy, macro-F1, confusion matrix).

### How it works
1. Your text is **cleaned** (@mentions / URLs removed) and **lemmatized** — the same preprocessing used in training.
2. For **each aspect** you list, the fine-tuned **SBERT** encoder + **sparsemax** aspect-conditioned
   attention predicts `negative` / `neutral` / `positive` with a confidence score.
3. Results are shown as a table and a per-aspect bar chart.

### Notes
- Model file: `models/absa_model_sbert_twitter.pt` (produced by `absa_notebook_twitter.ipynb`).
- The evaluation dashboard reads `reports/twitter_sbert/` (produced by the notebook's *Export
  evaluation artifacts* cell). If it's empty, run that notebook once.
"""
)

if (_ROOT / "models" / "absa_model_sbert_twitter.pt").exists():
    st.success("Model found ✓ — head to **📝 Input** to start.")
    st.page_link("pages/1_Input.py", label="Go to Input →", icon="📝")
else:
    st.error(
        "Model not found at `models/absa_model_sbert_twitter.pt`. "
        "Train and save it by running `absa_notebook_twitter.ipynb` first."
    )
