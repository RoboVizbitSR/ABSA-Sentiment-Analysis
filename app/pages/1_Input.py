"""Input page — enter a tweet and the aspects to analyze, then run the model."""
import streamlit as st

import absa_app

st.set_page_config(page_title="Input", page_icon="📝", layout="wide")
st.title("📝 Input")

if not absa_app.model_exists():
    st.error(f"Model not found at `{absa_app.MODEL_PATH}`. Train `absa_notebook_twitter.ipynb` first.")
    st.stop()

st.write("Paste an airline tweet, choose the aspects to analyze, and click **Analyze**.")

text = st.text_area(
    "Tweet / review text",
    value=st.session_state.get("input_text", ""),
    height=120,
    placeholder="e.g. Flight delayed three hours and no one at the gate told us anything.",
)

aspects_raw = st.text_area(
    "Aspects to analyze (one per line)",
    value="\n".join(st.session_state.get("aspects", absa_app.DEFAULT_ASPECTS)),
    height=200,
    help="These start from a preset airline list — edit or add your own.",
)

if st.button("Analyze", type="primary"):
    aspects = [a.strip() for a in aspects_raw.splitlines() if a.strip()]
    if not text.strip():
        st.warning("Please enter some text.")
    elif not aspects:
        st.warning("Please enter at least one aspect.")
    else:
        with st.spinner("Analyzing…"):
            results = absa_app.predict_aspects(text, aspects)
        st.session_state["input_text"] = text
        st.session_state["aspects"] = aspects
        st.session_state["results"] = results
        st.success(f"Analyzed {len(results)} aspect(s).")
        st.page_link("pages/2_Result_Analysis.py", label="See Result analysis →", icon="📊")

if st.session_state.get("results"):
    st.caption("You have a previous analysis — open **📊 Result analysis** for the full view.")
