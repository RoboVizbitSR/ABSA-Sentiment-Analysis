"""Result analysis page — table + chart of the last input's per-aspect sentiment."""
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import absa_app

st.set_page_config(page_title="Result Analysis", page_icon="📊", layout="wide")
st.title("📊 Result analysis")

results = st.session_state.get("results")
if not results:
    st.info("No analysis yet. Go to the **📝 Input** page, enter a tweet and click Analyze.")
    st.page_link("pages/1_Input.py", label="Go to Input →", icon="📝")
    st.stop()

st.markdown("**Tweet analyzed:**")
st.info(st.session_state.get("input_text", ""))

df = pd.DataFrame([{"aspect": r["aspect"], "sentiment": r["sentiment"],
                    "confidence": r["confidence"]} for r in results])

# table
show = df.copy()
show["confidence"] = (show["confidence"] * 100).round(1).astype(str) + "%"
st.dataframe(show, use_container_width=True, hide_index=True)

# per-aspect bar chart, coloured by predicted sentiment
fig, ax = plt.subplots(figsize=(8, 0.5 * len(df) + 1.2))
colors = [absa_app.SENTIMENT_COLORS.get(s, "#888888") for s in df["sentiment"]]
ax.barh(df["aspect"], df["confidence"], color=colors)
ax.set_xlim(0, 1.0)
ax.set_xlabel("confidence")
ax.invert_yaxis()
for i, (c, s) in enumerate(zip(df["confidence"], df["sentiment"])):
    ax.text(min(c + 0.01, 0.98), i, f"{s} ({c:.0%})", va="center", fontsize=8)
ax.set_title("Predicted sentiment per aspect")
fig.tight_layout()
st.pyplot(fig)

# sentiment mix + full probability breakdown
counts = df["sentiment"].value_counts().to_dict()
st.caption("Sentiment mix — " + ", ".join(f"{k}: {v}" for k, v in counts.items()))

with st.expander("Full probability breakdown"):
    prob_rows = []
    for r in results:
        row = {"aspect": r["aspect"]}
        row.update({k: round(v, 3) for k, v in r["probs"].items()})
        prob_rows.append(row)
    st.dataframe(pd.DataFrame(prob_rows), use_container_width=True, hide_index=True)
