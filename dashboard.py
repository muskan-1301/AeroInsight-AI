"""Streamlit entry point for inspecting airline reviews."""
from pathlib import Path
import os

import pandas as pd
import streamlit as st

from aero import SAMPLE, discover_topics, evaluate, model, predict, read_reviews, review_signals, summarize

st.set_page_config(page_title="AeroInsight AI", page_icon="✈️")
st.title("AeroInsight AI")
st.write("Explore airline reviews and check what prompts each service suggestion.")


@st.cache_resource
def load(path, version):
    rows = read_reviews(path)
    text, ratings, _ = map(list, zip(*rows))
    return rows, model().fit(text, ratings), evaluate(rows), discover_topics(text)


path = Path(os.environ.get("AERO_REVIEWS", str(SAMPLE)))
try:
    rows, estimator, evaluation, topics = load(path, path.stat().st_mtime_ns)
except (ValueError, OSError) as error:
    st.error(str(error))
    st.stop()

if path.resolve() == SAMPLE.resolve():
    st.caption("Using 30 synthetic reviews. Evaluation describes this demo dataset.")
overview, assessment = st.tabs(["Review dashboard", "Analyze a review"])
with overview:
    columns = st.columns(3)
    counters = summarize(rows)
    for amount, title, column in zip(counters, ("Star ratings", "Sentiment", "Service themes"), columns):
        column.subheader(title)
        column.bar_chart(pd.Series(dict(sorted(amount.items())), dtype="int64", name="Reviews"))
    selected = st.multiselect("Filter by star rating", [1, 2, 3, 4, 5])
    st.dataframe([{"Review": text, "Stars": rating, "Sentiment": review_signals(text)[0]}
                  for text, rating, group in rows if not selected or rating in selected], hide_index=True)
    with st.expander("Grouped validation and training-median baseline"):
        st.json(evaluation)
    with st.expander("Exploratory topics"):
        st.write("LDA groups words that occur together. Read the reviews before naming a theme.")
        for terms in topics:
            st.markdown(f"- {terms}")
with assessment:
    with st.form("review"):
        text = st.text_area("Passenger review", max_chars=2000)
        submitted = st.form_submit_button("Analyze")
    if submitted:
        try:
            result = predict(estimator, text)
        except ValueError as error:
            st.warning(str(error))
        else:
            if result["stars"] is None:
                st.info("This review has no terms in the training vocabulary. A star estimate is unavailable.")
            else:
                st.metric("Estimated rating", f"{result['stars']} / 5")
                st.write(f"Satisfaction — {result['satisfaction']}")
            st.write(f"Rule-based sentiment — {result['sentiment']}")
            for action in result["actions"]:
                st.write(f"**{action['area']}** — {action['suggestion']} Keywords: {', '.join(action['words'])}.")
            if not result["actions"]:
                st.write("No service keywords found. Read the review to decide what action fits.")
