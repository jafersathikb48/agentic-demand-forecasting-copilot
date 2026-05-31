import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.agent.agent import ask  # noqa: E402
from src.agent.tools import Toolbox  # noqa: E402

load_dotenv()
st.set_page_config(page_title="Demand Forecasting Copilot", layout="wide")
try:
    box = st.cache_resource(Toolbox.load)()
    results = json.loads(Path("reports/results.json").read_text())
except FileNotFoundError:
    st.error("Data files are missing. Run `make pipeline` first.")
    st.stop()
st.title("Demand Forecasting Copilot")
tabs = st.tabs(["Forecasts", "Leaderboard", "Hierarchy", "Inventory", "Chat"])
store = st.sidebar.selectbox("Store", sorted(box.forecast["store"].unique()))
product = st.sidebar.selectbox("Product", sorted(box.forecast["product"].unique()))

with tabs[0]:
    f = box.forecast.query("store == @store and product == @product").set_index("date")
    st.line_chart(f[["lower", "forecast", "upper"]])
with tabs[1]:
    st.dataframe(pd.DataFrame(results["leaderboard"]).T)
    st.metric("90% interval empirical coverage", f"{results['conformal_90_coverage']:.1%}")
with tabs[2]:
    level = st.selectbox("Level", ["region", "store", "category"])
    lookup = box.history[["store", "region"]].drop_duplicates()
    data = box.forecast.merge(lookup, on="store")
    st.line_chart(data.pivot_table(index="date", columns=level, values="forecast",
                                   aggfunc="sum"))
with tabs[3]:
    st.dataframe(pd.DataFrame(box.recommend_reorders(store, top=20)["items"]))
with tabs[4]:
    question = st.chat_input(f"Why is the forecast for {product} at {store} high next week?")
    if question:
        st.chat_message("user").write(question)
        reply = ask(question, box)
        st.chat_message("assistant").write(reply["answer"])
        with st.expander("Tool outputs"):
            st.json(reply["outputs"])
