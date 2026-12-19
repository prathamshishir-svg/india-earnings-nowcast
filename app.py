"""Dashboard: live forecasts, accuracy by stage, and forecast vs actual per company.

Run:  streamlit run app.py
      streamlit run app.py -- --sample      (synthetic data)
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
SAMPLE = "--sample" in sys.argv
TAG = "sample_" if SAMPLE else ""
RESULTS, PREDICTIONS = ROOT / "results", ROOT / "predictions"

st.set_page_config(page_title="India earnings nowcast", layout="wide")
st.title("Nowcasting quarterly revenue of Indian listed companies")
st.caption("Forecasts of year-on-year revenue growth from public monthly data, made before results are "
           "announced. Educational project, not investment advice."
           + ("  **SYNTHETIC SAMPLE DATA.**" if SAMPLE else ""))

# ---------------------------------------------------------------- live ----
live_files = sorted(PREDICTIONS.glob(f"{TAG}FY*_stage*_*.csv"))
st.header("Latest forecasts")
if live_files:
    latest = pd.read_csv(live_files[-1])
    st.write(f"From `{live_files[-1].name}`: made on {latest['made_on'].iloc[0]}, "
             f"using data published by {latest['as_of'].iloc[0]}.")
    show = latest.dropna(subset=["model"]).sort_values("model")
    fig = go.Figure(go.Scatter(
        x=show["model"] * 100, y=show["company_id"], mode="markers",
        error_x=dict(type="data", symmetric=False,
                     array=(show["model_hi"] - show["model"]) * 100,
                     arrayminus=(show["model"] - show["model_lo"]) * 100),
        marker=dict(size=9)))
    fig.update_layout(height=40 + 28 * len(show), xaxis_title="Forecast revenue growth, % year on year (80% range)",
                      yaxis_title=None, margin=dict(l=10, r=10, t=10, b=40))
    fig.add_vline(x=0, line_width=1, line_color="gray")
    st.plotly_chart(fig, width="stretch")
else:
    st.info("No live forecasts yet. Run `python src/predict.py --quarter FY27Q3`.")

# ------------------------------------------------------------ backtest ----
scores_path, preds_path = RESULTS / f"{TAG}backtest_scores.csv", RESULTS / f"{TAG}backtest_predictions.csv"
if scores_path.exists():
    st.header("How accurate is it? Walk-forward backtest")
    scores = pd.read_csv(scores_path)
    sector = st.selectbox("Sector", sorted(scores["sector"].unique()))
    s = scores[scores["sector"] == sector]
    names = {"model": "Model", "volume_only": "Volume growth only", "last_quarter_growth": "Last quarter's growth",
             "no_growth": "No growth"}
    s = s.assign(method=s["method"].map(names), stage=s["stage"].map({1: "1 month in", 2: "2 months in", 3: "Quarter over"}))
    fig = px.line(s, x="stage", y="mae_pp", color="method", markers=True,
                  labels={"mae_pp": "Average error, percentage points of growth", "stage": "When the forecast was made",
                          "method": ""})
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=40))
    st.plotly_chart(fig, width="stretch")
    st.caption("Lower is better. The model should beat the simple rules, and should improve as each month of data arrives.")

    preds = pd.read_csv(preds_path)
    st.subheader("Forecast vs actual")
    company = st.selectbox("Company", sorted(preds.loc[preds["sector"] == sector, "company_id"].unique()))
    p = preds[(preds["company_id"] == company) & (preds["stage"] == 3)].sort_values("fiscal_quarter")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=p["fiscal_quarter"], y=p["target"] * 100, name="Actual", mode="lines+markers"))
    fig.add_trace(go.Scatter(x=p["fiscal_quarter"], y=p["model"] * 100, name="Forecast (quarter over)",
                             mode="markers", error_y=dict(type="data", symmetric=False,
                                                          array=(p["model_hi"] - p["model"]) * 100,
                                                          arrayminus=(p["model"] - p["model_lo"]) * 100)))
    fig.update_layout(yaxis_title="Revenue growth, % year on year", margin=dict(l=10, r=10, t=10, b=40))
    st.plotly_chart(fig, width="stretch")

live_scores = RESULTS / "live_scores.csv"
if live_scores.exists() and not SAMPLE:
    st.header("Live track record")
    st.dataframe(pd.read_csv(live_scores)[["company_id", "fiscal_quarter", "stage", "made_on", "model",
                                            "growth", "err_model_pp", "in_range"]])
