"""Customer retention dashboard: cohorts, RFM, 90-day repeat-purchase scores and CLV.

    python analysis.py && python models.py
    streamlit run app.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).parent
RES, PROC = ROOT / "results", ROOT / "data" / "processed"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
FONT = dict(family="Segoe UI, system-ui, sans-serif", color="#191919", size=13)
st.set_page_config(page_title="Customer Retention", layout="wide")


def style(fig, h=360):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=80, b=10), title_y=0.97, font=FONT, plot_bgcolor="white",
                      paper_bgcolor="white", legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, title=None))
    fig.update_xaxes(showgrid=False, linecolor="#c2c2c2")
    fig.update_yaxes(gridcolor="#e7e7e7")
    return fig


st.title("Customer Retention — UK online retailer, Dec 2010 – Dec 2011")
mm = json.loads((RES / "model_metrics.json").read_text())
tab1, tab2, tab3, tab4 = st.tabs(["Cohorts", "RFM segments", "Who will buy again? (ML)", "Customer lifetime value"])

with tab1:
    c = pd.read_csv(RES / "cohort_retention.csv", parse_dates=["cohort_month"])
    grid = c.pivot(index="cohort_month", columns="month_number", values="retention_pct")
    grid.index = grid.index.strftime("%b %Y")
    fig = go.Figure(go.Heatmap(z=grid.values, x=grid.columns, y=grid.index, colorscale=[[0, "#eef5fe"], [1, "#0e3d7e"]],
                               zmin=0, zmax=50, zauto=False, texttemplate="%{z:.0f}", hovertemplate="%{y}, month %{x}: %{z:.1f}%<extra></extra>"))
    fig.update_layout(title="Monthly retention by first-purchase cohort (% active)", xaxis_title="Months since first purchase",
                      yaxis_autorange="reversed")
    st.plotly_chart(style(fig, 480), width="stretch")
    st.caption("Month 0 is 100% by definition and capped in the colour scale so later months stay readable.")
    curves = pd.read_csv(RES / "retention_curves.csv")
    fig = px.line(curves[curves.month_number > 0], x="month_number", y="retention_pct", color="cohort_group", markers=True,
                  color_discrete_sequence=SERIES, title="Retention curves: existing vs newly acquired customers",
                  labels={"month_number": "Months since first purchase", "retention_pct": "% active"})
    st.plotly_chart(style(fig), width="stretch")

with tab2:
    r = pd.read_csv(RES / "rfm_segments.csv")
    l, rr = st.columns(2)
    fig = go.Figure()
    fig.add_bar(y=r.segment, x=r.pct_customers, name="% of customers", orientation="h", marker_color=SERIES[0])
    fig.add_bar(y=r.segment, x=r.pct_revenue, name="% of revenue", orientation="h", marker_color=SERIES[1])
    fig.update_layout(title="RFM segments: customers vs revenue", yaxis_autorange="reversed", xaxis_title="%")
    l.plotly_chart(style(fig, 400), width="stretch")
    rr.dataframe(r, hide_index=True, width="stretch")

with tab3:
    p = mm["propensity"]
    k = st.columns(4)
    k[0].metric("ROC AUC (future period)", f"{p['lightgbm']['auc']:.3f}",
                f"{p['lightgbm']['auc'] - p['recency_only']['auc']:+.3f} vs recency-only", delta_color="normal")
    k[1].metric("PR AUC", f"{p['lightgbm']['pr_auc']:.3f}")
    k[2].metric("Top-decile precision", f"{p['top_decile_precision']:.0%}")
    k[3].metric("Base rate", f"{p['test_base_rate']:.0%}")
    s = pd.read_parquet(PROC / "propensity_scores.parquet")
    thr = st.slider("Target customers whose probability of buying in the next 90 days is below", 0.05, 0.95, 0.35, 0.05)
    at_risk = s[s.p_buy_90d < thr].sort_values("revenue", ascending=False)
    a = st.columns(3)
    a[0].metric("Customers flagged", f"{len(at_risk):,}")
    a[1].metric("Their historical revenue", f"£{at_risk.revenue.sum():,.0f}")
    a[2].metric("Actually did not return", f"{1 - at_risk.bought_next_90d.mean():.0%}" if len(at_risk) else "–",
                help="Share of flagged customers who really made no purchase Sep 10 – Dec 9 2011")
    fig = px.histogram(s, x="p_buy_90d", color=s.bought_next_90d.map({1: "Bought again", 0: "Did not"}),
                       nbins=40, barmode="overlay", opacity=0.75, color_discrete_sequence=SERIES,
                       title="Score distribution on the test snapshot", labels={"p_buy_90d": "Predicted probability"})
    fig.add_vline(x=thr, line_dash="dash", line_color="#898989")
    st.plotly_chart(style(fig), width="stretch")
    st.dataframe(at_risk[["customer_id", "p_buy_90d", "recency_days", "orders", "revenue", "avg_gap_days"]]
                 .head(50).round(2), hide_index=True, width="stretch")
    imp = pd.read_csv(RES / "propensity_feature_importance.csv").head(10).iloc[::-1]
    fig = px.bar(imp, x="gain_pct", y="feature", orientation="h", color_discrete_sequence=[SERIES[0]],
                 title="Top features (share of split gain)", labels={"gain_pct": "%", "feature": ""})
    st.plotly_chart(style(fig, 360), width="stretch")

with tab4:
    c = mm["clv"]
    k = st.columns(4)
    k[0].metric("Purchase model", c["purchase_model"].split(" (")[0])
    k[1].metric("Corr. with actual purchases", f"{c['bgnbd_purchases']['corr']:.2f}",
                f"naive {c['naive_rate_purchases']['corr']:.2f}", delta_color="off")
    k[2].metric("MAE purchases / customer", f"{c['bgnbd_purchases']['mae']:.2f}",
                f"naive {c['naive_rate_purchases']['mae']:.2f}", delta_color="off")
    k[3].metric("Corr. with actual revenue", f"{c['revenue_90d']['corr_model']:.2f}")
    st.caption(c["note"] + f" Total predicted purchases {c['bgnbd_purchases']['total_pred']:,} vs actual "
               f"{c['bgnbd_purchases']['total_actual']:,}: the ranking is strong, the level is seasonal.")
    v = pd.read_parquet(PROC / "clv_scores.parquet")
    fig = px.scatter(v, x="pred_revenue_90d", y="actual_revenue_90d", log_x=True, log_y=True, opacity=0.5,
                     color_discrete_sequence=[SERIES[0]],
                     labels={"pred_revenue_90d": "Predicted 90-day revenue (£)", "actual_revenue_90d": "Actual (£)"},
                     title="Predicted vs actual 90-day customer value (customers with any holdout purchase)")
    st.plotly_chart(style(fig, 440), width="stretch")
    st.dataframe(v.sort_values("pred_revenue_90d", ascending=False)[
        ["customer_id", "frequency", "pred_purchases_90d", "pred_order_value", "pred_revenue_90d",
         "actual_revenue_90d"]].head(50).round(2), hide_index=True, width="stretch")
