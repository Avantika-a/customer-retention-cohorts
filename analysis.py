"""Customer retention: monthly cohorts, retention curve and RFM segmentation (UCI Online Retail)."""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.sql_runner import run_all
from src.viz_style import plt, SEQ, SERIES, INK_2, finish

ROOT = Path(__file__).parent
IMG = ROOT / "images"
IMG.mkdir(exist_ok=True)


def main():
    con = duckdb.connect()
    con.execute((ROOT / "sql" / "00_clean.sql").read_text())
    r = run_all(con, ROOT / "sql" / "queries.sql", ROOT / "results")

    # Cohort heatmap (month 0 is 100% by definition, so show months 1+)
    c = r["cohort_retention"].copy()
    c["cohort"] = pd.to_datetime(c["cohort_month"]).dt.strftime("%b %Y")
    order = pd.to_datetime(c["cohort_month"]).drop_duplicates().sort_values().dt.strftime("%b %Y")
    sizes = c.drop_duplicates("cohort").set_index("cohort")["cohort_size"].reindex(order)
    grid = c[c.month_number > 0].pivot(index="cohort", columns="month_number", values="retention_pct").reindex(order)
    fig, ax = plt.subplots(figsize=(11, 6))
    im = ax.imshow(grid.values, cmap=SEQ, aspect="auto", vmin=0, vmax=50)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5,
                        color="white" if v > 28 else "#191919")
    ax.set_xticks(range(grid.shape[1]), grid.columns)
    ax.set_yticks(range(len(order)), [f"{o}  (n={sizes[o]:,})" for o in order])
    ax.set_xlabel("Months since first purchase")
    ax.grid(False)
    ax.set_title("Monthly cohort retention: % of each cohort buying again")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, label="% retained").outline.set_visible(False)
    finish(fig, IMG / "cohort_heatmap.png", "Dec 2011 is a partial month (data ends 9 Dec 2011), so the right-hand diagonal is understated.")

    # Retention curves: existing customers (Dec 2010) vs new 2011 customers
    rc = r["retention_curves"]
    rc = rc[rc.month_number > 0]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for color, (name, g) in zip(SERIES, rc.groupby("cohort_group", sort=True)):
        ax.plot(g["month_number"], g["retention_pct"], color=color, marker="o", markersize=5)
        last = g.iloc[-1]
        ax.annotate(f"{name}\n{last.retention_pct:.1f}% in month {last.month_number}",
                    (last.month_number, last.retention_pct), textcoords="offset points",
                    xytext=(8, 0), va="center", fontsize=9)
    ax.set_xlim(0.5, 14.5)
    ax.set_ylim(0, rc["retention_pct"].max() * 1.15)
    ax.set_xticks(range(1, 12))
    ax.set_xlabel("Months since first purchase")
    ax.set_ylabel("% of customers active")
    ax.set_title("Monthly retention: existing vs new customers")
    finish(fig, IMG / "retention_curve.png",
           "Jan-Jun 2011 line pools the six cohorts that were all observed for 5 full months.")

    # RFM segments: share of customers vs share of revenue
    s = r["rfm_segments"]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    y = np.arange(len(s))[::-1]
    h = 0.38
    ax.barh(y + h / 2, s["pct_customers"], h, color=SERIES[0], label="% of customers", edgecolor="white", linewidth=1.5)
    ax.barh(y - h / 2, s["pct_revenue"], h, color=SERIES[1], label="% of revenue", edgecolor="white", linewidth=1.5)
    for yy, a_, b_ in zip(y, s["pct_customers"], s["pct_revenue"]):
        ax.text(a_, yy + h / 2, f" {a_:.0f}%", va="center", fontsize=8.5, color=INK_2)
        ax.text(b_, yy - h / 2, f" {b_:.0f}%", va="center", fontsize=8.5, color=INK_2)
    ax.set_yticks(y, s["segment"])
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.legend(loc="lower right")
    ax.set_title("RFM segments: share of customers vs share of revenue")
    finish(fig, IMG / "rfm_segments.png")


if __name__ == "__main__":
    main()
