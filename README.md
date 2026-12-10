# Customer Retention Analysis: Cohorts + RFM

Who keeps coming back? Cohort retention and RFM segmentation for a UK online gift retailer, using **541,909 transaction lines** from December 2010 to December 2011 (UCI Online Retail dataset). All cohort and segment logic is written in SQL (DuckDB).

![Cohort heatmap](images/cohort_heatmap.png)

## Key findings

- **Two-thirds of customers come back:** 65.3% of customers placed a second order, after a median of **51 days**. Repeat customers produce **92.8% of revenue** — retention *is* the business.
- **New customers retain at roughly half the rate of established ones.** Genuinely new customers (Jan–Jun 2011 cohorts) are 18.7% active one month after their first order and 24.3% by month five. The December 2010 group — every customer already active when the data starts — runs at 32–40% every month.
- **Retention climbs into Q4.** Almost every cohort's best month is October–November 2011; the December 2010 group hit **50.2% active in November**. Many customers are wholesalers stocking up for Christmas, so seasonality matters more than cohort age.
- **Champions are 28% of customers and 67% of revenue** (1,213 customers, median 12 days since last order, 9.5 orders on average).
- **£796k sits in "At risk" customers:** 606 previously frequent buyers whose last order was a median 135 days ago. They brought in 9.1% of all revenue — more than the Hibernating, Needs-attention and New segments combined — which makes them the obvious win-back target.
- **Outside the UK** (Germany, France, Spain) repeat rates are similar or higher (65–71%) with higher spend per customer.

![Retention curve](images/retention_curve.png)
![RFM segments](images/rfm_segments.png)

## Method

**1. Cleaning (`sql/00_clean.sql`)** — 541,909 → **391,150 lines**:

| Removed | Why |
|---|---|
| 135,080 lines with no CustomerID | Guest checkouts can't be followed over time |
| Cancellations (invoice starts with `C`) | Not purchases |
| Quantity ≤ 0 or price ≤ 0 | Returns, adjustments, free samples |
| Postage, fees, manual adjustments (`POST`, `M`, `BANK CHARGES`…) | Not products |
| Exact duplicate lines | Double-logged rows |

Result: 18,402 invoices from 4,334 customers, £8.74M revenue.

**2. Cohorts (`cohort_retention`)** — each customer's cohort is the month of their first invoice; retention = % of the cohort with at least one invoice *N* months later.

**3. Fair comparison (`retention_curves`)** — a naive "average retention by month" rises over time because later months only contain the oldest, most loyal cohort (survivorship bias). The fixed-cohort comparison avoids that, and separates the December 2010 group (left-censored: existing customers, not new ones).

**4. RFM (`rfm_segments`)** — Recency, Frequency and Monetary value each scored 1–5 with `NTILE(5)`, then mapped to segments:

| Segment | Rule | Customers | % revenue |
|---|---|---|---|
| Champions | R ≥ 4, F ≥ 4 | 1,213 | 67.3% |
| Loyal | R ≥ 3, F ≥ 3 | 781 | 14.7% |
| At risk | R ≤ 2, F ≥ 3 | 606 | 9.1% |
| Hibernating | everything else, mostly old one-time buyers | 1,127 | 6.1% |
| Needs attention | R = 3, F ≤ 2 | 370 | 1.9% |
| New / promising | R ≥ 4, F ≤ 2 | 237 | 0.9% |

## Recommendations

1. **Win back "At risk" first** — high past value, recently gone quiet.
2. **Fix the first 30 days.** The biggest drop is between the first and second order; a second-purchase offer around day 30–50 (before the 51-day median) targets exactly that gap.
3. **Plan for Q4.** Retention and spend peak in October–November; re-engagement campaigns in late summer catch customers before the peak.

## Predictive models (`models.py`)

### Who will buy again in the next 90 days?
- **Design.** Features come from history before a snapshot date. The label is whether the customer purchases in the 90 days after it. The model is trained on the **11 Jun 2011** snapshot (label window Jun–Sep) and tested on the **10 Sep 2011** snapshot (label window Sep–Dec). That test period is a different season the model never saw.
- **Features.** Recency, tenure, orders, revenue, order counts in the last 30/90/180 days, average and SD of days between orders, an "overdue" ratio (recency ÷ the customer's usual gap), product breadth, returns, and country.

| Model (test: 3,368 customers, base rate 57%) | ROC AUC | PR AUC | Brier |
|---|---|---|---|
| **LightGBM** | **0.738** | **0.810** | 0.212 |
| Logistic regression on log-RFM | 0.736 | 0.805 | 0.209 |
| Recency only | 0.684 | 0.718 | n/a |

- **Lift.** The top-scored 10% of customers bought again **96%** of the time, against 57% on average (**1.7× lift**).
- **Calibration** stays close to the diagonal on the future period.
- **Drivers.** The strongest signals are the *regularity* of a customer's past orders (the SD of their gaps) and how many months they were active.
- **Honest reading.** LightGBM barely beats a well-specified logistic regression here. Purchase timing in this data is mostly captured by RFM, and a simpler, explainable model would be a defensible production choice.
- **A failed experiment.** Stacking four monthly training snapshots was tried. It lowered test AUC to 0.724, because repeated customers let the trees overfit, so it was dropped.

![Propensity model](images/propensity_model.png)

### Customer lifetime value (BG/NBD + Gamma-Gamma)
- **Fit.** The models are fitted on transactions up to 10 Sep 2011 and scored against what each customer actually did over the next 90 days.
- **Model choice.** Standard BG/NBD failed to converge: its dropout parameter ran to the boundary, because hardly any customers "die" in one year. Modified BG/NBD was used instead, and the code records which model was fitted.

| | Purchases per customer, 90 days | Revenue per customer, 90 days |
|---|---|---|
| Correlation with actual, **model** | **0.79** | **0.82** |
| Correlation with actual, naive "same rate as before" | 0.23 | 0.53 |
| MAE, model vs naive | **0.93** vs 1.62 purchases | n/a |

The model ranks customers well. It under-forecasts the *total* (3,296 predicted vs 4,428 actual purchases) because the holdout contains the November–December Christmas peak, which a stationary model cannot see coming. A seasonal adjustment or a model trained on a full prior year would close that gap.

![CLV holdout](images/clv_holdout.png)

## Dashboard

```bash
streamlit run app.py
```
The dashboard has four tabs:
- **Cohort heatmap and retention curves.**
- **RFM segments.**
- **Who will buy again?** Pick a probability threshold to get the at-risk list, its revenue at stake, and how many of those customers really did not return.
- **CLV:** predicted vs actual.

![Dashboard](images/dashboard_propensity.jpg)

## Run it

```bash
pip install -r requirements.txt
python scripts/download_data.py    # downloads ~24 MB from UCI, converts to Parquet
python analysis.py                 # SQL cohorts + RFM
python models.py                   # propensity model + CLV
streamlit run app.py
```

## Data

[Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail), UCI Machine Learning Repository (Chen, 2015), CC BY 4.0. Raw files are not committed.

**Tools:** SQL (DuckDB), Python, pandas, LightGBM, scikit-learn, lifetimes (BG/NBD), Plotly, Streamlit, matplotlib
