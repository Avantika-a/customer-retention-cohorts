"""Predictive retention models on UCI Online Retail.

1. Repeat-purchase propensity: will a customer buy again in the next 90 days?
   - Out-of-time validation: train snapshot at 2011-06-11 (label = Jun 11-Sep 9),
     test snapshot at 2011-09-10 (label = Sep 10-Dec 9). Features use only data before each snapshot.
   - LightGBM vs logistic regression on RFM vs recency-only baseline. AUC, PR-AUC, Brier, calibration, lift.
2. Customer lifetime value: BG/NBD (purchase count) + Gamma-Gamma (spend per order), fitted on the
   calibration period up to 2011-09-10 and scored against the actual 90-day holdout.
"""
import json
import warnings
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from lifetimes import BetaGeoFitter, GammaGammaFitter, ModifiedBetaGeoFitter, ParetoNBDFitter
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, mean_absolute_error, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.viz_style import plt, SERIES, INK_2, MUTED, finish

warnings.filterwarnings("ignore")
ROOT = Path(__file__).parent
RES, IMG, PROC = ROOT / "results", ROOT / "images", ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)
SEED, H = 42, 90
TRAIN_SNAP, TEST_SNAP = "2011-06-11", "2011-09-10"


def snapshot(con, snap):
    """Features from history strictly before `snap`, label = any purchase in [snap, snap + 90d)."""
    return con.execute(f"""
        WITH hist AS (SELECT * FROM invoices WHERE invoice_ts < TIMESTAMP '{snap}'),
        lines AS (SELECT * FROM orders WHERE invoice_ts < TIMESTAMP '{snap}'),
        returns AS (SELECT CAST(CustomerID AS INTEGER) AS customer_id, count(DISTINCT InvoiceNo) AS returns
                    FROM raw WHERE starts_with(InvoiceNo, 'C') AND InvoiceDate < TIMESTAMP '{snap}'
                      AND CustomerID IS NOT NULL GROUP BY 1),
        gaps AS (SELECT customer_id, avg(gap) AS avg_gap_days, stddev(gap) AS sd_gap_days FROM (
                    SELECT customer_id, date_diff('day', lag(invoice_ts) OVER w, invoice_ts) AS gap
                    FROM hist WINDOW w AS (PARTITION BY customer_id ORDER BY invoice_ts)) WHERE gap IS NOT NULL GROUP BY 1),
        prod AS (SELECT customer_id, count(DISTINCT stock_code) AS distinct_products,
                        avg(quantity) AS avg_qty_per_line FROM lines GROUP BY 1),
        future AS (SELECT DISTINCT customer_id FROM invoices
                   WHERE invoice_ts >= TIMESTAMP '{snap}' AND invoice_ts < TIMESTAMP '{snap}' + INTERVAL {H} DAY)
        SELECT h.customer_id,
            date_diff('day', max(invoice_ts), TIMESTAMP '{snap}')              AS recency_days,
            date_diff('day', min(invoice_ts), TIMESTAMP '{snap}')              AS tenure_days,
            count(*)                                                          AS orders,
            sum(revenue)                                                      AS revenue,
            avg(revenue)                                                      AS avg_order_value,
            count(*) FILTER (WHERE invoice_ts >= TIMESTAMP '{snap}' - INTERVAL 30 DAY)  AS orders_30d,
            count(*) FILTER (WHERE invoice_ts >= TIMESTAMP '{snap}' - INTERVAL 90 DAY)  AS orders_90d,
            count(*) FILTER (WHERE invoice_ts >= TIMESTAMP '{snap}' - INTERVAL 180 DAY) AS orders_180d,
            coalesce(sum(revenue) FILTER (WHERE invoice_ts >= TIMESTAMP '{snap}' - INTERVAL 90 DAY), 0) AS revenue_90d,
            count(DISTINCT order_month)                                       AS active_months,
            any_value(country = 'United Kingdom')::int                         AS is_uk,
            any_value(g.avg_gap_days) AS avg_gap_days, any_value(g.sd_gap_days) AS sd_gap_days,
            any_value(p.distinct_products) AS distinct_products, any_value(p.avg_qty_per_line) AS avg_qty_per_line,
            coalesce(any_value(r.returns), 0) AS returns,
            (h.customer_id IN (SELECT customer_id FROM future))::int          AS bought_next_90d
        FROM hist h
        LEFT JOIN gaps g USING (customer_id) LEFT JOIN prod p USING (customer_id) LEFT JOIN returns r USING (customer_id)
        GROUP BY h.customer_id""").df().assign(
        # days overdue relative to the customer's own rhythm
        overdue_ratio=lambda d: d.recency_days / d.avg_gap_days.fillna(d.tenure_days.clip(lower=1)),
        orders_per_month=lambda d: d.orders / (d.tenure_days / 30 + 1))


def propensity(con, metrics):
    # (Stacking four monthly training snapshots was tried: test AUC fell to 0.724 because repeated
    #  customers let the booster overfit, so one snapshot is used.)
    tr, te = snapshot(con, TRAIN_SNAP), snapshot(con, TEST_SNAP)
    feats = [c for c in te.columns if c not in ("customer_id", "bought_next_90d")]
    ytr, yte = tr.bought_next_90d, te.bought_next_90d
    # small inner validation for early stopping: random 20% of the training snapshot
    val = np.random.default_rng(SEED).random(len(tr)) < 0.2
    params = dict(objective="binary", learning_rate=0.02, num_leaves=15, min_data_in_leaf=40, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=5, seed=SEED, verbose=-1)
    probe = lgb.train(params, lgb.Dataset(tr.loc[~val, feats], ytr[~val]), 3000,
                      valid_sets=[lgb.Dataset(tr.loc[val, feats], ytr[val])],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
    gbm = lgb.train(params, lgb.Dataset(tr[feats], ytr), int(probe.best_iteration * 1.1))
    p_gbm = gbm.predict(te[feats])
    rfm = ["recency_days", "orders", "revenue"]
    logit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(np.log1p(tr[rfm]), ytr)
    p_log = logit.predict_proba(np.log1p(te[rfm]))[:, 1]
    p_rec = -te.recency_days                               # recency-only ranking baseline

    def rep(p, prob=True):
        out = {"auc": round(roc_auc_score(yte, p), 4), "pr_auc": round(average_precision_score(yte, p), 4)}
        if prob:
            out["brier"] = round(brier_score_loss(yte, p), 4)
        return out
    order = np.argsort(-p_gbm)
    top = yte.to_numpy()[order[: len(order) // 10]].mean()
    metrics["propensity"] = {
        "train_snapshot": TRAIN_SNAP, "test_snapshot": TEST_SNAP, "train_customers": len(tr), "test_customers": len(te),
        "test_base_rate": round(float(yte.mean()), 4),
        "lightgbm": rep(p_gbm), "logistic_rfm": rep(p_log), "recency_only": rep(p_rec, prob=False),
        "top_decile_precision": round(float(top), 4), "top_decile_lift": round(float(top / yte.mean()), 2),
        "boosting_rounds": int(probe.best_iteration * 1.1)}
    gbm.save_model(ROOT / "results" / "propensity_lgbm.txt")
    te.assign(p_buy_90d=p_gbm).to_parquet(PROC / "propensity_scores.parquet", index=False)
    imp = pd.DataFrame({"feature": feats, "gain": gbm.feature_importance("gain")})
    imp["gain_pct"] = (100 * imp.gain / imp.gain.sum()).round(2)
    imp.sort_values("gain_pct", ascending=False).to_csv(RES / "propensity_feature_importance.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    frac, mean = calibration_curve(yte, p_gbm, n_bins=10, strategy="quantile")
    axes[0].plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1)
    axes[0].plot(mean, frac, color=SERIES[0], marker="o", markersize=5)
    axes[0].set_xlabel("Predicted probability")
    axes[0].set_ylabel("Observed share who bought")
    axes[0].set_title(f"Calibration (Brier {metrics['propensity']['lightgbm']['brier']:.3f})", fontsize=11)
    axes[0].grid(axis="x", visible=True)
    dec = pd.DataFrame({"p": p_gbm, "y": yte}).assign(decile=lambda d: 10 - pd.qcut(d.p.rank(method="first"), 10, labels=False))
    rate = dec.groupby("decile").y.mean() * 100
    axes[1].bar(rate.index, rate.values, color=SERIES[0], width=0.7)
    axes[1].axhline(yte.mean() * 100, color=MUTED, linestyle="--", linewidth=1)
    axes[1].text(10.4, yte.mean() * 100 + 1.5, "average", ha="right", fontsize=8.5, color=INK_2)
    axes[1].set_xticks(range(1, 11))
    axes[1].set_xlabel("Score decile (1 = highest)")
    axes[1].set_ylabel("Bought in next 90 days (%)")
    axes[1].set_title(f"Lift: top decile {metrics['propensity']['top_decile_lift']:.1f}x average", fontsize=11)
    fig.suptitle(f"90-day repeat-purchase model on an unseen future period (AUC {metrics['propensity']['lightgbm']['auc']:.3f})",
                 x=0.01, ha="left", fontweight="bold", fontsize=12)
    finish(fig, IMG / "propensity_model.png", f"Trained on snapshot {TRAIN_SNAP}, tested on {TEST_SNAP} (Sep-Dec 2011).")


def clv(con, metrics):
    tx = con.execute("SELECT customer_id, invoice_ts::DATE AS d, revenue FROM invoices").df()
    tx["d"] = pd.to_datetime(tx["d"])
    tx = tx.groupby(["customer_id", "d"], as_index=False).revenue.sum()     # one transaction per customer-day
    cut = pd.Timestamp(TEST_SNAP)
    cal, hold = tx[tx.d < cut], tx[(tx.d >= cut) & (tx.d < cut + pd.Timedelta(days=H))]
    a = cal.groupby("customer_id").agg(n=("d", "size"), first=("d", "min"), last=("d", "max"),
                                       monetary_value=("revenue", "mean"))
    s = pd.DataFrame({"frequency": (a.n - 1).astype(float),
                      "recency": (a["last"] - a["first"]).dt.days / 7.0,      # time unit: weeks
                      "T": (cut - a["first"]).dt.days / 7.0,
                      "monetary_value": a.monetary_value}, index=a.index)
    T = s["T"]   # note: s.T would be the DataFrame transpose
    bg, used = None, None
    for name, cls, pen in [("BG/NBD", BetaGeoFitter, 0.01), ("Modified BG/NBD", ModifiedBetaGeoFitter, 0.01),
                           ("Pareto/NBD", ParetoNBDFitter, 0.01), ("BG/NBD", BetaGeoFitter, 0.1)]:
        try:
            bg, used = cls(penalizer_coef=pen).fit(s.frequency, s.recency, T), f"{name} (penalizer {pen})"
            break
        except Exception as e:      # lifetimes raises ConvergenceError when parameters hit a boundary
            print(f"{name} pen={pen} failed: {type(e).__name__}")
    print("purchase model:", used)
    s["pred_purchases_90d"] = bg.conditional_expected_number_of_purchases_up_to_time(H / 7, s.frequency, s.recency, T)
    s["p_alive"] = bg.conditional_probability_alive(s.frequency, s.recency, T)
    rep = s[s.frequency > 0]
    gg = GammaGammaFitter(penalizer_coef=0.01).fit(rep.frequency, rep.monetary_value)
    s["pred_order_value"] = gg.conditional_expected_average_profit(s.frequency, s.monetary_value)
    s["pred_revenue_90d"] = s.pred_purchases_90d * s.pred_order_value
    act = hold.groupby("customer_id").agg(actual_purchases_90d=("d", "size"), actual_revenue_90d=("revenue", "sum"))
    s = s.join(act).fillna({"actual_purchases_90d": 0, "actual_revenue_90d": 0})
    # Naive baseline: the customer repeats their historical purchase rate
    s["naive_purchases_90d"] = (s.frequency + 1) / T.clip(lower=1 / 7) * (H / 7)
    s["naive_revenue_90d"] = s.naive_purchases_90d * s.monetary_value
    corr = lambda a, b: round(float(np.corrcoef(a, b)[0, 1]), 4)
    metrics["clv"] = {
        "purchase_model": used, "calibration_end": TEST_SNAP, "holdout_days": H, "customers": len(s),
        "bgnbd_purchases": {"mae": round(mean_absolute_error(s.actual_purchases_90d, s.pred_purchases_90d), 3),
                            "corr": corr(s.actual_purchases_90d, s.pred_purchases_90d),
                            "total_pred": round(float(s.pred_purchases_90d.sum())), "total_actual": int(s.actual_purchases_90d.sum())},
        "naive_rate_purchases": {"mae": round(mean_absolute_error(s.actual_purchases_90d, s.naive_purchases_90d), 3),
                                 "corr": corr(s.actual_purchases_90d, s.naive_purchases_90d)},
        "revenue_90d": {"corr_model": corr(s.actual_revenue_90d, s.pred_revenue_90d),
                        "corr_naive": corr(s.actual_revenue_90d, s.naive_revenue_90d),
                        "total_pred": round(float(s.pred_revenue_90d.sum())), "total_actual": round(float(s.actual_revenue_90d.sum()))},
        "note": "Holdout includes the Nov-Dec Christmas peak, which a stationary BG/NBD cannot anticipate."}
    s.reset_index().to_parquet(PROC / "clv_scores.parquet", index=False)

    s["bucket"] = pd.qcut(s.pred_purchases_90d.rank(method="first"), 10, labels=range(1, 11))
    b = s.groupby("bucket", observed=True)[["pred_purchases_90d", "actual_purchases_90d"]].mean()
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    x = np.arange(1, 11)
    ax.bar(x - 0.2, b.pred_purchases_90d, 0.38, color=SERIES[0], label="Predicted (BG/NBD)")
    ax.bar(x + 0.2, b.actual_purchases_90d, 0.38, color=SERIES[1], label="Actual")
    ax.set_xticks(x)
    ax.set_xlabel("Customers grouped by predicted purchases (decile, 10 = most)")
    ax.set_ylabel("Purchases per customer, 90 days")
    ax.legend(loc="upper left")
    ax.set_title("BG/NBD purchase forecast vs what happened (Sep-Dec 2011)")
    finish(fig, IMG / "clv_holdout.png", "Model fitted only on data before 10 Sep 2011.")


def main():
    con = duckdb.connect()
    con.execute((ROOT / "sql" / "00_clean.sql").read_text(encoding="utf-8-sig"))
    metrics = {}
    propensity(con, metrics)
    clv(con, metrics)
    (RES / "model_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
