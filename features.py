"""Build observation-window features shared by modelling and the copilot."""
import pandas as pd

NUMERIC = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr",
           "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
           "channels_watched", "support_calls_90d", "n_success_6m", "n_failed_6m",
           "recency_days"]
CATEGORICAL = ["city", "plan_id", "payment_mode", "auto_renew"]
CUTOFF = pd.Timestamp("2026-03-31")


def build_features(subscribers, recharges):
    """Attach recharge counts and recency while preserving subscriber order."""
    rows = recharges.copy()
    rows["recharge_date"] = pd.to_datetime(rows["recharge_date"])
    rows = rows.loc[rows["recharge_date"].between(pd.Timestamp("2025-10-01"), CUTOFF)]
    counts = rows.groupby("subscriber_id")["status"].agg(
        n_success_6m=lambda s: (s == "success").sum(),
        n_failed_6m=lambda s: (s == "failed").sum(),
    )
    last = rows.loc[rows["status"].eq("success")].groupby("subscriber_id")["recharge_date"].max()
    counts["recency_days"] = (CUTOFF - last).dt.days
    result = subscribers.merge(counts, left_on="subscriber_id", right_index=True, how="left", validate="one_to_one")
    for col in ("n_success_6m", "n_failed_6m"):
        result[col] = result[col].fillna(0).astype(int)
    return result.replace({None: float("nan")})
