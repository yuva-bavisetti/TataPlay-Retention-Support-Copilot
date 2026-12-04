"""Segment subscribers and rank Part B's held-out accounts by revenue at risk."""
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from segments import segment_subscribers
from spend import SPEND_FEATURES, fit_spend_model


def retention_priority(scores, subscribers, segments, ridge):
    """Estimate spend if each test subscriber stays, then weight it by churn risk."""
    # Select in test-score order. A missing ID raises an error instead of silently
    # shrinking the test set. The target is used only to check and report outcomes.
    accounts = subscribers.set_index("subscriber_id")
    accounts = accounts.loc[scores["subscriber_id"]]
    ranked = scores.set_index("subscriber_id").copy()
    assert ranked["churned"].equals(accounts["churned"])
    assert ranked["churn_probability"].between(0, 1).all()
    ranked["predicted_next_recharge_inr"] = ridge.predict(accounts[SPEND_FEATURES])
    ranked["revenue_at_risk_inr"] = ranked["churn_probability"] * ranked["predicted_next_recharge_inr"]
    ranked["segment_name"] = segments.set_index("subscriber_id")["segment_name"]
    assert ranked.notna().all().all()
    columns = ["subscriber_id", "churn_probability", "predicted_next_recharge_inr",
               "revenue_at_risk_inr", "segment_name", "churned"]
    ordered = ranked.reset_index().sort_values(
        ["revenue_at_risk_inr", "subscriber_id"], ascending=[False, True]
    )
    return ordered.head(15)[columns].reset_index(drop=True)


def main():
    """Run all four Part C tasks and verify both exports before replacing them."""
    root = Path(__file__).resolve().parent
    output = root / "outputs"
    subscribers = pd.read_csv(root / "data" / "clean" / "subscribers.csv")
    scores = pd.read_csv(output / "test_scores.csv")
    assert len(subscribers) == 2400 and subscribers["subscriber_id"].is_unique
    assert len(scores) == 480 and scores["subscriber_id"].is_unique

    segments = segment_subscribers(subscribers)
    assert list(segments.columns) == ["subscriber_id", "segment_id", "segment_name"]
    assert len(segments) == len(subscribers)
    assert set(segments["subscriber_id"]) == set(subscribers["subscriber_id"])
    ridge = fit_spend_model(subscribers)
    priority = retention_priority(scores, subscribers, segments, ridge)
    print("\nPriority subscribers")
    print(priority.to_string(index=False))
    print(f"Total revenue at risk: INR {priority['revenue_at_risk_inr'].sum():,.2f}")
    print(f"Actual churners: {priority['churned'].sum()} of {len(priority)}")
    assert len(priority) == 15 and priority["churned"].sum() >= 9

    with TemporaryDirectory(dir=output) as temporary:
        stage = Path(temporary)
        for name, table in [("segments.csv", segments), ("retention_priority.csv", priority)]:
            table.to_csv(stage / name, index=False)
            saved = pd.read_csv(stage / name)
            pd.testing.assert_frame_equal(saved, table.reset_index(drop=True), check_exact=True)
        for name in ("segments.csv", "retention_priority.csv"):
            (stage / name).replace(output / name)


if __name__ == "__main__":
    main()
