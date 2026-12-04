"""Audit the raw exports and prepare the three Part A tables with pandas."""

from pathlib import Path

import pandas as pd


def print_column_audit(name, table):
    """Report inferred types and missing values before changing the data."""
    missing = table.isna().sum()
    audit = pd.DataFrame({
        "dtype": table.dtypes.astype(str),
        "missing": missing,
        "missing_pct": (100 * missing / len(table)).round(2),
    })
    print(f"\nRaw {name}: {len(table)} rows, {len(table.columns)} columns")
    print(audit.to_string())


def invalid_ages(age):
    """Identify recorded ages outside the inclusive range from 10 to 100."""
    return age.notna() & ~age.between(10, 100)


def audit_raw(subscribers, recharges):
    """Measure row, spelling, amount and key problems in the untouched exports."""
    print_column_audit("subscribers", subscribers)
    print("Exact duplicate rows:", subscribers.duplicated().sum())
    print("Distinct subscriber IDs:", subscribers["subscriber_id"].nunique())
    print("Out-of-range ages:", invalid_ages(subscribers["age"]).sum())
    for column in ("city", "auto_renew"):
        counts = subscribers[column].value_counts()
        print(f"{len(counts)} raw {column} spellings:", counts.to_dict())

    print_column_audit("recharges", recharges)
    print("Exact duplicate rows:", recharges.duplicated().sum())
    print("Distinct recharge IDs:", recharges["recharge_id"].nunique())
    amounts = recharges["amount_inr"]
    non_numeric = amounts.notna() & pd.to_numeric(amounts, errors="coerce").isna()
    print("Non-numeric recorded amounts:", non_numeric.sum())
    counts = recharges["status"].value_counts()
    print(f"{len(counts)} raw status spellings:", counts.to_dict())
    orphan = ~recharges["subscriber_id"].isin(subscribers["subscriber_id"])
    print("Orphan recharges:", orphan.sum())


def clean_subscribers(raw):
    """Keep the first copy of each row, normalise labels and mask invalid ages."""
    subscribers = raw.drop_duplicates().copy()
    assert subscribers["subscriber_id"].is_unique, "Conflicting rows for a subscriber"
    expected_missing = subscribers.isna()
    city = subscribers["city"]
    aliases = {
        "Bangalore": "Bengaluru", "Bombay": "Mumbai", "Madras": "Chennai",
        "Calcutta": "Kolkata", "New Delhi": "Delhi", "Hyd": "Hyderabad",
    }
    subscribers["city"] = city.str.strip().str.title().replace(aliases)
    valid_cities = {"Bengaluru", "Mumbai", "Chennai", "Kolkata", "Delhi", "Hyderabad", "Pune"}
    assert subscribers["city"].dropna().isin(valid_cities).all(), "Unknown city"

    auto = subscribers["auto_renew"]
    auto_labels = {"y": "Yes", "yes": "Yes", "n": "No", "no": "No"}
    subscribers["auto_renew"] = auto.str.strip().str.lower().map(auto_labels)
    bad_age = invalid_ages(subscribers["age"])
    subscribers.loc[bad_age, "age"] = float("nan")
    expected_missing.loc[bad_age, "age"] = True
    assert subscribers.isna().equals(expected_missing), "Unexpected change to missing values"

    print("\nClean subscribers")
    print("Exact duplicates removed:", len(raw) - len(subscribers))
    print("Rows retained:", len(subscribers))
    print("City values changed:", (city.notna() & city.ne(subscribers["city"])).sum())
    print("City totals:", subscribers["city"].value_counts().to_dict())
    print("Auto-renew values changed:", (auto.notna() & auto.ne(subscribers["auto_renew"])).sum())
    print("Auto-renew totals:", subscribers["auto_renew"].value_counts().to_dict())
    print("Ages changed to missing:", bad_age.sum())
    for column in ("age", "payment_mode", "next_cycle_recharge_inr"):
        print(f"Missing {column}:", subscribers[column].isna().sum())
    churn = subscribers["churned"]
    print(f"Churned: {churn.sum()} of {len(churn)} ({100 * churn.mean():.2f}%)")
    return subscribers.reset_index(drop=True)


def clean_recharges(raw, subscribers):
    """Keep distinct matched rows and use each subscriber's price to repair text amounts."""
    distinct = raw.drop_duplicates()
    matched = distinct["subscriber_id"].isin(subscribers["subscriber_id"])
    recharges = distinct.loc[matched].copy()
    assert recharges["recharge_id"].is_unique, "Conflicting rows for a recharge"
    expected_missing = recharges.isna()

    status = recharges["status"]
    recharges["status"] = status.str.lower()
    assert recharges["status"].dropna().isin(["success", "failed", "pending"]).all()

    raw_amount = recharges["amount_inr"]
    amount = pd.to_numeric(raw_amount, errors="coerce")
    needs_price = raw_amount.notna() & amount.isna()
    monthly_prices = subscribers.set_index("subscriber_id")["monthly_recharge_inr"]
    amount.loc[needs_price] = recharges.loc[needs_price, "subscriber_id"].map(monthly_prices)
    recharges["amount_inr"] = amount.astype("Int64")

    dates = pd.to_datetime(recharges["recharge_date"], format="%Y-%m-%d", errors="raise")
    recharges["recharge_date"] = dates.dt.date
    assert recharges.isna().equals(expected_missing), "Unexpected change to missing values"
    success = recharges["status"].eq("success")

    print("\nClean recharges")
    print("Exact duplicates removed:", len(raw) - len(distinct))
    print("Orphan rows removed:", (~matched).sum())
    print("Rows retained:", len(recharges))
    print("Status values changed:", (status.notna() & status.ne(recharges["status"])).sum())
    print("Status totals:", recharges["status"].value_counts().to_dict())
    print("Plain numeric amounts parsed:", (raw_amount.notna() & ~needs_price).sum())
    print("Text amounts rebuilt:", needs_price.sum())
    print("Dates parsed:", dates.notna().sum())
    print("Total successful amount (INR):", recharges.loc[success, "amount_inr"].sum())
    return recharges.reset_index(drop=True)


def prepare_tables(raw_dir: Path):
    """Read, audit and clean the raw exports, leaving the plan catalogue unchanged."""
    raw_subscribers = pd.read_csv(raw_dir / "subscribers.csv")
    raw_recharges = pd.read_csv(raw_dir / "recharges.csv")
    plans = pd.read_csv(raw_dir / "plans.csv")
    audit_raw(raw_subscribers, raw_recharges)
    subscribers = clean_subscribers(raw_subscribers)
    recharges = clean_recharges(raw_recharges, subscribers)
    assert plans["plan_id"].is_unique, "Duplicate plan IDs"
    assert subscribers["plan_id"].isin(plans["plan_id"]).all(), "Unknown subscriber plan"
    print("Unchanged plans:", len(plans))
    return subscribers, recharges, plans
