"""Store the cleaned tables and run the four Part A reports."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd


def write_database(path, subscribers, recharges, plans):
    """Write the clean tables to the staging database used by the Part A runner."""
    dates = pd.to_datetime(recharges["recharge_date"], errors="raise")
    recharges = recharges.assign(recharge_date=dates.dt.strftime("%Y-%m-%d"))

    with closing(sqlite3.connect(path)) as connection:
        subscribers.to_sql("subscribers", connection, if_exists="replace", index=False)
        recharges.to_sql("recharges", connection, if_exists="replace", index=False)
        plans.to_sql("plans", connection, if_exists="replace", index=False)


def run_queries(connection, sql_path):
    """Execute the four SELECT statements from the report file in their written order."""
    sql = Path(sql_path).read_text(encoding="utf-8")
    return [
        pd.read_sql_query(statement, connection)
        for statement in sql.split(";")
        if statement.strip()
    ]


def cross_check_revenue(q1, subscribers, recharges, plans):
    """Recalculate the leading plan's Q1 results in pandas and return the verified row."""
    successful = recharges.loc[
        recharges["status"] == "success", ["subscriber_id", "amount_inr"]
    ]
    payments = successful.merge(
        subscribers[["subscriber_id", "plan_id"]], on="subscriber_id", validate="many_to_one"
    ).merge(plans[["plan_id", "plan_name"]], on="plan_id", validate="many_to_one")
    grouped = payments.groupby("plan_name", as_index=False).agg(
        total_revenue_inr=("amount_inr", "sum"),
        average_recharge_inr=("amount_inr", "mean"),
        subscriber_count=("subscriber_id", "nunique"),
    )
    sql_row = q1.iloc[0]
    pandas_row = grouped.loc[grouped["plan_name"] == sql_row["plan_name"]].iloc[0]
    pd.testing.assert_series_equal(pandas_row, sql_row, check_names=False)
    return pandas_row
