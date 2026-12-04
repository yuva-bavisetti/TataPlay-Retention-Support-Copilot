"""Audit the generated exports, save the clean tables and report the SQL results."""

import shutil
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from data_foundation import prepare_tables
from part_a_sql import cross_check_revenue, run_queries, write_database


def verify_exports(connection, folder):
    """Read both saved formats back and compare every column, value and missing cell."""
    for table in ("subscribers", "recharges", "plans"):
        csv_rows = pd.read_csv(folder / f"{table}.csv")
        sql_rows = pd.read_sql_query(f"SELECT * FROM {table} ORDER BY rowid", connection)
        pd.testing.assert_frame_equal(csv_rows, sql_rows)
        print(f"Verified CSV and SQLite agree: {table} ({len(csv_rows):,} rows)")


def report_queries(results, pandas_row):
    """Print the plan, unmatched subscriber, city rank and running-total reports."""
    revenue, unmatched, rankings, history = results
    print("\nQ1. Successful recharge revenue by plan")
    print(revenue.round(2).to_string(index=False))
    print(
        f"Pandas groupby confirmed {pandas_row['plan_name']}: "
        f"INR {pandas_row['total_revenue_inr']:,} total, "
        f"INR {pandas_row['average_recharge_inr']:.2f} average, "
        f"{pandas_row['subscriber_count']} subscribers"
    )

    print("\nQ2. Subscribers without a successful recharge")
    print(f"{len(unmatched)} subscribers, including {unmatched.tenure_months.eq(0).sum()} with zero tenure")

    print("\nQ3. Number of top spenders by city")
    winners = rankings.assign(
        first_by_rank=rankings["spend_rank"].eq(1),
        first_by_row_number=rankings["row_number"].eq(1),
    ).groupby("city")[["first_by_rank", "first_by_row_number"]].sum()
    assert winners["first_by_row_number"].eq(1).all()
    print(winners.to_string())
    print("Kolkata's first four rows")
    print(rankings.loc[rankings["city"].eq("Kolkata")].head(4).to_string(index=False))

    print("\nQ4. Successful recharges for TP00010")
    print(history.to_string(index=False))
    assert history["amount_inr"].cumsum().equals(history["running_total_inr"])


def main():
    """Rebuild Part A from the raw exports, publishing files after the checks pass."""
    root = Path(__file__).resolve().parent
    data = root / "data"
    raw = data / "raw"
    subscribers, recharges, plans = prepare_tables(raw)

    # Build a fresh database on each run so a retry cannot append duplicate rows.
    with TemporaryDirectory(dir=data, prefix="part-a-") as temporary:
        stage = Path(temporary)
        subscribers.to_csv(stage / "subscribers.csv", index=False)
        recharges.to_csv(stage / "recharges.csv", index=False)
        shutil.copyfile(raw / "plans.csv", stage / "plans.csv")
        database = stage / "tataplay.db"
        write_database(database, subscribers, recharges, plans)

        with closing(sqlite3.connect(database)) as connection:
            verify_exports(connection, stage)
            results = run_queries(connection, root / "sql" / "queries.sql")
            pandas_row = cross_check_revenue(results[0], subscribers, recharges, plans)
            report_queries(results, pandas_row)

        clean = data / "clean"
        clean.mkdir(exist_ok=True)
        for csv_file in stage.glob("*.csv"):
            csv_file.replace(clean / csv_file.name)
        database.replace(data / "tataplay.db")


if __name__ == "__main__":
    main()
