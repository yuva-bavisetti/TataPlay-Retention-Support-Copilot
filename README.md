# Tata Play Subscriber Retention & Support Copilot

## Overview

This capstone uses fictional subscriber accounts, recharge transactions, tickets, policies and prices to study April 2026 churn. The observation window ends on 31 March 2026. All amounts are in INR. Part A turns the raw exports into three clean tables and a SQLite database for the later modelling and support tasks.

## Reproduce

From a fresh clone, use Windows PowerShell with 64-bit Python 3.12 and run these commands from the repository root. On the existing development machine, start at step 2 to reuse the project environment.

1. Create the environment.

   ```powershell
   py -3.12 -m venv .venv
   ```

2. Install the frozen dependencies and check their compatibility.

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe -m pip check
   ```

3. Generate the six raw CSVs and five policy documents.

   ```powershell
   .\.venv\Scripts\python.exe generate_data.py
   ```

4. Audit the raw exports, rebuild the clean CSVs and database, and print the four SQL reports and the pandas cross-check.

   ```powershell
   .\.venv\Scripts\python.exe part_a.py
   ```

5. Train and evaluate the churn models.

   ```powershell
   .\.venv\Scripts\python.exe part_b.py
   ```

Setup was verified on 64-bit Windows with Python 3.12.10, pip 26.3, SQLite 3.49.1 and Git 2.56.0.windows.2. The reference run used Python 3.11. All eight versioned assignment libraries matched the reference, their imports succeeded and `pip check` passed. The full environment is recorded in `requirements.txt` from `pip freeze`.

| Library | Installed | Library | Installed |
| --- | --- | --- | --- |
| pandas | 3.1.1 | Pydantic | 2.14.4 |
| NumPy | 2.4.6 | langchain-core | 1.8.4 |
| scikit-learn | 1.9.1 | ChromaDB | 1.5.9 |
| joblib | 1.6.0 | sentence-transformers | 6.3.0 |
| PyTorch | 2.15.0 | requests | 2.34.2 |

## Part A

### Input generation

The supplied generator uses seed 42. It writes the CSVs to `data/raw/` and the policy documents to `data/policies/`.

During setup, an independent run in an empty temporary directory produced the following final line. All 11 filenames and SHA-256 file hashes matched the existing workspace data.

```text
generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5
```

| Raw CSV | Rows, excluding the header |
| --- | ---: |
| subscribers.csv | 2,415 |
| recharges.csv | 13,055 |
| tickets.csv | 150 |
| plans.csv | 6 |
| few_shot_examples.csv | 13 |
| policy_eval.csv | 16 |

### Raw audit

Before cleaning, pandas read **2,415 rows × 17 columns** from `subscribers.csv` and **13,055 rows × 6 columns** from `recharges.csv`. Missing percentages use the raw row count of the corresponding file and are rounded to two decimals.

| Subscriber column | pandas dtype | Missing | Missing % |
| --- | --- | ---: | ---: |
| subscriber_id | str | 0 | 0.00 |
| city | str | 0 | 0.00 |
| plan_id | str | 0 | 0.00 |
| tenure_months | int64 | 0 | 0.00 |
| age | float64 | 99 | 4.10 |
| payment_mode | str | 116 | 4.80 |
| auto_renew | str | 0 | 0.00 |
| add_on_count | int64 | 0 | 0.00 |
| monthly_recharge_inr | int64 | 0 | 0.00 |
| hours_watched_per_week | float64 | 0 | 0.00 |
| hd_hours_per_week | float64 | 0 | 0.00 |
| sports_hours_per_week | float64 | 0 | 0.00 |
| channels_watched | int64 | 0 | 0.00 |
| support_calls_90d | int64 | 0 | 0.00 |
| closure_request_logged | str | 0 | 0.00 |
| next_cycle_recharge_inr | float64 | 516 | 21.37 |
| churned | int64 | 0 | 0.00 |

| Recharge column | pandas dtype | Missing | Missing % |
| --- | --- | ---: | ---: |
| recharge_id | str | 0 | 0.00 |
| subscriber_id | str | 0 | 0.00 |
| recharge_date | str | 0 | 0.00 |
| amount_inr | str | 0 | 0.00 |
| status | str | 0 | 0.00 |
| channel | str | 0 | 0.00 |

| Raw checkpoint | Measured | Reference |
| --- | ---: | ---: |
| Subscriber rows | 2,415 | 2,415 |
| Exact duplicate subscriber rows | 15 | 15 |
| Distinct subscriber IDs | 2,400 | 2,400 |
| Blank ages | 99 | 99 |
| Recorded ages outside 10–100 | 6 | 6 |
| Blank payment modes | 116 | 116 |
| Distinct raw city spellings | 22 | 22 |
| Distinct raw auto-renew spellings | 6 | 6 |
| Blank next-cycle amounts | 516 | 516 |
| Recharge rows | 13,055 | 13,055 |
| Exact duplicate recharge rows | 60 | 60 |
| Distinct recharge IDs | 12,995 | 12,995 |
| Recorded amounts that failed numeric conversion | 366 | 366 |
| Distinct raw status spellings | 6 | 6 |
| Recharge rows with an unknown subscriber ID | 10 | 10 |

### Clean subscribers

The pipeline kept the first occurrence of each exact row in file order. Removing 15 duplicates left 2,400 unique subscribers. All change counts below refer to these retained rows.

| Rule | Measured change |
| --- | --- |
| Trim city whitespace, standardise case and resolve aliases | 892 labels changed. Bangalore became Bengaluru, Bombay became Mumbai, Madras became Chennai, Calcutta became Kolkata, New Delhi became Delhi and Hyd became Hyderabad. |
| Standardise auto-renew | 695 labels changed. Y and yes map to Yes, and N and no map to No, regardless of case. |
| Mark recorded ages outside the inclusive range 10–100 as missing | 6 invalid ages became missing, giving 104 missing ages in total. |

| Clean city | Measured subscribers | Reference |
| --- | ---: | ---: |
| Mumbai | 524 | 524 |
| Delhi | 436 | 436 |
| Chennai | 391 | 391 |
| Bengaluru | 386 | 386 |
| Hyderabad | 262 | 262 |
| Pune | 245 | 245 |
| Kolkata | 156 | 156 |

| Clean subscriber checkpoint | Measured | Reference |
| --- | ---: | ---: |
| Subscribers | 2,400 | 2,400 |
| Auto-renew No | 1,355 | 1,355 |
| Auto-renew Yes | 1,045 | 1,045 |
| Missing age | 104 | 104 |
| Missing payment_mode | 114 | 114 |
| April churners | 514 (21.42%) | 514 (21.42%) |

The clean table also retains 514 missing next-cycle amounts. **No missing value was filled in Part A.** Imputation belongs inside the Part B training pipeline after the split so held-out subscribers cannot influence the values learned for training.

### Clean recharges and plans

| Rule in execution order | Measured change |
| --- | --- |
| Keep the first occurrence of each exact recharge row | Removed 60 duplicates, leaving 12,995 rows. |
| Keep recharges linked to a clean subscriber | Removed 10 orphans, leaving 12,985 rows. |
| Lowercase status | Changed 5,099 labels. |
| Convert amounts to integer INR | Parsed 12,621 plain numeric entries. Rebuilt the other 364 from the matching subscriber's `monthly_recharge_inr`, which includes add-ons. Two of the 366 raw text amounts had already disappeared with duplicate removal. |
| Parse the ISO date | Parsed all 12,985 dates and saved them as YYYY-MM-DD in CSV and SQLite. |
| Copy the plan catalogue | Preserved all six plan rows and all five columns. The raw and clean plan files match byte for byte. |

| Clean recharge checkpoint | Measured | Reference |
| --- | ---: | ---: |
| Rows | 12,985 | 12,985 |
| Amounts rebuilt | 364 | 364 |
| Successful | 11,442 | 11,442 |
| Failed | 1,422 | 1,422 |
| Pending | 121 | 121 |
| Total successful amount (INR) | 6,457,573 | 6,457,573 |

### SQLite and SQL results

`part_a.py` writes `data/clean/subscribers.csv`, `data/clean/recharges.csv` and `data/clean/plans.csv`. It uses pandas `to_sql` through Python's `sqlite3` connection to write the same three tables to `data/tataplay.db`. It reads both formats back, compares their rows and executes the four statements in `sql/queries.sql`. Every reference value for the following queries matched at the precision shown.

#### Q1. Successful recharge revenue by plan

An inner join links each successful recharge to its subscriber and plan. The average uses successful transactions as its denominator. The last column counts each paying subscriber once per plan.

| Plan | Total revenue (INR) | Average recharge (INR) | Distinct subscribers |
| --- | ---: | ---: | ---: |
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

An independent pandas merge and groupby confirmed all three Premium figures. The code checks the average before rounding it for display.

#### Q2. Subscribers without a successful recharge

The left join found **76 subscribers**, including **68 with zero months of tenure**. An inner join requires a matching successful recharge, so it would drop all 76 subscribers at the join step. A left join keeps their subscriber rows and leaves the unmatched recharge key NULL, allowing the query to count them.

#### Q3. Top spenders within each city

The query totals successful spend per subscriber, counting an empty recharge history as zero, then ranks the totals within each city.

| City | Subscribers with RANK() = 1 | Subscribers with ROW_NUMBER() = 1 |
| --- | ---: | ---: |
| Bengaluru | 10 | 1 |
| Chennai | 10 | 1 |
| Delhi | 5 | 1 |
| Hyderabad | 5 | 1 |
| Kolkata | 2 | 1 |
| Mumbai | 6 | 1 |
| Pune | 4 | 1 |

| Kolkata subscriber | Total (INR) | RANK() | DENSE_RANK() | ROW_NUMBER() |
| --- | ---: | ---: | ---: | ---: |
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

For exactly one top spender per city, use `ROW_NUMBER() = 1` with subscriber ID as the tie-breaker because `RANK() = 1` and `DENSE_RANK() = 1` both return everyone tied for the highest spend.

#### Q4. Running successful spend for TP00010

Payments are ordered by recharge date and then recharge ID. The running total reaches **INR 2,490** on the fifth successful payment.

| Recharge ID | Date | Amount (INR) | Running total (INR) |
| --- | --- | ---: | ---: |
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

#### Part A acceptance

| Check | Result |
| --- | --- |
| Raw audit, clean counts and Q1–Q4 | PASS. Every numeric reference matched at the stated precision. |
| Saved clean CSVs and database | PASS. An independent comparison against the raw inputs verified every clean row, column and missing-value position. SQLite's integrity check returned `ok`. |
| SQL and reproducibility | PASS. The four statements ran from Python. Starting with fresh generated inputs and then repeating the run reproduced all three CSVs and the database byte for byte. |

## Part B

### Business framing

| Question | Answer |
| --- | --- |
| Decision | Which subscribers should receive a retention alert before April? |
| Who acts | The retention desk contacts flagged subscribers and offers appropriate help. |
| Target | `churned` in April 2026. |
| Type | Binary category, 1 for churn and 0 for staying. |
| Error costs | A missed churner costs INR 1,200 and an unnecessary offer costs INR 300. |

There are 514 churners among 2,400 subscribers (21.42%). The features cover the observation window ending 2026-03-31. Counts include successful and failed attempts from October 2025 through March 2026, and recency is days since the last successful recharge. Recency is missing for 76 subscribers.

### Split, leakage and preprocessing

The training set has 1,440 rows and 308 churners, validation has 480 and 103, and test has 480 and 103. Training fits models and cross-validation folds, validation chooses the threshold and model, and test is used after those choices are fixed. No imputer, scaler, encoder or threshold search saw test rows.

The model uses 12 numeric and four categorical features listed in `features.py`. `closure_request_logged` is recorded during the exit and `next_cycle_recharge_inr` is known after the next cycle, so both are excluded from usable predictors. The isolated leakage experiment adds them, using median imputation for missing next-cycle amounts.

| Validation forest | Accuracy | Churn F1 |
| --- | ---: | ---: |
| Without leakage | 0.823 | 0.514 |
| With leakage | 0.983 | 0.961 |

The leaky score uses information unavailable at prediction time. It cannot be reproduced when the retention desk must act.

The training-fitted ColumnTransformer produces 31 columns. Its median age is 38.0 and the tenure scaler mean is 22.65 months, compared with the full-data mean of 22.46 months. The means differ because the training sample is a subset. Numeric median imputation and scaling and categorical most-frequent imputation and one-hot encoding are inside each model pipeline. The code asserts the transformed training values contain no missing data.

### Baselines and overfitting

| Validation model | Training accuracy | Accuracy | Precision | Recall | Churn F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Always stays | — | 0.785 | 0 | 0 | 0 |
| Logistic regression | 0.833 | 0.833 | 0.646 | 0.495 | 0.560 |
| Unrestricted tree | 1.000 | 0.750 | 0.429 | 0.495 | 0.459 |
| Default forest | 1.000 | 0.823 | 0.625 | 0.437 | 0.514 |

| Tree max depth | Training accuracy | Validation F1 |
| ---: | ---: | ---: |
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

Training accuracy rises while validation F1 falls after depth 6, showing increased fitting to the training sample. Greedy splits can capture incidental patterns that do not generalise.

### Training-only cross-validation

StratifiedKFold uses five shuffled folds and random state 42. Logistic regression tested five C values over 25 fits, and the forest tested 45 combinations over 225 fits, excluding the final refit.

| Model | Best parameters | Mean CV F1 | Fold standard deviation |
| --- | --- | ---: | ---: |
| Logistic regression | C=100 | 0.5073 | 0.0352 |
| Random forest | max_depth=8, max_features=5, n_estimators=100 | 0.4385 | 0.0614 |

Logistic regression has the smaller fold standard deviation, indicating more consistent F1 across these training folds. This matters because performance that varies less with the sample is easier to rely on.

### Validation costs and held-out test

Each validation cost is INR 1,200 per false negative plus INR 300 per false positive. Thresholds are evaluated in ascending order and the first minimum is selected.

| Threshold | Logistic cost INR | Forest cost INR |
| ---: | ---: | ---: |
| 0.10 | 65,400 | 76,800 |
| 0.15 | 61,200 | 63,600 |
| 0.20 | 56,400 | 55,800 |
| 0.25 | 60,600 | 54,300 |
| 0.30 | 61,500 | 53,100 |
| 0.35 | 62,400 | 58,800 |
| 0.40 | 63,900 | 58,200 |
| 0.45 | 66,600 | 66,000 |
| 0.50 | 72,300 | 75,600 |
| 0.55 | 75,300 | 89,700 |
| 0.60 | 79,500 | 100,500 |
| 0.65 | 80,400 | 107,100 |
| 0.70 | 85,800 | 109,200 |
| 0.75 | 88,500 | 118,800 |
| 0.80 | 91,800 | 122,400 |
| 0.85 | 98,400 | 122,400 |
| 0.90 | 109,200 | 123,600 |

The forest at threshold 0.30 was chosen using its validation cost of INR 53,100, compared with INR 56,400 for logistic regression at 0.20. The forest is less directly explainable than logistic coefficients, but its validation cost is lower for the specified business costs. Feature importance can give the retention desk a broad explanation of the signals used. Both model and threshold were fixed before test evaluation.

| Test model | TN | FP | FN | TP | Precision | Recall | F1 | Cost INR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic, 0.20 | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 |
| Forest, 0.30 | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | 54,900 |

No action costs INR 123,600 and offering everybody costs INR 113,100. The selected forest costs 44.4% of no action, below the 60% limit, with recall 0.718 and F1 0.607, above 0.55 and 0.50. The forest validation cost differs from the reference INR 51,900 by INR 1,200, within the stated tolerance. Test forest counts differ by one true negative and one false positive from the reference.

### Model explanation and persistence

| Forest feature | Importance |
| --- | ---: |
| numeric__support_calls_90d | 0.1961 |
| numeric__recency_days | 0.0906 |
| numeric__tenure_months | 0.0818 |
| numeric__n_success_6m | 0.0786 |
| numeric__hd_hours_per_week | 0.0668 |

The tuned logistic coefficients on standardised inputs are +1.075 for support calls, −0.511 for tenure and +0.211 for failed recharges. Holding the other predictors fixed, more support calls and failed recharges are associated with higher churn odds, while longer tenure is associated with lower churn odds.

The selected pipeline was saved to `outputs/churn_model.joblib`, reloaded, and reproduced test predictions and probabilities exactly. `outputs/test_scores.csv` contains 480 test subscribers with subscriber_id, churn_probability and churned. `features.py` accepts subscriber and recharge DataFrames, including rows read from SQLite, for reuse in the later copilot.

## Part C

Subscriber segmentation, spend modelling and revenue-at-risk ranking are planned after churn scoring.

## Part D

The planned support pipelines use the supplied offline mock for chat and Chroma's SentenceTransformerEmbeddingFunction with all-MiniLM-L6-v2 for local policy retrieval. The embedding weights require a free download on first use.

## Limitations and Next Steps

The inputs represent one synthetic observation window. Part B will use the clean tables to estimate April churn with training, validation and held-out test sets.
