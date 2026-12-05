# Tata Play Subscriber Retention & Support Copilot

## Overview

This capstone uses fictional subscriber accounts, recharge transactions, tickets, policies and prices to study April 2026 churn. The observation window ends on 31 March 2026. All amounts are in INR. Part A produces the clean tables and SQLite database. Part B estimates churn probabilities. Part C combines those probabilities with predicted recharge amounts to rank subscribers by the revenue at risk.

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

6. Fit the subscriber segments and spend models, then write the assignments and the 15 highest-priority accounts.

   ```powershell
   .\.venv\Scripts\python.exe part_c.py
   ```

7. Run the offline client demonstrations, ticket classification and ticket extraction.

   ```powershell
   $env:LLM_MODE = "mock"
   .\.venv\Scripts\python.exe tickets.py
   ```

8. Evaluate policy retrieval and generate `outputs/rag_eval.csv`. On a new machine this step needs internet access to Hugging Face to download the public all-MiniLM-L6-v2 weights (about 90 MB). Allow extra time for the first download. After an interrupted download, repeat this step using the same user cache. Chat generation uses the local mock throughout.

   ```powershell
   $env:LLM_MODE = "mock"
   $env:HF_HUB_OFFLINE = "0"
   .\.venv\Scripts\python.exe policy_qa.py
   ```

9. Build and validate the 15 retention briefs using the cached embedding model.

   ```powershell
   $env:LLM_MODE = "mock"
   $env:HF_HUB_OFFLINE = "1"
   .\.venv\Scripts\python.exe copilot.py
   ```

Setup was verified on 64-bit Windows with Python 3.12.10, pip 26.3, SQLite 3.49.1 and Git 2.56.0.windows.2. The reference run used Python 3.11. All eight versioned assignment libraries matched the reference, their imports succeeded and `pip check` passed. The full environment is recorded in `requirements.txt` from `pip freeze`.

| Library | Installed | Library | Installed |
| --- | --- | --- | --- |
| pandas | 3.1.1 | Pydantic | 2.14.4 |
| NumPy | 2.4.6 | langchain-core | 1.8.4 |
| scikit-learn | 1.9.1 | ChromaDB | 1.5.9 |
| joblib | 1.6.0 | sentence-transformers | 6.3.0 |
| PyTorch | 2.15.0 | requests | 2.34.2 |

The final Windows reproduction used a fresh clone and virtual environment with all 115 frozen distributions. The generated files shipped in the clone were set aside before step 3. Step 8 downloaded MiniLM into an empty cache, and step 9 used those same weights offline. The downloaded `model.safetensors` was 90,868,376 bytes and its SHA-256 matched the public model manifest for revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`.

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

Mean logistic CV F1 was 0.4149, 0.4996, 0.5031, 0.5047 and 0.5073 for C of 0.01, 0.1, 1, 10 and 100 respectively. Every C from 0.1 upward was within 0.01 of the best. Logistic regression has the smaller fold standard deviation, indicating more consistent F1 across these training folds. This matters because performance that varies less with the sample is easier to rely on.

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

The forest at threshold 0.30 was chosen using its validation cost of INR 53,100, compared with INR 56,400 for logistic regression at 0.20. At those thresholds the forest also classified 80.0% of validation accounts correctly, compared with 72.7% for logistic regression. Logistic coefficients are easier to explain to the retention desk, while forest feature importance identifies influential signals without giving their direction. The lower expected cost justified the forest, and both model and threshold were fixed before test evaluation.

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

The tuned logistic coefficients describe a one-standard-deviation increase in each feature, holding the other predictors fixed.

| Feature | Coefficient | Business interpretation |
| --- | ---: | --- |
| Support calls in 90 days | +1.075 | Accounts with more recent support calls have higher estimated churn odds. |
| Tenure in months | −0.511 | Longer-standing subscribers have lower estimated churn odds. |
| Failed recharges in six months | +0.211 | Accounts with more failed payments have higher estimated churn odds. |

The selected pipeline was saved to `outputs/churn_model.joblib`, reloaded, and reproduced test predictions and probabilities exactly. `outputs/test_scores.csv` contains 480 test subscribers with subscriber_id, churn_probability and churned. `features.py` accepts subscriber and recharge DataFrames, including rows read from SQLite, for reuse in the later copilot.

## Part C

### Choosing the number of segments

K-means used tenure in months, weekly viewing hours and monthly recharge in INR for all 2,400 clean subscribers. StandardScaler gave each input a comparable scale. Each fit used 10 initialisations and random state 42. Churn entered the analysis only after fitting, to describe the groups.

| K | Measured inertia | Reference inertia | Measured silhouette | Reference silhouette |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 3,728.2189 | 3,728.2 | 0.419924 | 0.420 |
| 3 | 2,812.9584 | 2,813.0 | 0.346376 | 0.346 |
| 4 | 2,193.9332 | 2,193.9 | 0.340011 | 0.340 |
| 5 | 1,781.0921 | 1,781.1 | 0.343365 | 0.343 |
| 6 | 1,502.4758 | 1,502.5 | 0.344029 | 0.344 |
| 7 | 1,292.8304 | 1,292.8 | 0.363811 | 0.364 |
| 8 | 1,191.4169 | 1,191.4 | 0.335532 | 0.336 |

Eight centres can sit closer to subscribers than two, reducing the sum of squared distances, while K=2 has the best silhouette because its two broad groups are more distinctly separated relative to their internal spread. The elbow is gradual. We chose **K=4** because the inertia improvement tapers from about 619 at the fourth centre to 413 at the fifth, the fifth improves silhouette by only 0.0034, and four groups already distinguish subscribers who warrant different actions.

### Profiles and actions

Cluster IDs are arbitrary labels with no inherent order. Each profile below uses the mean within its group. Premium has the highest mean spend and At-Risk has the highest observed churn rate.

| ID | Segment | Subscribers | Tenure (months) | Viewing (hours/week) | Monthly recharge (INR) | Churn rate | Suggested action |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | Budget Viewers | 593 | 23.58 | 7.08 | 301.33 | 22.43% | Review whether a lower-cost pack covers the channels they use. |
| 1 | Established Regulars | 543 | 34.16 | 22.24 | 559.73 | 13.44% | Offer a plan review at renewal to keep their regular channels covered. |
| 2 | Premium | 480 | 34.20 | 33.64 | 942.32 | 10.63% | Prioritise follow-up on unresolved service issues for these high-spend accounts. |
| 3 | At-Risk | 784 | 6.32 | 14.85 | 513.51 | 32.78% | Check in during the first renewal cycles to resolve recharge or setup problems. |

All four sizes match the K=4 reference. The assignments for all 2,400 IDs are in `outputs/segments.csv`.

### Assigning a new subscriber by hand

For each feature, subtract the fitted population mean and divide by the fitted population standard deviation. The table uses the same feature order as the model.

| Feature | New value | Mean | Population SD | Standardised value |
| --- | ---: | ---: | ---: | ---: |
| Tenure (months) | 4 | 22.460000 | 15.303351 | −1.206272 |
| Viewing (hours/week) | 15 | 18.359208 | 10.413543 | −0.322581 |
| Monthly recharge (INR) | 520 | 557.301250 | 261.045940 | −0.142892 |

For each centre, square the difference from the new subscriber on each of the three standardised features, add the squares and take the square root. Values below are rounded for display. The assignment uses full precision.

| ID | Standardised centre (tenure, viewing, recharge) | Euclidean distance calculation | Distance |
| ---: | --- | --- | ---: |
| 0 | (0.073414, −1.083411, −0.980578) | √(1.637594 + 0.578862 + 0.701718) | 1.708266 |
| 1 | (0.762852, 0.372675, 0.007458) | √(3.877448 + 0.483380 + 0.022605) | 2.093665 |
| 2 | (0.767288, 1.467296, 1.474919) | √(3.894939 + 3.203659 + 2.617311) | 3.117035 |
| 3 | (−1.055969, −0.337899, −0.166713) | √(0.022591 + 0.000235 + 0.000567) | 0.152947 |

The smallest distance is **0.152947** to **At-Risk**, followed by 1.708266 to Budget Viewers. Both match the approximate reference distances of 0.15 and 1.7. Calling `kmeans.predict` with the fitted scaler's output also returned ID 3.

### Viewing correlations

Pearson correlations across the 2,400 subscribers are shown below. Total, HD and sports are hours per week. Channels is the number of channels watched.

| Feature | Total hours | HD hours | Sports hours | Channels |
| --- | ---: | ---: | ---: | ---: |
| Total hours | 1.000000 | 0.978803 | 0.946901 | 0.937840 |
| HD hours | 0.978803 | 1.000000 | 0.926689 | 0.920845 |
| Sports hours | 0.946901 | 0.926689 | 1.000000 | 0.891373 |
| Channels | 0.937840 | 0.920845 | 0.891373 | 1.000000 |

Five pairs exceed 0.9 in absolute correlation. Total hours correlates with HD (0.979), sports (0.947) and channels (0.938), and HD correlates with sports (0.927) and channels (0.921). Sports and channels fall below the cutoff at 0.891. Multicollinearity means predictors carry overlapping information, which can make the estimated contribution of any one of them sensitive to the training sample.

### Predicting next-cycle spend

The spend target, `next_cycle_recharge_inr`, is observed for the 1,886 subscribers who stayed. The seven predictors were monthly recharge, tenure, total weekly hours, HD hours, sports hours, channels watched and support calls in the previous 90 days. The specified 80/20 split with seed 42 gave **1,508 training** and **378 test** rows. Each estimator used a StandardScaler fitted inside its pipeline. Five-fold cross-validation on the training rows selected Ridge and Lasso alpha from 0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30 and 100 using mean R². Lasso used 10,000 maximum iterations.

| Model | Best alpha | Mean training CV R² | Test R² | Test MAE (INR) | Test RMSE (INR) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear regression | — | 0.994115 | 0.992995 | 20.1567 | 24.7015 |
| Ridge | 0.01 | 0.994115 | 0.992995 | 20.1564 | 24.7010 |
| Lasso | 0.1 | 0.994121 | 0.993025 | 20.1135 | 24.6488 |

All three test results match the approximate reference of R² 0.993, MAE INR 20 and RMSE INR 25. Both chosen alphas match exactly. Lasso set **tenure_months, hours_watched_per_week and channels_watched** to exactly zero, matching the reference. Its penalty on absolute coefficient size can shrink a coefficient all the way to zero. Once other viewing features capture a shared signal, a redundant predictor may add too little accuracy to justify its penalty.

### Coefficient stability

Each row below uses the same random 80% sample of training rows for both fits. Each pipeline refits its own scaler. The reported coefficient is for one standard deviation of total weekly viewing hours on that subsample.

| Subsample seed | Linear hours coefficient | Ridge hours coefficient (alpha 30) |
| ---: | ---: | ---: |
| 0 | −5.731495 | 13.259816 |
| 1 | −1.712164 | 15.553740 |
| 2 | −4.838557 | 13.581189 |
| 3 | −7.736449 | 13.023673 |
| 4 | −4.733469 | 13.786055 |
| **Population SD (ddof=0)** | **1.945144** | **0.895522** |

Ridge's coefficient varied less across samples, matching the reference SDs of about 1.95 and 0.90. The change of sign between estimators illustrates how correlated inputs can share predictive weight in different ways. A good spend prediction alone does not establish an independent effect of an extra hour of viewing.

### Revenue at risk

For each of Part B's 480 test subscribers, the tuned Ridge pipeline estimates the next recharge **if the subscriber stays**. Multiplying that estimate by the saved churn probability gives the amount at risk. For example, TP00798 ranks first with a probability of 0.817617 and an estimated recharge of INR 973.55, giving INR 796.00 at risk. The ranking uses full precision and includes subscribers who left.

The top 15 sum to **INR 8,716.53** of estimated next-cycle revenue at risk. **12 of 15 actually churned (80%)**, matching the reference of 12 and exceeding the required minimum of 9. The complete ordered list and segment names are in `outputs/retention_priority.csv`.

These test subscribers' outcomes were already known, and all 377 stayers among them also appeared in the separate spend-training split. The list illustrates retrospective prioritisation. A forward-looking evaluation would score a later cohort before observing its outcomes.

## Part D

### D1. Reliable chat client

`call_llm(messages, temperature=0.0, max_tokens=300)` sends the model name `openai/gpt-4o-mini`, messages, temperature and token limit. It uses JSON content type and a Bearer header. The default transport is the supplied offline mock. For optional live use, setting `LLM_MODE=live` selects `requests.post` and reads the credential from `OPENROUTER_API_KEY` in the environment. The evaluation command runs offline.

| Demonstration after resetting the mock | Observed result |
| --- | --- |
| Omit the Authorization header, then separately use an incorrect URL | HTTP 401 and HTTP 404 respectively |
| Ask “What is my name?” with max_tokens=3 | Returned “I do” and reported finish_reason="length" |
| Ask the question alone, then send it with “My name is Asha.” and the previous assistant reply | “I do not know your name.” and “Your name is Asha.” respectively. The conversation history supplies the name. |
| Complete 30 logical calls | 33 posts, including 3 recovered HTTP 429 responses |

HTTP 400, 401 and 404 raise an error on the first response. For HTTP 429 the client waits 0.05, 0.10 and 0.20 seconds before the three permitted retries. A fourth consecutive 429 raises an error.

### D2. Ticket classification

The classifier processed the same 146 readable tickets for each prompt and scored the literal reply against the ticket label. Four tickets contained only “...”. The weak prompt requested classification, the zero-shot prompt restricted the response to one of four labels, and the few-shot prompt added all 13 supplied examples as alternating Ticket and Label lines. Each run began with a fresh mock counter.

| Prompt | Valid labels | Correct | Accuracy | Recovered 429s |
| --- | ---: | ---: | ---: | ---: |
| Weak | 0 | 0 | 0.00% | 18 |
| Strong zero-shot | 146 | 123 | 84.25% | 18 |
| Few-shot | 146 | 142 | 97.26% | 18 |

The weak prompt returned prose. The four remaining few-shot errors each mention two intents.

| ID | Original text | True | Predicted |
| --- | --- | --- | --- |
| T0041 | Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan. | plan_change | billing |
| T0094 | I want to cancel my subscription because the picture keeps freezing. | cancellation | signal |
| T0110 | Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night. | signal | cancellation |
| T0136 | Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help. | signal | cancellation |

Add labelled examples where a customer mentions a resolved issue or explicitly rejects cancellation. Teach the classifier to identify the current requested action, then evaluate the change on fresh mixed-intent tickets.

Reasoning through several steps could justify extra tokens for a case that requires reconciling a payment timeline with policy exceptions. These short routing requests need one label, and examples already produce 142 correct replies at that output length.

### D3. Validated ticket extraction

| Pydantic input | Observed result |
| --- | --- |
| urgency as the string "3" | Converted to integer 3 |
| urgency=9 | ValidationError on urgency, type `less_than_equal` |
| category="refund" | ValidationError on category, type `literal_error` |

The extraction prompt supplies the parser's schema instructions and passes the original ticket text verbatim. When parsing fails, the chain appends the rejected assistant reply and the actual error in a user message beginning with `VALIDATION ERROR:`. Each ticket gets up to two correction attempts. Transport retries are counted separately.

| Outcome in original file order | Tickets |
| --- | ---: |
| Valid on attempt 1 | 118 |
| Valid on attempt 2 | 28 |
| Manual review after attempt 3 | 4 |
| Total | 150 |

Of **32 first-attempt failures**, 16 were invalid JSON (12 chatty replies and 4 unreadable tickets). The other 16 were valid JSON with invalid fields (6 urgency values of 7 and 10 unsupported categories). The client recovered 23 rate limits. Of 146 validated records, 31 requested refunds and 75 lacked a subscriber ID.

`outputs/ticket_classification.csv` records both constrained predictions. `outputs/ticket_extractions.jsonl` records each ticket ID, status, attempt count and validated object or null. In production, the four manual-review tickets would enter a human queue with their original text and validation history. An agent would obtain clarification before approving any account or refund action.

An offline replay reproduced both ticket exports byte for byte. Reading the saved rows independently confirmed the classification totals, extraction attempt counts, refund flags and missing subscriber IDs.

### D4. Retrieval-augmented policy assistant

`policy_qa.py` splits the five fictional policy documents into overlapping character windows. A 400-character window with 60 characters of overlap starts at 0, 340, 680 and so on, while `start + overlap < len(text)`. Chroma's SentenceTransformerEmbeddingFunction encodes the chunks and questions locally with all-MiniLM-L6-v2. An in-memory Chroma collection uses explicit cosine distance, unique chunk IDs and metadata for source filename and chunk number. The returned similarity is 1 minus distance.

| Source policy | Chunks at 400/60 | Chunks at 200/30 |
| --- | ---: | ---: |
| Cancellation | 2 | 4 |
| Plan change | 3 | 5 |
| Recharge and refund | 3 | 6 |
| Retention offers | 3 | 5 |
| Technical support | 2 | 5 |
| **Total** | **13** | **25** |

On the 12 answerable questions, semantic retrieval ranked the correct file first **12/12** times and found it in the top three **12/12** times. The whole-file keyword baseline scored **9/12** using distinct lowercase words matched by `[a-z]+`, excluding the mock stopwords and resolving ties by alphabetical filename. Embeddings connect wording such as “switch to a cheaper pack” with the policy's term “downgrade.” Exact word overlap misses some of these paraphrases.

The answerable top-1 similarities ranged from **0.333993 to 0.636555**, with a mean of **0.513531**. The four unanswerable questions gave the following top matches.

| Question topic | Nearest policy | Top-1 similarity |
| --- | --- | ---: |
| Cricket World Cup final | Recharge and refund | 0.069392 |
| Paneer butter masala recipe | Plan change | −0.046615 |
| Student discount | Retention offers | 0.295445 |
| International roaming on the mobile app | Plan change | 0.303702 |

The roaming question came closest to acceptance. It resembles a subscriber asking about service options, even though the plan-change policy gives no roaming terms. The midpoint of 0.333993 and 0.303702 gave a rejection threshold of **0.318848**. The gap was **0.030291**, leaving only about **0.015145** on either side. The same 16 questions supplied the calibration and evaluation, so a borderline result could change with a new question or embedding build.

`retrieve(query, k=3)` returns ranked source filenames, similarities and chunk text. `answer(question)` returns answer text and sources. Below the threshold it returns exactly “I don't have enough information to answer that.” with an empty source list and zero model calls. Otherwise the offline mock receives a context-only instruction, three filename-labelled passages and the question.

| Evaluation | 400 characters / overlap 60 | 200 characters / overlap 30 |
| --- | ---: | ---: |
| Expected fact present in a top-three chunk | 12/12 | 11/12 |
| Grounded answer contains expected fact | 12/12 | 8/12 |

At 400/60, all **4/4** unanswerable questions received the exact fallback. Without grounding or rejection, **16/16** received the same invented claim of three working days and an INR 500 fee. The comparison uses the same calibrated threshold and checks for the expected fact even if the mock returns a sentence fragment. Shorter windows can split a rule from its amount or qualifying condition. Retrieving the correct file can therefore leave the assistant with an incomplete passage, which explains why answer quality fell even when the source was correct.

### D5. Retention briefs

For each account in Part C's priority list, `build_brief(subscriber_id)` reads the subscriber and recharges from SQLite. It checks the SQL failure count against Part B's shared feature builder, which counts successful and failed recharges and measures days since the last success through 31 March 2026. The saved churn pipeline receives the same 16 features as during training, with database nulls converted to missing values.

All **15/15** re-scores agreed with both the priority file and the held-out score file to four decimals. The largest absolute difference from the priority score was **0.0**. The unrounded file probability determines the band.

| Risk band | Probability | Actual | Illustrative reference |
| --- | --- | ---: | ---: |
| High | At least 0.40 | 14 | 13 |
| Medium | At least 0.20 and below 0.40 | 1 | 2 |
| Low | Below 0.20 | 0 | 0 |

The copilot retrieves three policy passages with D4's 400-character windows and 60-character overlap. The offline writer receives the ID, band, tenure, failed-recharge count and Part C segment, followed by the three labelled passages. D3's correction loop checks the response with Pydantic and retries if the fields or policy decision fail validation.

| First matching condition | Recommended action | Actual | Illustrative reference |
| --- | --- | ---: | ---: |
| High with at least 3 failed recharges | Offer an auto-renew setup call and a 7-day grace extension | 4 | 4 |
| Remaining High with at least 12 months of tenure | Offer a 15% loyalty discount on the next three recharges | 4 | 4 |
| Remaining High | Offer a free add-on pack for two months | 6 | 5 |
| Medium or Low | Continue monitoring without a retention offer | 1 | 2 |

All **15/15** saved records in `outputs/retention_briefs.jsonl` passed schema validation, matched their priority IDs and bands, followed the first applicable rule and cited the retrieved `retention_offers_policy.txt`. The illustrative counts depend on the fitted model. TP01015 scored **0.402137**, placing it just above the High cutoff. Its 16 months of tenure and two failures qualified it for the loyalty discount. A retention desk would still check offer history and approve an offer before applying it.

## Limitations and Next Steps

- The subscriber data and policy terms are fictional. Real-world use would require evidence from actual subscribers and approved policies.
- The study covers one observation window and one churn month. Repeating it across later billing cycles would test whether the model remains reliable over time.
- The priority list ranks a retrospective test cohort. A prospective retention trial would show whether acting on the ranking actually prevents lost revenue.
- Some churn-test accounts also appear in the separate spend model's training cohort. A shared subscriber holdout would give a cleaner evaluation of the combined ranking.
- The deterministic mock tests prompt structure, retries and validation. Evaluating ambiguous requests and varied model wording would require a separate evaluation set.
- The retrieval threshold had a similarity margin of about 0.015 on each side in the calibration questions. New borderline questions would test how well the fallback generalises.
- Semantic retrieval requires a one-time download of the embedding weights. A fresh offline installation needs those weights provisioned in advance.
