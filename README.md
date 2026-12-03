# Tata Play Subscriber Retention & Support Copilot

## Overview

This capstone uses fictional subscriber accounts, recharge transactions, tickets and policies to study April 2026 churn. The observation window ends on 31 March 2026. All amounts are in INR. The current milestone covers the Windows environment and the deterministic input data.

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

## Part B

Churn modelling is planned after the clean tables are available.

## Part C

Subscriber segmentation, spend modelling and revenue-at-risk ranking are planned after churn scoring.

## Part D

The planned support pipelines use the supplied offline mock for chat and Chroma's SentenceTransformerEmbeddingFunction with all-MiniLM-L6-v2 for local policy retrieval. The embedding weights require a free download on first use.

## Limitations and Next Steps

The inputs represent one synthetic observation window. The next milestone is the raw-data audit, cleaning and SQL verification in Part A.
