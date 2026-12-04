"""Estimate next-cycle recharge among subscribers who stay."""

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


VIEWING_FEATURES = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
]
SPEND_FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    *VIEWING_FEATURES,
    "support_calls_90d",
]
ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]


def report_correlations(subscribers):
    """Describe viewing relationships across the entire clean subscriber table."""
    matrix = subscribers[VIEWING_FEATURES].corr()
    print("\nViewing correlations")
    print(matrix.to_string(float_format="{:.6f}".format))
    print("Pairs with absolute correlation above 0.9")
    for first, second in combinations(VIEWING_FEATURES, 2):
        correlation = matrix.loc[first, second]
        if abs(correlation) > 0.9:
            print(f"  {first}, {second}: {correlation:.6f}")


def spend_pipeline(model):
    """Keep standardisation inside the estimator fitted in each training fold."""
    return Pipeline([("scale", StandardScaler()), ("model", model)])


def report_stability(x_train, y_train):
    """Compare standardised hours coefficients on the same five training subsamples."""
    hours_column = SPEND_FEATURES.index("hours_watched_per_week")
    records = []
    for seed in range(5):
        sample = x_train.sample(frac=0.8, random_state=seed)
        sample_target = y_train.loc[sample.index]
        row = {"seed": seed}
        for name, model in [("Linear", LinearRegression()), ("Ridge", Ridge(alpha=30))]:
            fitted = spend_pipeline(model).fit(sample, sample_target)
            row[name] = fitted.named_steps["model"].coef_[hours_column]
        records.append(row)
    coefficients = pd.DataFrame(records).set_index("seed")
    print("\nWeekly hours coefficient across training subsamples (Ridge alpha=30)")
    print(coefficients.to_string(float_format="{:.6f}".format))
    for name in coefficients:
        print(f"{name} population SD: {np.std(coefficients[name], ddof=0):.6f}")


def fit_spend_model(subscribers):
    """Evaluate the three spend models and return the training-fitted, tuned Ridge."""
    report_correlations(subscribers)
    stayers = subscribers.loc[subscribers["churned"].eq(0)]
    x_train, x_test, y_train, y_test = train_test_split(
        stayers[SPEND_FEATURES], stayers["next_cycle_recharge_inr"],
        test_size=0.2, random_state=42,
    )
    print(f"\nSpend split: {len(x_train)} training rows and {len(x_test)} test rows")

    linear = spend_pipeline(LinearRegression())
    linear_cv = cross_val_score(linear, x_train, y_train, cv=5, scoring="r2").mean()
    fitted = {"Linear": linear.fit(x_train, y_train)}
    cv_scores = {"Linear": linear_cv}
    for name, model in [("Ridge", Ridge()), ("Lasso", Lasso(max_iter=10000))]:
        search = GridSearchCV(
            spend_pipeline(model), {"model__alpha": ALPHAS}, cv=5, scoring="r2"
        )
        search.fit(x_train, y_train)
        fitted[name] = search.best_estimator_
        cv_scores[name] = search.best_score_
        print(f"{name} best alpha: {search.best_params_['model__alpha']}")

    print("Model        CV R2      Test R2    MAE (INR)   RMSE (INR)")
    for name, pipeline in fitted.items():
        predictions = pipeline.predict(x_test)
        print(f"{name:8} {cv_scores[name]:10.6f} {r2_score(y_test, predictions):10.6f}"
              f" {mean_absolute_error(y_test, predictions):12.6f}"
              f" {root_mean_squared_error(y_test, predictions):12.6f}")

    lasso_coefs = pd.Series(fitted["Lasso"].named_steps["model"].coef_, index=SPEND_FEATURES)
    print("Zero Lasso coefficients:", ", ".join(lasso_coefs[lasso_coefs.eq(0)].index))
    report_stability(x_train, y_train)
    return fitted["Ridge"]
