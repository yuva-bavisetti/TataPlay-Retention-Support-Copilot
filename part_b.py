"""Run the Part B churn experiments and save held-out scores."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import NUMERIC, CATEGORICAL, build_features


def pipeline(model, leakage=False):
    """Keep learned preprocessing inside the estimator and each CV fold."""
    numeric = NUMERIC + (["next_cycle_recharge_inr"] if leakage else [])
    categorical = CATEGORICAL + (["closure_request_logged"] if leakage else [])
    transform = ColumnTransformer([
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")),
                              ("scaler", StandardScaler())]), numeric),
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                  ("encoder", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    return Pipeline([("preprocess", transform), ("model", model)])


def metrics(y, predictions):
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "accuracy": accuracy_score(y, predictions),
            "precision": precision_score(y, predictions, zero_division=0),
            "recall": recall_score(y, predictions, zero_division=0),
            "f1": f1_score(y, predictions, zero_division=0), "cost": 1200 * fn + 300 * fp}


def main():
    root = Path(__file__).resolve().parent
    data = root / "data" / "clean"
    subscribers = pd.read_csv(data / "subscribers.csv")
    recharges = pd.read_csv(data / "recharges.csv")
    table = build_features(subscribers, recharges)
    y = table["churned"]
    print("Class balance", len(y), y.sum(), y.mean())
    print("Missing recency", table.recency_days.isna().sum())
    train_val, test = train_test_split(table.index, test_size=0.2, stratify=y, random_state=42)
    train, val = train_test_split(train_val, test_size=0.25, stratify=y.loc[train_val], random_state=42)
    for name, idx in (("train", train), ("validation", val), ("test", test)):
        print(name, len(idx), y.loc[idx].sum())
    x = table[NUMERIC + CATEGORICAL]
    x_leaky = table[NUMERIC + CATEGORICAL + ["closure_request_logged", "next_cycle_recharge_inr"]]
    for leaky, frame in ((False, x), (True, x_leaky)):
        model = pipeline(RandomForestClassifier(n_estimators=100, random_state=42), leaky)
        model.fit(frame.loc[train], y.loc[train])
        print("Leakage", leaky, metrics(y.loc[val], model.predict(frame.loc[val])))
    pre = pipeline(LogisticRegression(max_iter=1000))
    pre.fit(x.loc[train], y.loc[train])
    transform = pre.named_steps["preprocess"]
    transformed = transform.transform(x.loc[train])
    assert not np.isnan(transformed.toarray() if hasattr(transformed, "toarray") else transformed).any()
    num = transform.named_transformers_["numeric"]
    print("Preprocessing", len(transform.get_feature_names_out()),
          num.named_steps["imputer"].statistics_[NUMERIC.index("age")],
          num.named_steps["scaler"].mean_[NUMERIC.index("tenure_months")], table.tenure_months.mean())
    print("Majority baseline", metrics(y.loc[val], np.zeros(len(val), dtype=int)))
    for name, estimator in (("logistic", LogisticRegression(max_iter=1000)),
                            ("tree", DecisionTreeClassifier(random_state=42)),
                            ("forest", RandomForestClassifier(n_estimators=100, random_state=42))):
        fitted = pipeline(estimator).fit(x.loc[train], y.loc[train])
        print("Baseline", name, "train", fitted.score(x.loc[train], y.loc[train]),
              "validation", metrics(y.loc[val], fitted.predict(x.loc[val])))
    for depth in range(1, 11):
        fitted = pipeline(DecisionTreeClassifier(max_depth=depth, random_state=42)).fit(x.loc[train], y.loc[train])
        print("Depth", depth, fitted.score(x.loc[train], y.loc[train]), f1_score(y.loc[val], fitted.predict(x.loc[val])))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grids = {
        "logistic": GridSearchCV(pipeline(LogisticRegression(max_iter=1000)),
                                 {"model__C": [0.01, 0.1, 1, 10, 100]}, scoring="f1", cv=cv),
        "forest": GridSearchCV(pipeline(RandomForestClassifier(random_state=42)),
                               {"model__n_estimators": [50, 100, 150],
                                "model__max_depth": [3, 4, 5, 6, 8],
                                "model__max_features": [3, 4, 5]}, scoring="f1", cv=cv),
    }
    thresholds = {}
    for name, grid in grids.items():
        grid.fit(x.loc[train], y.loc[train])
        print("Grid", name, len(grid.cv_results_["params"]), grid.best_params_,
              grid.best_score_, grid.cv_results_["std_test_score"][grid.best_index_])
        probabilities = grid.predict_proba(x.loc[val])[:, 1]
        curve = [(round(i / 100, 2), metrics(y.loc[val], probabilities >= i / 100)["cost"])
                 for i in range(10, 91, 5)]
        thresholds[name], cost = min(curve, key=lambda item: item[1])
        print("Validation cost curve", name, curve)
        print("Selected threshold", name, thresholds[name], cost)
    chosen = min(grids, key=lambda name: metrics(y.loc[val], grids[name].predict_proba(x.loc[val])[:, 1] >= thresholds[name])["cost"])
    print("Selected model using validation", chosen)
    for name, grid in grids.items():
        probability = grid.predict_proba(x.loc[test])[:, 1]
        result = metrics(y.loc[test], probability >= thresholds[name])
        print("Test", name, result)
        if name == chosen:
            assert result["cost"] <= 0.6 * 1200 * y.loc[test].sum()
            assert result["recall"] >= 0.55 and result["f1"] >= 0.50
    forest = grids["forest"].best_estimator_
    names = forest.named_steps["preprocess"].get_feature_names_out()
    print("Forest importances", sorted(zip(names, forest.named_steps["model"].feature_importances_), key=lambda item: -item[1])[:5])
    logistic = grids["logistic"].best_estimator_
    print("Logistic coefficients", dict(zip(logistic.named_steps["preprocess"].get_feature_names_out(),
                                              logistic.named_steps["model"].coef_[0])))
    output = root / "outputs"
    output.mkdir(exist_ok=True)
    selected = grids[chosen].best_estimator_
    joblib.dump(selected, output / "churn_model.joblib")
    restored = joblib.load(output / "churn_model.joblib")
    assert np.array_equal(selected.predict(x.loc[test]), restored.predict(x.loc[test]))
    assert np.array_equal(selected.predict_proba(x.loc[test]), restored.predict_proba(x.loc[test]))
    pd.DataFrame({"subscriber_id": table.loc[test, "subscriber_id"],
                  "churn_probability": selected.predict_proba(x.loc[test])[:, 1],
                  "churned": y.loc[test]}).to_csv(output / "test_scores.csv", index=False)
    print("Persistence and scores verified", len(test))


if __name__ == "__main__":
    main()
