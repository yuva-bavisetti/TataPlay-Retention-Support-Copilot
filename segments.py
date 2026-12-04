"""Group subscribers by tenure, viewing and spend, then describe their outcomes."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


CLUSTER_FEATURES = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
FINAL_K = 4  # The sweep and the four business profiles are documented in the README.


def assign_example(scaler, model, names):
    """Standardise the example by hand and compare its distance to every centre."""
    example = np.array([4.0, 15.0, 520.0])
    scaled = (example - scaler.mean_) / scaler.scale_
    print("\nNew subscriber in feature order:", CLUSTER_FEATURES)
    print("Means:", scaler.mean_, "Population SDs:", scaler.scale_)
    print("Standardised example:", scaled)

    distances = []
    for segment_id, centre in enumerate(model.cluster_centers_):
        squared_differences = (scaled - centre) ** 2
        distance = np.sqrt(squared_differences.sum())
        distances.append(distance)
        print(segment_id, names[segment_id], "centre:", centre,
              "squared differences:", squared_differences, "distance:", distance)

    nearest = int(np.argmin(distances))
    example_frame = pd.DataFrame([example], columns=CLUSTER_FEATURES)
    from_scaler = scaler.transform(example_frame)
    np.testing.assert_allclose(scaled, from_scaler[0])
    predicted = model.predict(from_scaler)[0]
    assert nearest == predicted
    print("Manual ID:", nearest, "Predicted ID:", predicted, "Segment:", names[nearest])


def segment_subscribers(subscribers):
    """Fit K=2 through 8 and label the chosen solution after fitting."""
    scaler = StandardScaler()
    scaled = scaler.fit_transform(subscribers[CLUSTER_FEATURES])
    candidates = {}
    print("K   Inertia      Silhouette")
    for k in range(2, 9):
        model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(scaled)
        candidates[k] = model
        silhouette = silhouette_score(scaled, model.labels_)
        print(f"{k}   {model.inertia_:.4f}   {silhouette:.6f}")

    chosen = candidates[FINAL_K]
    assigned = subscribers.assign(segment_id=chosen.labels_.astype("int64"))
    profiles = assigned.groupby("segment_id").agg(
        count=("subscriber_id", "size"), tenure=("tenure_months", "mean"),
        weekly_hours=("hours_watched_per_week", "mean"), spend=("monthly_recharge_inr", "mean"),
        churn_rate=("churned", "mean"),
    )
    premium = profiles["spend"].idxmax()
    at_risk = profiles["churn_rate"].idxmax()
    others = profiles.drop(index=[premium, at_risk]).sort_values("spend")
    budget, regular = others.index
    names = {premium: "Premium", at_risk: "At-Risk", budget: "Budget Viewers",
             regular: "Established Regulars"}
    print("\nProfiles")
    print(profiles.assign(name=profiles.index.map(names)).to_string())
    assign_example(scaler, chosen, names)
    assigned["segment_name"] = assigned["segment_id"].map(names)
    return assigned[["subscriber_id", "segment_id", "segment_name"]]
