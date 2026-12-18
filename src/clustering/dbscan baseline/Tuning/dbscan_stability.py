import os
import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score
from shared.features import get_features
from shared.preprocessing import preprocess


OUT = "src/clustering/dbscan baseline/Tuning/results/stability"
os.makedirs(OUT, exist_ok=True)

train = pd.read_csv("data/train_preprocessed.csv")
test = pd.read_csv("data/test_preprocessed.csv")
data = pd.concat([train, test], ignore_index=True)
X_full, _ = get_features(data)

# Preprocessing
_, X, _ = preprocess("minmax", X_full, X_full.iloc[:1])
_, ref, _ = preprocess("standard", X_full, X_full.iloc[:1])

candidates = [
    # Trial, EPS, Min Samples, PCA Variance
    (65, 0.265, 302, 0.85),  # Highest Shared Silhouette
    (99, 0.300, 923, 0.90),  # More balanced clusters
    (46, 0.330, 135, 0.90),  # Very low noise
    (90, 0.260, 871, 0.90)   # Highest individual Silhouette
]

random_states = [42, 10, 20, 30, 50]

results = []

for seed in random_states:

    # Shuffle all bookings without removing any records
    indices = np.random.default_rng(seed).permutation(len(X))

    for trial, eps, min_samples, variance in candidates:

        X_pca = PCA(n_components=variance).fit_transform(X[indices])

        model = DBSCAN(
            eps=eps,
            min_samples=min_samples,
            metric="manhattan",
            n_jobs=-1
        )

        labels = model.fit_predict(X_pca)

        mask = labels != -1
        groups = labels[mask]
        sizes = pd.Series(groups).value_counts()

        results.append({
            "Trial": trial,
            "Seed": seed,
            "Clusters": len(sizes),
            "Noise (%)": (labels == -1).mean() * 100,
            "Silhouette": silhouette_score(X_pca[mask], groups, metric="manhattan"),
            "Davies-Bouldin": davies_bouldin_score(X_pca[mask], groups),
            "Shared Silhouette": silhouette_score(ref[indices][mask], groups),
            "Cluster Sizes": sizes.tolist()
        })

    print("Finished seed:", seed)

results = pd.DataFrame(results)

summary = results.groupby("Trial").mean(numeric_only=True).drop(columns="Seed")

print(summary.round(4))

results.round(4).to_csv(f"{OUT}/stability_results.csv", index=False)
summary.round(4).to_csv(f"{OUT}/stability_summary.csv")