import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    silhouette_samples,
    davies_bouldin_score
)

from shared.features import get_features
from shared.preprocessing import preprocess
from shared.profiling import describe_clusters, profile_clusters
from dbscan.dbscan_baseline import plot_clusters_2d


OUT = "src/clustering/dbscan baseline/Tuning/results/final"
os.makedirs(OUT, exist_ok=True)


# Load full dataset
train = pd.read_csv("data/train_preprocessed.csv")
test = pd.read_csv("data/test_preprocessed.csv")
data = pd.concat([train, test], ignore_index=True)
X_full, full_data = get_features(data)
_, X, _ = preprocess("minmax", X_full, X_full.iloc[:1])
_, ref, _ = preprocess("standard", X_full, X_full.iloc[:1])

pca = PCA(n_components=0.85, random_state=42)
X_pca = pca.fit_transform(X)

print("Original dimensions:", X.shape[1])
print("PCA dimensions:", X_pca.shape[1])
print("Explained variance:", pca.explained_variance_ratio_.sum())


# Final DBSCAN model - Trial 65
model = DBSCAN(
    eps=0.265,
    min_samples=302,
    metric="manhattan",
    n_jobs=-1
)

labels = model.fit_predict(X_pca)
mask = labels != -1
groups = labels[mask]

sizes = pd.Series(labels).value_counts()
print("\nCluster Sizes:")
print(sizes)

scores = silhouette_samples(
    X_pca[mask], groups, metric="manhattan"
)

# Evaluation metrics
results = {
    "Clusters": len(np.unique(groups)),
    "Noise (%)": (labels == -1).mean() * 100,
    "Silhouette": scores.mean(),
    "Davies-Bouldin": davies_bouldin_score(X_pca[mask], groups),
    "Shared Silhouette": silhouette_score(ref[mask], groups)
}
results_table = pd.DataFrame([results])
print("\nFinal Evaluation:")
print(results_table.round(4).to_string(index=False))

results_table.round(4).to_csv(
    f"{OUT}/final_results.csv",
    index=False
)


negative = (scores < 0).sum()
non_negative = (scores >= 0).sum()

print("\nNegative Silhouette:", negative)
print("Non-negative Silhouette:", non_negative)
print("Negative percentage:", (scores < 0).mean() * 100)

variance = pca.explained_variance_ratio_ * 100

plot_clusters_2d(
    X_pca[:, :2],   # All rows(Bookings) and just PCA1 and PCA2 Columns 
    labels,
    "Final DBSCAN Clusters",
    f"{OUT}/final_clusters_2d.png"
)

# Internal profiling
internal = describe_clusters(full_data, labels)

print("\nInternal Profiling:")
print(internal.to_string())

internal.to_csv(f"{OUT}/internal_profile.csv")


# External profiling
external = profile_clusters(full_data, labels)

print("\nExternal Profiling:")
print(external.to_string())

external.to_csv(f"{OUT}/external_profile.csv")
