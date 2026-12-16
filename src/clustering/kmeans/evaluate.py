import numpy as np
import pandas as pd
from sklearn.metrics import davies_bouldin_score, silhouette_score


def evaluate(X, labels, sample_size=6000, random_state=42):
    labels = np.asarray(labels)
    if len(np.unique(labels)) < 2:
        return {"silhouette": np.nan, "davies_bouldin": np.nan}
    sil = silhouette_score(
        X, labels, sample_size=min(sample_size, len(labels)), random_state=random_state
    )
    dbi = davies_bouldin_score(X, labels)
    return {"silhouette": sil, "davies_bouldin": dbi}


def min_cluster_share(labels):
    _, counts = np.unique(labels, return_counts=True)
    return counts.min() / counts.sum() * 100


def cancel_range(y, labels):
    """Info only (never used to fit): gap in cancel rate between the most and
    least canceling clusters, in percentage points."""
    rates = pd.Series(np.asarray(y)).groupby(np.asarray(labels)).mean() * 100
    return rates.max() - rates.min()