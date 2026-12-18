import os
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA

from shared.evaluate import evaluate, min_cluster_share
from shared.features import get_features
from kmeans.models import make_and_fit
from shared.preprocessing import preprocess
from shared.profiling import describe_clusters, profile_clusters

OUT = Path(__file__).parent / "results" / "final"

TUNED = {"n_clusters": 5, "pca_components": 0.7697, "init": "k-means++", "n_init": 11}

RUNS = {
    "Baseline (k=5, no PCA)": ("minmax", True, {"n_clusters": 5}),
    "Baseline + PCA 0.70 (k=5)": ("minmax", True, {"n_clusters": 5, "pca_components": 0.70}),
    "Tuned (Optuna, k=5)": ("minmax", True, TUNED),
}


def plot_k_curves(X):
    ks = list(range(2, 11))
    inertia, sil, db = [], [], []
    for k in ks:
        m = make_and_fit(X, **{**TUNED, "n_clusters": k})
        s = evaluate(m.space(X), m.labels_)
        inertia.append(m.inertia_)
        sil.append(s["silhouette"])
        db.append(s["davies_bouldin"])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for a, vals, title in zip(ax, [inertia, sil, db], ["Inertia (elbow)", "Silhouette", "Davies-Bouldin"]):
        a.plot(ks, vals, marker="o")
        a.axvline(5, linestyle="--", color="gray")
        a.set_title(title)
        a.set_xlabel("k")
    fig.tight_layout()
    fig.savefig(f"{OUT}/k_curves.png", dpi=120)
    plt.close(fig)


def plot_clusters(X, labels):
    pca = PCA(n_components=2, random_state=42)
    Z = pca.fit_transform(X)
    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(Z[:, 0], Z[:, 1], c=labels, cmap="tab10", s=4, alpha=0.5)
    ax.legend(*sc.legend_elements(), title="Cluster")
    ax.set_title(f"K-Means k=5 ({pca.explained_variance_ratio_.sum() * 100:.0f}% of variance shown)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    fig.tight_layout()
    fig.savefig(f"{OUT}/clusters_2d.png", dpi=120)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    X_train, full_train = get_features(pd.read_csv("data/train_preprocessed.csv"))
    X_test, _ = get_features(pd.read_csv("data/test_preprocessed.csv"))
    _, ref, _ = preprocess("standard", X_train, X_test)

    rows = []
    for name, (scaler, balance, params) in RUNS.items():
        pre, Xtr, Xte = preprocess(scaler, X_train, X_test, balance=balance)
        start = time.time()
        model = make_and_fit(Xtr, **params)
        secs = time.time() - start
        tr = evaluate(model.space(Xtr), model.labels_)
        te = evaluate(model.space(Xte), model.predict(Xte))
        shared = evaluate(ref, model.labels_)
        rows.append({
            "run": name,
            "k": params["n_clusters"],
            "dims": model.n_dims,
            "sil_train": tr["silhouette"],
            "sil_test": te["silhouette"],
            "db_train": tr["davies_bouldin"],
            "db_test": te["davies_bouldin"],
            "sil_shared": shared["silhouette"],
            "smallest_cluster_%": min_cluster_share(model.labels_),
            "train_secs": secs,
        })

    table = pd.DataFrame(rows).round(3)
    table.to_csv(f"{OUT}/baseline_vs_tuned.csv", index=False)
    print(table.to_string(index=False))

    # after the loop, pre / Xtr / model belong to the tuned run
    describe = describe_clusters(full_train, model.labels_)
    describe.to_csv(f"{OUT}/cluster_medians.csv")
    profile = profile_clusters(full_train, model.labels_)
    profile.to_csv(f"{OUT}/cluster_profile.csv")
    print(describe.to_string())
    plot_k_curves(Xtr)
    plot_clusters(Xtr, model.labels_)
    joblib.dump(
        {"preprocessor": pre, "model": model, "profile": describe.join(profile)},
        "artifacts/clustering_KMeans.joblib",
        compress=3,
    )


if __name__ == "__main__":
    main()