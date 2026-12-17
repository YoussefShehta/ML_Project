"""DBSCAN baseline without PCA and with PCA (70% variance)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from shared.evaluate import evaluate
from shared.features import get_features
from shared.preprocessing import preprocess
from shared.profiling import describe_clusters, profile_clusters

OUT = "dbscan/results"
EPS = 0.14
MIN_SAMPLES = 26
SEED = 42


def plot_k_distance(X, out_path):
    """Plot sorted distance to the MIN_SAMPLES-th nearest neighbor."""
    nn = NearestNeighbors(n_neighbors=MIN_SAMPLES, n_jobs=-1).fit(X)
    dists, _ = nn.kneighbors(X)
    k_dists = np.sort(dists[:, -1])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(k_dists, linewidth=1.2)
    ax.axhline(EPS, color="red", linestyle="--", linewidth=1.2, label=f"eps = {EPS}")
    ax.set_title(f"{MIN_SAMPLES}-NN Distance Plot (no PCA)")
    ax.set_xlabel("Points (sorted by distance)")
    ax.set_ylabel(f"Distance to {MIN_SAMPLES}th nearest neighbor")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_clusters_2d(Z_2d, labels, title, out_path):
    """2D PCA scatter plot with noise (-1) in black."""
    fig, ax = plt.subplots(figsize=(8, 6))
    noise = labels == -1
    if noise.any():
        ax.scatter(
            Z_2d[noise, 0],
            Z_2d[noise, 1],
            color="black",
            s=4,
            alpha=0.4,
            label="Noise (-1)",
        )

    non_noise = ~noise
    if non_noise.any():
        n_clusters = len(np.unique(labels[non_noise]))
        cmap = "tab20" if n_clusters > 10 else "tab10"
        sc = ax.scatter(
            Z_2d[non_noise, 0],
            Z_2d[non_noise, 1],
            c=labels[non_noise],
            cmap=cmap,
            s=4,
            alpha=0.5,
        )
        if n_clusters <= 15:
            handles, leg_labels = sc.legend_elements()
            if noise.any():
                noise_h, noise_l = ax.get_legend_handles_labels()
                handles = noise_h + handles
                leg_labels = noise_l + [f"Cluster {l}" for l in leg_labels]
            ax.legend(handles, leg_labels, title="Cluster", loc="best", markerscale=2)
        elif noise.any():
            ax.legend(loc="best", markerscale=2)
    elif noise.any():
        ax.legend(loc="best", markerscale=2)

    ax.set_title(title)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)

    X_train, full_train = get_features(pd.read_csv("data/train_preprocessed.csv"))
    X_test, _ = get_features(pd.read_csv("data/test_preprocessed.csv"))

    _, X_tr, _ = preprocess("minmax", X_train, X_test, balance=True)
    _, ref_tr, _ = preprocess("standard", X_train, X_test)

    plot_k_distance(X_tr, f"{OUT}/k_distance.png")

    pca_2d = PCA(n_components=2, random_state=SEED)
    Z_2d = pca_2d.fit_transform(X_tr)
    var_2d = pca_2d.explained_variance_ratio_.sum() * 100

    X_pca70 = PCA(n_components=0.70, random_state=SEED).fit_transform(X_tr)
    runs = [
        ("no_pca", "DBSCAN (no PCA)", X_tr),
        ("pca_70", "DBSCAN (PCA 0.70)", X_pca70),
    ]

    rows = []
    for tag, name, space_X in runs:
        labels = DBSCAN(eps=EPS, min_samples=MIN_SAMPLES, n_jobs=-1).fit(space_X).labels_

        mask = labels != -1
        non_noise_labels = labels[mask]
        _, counts = np.unique(non_noise_labels, return_counts=True)
        n_clusters = len(counts)
        noise_pct = float((labels == -1).mean() * 100)
        biggest_pct = float(counts.max() / len(labels) * 100) if n_clusters > 0 else 0.0

        own = evaluate(space_X[mask], non_noise_labels)
        shared_sil = evaluate(ref_tr[mask], non_noise_labels)["silhouette"]

        rows.append(
            {
                "run": name,
                "dims": space_X.shape[1],
                "clusters": n_clusters,
                "noise_%": noise_pct,
                "biggest_%": biggest_pct,
                "silhouette": own["silhouette"],
                "davies_bouldin": own["davies_bouldin"],
                "sil_shared": shared_sil,
            }
        )

        describe_clusters(full_train, labels).to_csv(f"{OUT}/medians_{tag}.csv")
        profile_clusters(full_train, labels).to_csv(f"{OUT}/profile_{tag}.csv")
        plot_clusters_2d(
            Z_2d,
            labels,
            f"{name}: {n_clusters} clusters, {noise_pct:.1f}% noise ({var_2d:.0f}% var shown)",
            f"{OUT}/clusters_2d_{tag}.png",
        )

    summary = pd.DataFrame(rows)
    summary.round(4).to_csv(f"{OUT}/baseline_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
