"""Compare k=5 baselines (no PCA vs PCA) against constrained Optuna runs."""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from shared.evaluate import cancel_range, evaluate, min_cluster_share
from shared.features import get_features
from kmeans.models import make_and_fit
from shared.preprocessing import preprocess
from shared.profiling import cancel_spread, describe_clusters


def max_cluster_share(labels):
    """Size of the largest cluster as a percentage of all rows."""
    _, counts = np.unique(labels, return_counts=True)
    return counts.max() / counts.sum() * 100


CONFIGS = [
    {
        "name": "Baseline k=5 (no PCA)",
        "scaler": "minmax",
        "balance": True,
        "pca_components": None,
        "n_clusters": 5,
        "init": "k-means++",
        "n_init": 10,
    },
    {
        "name": "Baseline k=5 + PCA 0.70",
        "scaler": "minmax",
        "balance": True,
        "pca_components": 0.70,
        "n_clusters": 5,
        "init": "k-means++",
        "n_init": 10,
    },
    {
        "name": "Optuna best k=5 (cap 42%)",
        "scaler": "minmax",
        "balance": True,
        "pca_components": 0.7697,
        "n_clusters": 5,
        "init": "k-means++",
        "n_init": 11,
    },
    {
        "name": "Optuna best overall (k=4)",
        "scaler": "minmax",
        "balance": True,
        "pca_components": 0.7756,
        "n_clusters": 4,
        "init": "k-means++",
        "n_init": 13,
    },
]


def passes_v2(sil, db, sil_ref, min_pct, max_pct, max_cap):
    return (
        sil >= 0.30
        and db <= 1.20
        and sil_ref >= 0.13
        and min_pct >= 4.0
        and max_pct <= max_cap
    )


def cluster_table(full_train, full_test, lab_tr, lab_te):
    tr = cancel_spread(full_train, lab_tr).drop(index="All")
    te = cancel_spread(full_test, lab_te).drop(index="All")
    med = describe_clusters(full_train, lab_tr)
    out = pd.DataFrame(
        {
            "train_n": tr["total"],
            "train_share_%": (tr["total"] / len(full_train) * 100).round(1),
            "train_cancel_%": tr["cancel_rate_%"],
            "test_n": te["total"],
            "test_share_%": (te["total"] / len(full_test) * 100).round(1),
            "test_cancel_%": te["cancel_rate_%"],
        }
    )
    return out.join(med)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", default="data/train_preprocessed.csv")
    p.add_argument("--test", default="data/test_preprocessed.csv")
    p.add_argument("--out", default="kmeans/results/report")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    X_train, full_train = get_features(pd.read_csv(args.train))
    X_test, full_test = get_features(pd.read_csv(args.test))
    y_train = full_train["IsCanceled"]
    y_test = full_test["IsCanceled"]

    _, ref_train, _ = preprocess("standard", X_train, X_test)
    cache = {}
    rows = []
    labels_train = {}
    per_cluster = {}

    for cfg in CONFIGS:
        key = (cfg["scaler"], cfg["balance"])
        if key not in cache:
            cache[key] = preprocess(cfg["scaler"], X_train, X_test, balance=cfg["balance"])
        _, Xtr, Xte = cache[key]

        model = make_and_fit(
            Xtr,
            n_clusters=cfg["n_clusters"],
            init=cfg["init"],
            n_init=cfg["n_init"],
            pca_components=cfg["pca_components"],
        )
        lab_tr, lab_te = model.labels_, model.predict(Xte)
        tr = evaluate(model.space(Xtr), lab_tr)
        te = evaluate(model.space(Xte), lab_te)
        ref = evaluate(ref_train, lab_tr)
        min_pct = min_cluster_share(lab_tr)
        max_pct = max_cluster_share(lab_tr)

        rows.append(
            {
                "run": cfg["name"],
                "scaler": cfg["scaler"],
                "balance": cfg["balance"],
                "pca_var": cfg["pca_components"] if cfg["pca_components"] else "none",
                "dims": model.n_dims,
                "k": cfg["n_clusters"],
                "init": cfg["init"],
                "n_init": cfg["n_init"],
                "sil_train": tr["silhouette"],
                "sil_test": te["silhouette"],
                "db_train": tr["davies_bouldin"],
                "db_test": te["davies_bouldin"],
                "sil_ref": ref["silhouette"],
                "min_cluster_%": min_pct,
                "max_cluster_%": max_pct,
                "cancel_range_train_pp": cancel_range(y_train, lab_tr),
                "cancel_range_test_pp": cancel_range(y_test, lab_te),
                "passes_v2_40": passes_v2(
                    tr["silhouette"], tr["davies_bouldin"], ref["silhouette"], min_pct, max_pct, 40.0
                ),
                "passes_v2_42": passes_v2(
                    tr["silhouette"], tr["davies_bouldin"], ref["silhouette"], min_pct, max_pct, 42.0
                ),
            }
        )
        labels_train[cfg["name"]] = lab_tr
        per_cluster[cfg["name"]] = cluster_table(full_train, full_test, lab_tr, lab_te)

    comp = pd.DataFrame(rows)
    comp.round(4).to_csv(f"{args.out}/comparison.csv", index=False)

    names = [c["name"] for c in CONFIGS]
    ari = pd.DataFrame(
        [
            [adjusted_rand_score(labels_train[a], labels_train[b]) for b in names]
            for a in names
        ],
        index=names,
        columns=names,
    )
    ari.round(4).to_csv(f"{args.out}/ari.csv")

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 30)
    print("=== 4-Way Comparison ===")
    print(comp.round(3).to_string(index=False))

    print("\n=== Adjusted Rand Index (train labels) ===")
    print(ari.round(4).to_string())

    for name in names:
        print(f"\n=== Per-cluster summary: {name} ===")
        print(per_cluster[name].to_string())


if __name__ == "__main__":
    main()
