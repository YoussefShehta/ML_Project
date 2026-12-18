import argparse
import os
import time

import pandas as pd

from shared.evaluate import cancel_range, evaluate, min_cluster_share
from shared.features import get_features
from kmeans.models import make_and_fit
from shared.preprocessing import NUMERIC_SCALERS, preprocess
from shared.profiling import cancel_spread, describe_clusters, profile_clusters

K_RANGE = range(2, 9)
PCA_OPTIONS = [None, 0.90]
BALANCE_OPTIONS = [False, True]
MIN_CLUSTER_PCT = 5.0
REF_KEEP = 0.80


def run_all(X_train, X_test, y_train):
    _, ref_train, _ = preprocess("standard", X_train, X_test)  # one shared space for fair comparison
    rows, fitted = [], {}
    for scaler, balance in [(s, b) for s in NUMERIC_SCALERS for b in BALANCE_OPTIONS]:
        pre, Xtr, Xte = preprocess(scaler, X_train, X_test, balance=balance)
        if balance and abs(pre.nonnumeric_weight_ - 1) < 1e-6:
            continue  # same as the raw run, skip duplicate
        for pca in PCA_OPTIONS:
            for k in K_RANGE:
                t = time.time()
                model = make_and_fit(Xtr, n_clusters=k, pca_components=pca)
                lab_tr, lab_te = model.labels_, model.predict(Xte)
                tr = evaluate(model.space(Xtr), lab_tr)
                te = evaluate(model.space(Xte), lab_te)
                ref = evaluate(ref_train, lab_tr)
                tag = "bal" if balance else "raw"
                run_id = f"{scaler}|{tag}|{'pca90' if pca else 'nopca'}|k{k}"
                rows.append(
                    {
                        "run": run_id,
                        "scaler": scaler,
                        "bin_cat": tag,
                        "bin_cat_w": round(pre.nonnumeric_weight_, 3),
                        "pca": "0.90" if pca else "none",
                        "dims": model.n_dims,
                        "k": k,
                        "sil_train": tr["silhouette"],
                        "sil_test": te["silhouette"],
                        "db_train": tr["davies_bouldin"],
                        "db_test": te["davies_bouldin"],
                        "sil_ref": ref["silhouette"],
                        "db_ref": ref["davies_bouldin"],
                        "min_cluster_%": min_cluster_share(lab_tr),
                        "cancel_range_pp": cancel_range(y_train, lab_tr),
                        "inertia": model.inertia_,
                        "secs": time.time() - t,
                    }
                )
                fitted[run_id] = (model, lab_tr, lab_te)
                print(f"{run_id:32s} sil={tr['silhouette']:.3f} db={tr['davies_bouldin']:.3f}")
    return pd.DataFrame(rows), fitted


def pick_best(best):
    """Own-space silhouette isn't comparable across scalers (minmax / quantile
    inflate it), so only keep runs that also hold up in the shared standard
    space (sil_ref within 80% of the top), then take the best own silhouette."""
    solid = best[best["sil_ref"] >= REF_KEEP * best["sil_ref"].max()]
    return solid.sort_values("sil_train", ascending=False).iloc[0]["run"]


def best_per_scaler(results):
    ok = results[(results["k"] >= 3) & (results["min_cluster_%"] >= MIN_CLUSTER_PCT)]
    idx = ok.groupby(["scaler", "bin_cat", "pca"])["sil_train"].idxmax()
    return ok.loc[idx].sort_values("sil_train", ascending=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", default="data/train_preprocessed.csv")
    p.add_argument("--test", default="data/test_preprocessed.csv")
    p.add_argument("--out", default="kmeans/results/grid")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    X_train, full_train = get_features(pd.read_csv(args.train))
    X_test, full_test = get_features(pd.read_csv(args.test))

    results, fitted = run_all(X_train, X_test, full_train["IsCanceled"])
    results.round(4).to_csv(f"{args.out}/all_runs.csv", index=False)

    best = best_per_scaler(results)
    best.round(4).to_csv(f"{args.out}/best_per_scaler.csv", index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print("\nBest k per scaler/PCA (k>=3, every cluster >= 5%):")
    print(best.drop(columns=["inertia", "secs"]).round(3).to_string(index=False))

    top = pick_best(best)
    _, lab_tr, lab_te = fitted[top]
    print(f"\nProfiling best run: {top}")
    print(describe_clusters(full_train, lab_tr).to_string())
    print(cancel_spread(full_train, lab_tr).to_string())
    print(profile_clusters(full_train, lab_tr).to_string())
    print("\nTest set cancel spread (same clusters):")
    print(cancel_spread(full_test, lab_te).to_string())

    describe_clusters(full_train, lab_tr).to_csv(f"{args.out}/best_cluster_centers.csv")
    profile_clusters(full_train, lab_tr).to_csv(f"{args.out}/best_profile_train.csv")
    profile_clusters(full_test, lab_te).to_csv(f"{args.out}/best_profile_test.csv")


if __name__ == "__main__":
    main()