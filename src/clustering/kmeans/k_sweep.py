"""K sweep: K-Means for k=2..10, without PCA and with PCA keeping >= 70% variance.

Same pipeline and selection rules as main.py (every cluster >= 5%, sil_ref within
80% of the best eligible run, then highest own-space silhouette).
Usage: python k_sweep.py [--out results_ksweep]
"""
import argparse
import os

import pandas as pd
from joblib import Parallel, delayed

from shared.evaluate import cancel_range, evaluate, min_cluster_share
from shared.features import get_features
from kmeans.models import make_and_fit
from shared.preprocessing import NUMERIC_SCALERS, preprocess

K_RANGE = range(2, 11)
PCA_OPTIONS = [None, 0.70]
MIN_CLUSTER_PCT = 5.0
REF_KEEP = 0.80


def run_one(scaler, tag, w, Xtr, Xte, ref_train, y, pca, k):
    model = make_and_fit(Xtr, n_clusters=k, pca_components=pca)
    lab_tr, lab_te = model.labels_, model.predict(Xte)
    tr = evaluate(model.space(Xtr), lab_tr)
    te = evaluate(model.space(Xte), lab_te)
    ref = evaluate(ref_train, lab_tr)
    return {
        "run": f"{scaler}|{tag}|{'pca70' if pca else 'nopca'}|k{k}",
        "scaler": scaler, "bin_cat": tag, "bin_cat_w": round(w, 3),
        "pca": "0.70" if pca else "none", "dims": model.n_dims, "k": k,
        "sil_train": tr["silhouette"], "sil_test": te["silhouette"],
        "db_train": tr["davies_bouldin"], "db_test": te["davies_bouldin"],
        "sil_ref": ref["silhouette"], "min_cluster_%": min_cluster_share(lab_tr),
        "cancel_range_pp": cancel_range(y, lab_tr),
    }


def pick_best(df):
    ok = df[df["min_cluster_%"] >= MIN_CLUSTER_PCT]
    solid = ok[ok["sil_ref"] >= REF_KEEP * ok["sil_ref"].max()]
    return solid.sort_values("sil_train", ascending=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", default="data/train_preprocessed.csv")
    p.add_argument("--test", default="data/test_preprocessed.csv")
    p.add_argument("--out", default="kmeans/results/ksweep")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    X_train, full_train = get_features(pd.read_csv(args.train))
    X_test, _ = get_features(pd.read_csv(args.test))
    y = full_train["IsCanceled"]
    _, ref_train, _ = preprocess("standard", X_train, X_test)

    jobs = []
    for scaler in NUMERIC_SCALERS:
        for balance in [False, True]:
            pre, Xtr, Xte = preprocess(scaler, X_train, X_test, balance=balance)
            if balance and abs(pre.nonnumeric_weight_ - 1) < 1e-6:
                continue
            tag = "bal" if balance else "raw"
            for pca in PCA_OPTIONS:
                for k in K_RANGE:
                    jobs.append((scaler, tag, pre.nonnumeric_weight_, Xtr, Xte, ref_train, y, pca, k))

    rows = Parallel(n_jobs=-1, verbose=5)(delayed(run_one)(*j) for j in jobs)
    df = pd.DataFrame(rows)
    df.round(4).to_csv(f"{args.out}/all_runs.csv", index=False)

    pd.set_option("display.width", 220)
    cols = ["run", "dims", "sil_train", "sil_test", "db_train", "db_test", "sil_ref", "min_cluster_%", "cancel_range_pp"]
    for pca in ["none", "0.70"]:
        sub = df[df["pca"] == pca]
        for label, d in [("k=2..10", sub), ("k=3..10", sub[sub["k"] >= 3])]:
            ranked = pick_best(d)
            print(f"\n=== PCA {pca}, {label}: top 5 eligible (ref cutoff {REF_KEEP * d[d['min_cluster_%'] >= MIN_CLUSTER_PCT]['sil_ref'].max():.3f}) ===")
            print(ranked[cols].head(5).round(3).to_string(index=False))
            ranked.round(4).to_csv(f"{args.out}/ranked_pca{pca}_{label.replace('=', '').replace('..', '-')}.csv", index=False)


if __name__ == "__main__":
    main()
