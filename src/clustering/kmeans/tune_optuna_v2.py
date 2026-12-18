"""Optuna search with silhouette, Davies-Bouldin, PCA, k, and cluster size constraints."""
import argparse
import os

import numpy as np
import optuna
import pandas as pd

from shared.evaluate import cancel_range, evaluate, min_cluster_share
from shared.features import get_features
from kmeans.models import make_and_fit
from shared.preprocessing import NUMERIC_SCALERS, preprocess
from shared.profiling import cancel_spread, describe_clusters, profile_clusters

SIL_MIN = 0.30
DB_MAX = 1.20
REF_MIN = 0.13
MIN_CLUSTER_PCT = 4.0
MAX_CLUSTER_PCT = 40.0
N_TRIALS = 300
N_STARTUP = 60
SEED = 42


def max_cluster_share(labels):
    """Size of the largest cluster as a percentage of all rows."""
    _, counts = np.unique(labels, return_counts=True)
    return counts.max() / counts.sum() * 100


def make_objective(X_train, X_test):
    _, ref_train, _ = preprocess("standard", X_train, X_test)
    cache = {}

    def get_data(scaler, balance):
        key = (scaler, balance)
        if key not in cache:
            cache[key] = preprocess(scaler, X_train, X_test, balance=balance)
        return cache[key]

    def objective(trial):
        scaler = trial.suggest_categorical("scaler", list(NUMERIC_SCALERS))
        balance = trial.suggest_categorical("balance", [False, True])
        pca_var = trial.suggest_float("pca_var", 0.70, 0.99)
        k = trial.suggest_int("k", 4, 8)
        init = trial.suggest_categorical("init", ["k-means++", "random"])
        n_init = trial.suggest_int("n_init", 5, 20)

        _, Xtr, _ = get_data(scaler, balance)
        model = make_and_fit(Xtr, n_clusters=k, init=init, n_init=n_init, pca_components=pca_var)
        labels = model.labels_

        own = evaluate(model.space(Xtr), labels)
        ref = evaluate(ref_train, labels)
        min_pct = min_cluster_share(labels)
        max_pct = max_cluster_share(labels)

        sil = own["silhouette"]
        db = own["davies_bouldin"]
        sil_ref = ref["silhouette"]

        trial.set_user_attr("sil_ref", sil_ref)
        trial.set_user_attr("db_train", db)
        trial.set_user_attr("min_cluster_%", min_pct)
        trial.set_user_attr("max_cluster_%", max_pct)
        trial.set_user_attr("dims", model.n_dims)
        # constraints: <= 0 means satisfied
        trial.set_user_attr(
            "constraints",
            (
                SIL_MIN - sil,
                db - DB_MAX,
                REF_MIN - sil_ref,
                MIN_CLUSTER_PCT - min_pct,
                max_pct - MAX_CLUSTER_PCT,
            ),
        )
        return sil

    return objective, get_data


def feasible(trial):
    return all(c <= 0 for c in trial.user_attrs["constraints"])


def total_violation(trial):
    return sum(max(c, 0.0) for c in trial.user_attrs["constraints"])


def _summary_row(t):
    return {
        "trial": t.number,
        "sil_train": t.value,
        "scaler": t.params["scaler"],
        "balance": t.params["balance"],
        "pca_var": t.params["pca_var"],
        "dims": t.user_attrs["dims"],
        "k": t.params["k"],
        "db_train": t.user_attrs["db_train"],
        "sil_ref": t.user_attrs["sil_ref"],
        "min_%": t.user_attrs["min_cluster_%"],
        "max_%": t.user_attrs["max_cluster_%"],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", default="data/train_preprocessed.csv")
    p.add_argument("--test", default="data/test_preprocessed.csv")
    p.add_argument("--out", default="kmeans/results/optuna_v2")
    p.add_argument("--trials", type=int, default=N_TRIALS)
    p.add_argument("--startup", type=int, default=N_STARTUP)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    X_train, full_train = get_features(pd.read_csv(args.train))
    X_test, full_test = get_features(pd.read_csv(args.test))

    objective, get_data = make_objective(X_train, X_test)
    sampler = optuna.samplers.TPESampler(
        seed=SEED, n_startup_trials=args.startup, constraints_func=lambda t: t.user_attrs["constraints"]
    )
    study = optuna.create_study(direction="maximize", sampler=sampler)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=args.trials, show_progress_bar=False)

    trials_df = study.trials_dataframe()
    trials_df["feasible"] = [feasible(t) for t in study.trials]
    trials_df.to_csv(f"{args.out}/optuna_trials.csv", index=False)

    feasible_trials = [t for t in study.trials if feasible(t)]
    print(f"Feasible trials: {len(feasible_trials)} / {len(study.trials)}")

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    if not feasible_trials:
        print("\nNo trials satisfied all constraints.")
        closest = sorted(study.trials, key=total_violation)[:5]
        rows = []
        for t in closest:
            row = _summary_row(t)
            row["violation"] = total_violation(t)
            rows.append(row)
        print("Top 5 closest trials by smallest total violation:")
        print(pd.DataFrame(rows).round(4).to_string(index=False))
        return

    top5 = sorted(feasible_trials, key=lambda t: t.value, reverse=True)[:5]
    print("\nTop 5 feasible trials:")
    print(pd.DataFrame([_summary_row(t) for t in top5]).round(4).to_string(index=False))

    best = top5[0]
    bp = best.params
    print("\nBest params:", bp)

    _, Xtr, Xte = get_data(bp["scaler"], bp["balance"])
    model = make_and_fit(
        Xtr,
        n_clusters=bp["k"],
        init=bp["init"],
        n_init=bp["n_init"],
        pca_components=bp["pca_var"],
    )
    lab_tr, lab_te = model.labels_, model.predict(Xte)
    tr = evaluate(model.space(Xtr), lab_tr)
    te = evaluate(model.space(Xte), lab_te)
    print(
        f"sil_train={tr['silhouette']:.3f} sil_test={te['silhouette']:.3f} "
        f"db_train={tr['davies_bouldin']:.3f} db_test={te['davies_bouldin']:.3f} "
        f"sil_ref={best.user_attrs['sil_ref']:.3f} dims={model.n_dims} "
        f"min_cluster={min_cluster_share(lab_tr):.1f}% "
        f"max_cluster={max_cluster_share(lab_tr):.1f}% "
        f"cancel_range={cancel_range(full_train['IsCanceled'], lab_tr):.1f}pp"
    )

    print("\nCluster medians (train):")
    print(describe_clusters(full_train, lab_tr).to_string())
    print("\nTrain cancel spread:")
    print(cancel_spread(full_train, lab_tr).to_string())
    print("\nTrain profile:")
    print(profile_clusters(full_train, lab_tr).to_string())
    print("\nTest cancel spread:")
    print(cancel_spread(full_test, lab_te).to_string())

    profile_clusters(full_train, lab_tr).to_csv(f"{args.out}/optuna_profile_train.csv")
    profile_clusters(full_test, lab_te).to_csv(f"{args.out}/optuna_profile_test.csv")


if __name__ == "__main__":
    main()
