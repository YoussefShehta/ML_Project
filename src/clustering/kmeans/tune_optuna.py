import argparse
import os

import optuna
import pandas as pd

from shared.evaluate import cancel_range, evaluate, min_cluster_share
from shared.features import get_features
from kmeans.models import make_and_fit
from shared.preprocessing import NUMERIC_SCALERS, preprocess
from shared.profiling import cancel_spread, describe_clusters, profile_clusters

MIN_CLUSTER_PCT = 5.0
REF_MIN = 0.13  # 80% of the best sil_ref from the grid search (0.162)
N_TRIALS = 150
SEED = 42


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
        use_pca = trial.suggest_categorical("use_pca", [False, True])
        pca = trial.suggest_float("pca_var", 0.70, 0.99) if use_pca else None
        k = trial.suggest_int("k", 3, 8)
        init = trial.suggest_categorical("init", ["k-means++", "random"])
        n_init = trial.suggest_int("n_init", 5, 20)

        _, Xtr, _ = get_data(scaler, balance)
        model = make_and_fit(Xtr, n_clusters=k, init=init, n_init=n_init, pca_components=pca)
        labels = model.labels_

        own = evaluate(model.space(Xtr), labels)
        ref = evaluate(ref_train, labels)
        min_pct = min_cluster_share(labels)

        trial.set_user_attr("sil_ref", ref["silhouette"])
        trial.set_user_attr("db_train", own["davies_bouldin"])
        trial.set_user_attr("min_cluster_%", min_pct)
        # constraints: <= 0 means satisfied
        trial.set_user_attr(
            "constraints", (REF_MIN - ref["silhouette"], MIN_CLUSTER_PCT - min_pct)
        )
        return own["silhouette"]

    return objective, get_data


def feasible(trial):
    return all(c <= 0 for c in trial.user_attrs["constraints"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", default="data/train_preprocessed.csv")
    p.add_argument("--test", default="data/test_preprocessed.csv")
    p.add_argument("--out", default="kmeans/results/optuna")
    p.add_argument("--trials", type=int, default=N_TRIALS)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    X_train, full_train = get_features(pd.read_csv(args.train))
    X_test, full_test = get_features(pd.read_csv(args.test))

    objective, get_data = make_objective(X_train, X_test)
    sampler = optuna.samplers.TPESampler(
        seed=SEED, constraints_func=lambda t: t.user_attrs["constraints"]
    )
    study = optuna.create_study(direction="maximize", sampler=sampler)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=args.trials, show_progress_bar=False)

    trials = study.trials_dataframe()
    trials["feasible"] = [feasible(t) for t in study.trials]
    trials.to_csv(f"{args.out}/optuna_trials.csv", index=False)

    best = max((t for t in study.trials if feasible(t)), key=lambda t: t.value)
    bp = best.params
    print("Best params:", bp)

    _, Xtr, Xte = get_data(bp["scaler"], bp["balance"])
    model = make_and_fit(
        Xtr,
        n_clusters=bp["k"],
        init=bp["init"],
        n_init=bp["n_init"],
        pca_components=bp.get("pca_var"),
    )
    lab_tr, lab_te = model.labels_, model.predict(Xte)
    tr = evaluate(model.space(Xtr), lab_tr)
    te = evaluate(model.space(Xte), lab_te)
    print(
        f"sil_train={tr['silhouette']:.3f} sil_test={te['silhouette']:.3f} "
        f"db_train={tr['davies_bouldin']:.3f} db_test={te['davies_bouldin']:.3f} "
        f"sil_ref={best.user_attrs['sil_ref']:.3f} dims={model.n_dims} "
        f"min_cluster={min_cluster_share(lab_tr):.1f}% "
        f"cancel_range={cancel_range(full_train['IsCanceled'], lab_tr):.1f}pp"
    )

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print(describe_clusters(full_train, lab_tr).to_string())
    print(cancel_spread(full_train, lab_tr).to_string())
    print(profile_clusters(full_train, lab_tr).to_string())
    print("\nTest cancel spread:")
    print(cancel_spread(full_test, lab_te).to_string())

    profile_clusters(full_train, lab_tr).to_csv(f"{args.out}/optuna_profile_train.csv")
    profile_clusters(full_test, lab_te).to_csv(f"{args.out}/optuna_profile_test.csv")


if __name__ == "__main__":
    main()