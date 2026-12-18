import os
import optuna
import numpy as np
import pandas as pd

from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score

from shared.features import get_features
from shared.preprocessing import preprocess
from dbscan.dbscan_baseline import plot_clusters_2d
from shared.profiling import describe_clusters, profile_clusters


# Output folder
OUT = "src/clustering/dbscan baseline/Tuning/results/tuning_full_data"
os.makedirs(OUT, exist_ok=True)


# Load both datasets
train = pd.read_csv("data/train_preprocessed.csv")
test = pd.read_csv("data/test_preprocessed.csv")

# Combine both datasets
full_data = pd.concat([train, test], ignore_index=True)

# Feature engineering
X_full, full_train = get_features(full_data)

# Preprocessing
_, X_tr, _ = preprocess(
    "minmax", X_full, X_full.iloc[:1], balance=True
)

_, ref_tr, _ = preprocess(
    "standard", X_full, X_full.iloc[:1]
)

print("Training bookings:", len(train))
print("Testing bookings:", len(test))
print("Total bookings:", len(full_data))
print("Clustering dataset shape:", X_tr.shape)


# Prepare PCA datasets
datasets = {
    "no_pca": X_tr
}

for variance in [0.70, 0.85, 0.90, 0.95]:

    pca = PCA(n_components=variance, random_state=42)

    datasets[variance] = pca.fit_transform(X_tr)


# Optuna objective function
def objective(trial):

    # Select distance metric
    metric = trial.suggest_categorical(
        "metric",
        ["euclidean", "manhattan", "cosine", "chebyshev"]
    )

    # Select EPS according to the distance metric
    if metric == "manhattan":
        eps = trial.suggest_float("eps", 0.05, 0.80, step=0.005)

    elif metric == "cosine":
        eps = trial.suggest_float("eps", 0.005, 0.20, step=0.005)

    else:
        eps = trial.suggest_float("eps", 0.02, 0.30, step=0.005)

    min_samples = trial.suggest_int("min_samples", 10, 1500)

    variance = trial.suggest_categorical(
        "pca", ["no_pca", 0.70, 0.85, 0.90, 0.95]
    )

    X = datasets[variance]

    model = DBSCAN(
        eps=eps,
        min_samples=min_samples,
        metric=metric,
        n_jobs=-1
    )

    labels = model.fit_predict(X)

    # Exclude noise
    mask = labels != -1
    clean_labels = labels[mask]

    # Calculate cluster statistics
    sizes = pd.Series(clean_labels).value_counts()

    n_clusters = len(sizes)
    noise_pct = (labels == -1).mean() * 100

    # Reject unsuitable cluster counts
    if n_clusters < 2 or n_clusters > 15:
        raise optuna.TrialPruned()

    biggest = sizes.max() / len(labels) * 100
    smallest = sizes.min() / len(labels) * 100

    # Reject unsuitable cluster distributions
    if noise_pct > 10 or biggest > 85 or smallest < 0.5:
        raise optuna.TrialPruned()

    # Silhouette Score
    silhouette = silhouette_score(
        X[mask],
        clean_labels,
        metric=metric
    )

    # Davies-Bouldin Index
    db_score = davies_bouldin_score(
        X[mask],
        clean_labels
    )

    # Shared Silhouette Score
    shared_silhouette = silhouette_score(
        ref_tr[mask],
        clean_labels,
        metric="euclidean"
    )

    # Store additional results
    trial.set_user_attr("Clusters", n_clusters)
    trial.set_user_attr("Noise (%)", noise_pct)
    trial.set_user_attr("Biggest (%)", biggest)
    trial.set_user_attr("Smallest (%)", smallest)
    trial.set_user_attr("Silhouette", silhouette)
    trial.set_user_attr("Davies-Bouldin", db_score)
    trial.set_user_attr("Cluster Sizes", sizes.tolist())

    return shared_silhouette


# Create Optuna study
study = optuna.create_study(
    direction="maximize",
    sampler=optuna.samplers.TPESampler(seed=42)
)

# Run the search
study.optimize(
    objective,
    n_trials=100,
    gc_after_trial=True
)


# Collect completed trials
results = []

for trial in study.trials:

    if trial.state != optuna.trial.TrialState.COMPLETE:
        continue

    results.append({
        "Trial": trial.number,
        "EPS": trial.params["eps"],
        "Min Samples": trial.params["min_samples"],
        "Metric": trial.params["metric"],
        "PCA": trial.params["pca"],
        "Clusters": trial.user_attrs["Clusters"],
        "Noise (%)": trial.user_attrs["Noise (%)"],
        "Biggest (%)": trial.user_attrs["Biggest (%)"],
        "Smallest (%)": trial.user_attrs["Smallest (%)"],
        "Silhouette": trial.user_attrs["Silhouette"],
        "Davies-Bouldin": trial.user_attrs["Davies-Bouldin"],
        "Shared Silhouette": trial.value,
        "Cluster Sizes": trial.user_attrs["Cluster Sizes"]
    })


if results:

    # Sort results
    results_table = pd.DataFrame(results)

    results_table = results_table.sort_values(
        by="Shared Silhouette",
        ascending=False
    )

    # Save all completed trials
    results_table.round(4).to_csv(
        f"{OUT}/tuning_results.csv",
        index=False
    )

    # Save the best trial
    best_result = results_table[
        results_table["Trial"] == study.best_trial.number
    ]

    best_result.round(4).to_csv(
        f"{OUT}/best_model.csv",
        index=False
    )

    # Display results
    print(results_table.round(4).to_string(index=False))

    print("\nBest Trial:")
    print(study.best_trial.number)

    print("\nBest Hyperparameters:")
    print(study.best_params)

    print("\nBest Shared Silhouette:")
    print(round(study.best_value, 4))


    # Train the final model
    best_params = study.best_params

    X_final = datasets[best_params["pca"]]

    final_model = DBSCAN(
        eps=best_params["eps"],
        min_samples=best_params["min_samples"],
        metric=best_params["metric"],
        n_jobs=-1
    )

    final_labels = final_model.fit_predict(X_final)

    print("\nFinal Cluster Sizes:")
    print(pd.Series(final_labels).value_counts())


    # PCA for visualization
    pca_2d = PCA(n_components=2, random_state=42)

    Z_2d = pca_2d.fit_transform(X_tr)

    var_2d = pca_2d.explained_variance_ratio_.sum() * 100

    n_clusters = len(np.unique(final_labels[final_labels != -1]))

    noise_pct = (final_labels == -1).mean() * 100

    # Plot title
    title = (
        f"Tuned DBSCAN ({best_params['metric']})\n"
        f"EPS={best_params['eps']:.3f}, "
        f"Min Samples={best_params['min_samples']}, "
        f"PCA={best_params['pca']}\n"
        f"{n_clusters} clusters, "
        f"{noise_pct:.2f}% noise, "
        f"{var_2d:.1f}% variance shown"
    )

    # Save PCA visualization
    plot_clusters_2d(
        Z_2d,
        final_labels,
        title,
        f"{OUT}/tuned_clusters_2d.png"
    )


    # Internal cluster profiling
    describe_clusters(full_train, final_labels).to_csv(
        f"{OUT}/tuned_medians.csv"
    )

    # External cluster profiling
    profile_clusters(full_train, final_labels).to_csv(
        f"{OUT}/tuned_profile.csv"
    )

else:
    print("No trial satisfied the conditions.")