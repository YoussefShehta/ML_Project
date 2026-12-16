
# Imports 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.base import BaseEstimator, TransformerMixin, clone
import optuna
from optuna.samplers import GridSampler
from scipy.cluster.hierarchy import dendrogram, linkage as scipy_linkage
from sklearn.decomposition import PCA

# reading the training data
train_bookings = pd.read_csv("data/train_preprocessed.csv")

# keeping the needed columns 
columns_to_keep = [
    "LeadTime",             # Model
    "ArrivalDateMonth",     # Derivation ArrivalMonthSin and ArrivalMonthCos
    "StaysInWeekNights",    # Derivation TotalNights
    "StaysInWeekendNights", # Derivation TotalNights and WeekendNightRatio
    "Adults",               # Derivation= TotalGuests
    "Children",             # Derivation: TotalGuests and HasChildren
    "Babies",               # Derivation: TotalGuests and HasChildren
    "Meal",                 # Model
    "MarketSegment",        # Model
    "CustomerType",         # Model
    "IsRepeatedGuest",      # Model
    "ReservedRoomType",     # Model
    ]

clustering_train_data = train_bookings[columns_to_keep].copy()


# Feature Engineering
def engineer_features(data: pd.DataFrame):
    data = data.copy()
    data["TotalNights"] = data["StaysInWeekNights"] + data["StaysInWeekendNights"]
    data["WeekendNightRatio"] = (data["StaysInWeekendNights"] / data["TotalNights"]).fillna(0)  # 0/0 gives 0
    childrens = data["Children"] + data["Babies"]
    data["TotalGuests"] = data["Adults"] + childrens
    data["HasChildren"] = (childrens > 0).astype(int)

    # Put months on a circle so December and January are close
    month = pd.to_datetime(data["ArrivalDateMonth"].str.strip(), format="%B").dt.month      # January -> Timestamp -> 1
    angle = 2 * np.pi * (month - 1) / 12
    data["ArrivalMonthSin"] = np.sin(angle)
    data["ArrivalMonthCos"] = np.cos(angle)

    # Removing spaces
    for column in ["Meal", "MarketSegment", "CustomerType", "ReservedRoomType"]:
        data[column] = data[column].str.strip() 


    # drop the derivation cols and return
    return data.drop(columns=[
        "StaysInWeekNights",
        "StaysInWeekendNights",
        "Adults",
        "Children",
        "Babies",
        "ArrivalDateMonth",
    ])

feature_step = FunctionTransformer(engineer_features)
# converts a normal Python function into a Scikit-learn transformer.
# allow you to use your own functions inside a Scikit-learn Pipeline.


# Preprocessing and pipelining
log_and_scale = Pipeline([                  # ("name", transformer)
    ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
    ("scale", StandardScaler()),
])

categorical_columns = [
    "Meal",
    "MarketSegment",
    "CustomerType",
    "ReservedRoomType"
    ]

passthrough_columns = [
    "IsRepeatedGuest", "WeekendNightRatio", "HasChildren",
    "ArrivalMonthSin", "ArrivalMonthCos",
]

preprocessor = ColumnTransformer([          # ("name", transformer, columns)
    ("log_and_scale", log_and_scale, ["LeadTime", "TotalNights"]),
    ("scale", StandardScaler(), ["TotalGuests"]),
    ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_columns),
    ("keep", "passthrough", passthrough_columns),
    ], remainder="drop")     # ColumnTransformer drops any column that you haven't assigned to a transformer.                 
                            # passthrough keep these columns


baseline_pipeline = Pipeline([
    ("features", feature_step),
    ("preprocessing", preprocessor),
    ("cluster", AgglomerativeClustering(n_clusters=2, linkage="ward")),
])

# Running the baseline model 
X_sample = clustering_train_data.sample(n=5000, random_state=42)

baseline_labels = baseline_pipeline.fit_predict(X_sample) # This doesn't affect X_sample itself

X_processed = baseline_pipeline[:-1].transform(X_sample)
feature_names = baseline_pipeline.named_steps["preprocessing"].get_feature_names_out()
model_input = pd.DataFrame(X_processed, columns=feature_names, index=X_sample.index)

print("Model input shape:", model_input.shape)
#print(model_input.head(3).T.round(3))

print("*****************************************************************")
print("Baseline Results\n")
print("Bookings per cluster:")
print(pd.Series(baseline_labels).value_counts())
print("Silhouette score:", silhouette_score(X_processed, baseline_labels))
print("Davies-Bouldin index:",davies_bouldin_score(X_processed, baseline_labels))
print("*****************************************************************")

print("The Elbow method\n")
k_values = range(1, 11)
wcss_values = []

for k in k_values:
    model = AgglomerativeClustering(n_clusters=k)
    ward_labels = model.fit_predict(X_processed)

    wcss = 0.0
    for cluster_id in range(k):
        members = X_processed[ward_labels == cluster_id]
        center = members.mean(axis=0)
        wcss += np.sum((members - center) ** 2)

    wcss_values.append(wcss)

elbow_results = pd.DataFrame({"k": k_values, "WCSS": wcss_values})
elbow_results["Drop from previous k"] = -elbow_results["WCSS"].diff()
print(elbow_results.round(2).to_string(index=False))

plt.plot(k_values, wcss_values, marker="o")
plt.xticks(k_values)
plt.xlabel("Number of clusters (k)")
plt.ylabel("Within-cluster sum of squares (WCSS)")
plt.title("Elbow method for Ward agglomerative clustering")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
print("*****************************************************************")

print("Number of clusters according to Silhouette score and Davies Bouldin score\n")
results = []
for k in range(2, 10):
    model = AgglomerativeClustering(n_clusters=k)
    cluster_labels = model.fit_predict(X_processed)

    sizes = pd.Series(cluster_labels).value_counts().sort_index()
    results.append({
        "Clusters": k,
        "Silhouette": silhouette_score(X_processed, cluster_labels),
        "Davies-Bouldin": davies_bouldin_score(X_processed, cluster_labels),
        "Bookings per cluster": sizes.tolist(),
    })
print(pd.DataFrame(results).round(3).to_string(index=False))
print("*****************************************************************")

print("Searching the best linkage\n")
linkage_results = []

for k in [2, 3, 4, 5, 6]:
    for linkage in ["ward", "average", "complete", "single"]:
        if k == 2 and linkage == "ward":
            candidate_labels = baseline_labels
        else:
            model = AgglomerativeClustering(
                n_clusters=k,
                linkage=linkage,
                metric="euclidean",
            )
            candidate_labels = model.fit_predict(X_processed)

        sizes = pd.Series(candidate_labels).value_counts()
        linkage_results.append({
            "Clusters": k,
            "Linkage": linkage,
            "Silhouette": silhouette_score(X_processed, candidate_labels),
            "Davies-Bouldin": davies_bouldin_score(X_processed, candidate_labels),
            "Bookings per cluster": sizes.tolist(),
        })

linkage_table = pd.DataFrame(linkage_results)
print(linkage_table.round(3).to_string(index=False))

print("*****************************************************************")
print("Inspection of Single-Booking Clusters")
single_model = AgglomerativeClustering(
    n_clusters=6,
    linkage="single",
    metric="euclidean",
)
single_labels = single_model.fit_predict(X_processed)
labels = pd.Series(single_labels, index=X_sample.index)
print(X_sample.loc[~labels.duplicated(keep=False)].to_string())
print("*****************************************************************")

print("Hyperparameter tuning using Optuna")

search_space = {
    "n_clusters": [2, 3, 4, 5, 6],
    "linkage_metric": [
        "ward_euclidean",

        "average_euclidean",
        "average_manhattan",
        "average_cosine",

        "complete_euclidean",
        "complete_manhattan",
        "complete_cosine",
    ],
}


def objective(trial):      #

    # Select hyperparameters
    k = trial.suggest_categorical(
        "n_clusters", search_space["n_clusters"]
    )

    linkage_metric = trial.suggest_categorical(
        "linkage_metric", search_space["linkage_metric"]
    )

    linkage, metric = linkage_metric.split("_")

    # Build and train the model
    model = AgglomerativeClustering(
        n_clusters=k,
        linkage=linkage,
        metric=metric,
    )

    labels = model.fit_predict(X_processed)

    silhouette = silhouette_score(
        X_processed, labels, metric=metric
    )
    db_score = davies_bouldin_score(X_processed, labels)

    sizes = pd.Series(labels).value_counts()
    # Store additional results
    trial.set_user_attr("Linkage", linkage)
    trial.set_user_attr("Metric", metric)
    trial.set_user_attr("Davies-Bouldin", db_score)
    trial.set_user_attr("Smallest cluster", int(sizes.min()))
    trial.set_user_attr("Bookings per cluster", sizes.tolist())

    return silhouette


# Create the Optuna study
study = optuna.create_study(
    direction="maximize",   # Maximizing the silhouette score
    sampler=GridSampler(search_space, seed=42),
)

# Run the search
study.optimize(objective)

results = []
for trial in study.trials:
    results.append({
        "Clusters": trial.params["n_clusters"],
        "Linkage": trial.user_attrs["Linkage"],
        "Metric": trial.user_attrs["Metric"],
        "Silhouette": trial.value,
        "Davies-Bouldin": trial.user_attrs["Davies-Bouldin"],
        "Smallest cluster": trial.user_attrs["Smallest cluster"],
        "Bookings per cluster": trial.user_attrs["Bookings per cluster"],
    })


joint_results = pd.DataFrame(results)

joint_results = joint_results.sort_values(
    by="Silhouette", ascending=False
)

print(joint_results.round(3).to_string(index=False))
print("*****************************************************************")

print("Model stability investigation")

random_states = [42, 10, 20, 30, 50]
candidates = [
    ("ward", "euclidean", 2),
    ("average", "euclidean", 2),
    ("complete", "manhattan", 2),
    ("average", "cosine", 4),
]

stability_results = []
for seed in random_states:

    sample = clustering_train_data.sample(
        n=5000,
        random_state=seed
    )

    preprocessing_pipeline = clone(baseline_pipeline[:-1])
    X_stability = preprocessing_pipeline.fit_transform(sample)

    for linkage, metric, k in candidates:
        model = AgglomerativeClustering(
            n_clusters=k,
            linkage=linkage,
            metric=metric
        )

        labels = model.fit_predict(X_stability)
        sizes = pd.Series(labels).value_counts()

        stability_results.append({
            "Seed": seed,
            "Linkage": linkage,
            "Metric": metric,
            "Clusters": k,
            "Silhouette": silhouette_score(X_stability, labels),
            "Davies-Bouldin": davies_bouldin_score(X_stability, labels),
            "Smallest": sizes.min(),
            "Bookings per cluster": sizes.tolist()
        })

    print("Finished sample:", seed)


stability_table = pd.DataFrame(stability_results)
print("\nModel Stability Results\n")
print(stability_table.round(3).to_string(index=False))
print("*****************************************************************")


print("Final Agglomerative Clustering Model")

final_model = AgglomerativeClustering(
    n_clusters=2,
    linkage="complete",
    metric="manhattan"
)

final_labels = final_model.fit_predict(X_processed)

print("Bookings per cluster:")
print(pd.Series(final_labels).value_counts())

print("*****************************************************************")

print("Dendrogram")

linkage_matrix = scipy_linkage(
    X_processed,
    method="complete",
    metric="cityblock"
)
cutting_height = (linkage_matrix[-1, 2] + linkage_matrix[-2, 2]) / 2

plt.figure(figsize=(14, 7))

dendrogram(
    linkage_matrix,
    truncate_mode="lastp",
    p=30,
    show_leaf_counts=True,
    color_threshold=cutting_height,
    above_threshold_color="blue"
)

plt.axhline(
    y=cutting_height,
    color="red",
    linestyle="--",
    label="Cut for 2 clusters"
)

plt.title("Agglomerative Clustering Dendrogram")
plt.xlabel("clusters Bookings")
plt.ylabel("Distance")
plt.legend()
plt.tight_layout()
plt.show()

print("*****************************************************************")

print("PCA Visualization")

pca = PCA(n_components=2, svd_solver="full")

X_pca = pca.fit_transform(X_processed)

print("Original shape:", X_processed.shape)
print("PCA shape:", X_pca.shape)

explained_variance = pca.explained_variance_ratio_ * 100
print("PC1:", round(explained_variance[0], 2), "%")
print("PC2:", round(explained_variance[1], 2), "%")
print("Total explained variance:", round(explained_variance.sum(), 2), "%")

plt.figure(figsize=(12, 7))
colors = ["green", "orange"]
for cluster in range(2):

    mask = (final_labels == cluster)

    plt.scatter(
        X_pca[mask, 0],
        X_pca[mask, 1],
        color=colors[cluster],
        alpha=0.5,
        s=15,
        label=f"Cluster {cluster} ({mask.sum()} bookings)"
    )

plt.title(
    "PCA Visualization of Agglomerative Clustering\n"
    "Complete Linkage - Manhattan Distance"
)

plt.xlabel(f"PC1 ({explained_variance[0]:.2f}%)")
plt.ylabel(f"PC2 ({explained_variance[1]:.2f}%)")

plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()
plt.show()

print("*****************************************************************")

print("Cluster Internal Profiling")

profile_data = X_sample.copy()      # Not preprocessed
profile_data["Cluster"] = final_labels


# Feature Engineering for Profiling
profile_data["TotalNights"] = (
    profile_data["StaysInWeekNights"] +
    profile_data["StaysInWeekendNights"]
)

profile_data["TotalGuests"] = (
    profile_data["Adults"] +
    profile_data["Children"] +
    profile_data["Babies"]
)

profile_data["WeekendNightRatio"] = (
    profile_data["StaysInWeekendNights"] /
    profile_data["TotalNights"]
).fillna(0)

profile_data["HasChildren"] = (
    (profile_data["Children"] + profile_data["Babies"]) > 0
).astype(int)


# Numerical Characteristics
numeric_profile = profile_data.groupby("Cluster").agg(
    Bookings=("Cluster", "size"),
    MedianLeadTime=("LeadTime", "median"),
    MedianTotalNights=("TotalNights", "median"),
    MedianTotalGuests=("TotalGuests", "median"),
    WeekendNightRatio=("WeekendNightRatio", "mean"),
    RepeatGuestRate=("IsRepeatedGuest", "mean"),
    ChildrenRate=("HasChildren", "mean")
)


percentage_columns = [
    "WeekendNightRatio",
    "RepeatGuestRate",
    "ChildrenRate"
]

numeric_profile[percentage_columns] *= 100

print("\nNumerical Characteristics:")
print(numeric_profile.round(2))

categorical_columns = [
    "MarketSegment",
    "CustomerType",
    "Meal",
    "ReservedRoomType",
    "ArrivalDateMonth"
]

for column in categorical_columns:

    print(f"\n{column} Distribution (%)")

    distribution = pd.crosstab(
        profile_data["Cluster"],
        profile_data[column],
        normalize="index"
    ) * 100

    print(distribution.round(1))


print("*****************************************************************")
print("External Profiling")

# the rows in the sample with all columns
external_data = train_bookings.loc[X_sample.index].copy()
external_data["Cluster"] = final_labels


# Numerical Characteristics
external_profile = external_data.groupby("Cluster").agg(
    AverageADR=("ADR", "mean"),
    MedianADR=("ADR", "median"),
    CancellationRate=("IsCanceled", "mean"),
    AverageSpecialRequests=("TotalOfSpecialRequests", "mean"),
    AverageParkingSpaces=("RequiredCarParkingSpaces", "mean"),
    AverageBookingChanges=("BookingChanges", "mean"),
    AveragePreviousCancellations=("PreviousCancellations", "mean"),
    AveragePreviousBookings=("PreviousBookingsNotCanceled", "mean")
)

external_profile["CancellationRate"] *= 100

print("\nExternal Numerical Characteristics:")
print(external_profile.round(2).T)

print("*****************************************************************")