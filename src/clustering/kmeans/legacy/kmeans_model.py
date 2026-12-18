# import json
# import time
# from pathlib import Path

# import joblib
# import matplotlib
# matplotlib.use("Agg")
# import matplotlib.pyplot as plt
# import numpy as np
# import pandas as pd
# from sklearn.cluster import KMeans
# from sklearn.compose import ColumnTransformer
# from sklearn.decomposition import PCA
# from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
# from sklearn.pipeline import Pipeline
# from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, OneHotEncoder

# SEED = 42
# SIL_SAMPLE = 10000

# LEAKY_COLUMNS = [
#     "IsCanceled",
#     "ReservationStatus",
#     "ReservationStatusDate",
#     "AssignedRoomType",
#     "BookingChanges",
# ]

# NUMERIC_FEATURES = [
#     "LeadTimeLog",
#     "TotalNightsLog",
#     "Adults",
#     "Kids",
#     "ADRLog",
#     "TotalOfSpecialRequests",
#     "RequiredCarParkingSpaces",
#     "IsRepeatedGuest",
# ]
# PROFILE_CATEGORICALS = ["MarketSegmentGrouped", "CustomerType"]

# MAIN_SEGMENTS = ["Online TA", "Offline TA/TO", "Groups", "Direct", "Corporate"]

# OUT_DIR = Path("outputs/clustering/kmeans")
# ARTIFACT_PATH = Path("artifacts/clustering/kmeans_pipeline.joblib")


# def load_h2(path="data/H2.csv"):
#     df = pd.read_csv(path)
#     for col in df.columns:
#         if not pd.api.types.is_numeric_dtype(df[col]):
#             df[col] = df[col].str.strip()
#     return df


# def build_features(df):
#     out = pd.DataFrame(index=df.index)
#     out["LeadTimeLog"] = np.log1p(df["LeadTime"].clip(lower=0))
#     nights = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
#     out["TotalNightsLog"] = np.log1p(nights.clip(lower=0))
#     out["Adults"] = df["Adults"]
#     out["Kids"] = df["Children"].fillna(0) + df["Babies"]
#     out["ADRLog"] = np.log1p(df["ADR"].clip(lower=0, upper=500))
#     out["TotalOfSpecialRequests"] = df["TotalOfSpecialRequests"]
#     out["RequiredCarParkingSpaces"] = df["RequiredCarParkingSpaces"]
#     out["IsRepeatedGuest"] = df["IsRepeatedGuest"]
#     seg = df["MarketSegment"].astype(str).str.strip()
#     out["MarketSegmentGrouped"] = seg.where(seg.isin(MAIN_SEGMENTS), "Other")
#     out["CustomerType"] = df["CustomerType"].astype(str).str.strip()
#     return out


# def make_preprocessor():
#     return Pipeline([
#         ("features", FunctionTransformer(build_features)),
#         ("scale", ColumnTransformer([
#             ("num", MinMaxScaler(), NUMERIC_FEATURES),
#         ])),
#     ])


# def make_pipeline(n_clusters=8, init="k-means++", n_init="auto", seed=SEED):
#     return Pipeline([
#         ("prep", make_preprocessor()),
#         ("kmeans", KMeans(n_clusters=n_clusters, init=init, n_init=n_init, random_state=seed)),
#     ])


# def score(X, labels, seed=SEED):
#     sil = silhouette_score(X, labels, sample_size=min(SIL_SAMPLE, len(X)), random_state=seed)
#     dbi = davies_bouldin_score(X, labels)
#     return float(sil), float(dbi)


# def run_baseline(df):
#     pipe = make_pipeline()
#     t0 = time.time()
#     labels = pipe.fit_predict(df)
#     secs = time.time() - t0
#     X = pipe.named_steps["prep"].transform(df)
#     sil, dbi = score(X, labels)
#     return {
#         "config": "baseline", "k": 8, "init": "k-means++", "n_init": "auto",
#         "silhouette": sil, "davies_bouldin": dbi,
#         "inertia": float(pipe.named_steps["kmeans"].inertia_), "train_seconds": secs,
#     }


# def run_search(X, k_values=range(2, 11), inits=("k-means++", "random"), n_inits=(1, 10, 25)):
#     rows = []
#     for k in k_values:
#         for init in inits:
#             for n_init in n_inits:
#                 km = KMeans(n_clusters=k, init=init, n_init=n_init, random_state=SEED)
#                 t0 = time.time()
#                 labels = km.fit_predict(X)
#                 secs = time.time() - t0
#                 sil, dbi = score(X, labels)
#                 rows.append({
#                     "k": k, "init": init, "n_init": n_init,
#                     "silhouette": sil, "davies_bouldin": dbi,
#                     "inertia": float(km.inertia_), "train_seconds": secs,
#                 })
#     res = pd.DataFrame(rows)
#     res["sil_rank"] = res["silhouette"].rank(ascending=False)
#     res["dbi_rank"] = res["davies_bouldin"].rank(ascending=True)
#     res["avg_rank"] = (res["sil_rank"] + res["dbi_rank"]) / 2
#     return res.sort_values(["avg_rank", "inertia"]).reset_index(drop=True)


# def stability(X, k, init, n_init, seeds=(0, 1, 2, 3, 4)):
#     runs = [KMeans(n_clusters=k, init=init, n_init=n_init, random_state=s).fit_predict(X) for s in seeds]
#     aris = [adjusted_rand_score(runs[i], runs[j]) for i in range(len(runs)) for j in range(i + 1, len(runs))]
#     return {"ari_mean": float(np.mean(aris)), "ari_std": float(np.std(aris))}


# def temporal_check(df, k, init, n_init):
#     old = df[df["ArrivalDateYear"] < 2017]
#     new = df[df["ArrivalDateYear"] == 2017]
#     pipe = make_pipeline(k, init, n_init)
#     pipe.fit(old)
#     X_old = pipe.named_steps["prep"].transform(old)
#     X_new = pipe.named_steps["prep"].transform(new)
#     lab_old = pipe.named_steps["kmeans"].predict(X_old)
#     lab_new = pipe.named_steps["kmeans"].predict(X_new)
#     sil_old, dbi_old = score(X_old, lab_old)
#     sil_new, dbi_new = score(X_new, lab_new)
#     share_old = pd.Series(lab_old).value_counts(normalize=True).sort_index()
#     share_new = pd.Series(lab_new).value_counts(normalize=True).reindex(share_old.index, fill_value=0)
#     return {
#         "fit_rows_2015_2016": int(len(old)), "unseen_rows_2017": int(len(new)),
#         "silhouette_fit": sil_old, "silhouette_unseen": sil_new,
#         "dbi_fit": dbi_old, "dbi_unseen": dbi_new,
#         "max_cluster_share_shift": float((share_old - share_new).abs().max()),
#     }


# def categorical_ablation(df, k=6):
#     feats = build_features(df)
#     num = MinMaxScaler().fit_transform(feats[NUMERIC_FEATURES])
#     cat = OneHotEncoder(sparse_output=False).fit_transform(feats[["MarketSegmentGrouped"]])
#     X = np.hstack([num, cat])
#     labels = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(X)
#     sil, dbi = score(X, labels)
#     table = pd.crosstab(pd.Series(labels, name="cluster"), feats["MarketSegmentGrouped"])
#     return table, {"k": k, "silhouette": sil, "davies_bouldin": dbi}


# def profile_clusters(df, labels):
#     feats = build_features(df)
#     prof = pd.DataFrame({
#         "size": pd.Series(labels).value_counts().sort_index(),
#         "LeadTime_mean": df.groupby(labels)["LeadTime"].mean(),
#         "Nights_mean": (df["StaysInWeekendNights"] + df["StaysInWeekNights"]).groupby(labels).mean(),
#         "Adults_mean": df.groupby(labels)["Adults"].mean(),
#         "Kids_mean": feats.groupby(labels)["Kids"].mean(),
#         "ADR_mean": df.groupby(labels)["ADR"].mean(),
#         "SpecialReq_mean": df.groupby(labels)["TotalOfSpecialRequests"].mean(),
#         "Parking_rate": (df["RequiredCarParkingSpaces"] > 0).groupby(labels).mean(),
#         "Repeated_rate": df.groupby(labels)["IsRepeatedGuest"].mean(),
#         "Top_MarketSegment": feats.groupby(labels)["MarketSegmentGrouped"].agg(lambda s: s.mode()[0]),
#         "Top_CustomerType": feats.groupby(labels)["CustomerType"].agg(lambda s: s.mode()[0]),
#     })
#     prof.index.name = "cluster"
#     return prof.round(2)


# def plot_k_curves(search, path):
#     best_per_k = search[(search["init"] == "k-means++") & (search["n_init"] == 10)].sort_values("k")
#     fig, ax = plt.subplots(1, 3, figsize=(15, 4))
#     ax[0].plot(best_per_k["k"], best_per_k["inertia"], marker="o")
#     ax[0].set_title("Elbow (inertia)")
#     ax[1].plot(best_per_k["k"], best_per_k["silhouette"], marker="o", color="green")
#     ax[1].set_title("Silhouette (higher = better)")
#     ax[2].plot(best_per_k["k"], best_per_k["davies_bouldin"], marker="o", color="red")
#     ax[2].set_title("Davies-Bouldin (lower = better)")
#     for a in ax:
#         a.set_xlabel("k")
#     fig.tight_layout()
#     fig.savefig(path, dpi=120)
#     plt.close(fig)


# def plot_pca(X, labels, path, title):
#     rng = np.random.default_rng(SEED)
#     idx = rng.choice(len(X), size=min(15000, len(X)), replace=False)
#     pca = PCA(n_components=2, random_state=SEED)
#     Z = pca.fit_transform(X)
#     fig, ax = plt.subplots(figsize=(7, 6))
#     sc = ax.scatter(Z[idx, 0], Z[idx, 1], c=labels[idx], s=4, cmap="tab10", alpha=0.6)
#     ax.legend(*sc.legend_elements(), title="cluster", loc="best", fontsize=8)
#     var = pca.explained_variance_ratio_.sum() * 100
#     ax.set_title(f"{title} (PCA 2D, {var:.1f}% variance)")
#     ax.set_xlabel("PC1")
#     ax.set_ylabel("PC2")
#     fig.tight_layout()
#     fig.savefig(path, dpi=120)
#     plt.close(fig)


# def run_all(data_path="data/H2.csv"):
#     OUT_DIR.mkdir(parents=True, exist_ok=True)
#     ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
#     df = load_h2(data_path)
#     print(f"loaded {len(df)} rows")

#     baseline = run_baseline(df)
#     print("baseline:", baseline)

#     prep = make_preprocessor()
#     X = prep.fit_transform(df)
#     search = run_search(X)
#     search.to_csv(OUT_DIR / "kmeans_search_results.csv", index=False)
#     plot_k_curves(search, OUT_DIR / "kmeans_k_selection.png")

#     best_k = int(search.iloc[0]["k"])
#     cands = search[search["k"] == best_k].copy()
#     stab_rows = [stability(X, best_k, r["init"], int(r["n_init"])) for _, r in cands.iterrows()]
#     cands["ari_mean"] = [r["ari_mean"] for r in stab_rows]
#     cands["ari_std"] = [r["ari_std"] for r in stab_rows]
#     cands = cands.sort_values(["ari_mean", "train_seconds"], ascending=[False, True])
#     cands.to_csv(OUT_DIR / "kmeans_tiebreak_stability.csv", index=False)
#     best = cands.iloc[0]
#     k, init, n_init = best_k, best["init"], int(best["n_init"])
#     print(f"best config: k={k} init={init} n_init={n_init}")

#     final = make_pipeline(k, init, n_init)
#     labels = final.fit_predict(df)
#     X_final = final.named_steps["prep"].transform(df)
#     sil, dbi = score(X_final, labels)
#     tuned = {
#         "config": "tuned", "k": k, "init": init, "n_init": n_init,
#         "silhouette": sil, "davies_bouldin": dbi,
#         "inertia": float(final.named_steps["kmeans"].inertia_),
#         "train_seconds": float(best["train_seconds"]),
#     }
#     pd.DataFrame([baseline, tuned]).to_csv(OUT_DIR / "kmeans_baseline_vs_tuned.csv", index=False)

#     base_labels = make_pipeline().fit_predict(df)
#     plot_pca(X_final, base_labels, OUT_DIR / "kmeans_pca_baseline.png", "K-Means baseline k=8")
#     plot_pca(X_final, labels, OUT_DIR / "kmeans_pca_tuned.png", f"K-Means tuned k={k}")

#     prof = profile_clusters(df, labels)
#     prof.to_csv(OUT_DIR / "kmeans_cluster_profiles.csv")

#     seg_table = pd.crosstab(pd.Series(labels, name="cluster"), build_features(df)["MarketSegmentGrouped"])
#     seg_table.to_csv(OUT_DIR / "kmeans_clusters_vs_market_segment.csv")

#     abl_table, abl_scores = categorical_ablation(df)
#     abl_table.to_csv(OUT_DIR / "ablation_with_onehot_clusters_vs_segment.csv")

#     stab = stability(X_final, k, init, n_init)
#     temp = temporal_check(df, k, init, n_init)
#     with open(OUT_DIR / "kmeans_validation.json", "w") as f:
#         json.dump({"seed_stability": stab, "temporal_check": temp, "onehot_ablation": abl_scores}, f, indent=2)

#     joblib.dump(final, ARTIFACT_PATH)
#     print(f"saved pipeline to {ARTIFACT_PATH}")
#     print(pd.DataFrame([baseline, tuned]).to_string(index=False))
#     print(prof.to_string())
#     print("stability:", stab)
#     print("temporal:", temp)
#     print("one-hot ablation:", abl_scores)
#     print(abl_table.to_string())
#     return final


# def load_pipeline(path=ARTIFACT_PATH):
#     return joblib.load(path)


# def assign_cluster(booking: dict, path=ARTIFACT_PATH):
#     pipe = load_pipeline(path)
#     return int(pipe.predict(pd.DataFrame([booking]))[0])


# if __name__ == "__main__":
#     run_all()