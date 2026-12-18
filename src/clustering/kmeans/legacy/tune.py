
# import time

# import pandas as pd
# from sklearn.cluster import KMeans

# from evaluate import SEED, score, stability


# # Grid search: every k from 2 to 10, both inits, 3 restart counts = 54 configs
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


# # Best k by avg rank, then break ties between init/n_init by stability
# def pick_best(search, X):
#     best_k = int(search.iloc[0]["k"])
#     cands = search[search["k"] == best_k].copy()
#     stab_rows = [stability(X, best_k, r["init"], int(r["n_init"])) for _, r in cands.iterrows()]
#     cands["ari_mean"] = [r["ari_mean"] for r in stab_rows]
#     cands["ari_std"] = [r["ari_std"] for r in stab_rows]
#     cands = cands.sort_values(["ari_mean", "train_seconds"], ascending=[False, True])
#     best = cands.iloc[0]
#     return best_k, best["init"], int(best["n_init"]), cands
