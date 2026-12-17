# K-Means vs DBSCAN Comparison (PCA vs No PCA)

This report compares K-Means (`k=5`) and baseline DBSCAN (`eps=0.14`, `min_samples=26`) with and without PCA, using the same preprocessing and evaluation pipeline.

## Shared Setup

- **Data:** `data/train_preprocessed.csv` (42,221 rows)
- **Preprocessing:** `preprocess("minmax", X_train, X_test, balance=True)` (13 columns after one-hot encoding `MarketSegment`)
- **PCA setting:** `PCA(n_components=0.70, random_state=42)` — selects 3 components holding **80.7%** of total variance
- **Evaluation:** `silhouette` and `davies_bouldin` are computed on a 6,000-row sample (`random_state=42`) in the space each model clustered in. For DBSCAN, noise points (`label == -1`) are excluded from silhouette and Davies-Bouldin.
- **`sil_shared`:** silhouette of the same cluster labels scored in one shared standard-scaled 13D space (`preprocess("standard", X_train, X_test)` without PCA), so models in 13D and 3D can be compared fairly.
- **Note:** K-Means `k=5` is already its tuned/best baseline configuration, whereas DBSCAN here is the untuned baseline (`eps=0.14`, `min_samples=26`).

---

## Master Overview

| model | dims | clusters | noise % | smallest cluster % | biggest cluster % | silhouette | Davies-Bouldin | sil_shared |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **K-Means (no PCA)** | 13 | 5 | 0.00% | 12.6% | 41.6% | 0.259 | 1.295 | 0.138 |
| **K-Means (PCA 0.70)** | 3 | 5 | 0.00% | 12.7% | 41.5% | 0.399 | 0.951 | 0.138 |
| **DBSCAN (no PCA)** | 13 | 52 | 3.44% | 0.06% | 19.24% | 0.1878 | 1.4575 | 0.0649 |
| **DBSCAN (PCA 0.70)** | 3 | 6 | 0.24% | 0.06% | 49.37% | 0.2542 | 1.6115 | 0.0666 |

*(Sources: [kmeans/results/final/baseline_vs_tuned.csv](kmeans/results/final/baseline_vs_tuned.csv), [kmeans/results/report/comparison.csv](kmeans/results/report/comparison.csv), [dbscan/results/baseline_summary.csv](dbscan/results/baseline_summary.csv))*

---

## 1. K-Means: PCA (0.70) vs Without PCA

| run | dims | sil train | sil test | DB train | DB test | sil_shared | cluster sizes |
|---|---:|---:|---:|---:|---:|---:|---|
| Baseline (`k=5`, no PCA) | 13 | 0.259 | 0.260 | 1.295 | 1.289 | 0.138 | 12.6% – 41.6% |
| Baseline + PCA 0.70 (`k=5`) | 3 | 0.399 | 0.395 | 0.951 | 0.953 | 0.138 | 12.7% – 41.5% |

- **Almost identical clusters (`ARI = 0.9907`):** PCA does not discover different bookings groups; `sil_shared` is unchanged at `0.138`, and cluster shares shift by at most 0.1 percentage points.
- **Why silhouette and DB jump:** PCA at `0.70` keeps 3 components (80.7% of variance) and drops 10 components (19.3% of variance). In those 10 dropped dimensions, only **2%** of variance separates clusters (`silhouette = -0.025`), so removing them shrinks within-cluster noise while leaving cluster separation intact. Because silhouette and DB depend on the dimensionality of the space, `sil_shared` confirms the real cluster quality is unchanged.

---

## 2. DBSCAN: PCA (0.70) vs Without PCA

| run | dims | clusters | noise % | smallest % | biggest % | silhouette | Davies-Bouldin | sil_shared |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DBSCAN (no PCA) | 13 | 52 | 3.44% | 0.06% | 19.24% | 0.1878 | 1.4575 | 0.0649 |
| DBSCAN (PCA 0.70) | 3 | 6 | 0.24% | 0.06% | 49.37% | 0.2542 | 1.6115 | 0.0666 |

- **PCA radically changes DBSCAN's clustering:** In 13D without PCA, binary and one-hot columns break the data into **52 fragmented pockets** (with 3.44% noise) at `eps = 0.14`. Compressing to 3 continuous PCA dimensions merges those pockets down to **6 clusters** and drops noise to 0.24%.
- **Why the 6 PCA clusters are still weak:** Looking at [dbscan/results/medians_pca_70.csv](dbscan/results/medians_pca_70.csv) and [dbscan/results/profile_pca_70.csv](dbscan/results/profile_pca_70.csv), DBSCAN in 3D mainly slices the discrete `TotalOfSpecialRequests` counts (`0`, `1`, `2`, `3`, `4` requests) into one massive cluster (**49.37%** of data, `0` requests), two medium clusters (**33.78%** with `1` request, **13.67%** with `2` requests), and three tiny tails (**2.67%**, **0.20%**, **0.06%**).
- **Mixed metrics:** Own-space silhouette rises from `0.1878` to `0.2542` (again because of fewer dimensions), **Davies-Bouldin actually gets worse** (`1.4575 → 1.6115`), and `sil_shared` barely moves (`0.0649 → 0.0666`).

---

## 3. DBSCAN (No PCA) vs K-Means (No PCA)

Comparing both models directly in the **same 13D space** (`minmax`, balanced):

| model | clusters | noise % | smallest % | biggest % | silhouette | Davies-Bouldin | sil_shared |
|---|---:|---:|---:|---:|---:|---:|---:|
| **K-Means (no PCA)** | 5 | 0.00% | 12.6% | 41.6% | **0.259** | **1.295** | **0.138** |
| **DBSCAN (no PCA)** | 52 | 3.44% | 0.06% | 19.24% | 0.1878 | 1.4575 | 0.0649 |

- **K-Means wins on every metric:** higher silhouette (`0.259` vs `0.188`), lower Davies-Bouldin (`1.295` vs `1.458`), and more than double the `sil_shared` (`0.138` vs `0.065`).
- **Usability:** K-Means produces 5 clear, balanced segments (12.6%–41.6% each). DBSCAN fragments the 13D space into 52 tiny clusters (down to 26 rows / 0.06% each) because discrete `BookingChanged` and one-hot `MarketSegment` columns create dense isolated sub-grids at fixed `eps = 0.14`.

---

## 4. DBSCAN (PCA 0.70) vs K-Means (PCA 0.70)

**Is comparing PCA vs PCA useful?** **Yes — it is directly valid and useful.** Both models cluster in the **exact same 3D PCA space** (`minmax`, balanced, 3 principal components), so own-space silhouette and Davies-Bouldin are directly apples-to-apples here (unlike comparing 13D against 3D), and PCA solves DBSCAN's 52-cluster fragmentation problem.

| model | dims | clusters | noise % | smallest % | biggest % | silhouette | Davies-Bouldin | sil_shared |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **K-Means (PCA 0.70)** | 3 | 5 | 0.00% | 12.7% | 41.5% | **0.399** | **0.951** | **0.138** |
| **DBSCAN (PCA 0.70)** | 3 | 6 | 0.24% | 0.06% | 49.37% | 0.2542 | 1.6115 | 0.0666 |

- **Even in 3D PCA space, K-Means wins decisively:** higher silhouette (`0.399` vs `0.254`), much lower Davies-Bouldin (`0.951` vs `1.612`), and double the `sil_shared` (`0.138` vs `0.067`).
- **Cluster balance & structure:** K-Means separates bookings cleanly across lead time, guest count, ADR, and special requests (12.7%–41.5% per cluster), while DBSCAN collapses nearly half of all bookings (49.37%) into one cluster and leaves tail clusters of 0.06%–2.67%.

---

## Overall Takeaway

- **K-Means outperforms baseline DBSCAN both without PCA and with PCA.** Hotel booking behavior forms overlapping, continuous regions rather than dense islands separated by empty gaps, which suits centroid-based K-Means much better than density-based DBSCAN.
- **Next step for a fair final comparison:** DBSCAN here used only fixed baseline parameters (`eps = 0.14`, `min_samples = 26`). Tuning `eps` and `min_samples` (and testing other scalers on the 3D PCA space) is needed to see whether DBSCAN can avoid the 49.4% mega-cluster before making a final conclusion.
