# Baseline vs Optuna Comparison (K-Means, City Hotel)

This report extends [README.md](../README.md). Scripts: `kmeans/k_sweep.py`, `kmeans/tune_optuna_v2.py`, and `kmeans/compare_report.py`, with outputs in `kmeans/results/ksweep/`, `kmeans/results/optuna_v2/`, and `kmeans/results/report/`.

## Constrained Optuna search (v2)

**Search space**
- scaler: the 7 options above
- balance: True / False
- PCA: always on, variance kept is 0.70 to 0.99
- k: 4 to 8
- init: k-means++ / random
- n_init: 5 to 20

**Objective and constraints**
- Objective: maximize sil_train.
- Constraints: sil_train ≥ 0.30, db_train ≤ 1.20, sil_ref ≥ 0.13, and every cluster between 4% and 40% of the data.
- 300 TPE trials (seed 42, 60 random startup trials). An earlier 150-trial run with Optuna's default 10 startup trials found 0 feasible trials because TPE locked onto `quantile` early (118 of 150 trials, sil_ref 0.104) and never sampled `minmax` with `balance=True`.

**Results**
- **128 of 300 trials were feasible, and all 128 had k = 4** (feasible by k: k=4: 128/222; k=5: 0/43; k=6: 0/13; k=7: 0/14; k=8: 0/8).
- **Why k = 5 fails under the 40% cap:** `minmax` balanced k = 5 passes silhouette (0.399), DB (0.951), and sil_ref (0.138), but its largest cluster holds 41.5% of rows (1.5 points over the 40% limit). `quantile` k = 5 fails sil_ref (0.104), and `robust` / `standard` k = 5 fail silhouette (0.253 / 0.182) and DB (1.23 / 1.55).
- **Why k = 6 to 8 fail:** sil_ref drops to about 0.10, below the 0.13 minimum.
- **If the largest-cluster cap is relaxed to 42%:** 6 of the k = 5 trials pass; the best is **trial 207** (`minmax`, `balance=True`, `pca_var=0.7697` → 3 dims, `k-means++`, `n_init=11`), with sil_train 0.399, DB 0.951, sil_ref 0.138, and clusters from 12.7% to 41.5%.

## Baseline vs Optuna comparison

Four runs are compared from `compare_report.py` (all using `minmax`, `balance=True`, `init='k-means++'`):
1. **Baseline k=5 (no PCA):** manual grid baseline (`pca=none`, 13 dims, `n_init=10`).
2. **Baseline k=5 + PCA 0.70:** best manual k=5 baseline with PCA (`pca_var=0.70`, 3 dims, `n_init=10`).
3. **Optuna best k=5 (cap 42%):** trial 207 from `tune_optuna_v2.py` (`pca_var=0.7697`, 3 dims, `n_init=11`).
4. **Optuna best overall (k=4):** trial 177 from `tune_optuna_v2.py` (`pca_var=0.7756`, 3 dims, `n_init=13`).

| run | PCA dims | k | sil train | sil test | DB train | DB test | sil_ref | min % | max % | cancel range tr (pp) | passes v2 (40%) | passes v2 (42%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline k=5 (no PCA) | 13 | 5 | 0.259 | 0.260 | 1.295 | 1.289 | 0.138 | 12.6 | 41.6 | 24.3 | False | False |
| Baseline k=5 + PCA 0.70 | 3 | 5 | 0.399 | 0.395 | 0.951 | 0.953 | 0.138 | 12.7 | 41.5 | 23.8 | False | True |
| Optuna best k=5 (cap 42%) | 3 | 5 | 0.399 | 0.395 | 0.951 | 0.953 | 0.138 | 12.7 | 41.5 | 23.8 | False | True |
| Optuna best overall (k=4) | 3 | 4 | 0.363 | 0.353 | 1.019 | 1.026 | 0.138 | 14.1 | 34.6 | 23.7 | True | True |

### Per-cluster cancel breakdown (Baseline no-PCA k=5 and Optuna k=4)

The two PCA k=5 runs match the clusters in [README.md](../README.md) → Final clusters (Optuna best run).

**Baseline k=5 (no PCA):**

| cluster | train share % | train cancel % | test share % | test cancel % | profile (medians) |
|---|---|---|---|---|---|
| 0 | 16.4 | 21.1 | 16.6 | 21.3 | short notice solo (lead 14d, 1 guest, ADR 90.0, 0 req, Online TA 37%) |
| 1 | 41.6 | 29.6 | 41.3 | 29.2 | typical online (lead 38d, 2 guests, ADR 100.0, 0 req, Online TA 68%) |
| 2 | 15.5 | 20.0 | 16.0 | 19.5 | special requests (lead 55d, 2 guests, ADR 119.0, 2 req, Online TA 86%) |
| 3 | 13.9 | 44.3 | 13.7 | 46.2 | early planners (lead 200d, 2 guests, ADR 96.3, 0 req, Online TA 60%) |
| 4 | 12.6 | 40.9 | 12.4 | 41.0 | families, pricey rooms (lead 66d, 3 guests, ADR 156.6, 0 req, Online TA 78%) |

**Optuna best overall (k=4):**

| cluster | train share % | train cancel % | test share % | test cancel % | profile (medians) |
|---|---|---|---|---|---|
| 0 | 34.6 | 31.7 | 34.2 | 31.3 | shorter-lead mixed (lead 30d, 2 guests, ADR 95.0, 0 req, Online TA 46%) |
| 1 | 14.1 | 44.3 | 14.0 | 47.0 | early planners (lead 205d, 2 guests, ADR 96.3, 0 req, Online TA 60%) |
| 2 | 16.9 | 34.9 | 16.7 | 35.0 | families, pricey rooms (lead 66d, 3 guests, ADR 152.1, 1 req, Online TA 80%) |
| 3 | 34.4 | 20.6 | 35.2 | 20.1 | online with requests (lead 36d, 2 guests, ADR 105.3, 1 req, Online TA 81%) |

**Findings**
- **Baseline no PCA vs baseline PCA:** they find essentially the same clusters (adjusted Rand index = 0.9907), and `sil_ref` is unchanged (0.138). Silhouette rises from 0.259 to 0.399 and DB drops from 1.295 to 0.951 only because the scores are measured in a smaller space: PCA at `≥ 0.70` keeps 3 components holding 80.7% of variance, and in the 10 dropped components only 2% of total variance separates clusters (silhouette there = −0.025). Dropping within-cluster noise shrinks within-cluster distance more than between-cluster distance, which inflates silhouette and lowers DB without changing the clusters. Because silhouette is not comparable across dimensionalities, `sil_ref` is needed for fair comparison.
- **Optuna best k=5 vs PCA baseline:** identical clusters (ARI = 1.0000) and identical scores (`sil_train = 0.399`, `db_train = 0.951`). Optuna confirmed the manual baseline rather than improving on it by tuning `pca_var`, `init`, or `n_init`.
- **Optuna best overall (k=4):** enforced by the 40% cap, k = 4 trades own-space silhouette (0.363 vs 0.399) and DB (1.019 vs 0.951) for more balanced cluster sizes (largest 34.6% vs 41.5%), keeping the same `sil_ref` (0.138) and a similar cancel spread (23.7 vs 23.8 pp train; 26.9 vs 26.4 pp test). In k = 4, early planners stay intact (14.1%, 44.3% cancel) and families/pricey stay distinct (16.9%, 34.9% cancel), while the remaining bookings reorganize into two balanced ~34.5% groups (0 requests / 46% Online TA at 31.7% cancel vs 1 request / 81% Online TA at 20.6% cancel) instead of isolating the 41.5% typical-online cluster.
- **Recommendation:** report the k = 5 `minmax` balanced PCA run if the largest-cluster limit can be 42%; otherwise use the k = 4 Optuna run to stay strictly under 40%.
