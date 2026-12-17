# K-Means Clustering: City Hotel Bookings (CSE382)

This is the K-Means part of the CSE382 Intro to ML group project. It groups City Hotel bookings by booking behavior, then checks how cancellations spread across the groups. `IsCanceled` is **never** used to build the clusters. It is used only afterwards, for profiling.

## Project structure

```
data/
  train_preprocessed.csv
  test_preprocessed.csv
shared/            model-agnostic code reused by K-Means and DBSCAN
  features.py      selects features and splits into numeric / binary / categorical
  preprocessing.py scales numeric, leaves binary, one-hot encodes categorical
  evaluate.py      silhouette, Davies-Bouldin, smallest cluster %, cancel range
  profiling.py     cluster centers, cancel spread, profile with non-clustering features
kmeans/
  models.py        KMeansConfig + KMeansModel (optional PCA, then K-Means)
  main.py          grid search over every scaler x PCA x k
  k_sweep.py       k=2..10 grid, no PCA vs PCA 70%
  tune_optuna.py   Optuna search (150 trials)
  tune_optuna_v2.py constrained Optuna (sil/DB/cluster-size limits, 300 trials)
  compare_report.py baseline vs Optuna comparison
  kmeans_final.py  final reproducible run, plots, saved model
  REPORT_comparison.md baseline vs Optuna report
  results/         K-Means CSV outputs, plots, saved model
  legacy/          archived older scripts and outputs
dbscan/            folder ready for DBSCAN (reuses shared/)
```

## How to run

```
pip install pandas numpy scikit-learn optuna
python -m kmeans.main            # grid search (about 4 min)
python -m kmeans.tune_optuna     # Optuna, 150 trials (about 3 min)
python -m kmeans.k_sweep         # k=2..10 sweep, no PCA vs PCA 70%
python -m kmeans.tune_optuna_v2  # constrained Optuna, 300 trials
python -m kmeans.compare_report  # 4-way baseline vs Optuna comparison
python -m kmeans.kmeans_final    # final run, plots, joblib
```

Custom paths: `python -m kmeans.main --train path/train.csv --test path/test.csv --out kmeans/results/grid`

All preprocessing and K-Means fitting happen on **train only**. Test is transformed and predicted with the fitted objects, to check that the clusters are stable.

## Features

| type | features |
|---|---|
| numeric | LeadTime, StaysInWeekNights, StaysInWeekendNights, TotalGuests (Adults + Children + Babies), ADR, TotalOfSpecialRequests |
| binary | BookingChanged (BookingChanges > 0, 16% of rows) |
| categorical | MarketSegment (Complementary and Aviation merged into Other) |

That's 8 features, which become 13 columns after one-hot encoding.

**Excluded from clustering**
- **Leakage:** IsCanceled, ReservationStatus, ReservationStatusDate.
- **One-sided (96 to 99% one value):** IsRepeatedGuest, PreviousCancellations, DaysInWaitingList, RequiredCarParkingSpaces, DepositType, Babies.
- **ADR is kept.** It's the price set when booking, not a result of cancelling (corr with IsCanceled = 0.09).

## Preprocessing tested (numeric columns)

standard, robust, log1p, log1p + robust, quantile (normal output), minmax, clip (1st to 99th percentile) + yeo-johnson.

**The 0/1 balance option.** With MinMax or log1p, the numeric columns end up with a small spread (MinMax std is about 0.05 to 0.17). The 0/1 binary and one-hot columns then dominate the distances. With `balance=True`, the binary and one-hot blocks are multiplied by the average numeric std learned on train. For standard and yeo-johnson that weight is 1, so nothing changes.

## Evaluation

| metric | meaning |
|---|---|
| sil_train / sil_test | silhouette in the space K-Means used (higher is better) |
| db_train / db_test | Davies-Bouldin (lower is better) |
| sil_ref | silhouette of the same labels in one shared standard-scaled space |
| min_cluster_% | size of the smallest cluster |
| cancel_range_pp | cancel rate gap between clusters (info only, never used for selection) |

Silhouette is **not comparable across scalers**, because each scaler builds a different space. `sil_ref` scores every run in the same space, so it shows when a high score is fake. A run only counts if its sil_ref is at least 80% of the best one, and if every cluster holds at least 5% of the data.

## Grid search results (best k per setup, k ≥ 3, smallest cluster ≥ 5%)

| setup | k | sil tr | sil te | DB tr | sil_ref | min % |
|---|---|---|---|---|---|---|
| minmax raw pca90 | 6 | 0.742 | 0.742 | 0.62 | 0.060 | 5.0 |
| minmax raw | 6 | 0.622 | 0.623 | 0.85 | 0.060 | 5.0 |
| quantile raw pca90 | 6 | 0.541 | 0.536 | 0.95 | 0.098 | 8.8 |
| quantile bal pca90 | 8 | 0.528 | 0.525 | 0.89 | 0.088 | 5.3 |
| quantile raw | 7 | 0.495 | 0.494 | 0.95 | 0.093 | 5.9 |
| quantile bal | 6 | 0.419 | 0.418 | 1.19 | 0.098 | 8.8 |
| minmax bal pca90 | 7 | 0.317 | 0.318 | 1.08 | 0.101 | 5.1 |
| log1p bal pca90 | 3 | 0.301 | 0.306 | 1.17 | 0.036 | 17.3 |
| log1p raw pca90 | 3 | 0.266 | 0.270 | 1.30 | 0.037 | 17.2 |
| log1p bal | 3 | 0.262 | 0.267 | 1.30 | 0.036 | 17.3 |
| **minmax bal** | **5** | **0.259** | **0.260** | **1.30** | **0.138** | **12.6** |
| log1p raw | 3 | 0.231 | 0.234 | 1.45 | 0.037 | 17.1 |
| robust bal pca90 | 5 | 0.205 | 0.204 | 1.43 | 0.154 | 9.9 |
| clip + yeo-johnson pca90 | 7 | 0.191 | 0.192 | 1.49 | 0.101 | 9.9 |
| robust raw pca90 | 5 | 0.190 | 0.190 | 1.51 | 0.154 | 9.8 |
| standard pca90 | 6 | 0.183 | 0.176 | 1.51 | 0.156 | 6.6 |
| robust bal | 5 | 0.179 | 0.178 | 1.55 | 0.155 | 9.7 |
| robust raw | 5 | 0.167 | 0.166 | 1.62 | 0.154 | 9.8 |
| clip + yeo-johnson | 7 | 0.164 | 0.165 | 1.65 | 0.101 | 9.8 |
| standard | 3 | 0.162 | 0.162 | 1.94 | 0.162 | 24.7 |

The full table of 168 runs is written to `kmeans/results/grid/all_runs.csv` when running `python -m kmeans.main`.

**Findings**
- **MinMax raw:** it has the highest silhouette, but its clusters just copy MarketSegment (sil_ref 0.06).
- **Quantile:** the discrete columns have many ties, so their values get pushed to the tails. The clusters then split "0 vs ≥ 1" special requests and weekend nights.
- **log1p:** LeadTime dominates, so its clusters are just lead-time bands (sil_ref 0.04).
- **Best real result:** MinMax with balanced 0/1 columns, k = 5. Robust balanced + PCA 90%, k = 5 is a close runner-up with similar clusters.

## Optuna search

**Search space**
- scaler: the 7 options above
- balance: True / False
- PCA: on / off; when on, variance kept is 0.70 to 0.99
- k: 3 to 8
- init: k-means++ / random
- n_init: 5 to 20

**Objective and constraints**
- It maximizes sil_train.
- Constraints: sil_ref ≥ 0.13 and smallest cluster ≥ 5%.
- 150 TPE trials (seed 42), of which 80 passed the constraints.

**Best parameters**

| param | value |
|---|---|
| scaler | minmax |
| balance | True |
| PCA | 0.72 variance (3 dims) |
| k | 5 |
| init | k-means++ |
| n_init | 5 |

**Scores**

| sil train | sil test | DB train | DB test | sil_ref | min % |
|---|---|---|---|---|---|
| 0.399 | 0.395 | 0.951 | 0.953 | 0.138 | 12.7 |

These are the **same 5 clusters as the grid search's best run**: sil_ref is identical, and the cluster sizes and cancel rates match within about 1 point. The silhouette rises from 0.259 to 0.399 only because it's measured in the smaller 3-dimensional PCA space. Without the sil_ref constraint, Optuna's top trials were plain MinMax with silhouettes of 0.87 to 0.89, but those runs had sil_ref of 0.04 to 0.06, so their clusters weren't real.

See [kmeans/REPORT_comparison.md](kmeans/REPORT_comparison.md) for the constrained Optuna search (v2) and the baseline vs Optuna comparison.

## Final clusters (Optuna best run)

### What each cluster is made of (medians of the clustering features)

| cluster | name | lead days | week nights | weekend nights | guests | ADR | requests | changed % | top segment |
|---|---|---|---|---|---|---|---|---|---|
| 0 | special requests | 55 | 2 | 1 | 2 | 119 | 2 | 16.6 | Online TA 86% |
| 1 | short notice solo | 13 | 1 | 0 | 1 | 90 | 0 | 25.7 | Online TA 37% |
| 2 | families, pricey rooms | 66 | 2 | 1 | 3 | 157 | 0 | 18.5 | Online TA 78% |
| 3 | typical online booking | 38 | 2 | 1 | 2 | 100 | 0 | 11.8 | Online TA 68% |
| 4 | early planners | 199 | 2 | 1 | 2 | 96 | 0 | 17.3 | Online TA 60% |

### Cancel spread

Train:

| cluster | not canceled | canceled | total | cancel % |
|---|---|---|---|---|
| 0 | 5,240 | 1,311 | 6,551 | 20.0 |
| 1 | 5,425 | 1,449 | 6,874 | 21.1 |
| 2 | 3,159 | 2,187 | 5,346 | 40.9 |
| 3 | 12,326 | 5,196 | 17,522 | 29.7 |
| 4 | 3,328 | 2,600 | 5,928 | 43.9 |
| all | 29,478 | 12,743 | 42,221 | 30.2 |

Test:

| cluster | not canceled | canceled | total | cancel % |
|---|---|---|---|---|
| 0 | 1,359 | 330 | 1,689 | 19.5 |
| 1 | 1,369 | 372 | 1,741 | 21.4 |
| 2 | 773 | 538 | 1,311 | 41.0 |
| 3 | 3,080 | 1,271 | 4,351 | 29.2 |
| 4 | 796 | 676 | 1,472 | 45.9 |
| all | 7,377 | 3,187 | 10,564 | 30.2 |

### Profile with features not used for clustering (all values in %)

| cluster | share | cancel | lift | share of cancels | non-refund | transient | repeat guest | prev cancel | parking | waitlist | summer |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 15.5 | 20.0 | 0.66 | 10.3 | 0.0 | 87.2 | 2.1 | 1.9 | 5.0 | 0.1 | 32.6 |
| 1 | 16.3 | 21.1 | 0.70 | 11.4 | 1.6 | 71.8 | 12.4 | 4.8 | 3.7 | 2.0 | 21.1 |
| 2 | 12.7 | 40.9 | 1.36 | 17.2 | 0.1 | 93.5 | 0.3 | 0.3 | 4.2 | 0.2 | 46.8 |
| 3 | 41.5 | 29.7 | 0.98 | 40.8 | 0.7 | 87.1 | 1.0 | 1.2 | 3.2 | 0.7 | 26.2 |
| 4 | 14.0 | 43.9 | 1.45 | 20.4 | 7.0 | 73.6 | 0.3 | 4.3 | 2.1 | 4.7 | 52.7 |

| cluster | top channel | top meal | top country |
|---|---|---|---|
| 0 | TA/TO 89% | BB 78% | Other 20% |
| 1 | TA/TO 61% | BB 85% | PRT 43% |
| 2 | TA/TO 88% | BB 90% | Other 21% |
| 3 | TA/TO 86% | BB 71% | PRT 22% |
| 4 | TA/TO 93% | BB 75% | PRT 24% |

### Interpretation

- **Cluster 4, early planners (44% cancel, highest risk).** They book about 200 days ahead and more than half arrive in summer. This cluster has the most non-refund deposits and waitlisted bookings, and it holds 20% of all cancellations.
- **Cluster 2, families in pricey rooms (41% cancel).** 3 guests, an ADR around 157, almost all transient, mostly summer.
- **Cluster 3, typical online bookings (30% cancel).** The average booking. Because it's the biggest group (42%), it holds 41% of all cancellations.
- **Cluster 1, short-notice solo trips (21% cancel).** Booked about 2 weeks ahead. It has the most repeat guests (12%) and is the most Portuguese (43%).
- **Cluster 0, special requests (20% cancel, lowest risk).** Guests who ask for extras are committed to the stay.

Cancel rates range from 20% to 44%, even though IsCanceled was never used to build the clusters. Clusters 4 and 2 are 27% of bookings but 38% of cancellations. Every cluster's test rate is within about 2 points of its train rate, so the groups hold up on new data.

## Limitations

- A silhouette of about 0.2 to 0.4 means the clusters overlap. That's expected for booking data, which doesn't fall into sharp groups.
- Silhouette is computed on a 6,000-row sample (random_state = 42) to keep runs fast.
- The sil_ref threshold (80% of the best) is a judgment call.
