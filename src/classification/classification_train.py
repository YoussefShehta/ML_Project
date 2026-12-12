from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
from src.classification.classification_pipeline import build_cancellation_pipeline
from src.features.classification_features import LEAKAGE_COLUMNS, TARGET

SEED = 42
CV = StratifiedKFold(n_splits=8, shuffle=True, random_state=SEED)
SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc"]
RESULTS_PATH = Path("outputs/classification_untuned.csv")

def load_data(path):
    df = pd.read_csv(path)
    x = df.drop([TARGET] + LEAKAGE_COLUMNS, axis=1)
    y = df[TARGET]
    return x, y

x_train, y_train = load_data("data/train_preprocessed.csv")


def evaluate_model(name, model, results_path=RESULTS_PATH):
    pipe = build_cancellation_pipeline(model)
    cv_results = cross_validate(
        pipe,
        x_train,
        y_train,
        cv=CV,
        scoring=SCORING,
        return_train_score=True,
        n_jobs=-1,
    )

    row = {"model": name}
    print(f"\n=== {name} ===")
    for m in SCORING:
        tr = cv_results[f"train_{m}"].mean()
        va = cv_results[f"test_{m}"].mean()
        sd = cv_results[f"test_{m}"].std()
        print(f"{m:10s} train={tr:.4f}  cv={va:.4f} (+/- {sd:.4f})")
        row[f"train_{m}"] = tr
        row[f"cv_{m}"] = va
    row["fit_time_s"] = cv_results["fit_time"].mean()
    print(f"fit time (s): {row['fit_time_s']:.4f}")

    save_result(row, results_path)
    return row


def save_result(row, results_path=RESULTS_PATH):
    results = pd.DataFrame([row])
    old = pd.DataFrame()
    if results_path.exists() and results_path.read_text().strip():
        old = pd.read_csv(results_path)
    if not old.empty:
        results = pd.concat([old[old["model"] != row["model"]], results])
    results = results.sort_values("cv_roc_auc", ascending=False)

    results_path.parent.mkdir(exist_ok=True)
    results.to_csv(results_path, index=False)
    print("\n--- Comparison so far (CV ROC-AUC) ---")
    print(results[["model", "cv_roc_auc", "cv_f1"]].to_string(index=False))