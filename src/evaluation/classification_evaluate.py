from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.features.classification_features import LEAKAGE_COLUMNS

TARGET = "IsCanceled"
TEST_PATH = Path("data/test_preprocessed.csv")
TEST_RESULTS_PATH = Path("outputs/classification_test_results.csv")
FIG_DIR = Path("outputs/figures")
MODELS = {
    Path("artifacts/classification_XGBoost_tuned.joblib"): 0.5,
}
def load_test():
    test_df = pd.read_csv(TEST_PATH)
    x_test = test_df.drop([TARGET] + LEAKAGE_COLUMNS, axis=1)
    y_test = test_df[TARGET]
    return x_test, y_test

def evaluate_on_test(model_path, threshold, x_test, y_test):
    pipe = joblib.load(model_path)

    y_proba = pipe.predict_proba(x_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    metrics = {
        "model": model_path.stem,
        "threshold": threshold,
        "test_accuracy": accuracy_score(y_test, y_pred),
        "test_precision": precision_score(y_test, y_pred),
        "test_recall": recall_score(y_test, y_pred),
        "test_f1": f1_score(y_test, y_pred),
        "test_roc_auc": roc_auc_score(y_test, y_proba),
        "test_pr_auc": average_precision_score(y_test, y_proba),
    }

    print(f"\n=== Test Evaluation: {model_path.stem} (threshold = {threshold}) ===")
    for k, v in metrics.items():
        if k not in ("model", "threshold"):
            print(f"{k:<16}: {v:.4f}")

    cm = confusion_matrix(y_test, y_pred)
    print("\n--- Confusion Matrix ---")
    print(cm)

    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_pred, digits=4))

    # Save the confusion matrix figure
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    disp = ConfusionMatrixDisplay(cm, display_labels=["Not canceled", "Canceled"])
    disp.plot(cmap="Blues", values_format="d")
    plt.title(f"{model_path.stem} (test, threshold={threshold})")
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"confusion_matrix_{model_path.stem}.png", dpi=150)
    plt.close()

    return metrics


def main():
    x_test, y_test = load_test()
    print(f"Test set: {x_test.shape[0]} rows, cancel rate = {y_test.mean():.3f}")

    rows = []
    for model_path, threshold in MODELS.items():
        if not model_path.exists():
            print(f"\n[skip] {model_path} not found")
            continue
        rows.append(evaluate_on_test(model_path, threshold, x_test, y_test))

    if not rows:
        print("No models evaluated.")
        return

    TEST_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(TEST_RESULTS_PATH, index=False)
    print(f"\nSaved: {TEST_RESULTS_PATH} and confusion matrices in {FIG_DIR}/")


if __name__ == "__main__":
    main()