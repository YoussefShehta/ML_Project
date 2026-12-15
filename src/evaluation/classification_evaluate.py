from pathlib import Path
from src.classification.classification_train import load_data
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, average_precision_score, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)

RESULTS_PATH = "outputs/classification_test_results.csv"
FIG_DIR = Path("outputs/figures")
MODELS = {"classification_XGBoost_tuned": 0.5}   


def main():
    x_test, y_test = load_data("data/test_preprocessed.csv")
    print(f"Test set: {len(y_test)} rows, cancel rate = {y_test.mean():.3f}")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    for name, threshold in MODELS.items():
        model_path = Path(f"artifacts/{name}.joblib")
        if not model_path.exists():
            print(f"\n[skip] {model_path} not found")
            continue

        y_proba = joblib.load(model_path).predict_proba(x_test)[:, 1]
        y_pred = (y_proba >= threshold).astype(int)

        scores = {
            "test_accuracy": accuracy_score(y_test, y_pred),
            "test_precision": precision_score(y_test, y_pred),
            "test_recall": recall_score(y_test, y_pred),
            "test_f1": f1_score(y_test, y_pred),
            "test_roc_auc": roc_auc_score(y_test, y_proba),
            "test_pr_auc": average_precision_score(y_test, y_proba),
        }
        rows.append({"model": name, "threshold": threshold, **scores})

        print(f"\n=== Test Evaluation: {name} (threshold = {threshold}) ===")
        for metric, value in scores.items():
            print(f"{metric:<16}: {value:.4f}")

        cm = confusion_matrix(y_test, y_pred)
        print("\n--- Confusion Matrix ---")
        print(cm)
        print("\n--- Classification Report ---")
        print(classification_report(y_test, y_pred, digits=4))

        ConfusionMatrixDisplay(cm, display_labels=["Not canceled", "Canceled"]).plot(cmap="Blues", values_format="d")
        plt.title(f"{name} (test, threshold={threshold})")
        plt.tight_layout()
        plt.savefig(FIG_DIR / f"confusion_matrix_{name}.png", dpi=150)
        plt.close()

    if not rows:
        print("No models evaluated.")
        return

    pd.DataFrame(rows).to_csv(RESULTS_PATH, index=False)
    print(f"\nSaved: {RESULTS_PATH} and confusion matrices in {FIG_DIR}/")


if __name__ == "__main__":
    main()