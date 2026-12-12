from pathlib import Path
import joblib
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.classification.classification_pipeline import build_cancellation_pipeline
from src.classification.classification_train import SEED, evaluate_model, x_train, y_train

RESULTS_PATH = Path("outputs/classification_lda_results.csv")
ARTIFACTS_DIR = Path("artifacts")

POS_WEIGHT = float((y_train == 0).sum() / (y_train == 1).sum())

BEST_XGB_PARAMS = {
    "n_estimators": 400,
    "max_depth": 8,
    "learning_rate": 0.03887383370752332,
    "subsample": 0.7743675360587353,
    "colsample_bytree": 0.8158978394931129,
    "min_child_weight": 1,
    "gamma": 1.8815194316268438,
    "reg_lambda": 0.04442588454801048,
}


def build_xgb():
    return XGBClassifier(
        random_state=SEED,
        scale_pos_weight=POS_WEIGHT,
        eval_metric="logloss",
        n_jobs=-1,
        **BEST_XGB_PARAMS,
    )


def build_lda_xgb():
    return Pipeline([
        ("lda", LinearDiscriminantAnalysis()),
        ("xgb", build_xgb()),
    ])


if __name__ == "__main__":
    xgb_only = build_xgb()
    evaluate_model("XGBoost_Balanced_Best", xgb_only, results_path=RESULTS_PATH)
    xgb_with_lda = build_lda_xgb()
    evaluate_model("XGBoost_Balanced_LDA", xgb_with_lda, results_path=RESULTS_PATH)
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    final_pipe = build_cancellation_pipeline(build_lda_xgb()).fit(x_train, y_train)
    joblib.dump(final_pipe, ARTIFACTS_DIR / "classification_XGBoost_LDA.joblib")