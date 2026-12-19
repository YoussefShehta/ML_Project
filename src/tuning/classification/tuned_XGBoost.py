from xgboost import XGBClassifier
from src.classification.classification_train import SEED
from src.tuning.classification.optuna_common import tune_and_evaluate
from src.classification.classification_train import SEED, y_train
N_TRIALS = 40

POS_WEIGHT = float((y_train == 0).sum() / (y_train == 1).sum())
def suggest(trial):
    return {
                # Number of boosting rounds (more trees = more capacity, risk of overfit).
                "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
                # Max tree depth (higher = more complex interactions, more overfit).
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                # Step size per tree (log scale samples small rates fairly).
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                # Row sampling ratio per tree (reduces variance/overfitting).
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                # Feature sampling ratio per tree (prevents relying on one column).
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                # Min leaf weight to allow a split (higher = more conservative).
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                # Min loss drop needed to split (higher = prunes weak branches).
                "gamma": trial.suggest_float("gamma", 0.0, 5.0),
                # L2 leaf regularization (log scale covers tiny to large penalties).
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
    }


def build(params):
    return XGBClassifier(random_state=SEED, scale_pos_weight=POS_WEIGHT, n_jobs=-1, **params)


if __name__ == "__main__":
    tune_and_evaluate("XGBoost", build, suggest, N_TRIALS)