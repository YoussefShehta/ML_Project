from xgboost import XGBClassifier
from src.classification.classification_train import SEED
from src.tuning.classification.optuna_common import tune_and_evaluate
from src.classification.classification_train import SEED, y_train
N_TRIALS = 40

POS_WEIGHT = float((y_train == 0).sum() / (y_train == 1).sum())
def suggest(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
    }


def build(params):
    return XGBClassifier(random_state=SEED, scale_pos_weight=POS_WEIGHT, eval_metric="logloss", n_jobs=-1, **params)


if __name__ == "__main__":
    tune_and_evaluate("XGBoost", build, suggest, N_TRIALS)