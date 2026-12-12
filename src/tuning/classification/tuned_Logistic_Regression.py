from sklearn.linear_model import LogisticRegression
from src.classification.classification_train import SEED
from src.tuning.classification.optuna_common import tune_and_evaluate

N_TRIALS = 30


def suggest(trial):
    return {
        "C": trial.suggest_float("C", 1e-3, 1e2, log=True),
        "penalty": trial.suggest_categorical("penalty", ["l1", "l2"]),
    }


def build(params):
    return LogisticRegression(solver="liblinear", max_iter=1000, class_weight="balanced", random_state=SEED, **params)


if __name__ == "__main__":
    tune_and_evaluate("LogisticRegression", build, suggest, N_TRIALS)