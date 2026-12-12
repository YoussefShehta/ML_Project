from sklearn.ensemble import RandomForestClassifier
from src.classification.classification_train import SEED
from src.tuning.classification.optuna_common import tune_and_evaluate

N_TRIALS = 25


def suggest(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
        "max_depth": trial.suggest_int("max_depth", 5, 30),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5]),
    }


def build(params):
    return RandomForestClassifier(random_state=SEED, n_jobs=-1, class_weight="balanced", **params)


if __name__ == "__main__":
    tune_and_evaluate("RandomForest", build, suggest, N_TRIALS)