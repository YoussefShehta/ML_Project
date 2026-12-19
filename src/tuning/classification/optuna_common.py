import json
from pathlib import Path

import joblib
import optuna
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.classification.classification_pipeline import build_cancellation_pipeline
from src.classification.classification_train import SEED, evaluate_model, x_train, y_train

TUNED_RESULTS_PATH = Path("outputs/classification_tuned.csv")
BEST_PARAMS_PATH = Path("outputs/classification_best_params.json")
ARTIFACTS_DIR = Path("artifacts")
TRIALS_DIR = Path("outputs/optuna_trials")
TUNING_CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def tune_and_evaluate(name, build_model, suggest_params, n_trials):
    def objective(trial):
        model = build_model(suggest_params(trial))
        pipe = build_cancellation_pipeline(model)
        return cross_val_score(
            pipe, x_train, y_train, cv=TUNING_CV, scoring="roc_auc", n_jobs=-1
        ).mean()

    optuna.logging.set_verbosity(optuna.logging.CRITICAL)
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED)
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best_params = study.best_params
    print(f"\n##### {name}: best params (tuning CV ROC-AUC = {study.best_value:.4f})")
    for k, v in best_params.items():
        print(f"  {k}: {v}")

   
    model = build_model(best_params)
    evaluate_model(name, model, results_path=TUNED_RESULTS_PATH)

   
    BEST_PARAMS_PATH.parent.mkdir(exist_ok=True)
    all_params = {}
    if BEST_PARAMS_PATH.exists() and BEST_PARAMS_PATH.stat().st_size > 0:
        all_params = json.loads(BEST_PARAMS_PATH.read_text())
    all_params[name] = {"tuning_cv_roc_auc": study.best_value, "params": best_params}
    BEST_PARAMS_PATH.write_text(json.dumps(all_params, indent=2))

   
    TRIALS_DIR.mkdir(parents=True, exist_ok=True)
    study.trials_dataframe().to_csv(TRIALS_DIR / f"{name}_trials.csv", index=False)

    final_pipe = build_cancellation_pipeline(model).fit(x_train, y_train)
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    joblib.dump(final_pipe, ARTIFACTS_DIR / f"classification_{name}_tuned.joblib")
    return best_params