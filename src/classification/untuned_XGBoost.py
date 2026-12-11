from xgboost import XGBClassifier
from src.classification.classification_train import SEED, evaluate_model

model = XGBClassifier(random_state=SEED, eval_metric="logloss", n_jobs=-1)

if __name__ == "__main__":
    evaluate_model("XGBoost", model)