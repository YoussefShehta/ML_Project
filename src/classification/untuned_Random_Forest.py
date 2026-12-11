from sklearn.ensemble import RandomForestClassifier
from src.classification.classification_train import SEED, evaluate_model

model = RandomForestClassifier(random_state=SEED, n_jobs=-1)

if __name__ == "__main__":
    evaluate_model("RandomForest", model)