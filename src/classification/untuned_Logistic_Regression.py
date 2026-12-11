from sklearn.linear_model import LogisticRegression
from src.classification.classification_train import SEED, evaluate_model

model = LogisticRegression(max_iter=1000, random_state=SEED)
if __name__ == "__main__":
    evaluate_model("LogisticRegression", model)