import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from xgboost import XGBClassifier

from src.classification.classification_pipeline import build_cancellation_pipeline
from src.features.classification_features import LEAKAGE_COLUMNS

target_feature = "IsCanceled"
train_df = pd.read_csv(r"data/train_preprocessed.csv")
test_df = pd.read_csv(r"data/test_preprocessed.csv")
print(train_df.head())

x_train = train_df.drop([target_feature] + LEAKAGE_COLUMNS, axis=1)
y_train = train_df[target_feature]
x_test = test_df.drop([target_feature] + LEAKAGE_COLUMNS, axis=1)
y_test = test_df[target_feature]

seed = 42
cv = StratifiedKFold(n_splits=8, shuffle=True, random_state=seed)
scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]

models = {
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=seed, n_jobs=-1),
    "RandomForest": RandomForestClassifier(random_state=seed, n_jobs=-1),
    "XGBoost": XGBClassifier(random_state=seed, eval_metric="logloss", n_jobs=-1),
}

best_name = None
best_auc = -1.0
best_pipe = None

for name, model in models.items():
    pipe = build_cancellation_pipeline(model)
    cv_results = cross_validate(
        pipe,
        x_train,
        y_train,
        cv=cv,
        scoring=scoring,
        return_train_score=True,
        n_jobs=-1,
    )
    print(f"\n=== {name} ===")
    for m in scoring:
        tr = cv_results[f"train_{m}"].mean()
        va = cv_results[f"test_{m}"].mean()
        sd = cv_results[f"test_{m}"].std()
        print(f"{m:10s} train={tr:.4f}  cv={va:.4f} (+/- {sd:.4f})")
    print(f"fit time (s): {cv_results['fit_time'].mean():.4f}")

    mean_cv_auc = cv_results["test_roc_auc"].mean()
    if mean_cv_auc > best_auc:
        best_auc = mean_cv_auc
        best_name = name
        best_pipe = pipe

print(f"\n>>> Best Model on CV (ROC-AUC): {best_name} ({best_auc:.4f})")
best_pipe.fit(x_train, y_train)

# y_test_pred = best_pipe.predict(x_test)
# y_test_proba = best_pipe.predict_proba(x_test)[:, 1]

# print("\n=== Final Test Set Evaluation ===")
# print(classification_report(y_test, y_test_pred, digits=4))
# print(f"Test ROC-AUC: {roc_auc_score(y_test, y_test_proba):.4f}")