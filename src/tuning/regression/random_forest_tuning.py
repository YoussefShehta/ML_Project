from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.regression.regression_preprocessing import load_regression_data
from sklearn.model_selection import GridSearchCV
import pandas as pd
import optuna
import joblib
from sklearn.model_selection import cross_val_score

# Load regression data
X_train, X_test, y_train, y_test, preprocessor = load_regression_data()

print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# Create Random Forest pipeline
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
    random_state=42,
    n_jobs=-1
))
])

#----------------------------------------------------------------------------------
# #Randomized Search
# #Define hyperparameters
# param_distributions = {
#    "regressor__n_estimators": [100, 150, 200], #no of decision trees
#    "regressor__max_depth": [None, 15, 20, 25], #max depth for each tree
#    "regressor__min_samples_split": [2, 5, 10], #min samples required to split an internal node
#    "regressor__min_samples_leaf": [1, 2, 3], #min samples required in a leaf node
#    "regressor__max_features": [1.0, 0.8, "sqrt"]
# }

# #Randomized Search
# random_search = RandomizedSearchCV(
#    estimator=model,
#    param_distributions=param_distributions,
#    n_iter=15, #15 different hyperparameter combinations
#    cv=3,
#    scoring="neg_mean_absolute_error",
#    random_state=42,
#    n_jobs=-1,
# )

# #Fit Randomized Search
# random_search.fit(X_train, y_train)

# #Evaluate the best Random Forest model
# y_pred = random_search.best_estimator_.predict(X_test)
# mae = mean_absolute_error(y_test, y_pred)
# mse = mean_squared_error(y_test, y_pred)
# rmse = mse ** 0.5
# r2 = r2_score(y_test, y_pred)
# print("\nTuned Random Forest Test Results")
# print("MAE:", mae)
# print("MSE:", mse)
# print("RMSE:", rmse)
# print("R2 Score:", r2)

#randomized search random forest results:
#MAE: 8.472694431710202
#MSE: 239.68163989113853
#RMSE: 15.481654946779383
#R2 Score: 0.8549369425320729
#----------------------------------------------------------------------------------

# # GRID SEARCH 

# # Define hyperparameters
# param_grid = {
#    "regressor__n_estimators": [100, 150],
#    "regressor__max_depth": [15, 20],
#    "regressor__max_features": [0.8],
#     "regressor__min_samples_leaf": [1],
#    "regressor__min_samples_split": [2]
# }
# #Grid Search
# grid_search = GridSearchCV(
#     estimator=model,
#     param_grid=param_grid,
#     cv=3,
#     scoring="neg_mean_absolute_error",
#     n_jobs=-1,
# )

# #Fit Grid Search
# grid_search.fit(X_train, y_train)

# print("\nGrid Search Random Forest Results")
# print("Best parameters:", grid_search.best_params_)
# print("Best CV MAE:", -grid_search.best_score_)

# # Evaluate the best model
# y_pred = grid_search.best_estimator_.predict(X_test)

# mae = mean_absolute_error(y_test, y_pred)
# mse = mean_squared_error(y_test, y_pred)
# rmse = mse ** 0.5
# r2 = r2_score(y_test, y_pred)

# print("\nTuned Random Forest Test Results")
# print("MAE:", mae)
# print("MSE:", mse)
# print("RMSE:", rmse)
# print("R2 Score:", r2)

# grid Search Random Forest Results:
# MAE: 8.78551089548606
# MSE: 242.01414075953127
# RMSE: 15.556803680690043
# R2 Score: 0.8535252377904443
#----------------------------------------------------------------------------------

# OPTUNA

#find the combination that gives the lowest MAE

def objective(trial):

    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 200, step=25),
        "max_depth": trial.suggest_categorical(
            "max_depth", [None, 10, 15, 20, 25]
        ),
        "max_features": trial.suggest_categorical(
            "max_features", [0.6, 0.8, 1.0]
        ),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 4),
        "min_samples_split": trial.suggest_categorical(
            "min_samples_split", [2, 5, 10]
        )
    }

    optuna_model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            **params,
            random_state=42,
            n_jobs=-1
        ))
    ])

    scores = cross_val_score(
    optuna_model,
    X_train,
    y_train,
    cv=3,
    scoring="neg_mean_absolute_error",
    n_jobs=1
)

    return -scores.mean()


study = optuna.create_study(
    direction="minimize",
    sampler=optuna.samplers.TPESampler(seed=42)
)

study.optimize(objective, n_trials=20)

print("\nOptuna Results")
print("Best parameters:", study.best_params)
print("Best CV MAE:", study.best_value)

optuna_best_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        **study.best_params,
        random_state=42,
        n_jobs=-1
    ))
])

optuna_best_model.fit(X_train, y_train)
joblib.dump(
    optuna_best_model,
    "artifacts/regression_RandomForest.joblib",
    compress=3,
)

# Make predictions on the test data
y_pred_optuna = optuna_best_model.predict(X_test)

mae_optuna = mean_absolute_error(y_test, y_pred_optuna)
mse_optuna = mean_squared_error(y_test, y_pred_optuna)
rmse_optuna = mse_optuna ** 0.5
r2_optuna = r2_score(y_test, y_pred_optuna)

print("\nOptuna Random Forest Results:")
print("MAE:", mae_optuna)
print("MSE:", mse_optuna)
print("RMSE:", rmse_optuna)
print("R2 Score:", r2_optuna)

# optuna random forest results:
# MAE: 8.377481725450732
# MSE: 230.31076942271804
# RMSE: 15.175993193946749
# R2 Score: 0.8606084955217069
#----------------------------------------------------------------------------------

# FEATURE IMPORTANCE ANALYSIS
# Extract feature names after preprocessing
fitted_preprocessor = optuna_best_model.named_steps["preprocessor"]
feature_names = fitted_preprocessor.get_feature_names_out()

importances = optuna_best_model.named_steps["regressor"].feature_importances_

# Combine importance of encoded columns belonging to the same original feature
feature_importance = {} #dictionary stores information as key-value pairs

#add index to each feature
for feature in X_train.columns:
    matching_indices = [
        i for i, name in enumerate(feature_names)
        if name == f"num__{feature}"
        or name.startswith(f"cat__{feature}_")
    ]

     #add importance values of all encoded columns in same feature
    feature_importance[feature] = sum(importances[i] for i in matching_indices)

# Create and sort the results in table
importance_df = pd.DataFrame({
    "Feature": feature_importance.keys(),
    "Importance": feature_importance.values()
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

importance_df["Importance (%)"] = importance_df["Importance"] * 100

print("\nTuned Random Forest Feature Importance:")
print(importance_df[["Feature", "Importance (%)"]].to_string(index=False))
#----------------------------------------------------------------------------------