#Optuna KNN Regression
import joblib
import optuna
from sklearn import set_config
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline

from src.regression.regression_preprocessing import load_regression_data

# Keep sparse distance chunks small enough for parallel CV workers.
set_config(working_memory=256)

# Load data and preprocessing steps
X_train, X_test, y_train, y_test, preprocessor = load_regression_data(
    scale_numeric=True
)

cv = KFold(n_splits=5, shuffle=True, random_state=42)


def objective(trial):
    params = {
        "n_neighbors": trial.suggest_int("n_neighbors", 1, 20),
        "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
        "metric": trial.suggest_categorical(
            "metric", ["euclidean", "manhattan"]
        )
    }

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", KNeighborsRegressor(algorithm="brute", **params))
    ])

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="r2",
        n_jobs=-1
    )

    return scores.mean()


# Create and run Optuna study
study = optuna.create_study(
    direction="maximize",
    sampler=optuna.samplers.TPESampler(seed=42)
)
study.optimize(objective, n_trials=20)

print("\nBest Parameters:", study.best_params)
print("Best CV R2 Score:", study.best_value)

# Train the best model on the full training data
best_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", KNeighborsRegressor(algorithm="brute", **study.best_params))
])
best_model.fit(X_train, y_train)
joblib.dump(best_model, "artifacts/regression_KNN.joblib", compress=3)

# Make predictions on the test data
y_pred_optuna = best_model.predict(X_test)

mae_optuna = mean_absolute_error(y_test, y_pred_optuna)
mse_optuna = mean_squared_error(y_test, y_pred_optuna)
rmse_optuna = mse_optuna ** 0.5
r2_optuna = r2_score(y_test, y_pred_optuna)

print("\nOptuna KNN Results:")
print("MAE:", mae_optuna)
print("MSE:", mse_optuna)
print("RMSE:", rmse_optuna)
print("R2 Score:", r2_optuna)

# Optuna KNN Results:
# MAE: 12.374949942300194
# MSE: 407.83407807214746
# RMSE: 20.194902279341374
# R2 Score: 0.7531656645388869

# #--------------------------------------------------------------------------

# #Randomized Search KNN Regression
# from scipy.stats import randint
# from sklearn import set_config
# from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
# from sklearn.model_selection import KFold, RandomizedSearchCV
# from sklearn.neighbors import KNeighborsRegressor
# from sklearn.pipeline import Pipeline

# from src.regression.regression_preprocessing import load_regression_data

# # Keep sparse distance chunks small enough for parallel CV workers.
# set_config(working_memory=256)

# # Load data and preprocessing steps
# X_train, X_test, y_train, y_test, preprocessor = load_regression_data(
#     scale_numeric=True
# )

# # Create KNN pipeline with the existing preprocessing
# knn_model = Pipeline(steps=[
#     ("preprocessor", preprocessor),
#     ("regressor", KNeighborsRegressor(algorithm="brute"))
# ])

# # Define hyperparameter distributions
# # One-hot output is sparse, so only sparse-compatible metrics are used.
# param_distributions = {
#     "regressor__n_neighbors": randint(1, 21),
#     "regressor__weights": ["uniform", "distance"],
#     "regressor__metric": ["euclidean", "manhattan"]
# }

# # Configure RandomizedSearchCV
# cv = KFold(n_splits=5, shuffle=True, random_state=42)
# random_search = RandomizedSearchCV(
#     estimator=knn_model,
#     param_distributions=param_distributions,
#     n_iter=20,
#     cv=cv,
#     scoring="r2",
#     n_jobs=-1,
#     verbose=1,
#     random_state=42
# )

# # Run RandomizedSearchCV
# random_search.fit(X_train, y_train)

# print("\nBest Parameters:", random_search.best_params_)
# print("Best CV R2 Score:", random_search.best_score_)

# # Get the best model and make predictions
# best_model = random_search.best_estimator_
# y_pred_random = best_model.predict(X_test)

# mae_random = mean_absolute_error(y_test, y_pred_random)
# mse_random = mean_squared_error(y_test, y_pred_random)
# rmse_random = mse_random ** 0.5
# r2_random = r2_score(y_test, y_pred_random)

# print("\nRandomized Search KNN Results:")
# print("MAE:", mae_random)
# print("MSE:", mse_random)
# print("RMSE:", rmse_random)
# print("R2 Score:", r2_random)

# # Randomized Search KNN Results:
# # MAE: 12.40959689118399
# # MSE: 407.9587614741804
# # RMSE: 20.19798904530301
# # R2 Score: 0.753090202123315

# #--------------------------------------------------------------------------

# # KNN Regression with GridSearchCV
# from sklearn import set_config
# from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
# from sklearn.model_selection import GridSearchCV, KFold
# from sklearn.neighbors import KNeighborsRegressor
# from sklearn.pipeline import Pipeline

# from src.regression.regression_preprocessing import load_regression_data

# # Keep sparse distance chunks small enough for parallel CV workers.
# set_config(working_memory=256)

# # Load data and preprocessing steps
# X_train, X_test, y_train, y_test, preprocessor = load_regression_data(
#     scale_numeric=True
# )

# # Create KNN pipeline with the existing preprocessing
# knn_model = Pipeline(steps=[
#     ("preprocessor", preprocessor),
#     ("regressor", KNeighborsRegressor(algorithm="brute"))
# ])

# # Hyperparameters to tune
# param_grid = {
#     "regressor__n_neighbors": [1, 3, 5, 7, 9],
#     "regressor__weights": ["uniform", "distance"],
#     "regressor__metric": ["euclidean", "manhattan"]
# }

# # Configure GridSearchCV
# cv = KFold(n_splits=5, shuffle=True, random_state=42)
# grid_search = GridSearchCV(
#     estimator=knn_model,
#     param_grid=param_grid,
#     cv=cv,
#     scoring="r2",
#     n_jobs=-1,
#     verbose=1
# )

# # Run GridSearchCV
# grid_search.fit(X_train, y_train)

# print("\nBest Parameters:", grid_search.best_params_)
# print("Best CV R2 Score:", grid_search.best_score_)

# # Get the best model and make predictions
# best_model = grid_search.best_estimator_
# y_pred_tuned = best_model.predict(X_test)

# mae = mean_absolute_error(y_test, y_pred_tuned)
# mse = mean_squared_error(y_test, y_pred_tuned)
# rmse = mse ** 0.5
# r2 = r2_score(y_test, y_pred_tuned)

# print("\nGridSearch KNN Results:")
# print("MAE:", mae)
# print("MSE:", mse)
# print("RMSE:", rmse)
# print("R2 Score:", r2)


# # GridSearch KNN Results:
# # MAE: 12.374949942300194
# # MSE: 407.83407807214746
# # RMSE: 20.194902279341374
# # R2 Score: 0.7531656645388869