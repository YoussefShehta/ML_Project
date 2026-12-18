#RANDOMIZED SEARCH DECISION TREE
import joblib
from sklearn.tree import DecisionTreeRegressor
from sklearn.pipeline import Pipeline
from src.regression.regression_preprocessing import load_regression_data
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint

# Load data and preprocessing steps
X_train, X_test, y_train, y_test, preprocessor = load_regression_data()


# Create Decision Tree Pipeline
decision_tree_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", DecisionTreeRegressor(random_state=42))
])


# Define hyperparameter distributions
param_distributions = {
    "regressor__max_depth": [None, 5, 10, 15, 20, 25, 30, 40, 50], #None = no limit on depth
    "regressor__min_samples_split": randint(2, 31), #large values = simpler model, less overfitting
    "regressor__min_samples_leaf": randint(1, 21),  #small values = more complex model, more overfitting
    "regressor__max_features": [None, "sqrt", "log2"] 
}


# Configure RandomizedSearchCV
random_search = RandomizedSearchCV(
    estimator=decision_tree_model,
    param_distributions=param_distributions,
    n_iter=50, #number of parameter settings sampled istead of trying all combinations
    cv=5, #data is split into 5 folds for cross-validation, so each model is trained and validated 5 times on different subsets of the data
    scoring="r2",
    n_jobs=-1, 
    verbose=1, 
    random_state=42 #meaning that if you run the code multiple times with the same random seed, you will get the same results each time.
)


# Run RandomizedSearchCV
random_search.fit(X_train, y_train)


# Print best results
print("\nBest Parameters:", random_search.best_params_)
print("Best CV R2 Score:", random_search.best_score_)


# Get the best model
best_model = random_search.best_estimator_
joblib.dump(best_model, "artifacts/regression_DecisionTree.joblib", compress=3)


# Make predictions
y_pred_random = best_model.predict(X_test)


# Calculate evaluation metrics
mae = mean_absolute_error(y_test, y_pred_random)
mse = mean_squared_error(y_test, y_pred_random)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred_random)


# Print test results
print("\nRandomized Search Decision Tree Results:")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# Randomized Search Decision Tree Results:
# MAE: 10.911965033611065
# MSE: 348.9844542547045
# RMSE: 18.68112561530232
# R2 Score: 0.7887833545950507

#--------------------------------------------------------------------------------------------------------------
# # GRID SEARCH DECISION TREE
# from sklearn.tree import DecisionTreeRegressor
# from sklearn.pipeline import Pipeline
# from src.regression.regression_preprocessing import load_regression_data
# from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
# import numpy as np
# from sklearn.model_selection import GridSearchCV

# # # Load data and preprocessing steps
# X_train, X_test, y_train, y_test, preprocessor = load_regression_data()

# # Hyperparameters to tune
# param_grid = {
#     "regressor__max_depth": [None, 10, 20, 30],
#     "regressor__min_samples_split": [2, 10],
#     "regressor__min_samples_leaf": [1, 5]
# }

# decision_tree_model = Pipeline(steps=[
#     ("preprocessor", preprocessor),
#     ("regressor", DecisionTreeRegressor())
# ])

# # Configure GridSearchCV
# grid_search = GridSearchCV(
#     estimator=decision_tree_model,
#     param_grid=param_grid,
#     cv=5,
#     scoring="r2",
#     n_jobs=-1,
#     verbose=1
# )

# # Run GridSearchCV
# grid_search.fit(X_train, y_train)

# # Get the best parameters
# print("Best Parameters:", grid_search.best_params_)

# # Get the best cross-validation score
# print("Best CV R2 Score:", grid_search.best_score_)

# # Get the best model
# best_model = grid_search.best_estimator_

# # Make predictions
# y_pred_tuned = best_model.predict(X_test)

# # Calculate evaluation metrics
# mae = mean_absolute_error(y_test, y_pred_tuned)
# mse = mean_squared_error(y_test, y_pred_tuned)
# rmse = np.sqrt(mse)
# r2 = r2_score(y_test, y_pred_tuned)

# print("\nTuned Decision Tree Results:")
# print("MAE:", mae)
# print("MSE:", mse)
# print("RMSE:", rmse)
# print("R2 Score:", r2)

# # MAE: 10.905951276085938
# # MSE: 361.614862084636
# # RMSE: 19.016173697267178
# # R2 Score: 0.7811390244840379

#---------------------------------------------------------------------------------------------------------------------
# #Optuna Decision Tree
# from sklearn.tree import DecisionTreeRegressor
# from sklearn.pipeline import Pipeline
# from src.regression.regression_preprocessing import load_regression_data
# from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
# import numpy as np
# import optuna
# from sklearn.model_selection import cross_val_score

# # # Load data and preprocessing steps
# X_train, X_test, y_train, y_test, preprocessor = load_regression_data()

# # Define the objective function
# def objective(trial):

#     params = {
#         "max_depth": trial.suggest_categorical(
#             "max_depth", [None, 5, 10, 15, 20, 25, 30, 40, 50]
#         ),

#         "min_samples_split": trial.suggest_int(
#             "min_samples_split", 2, 30
#         ),

#         "min_samples_leaf": trial.suggest_int(
#             "min_samples_leaf", 1, 20
#         ),

#         "max_features": trial.suggest_categorical(
#             "max_features", [None, "sqrt", "log2"]
#         )
#     }

#     model = Pipeline(steps=[
#         ("preprocessor", preprocessor),
#         ("regressor", DecisionTreeRegressor(
#             random_state=42,
#             **params
#         ))
#     ])

#     scores = cross_val_score(
#         model,
#         X_train,
#         y_train,
#         cv=5,
#         scoring="r2",
#         n_jobs=-1
#     )

#     return scores.mean()


# # Create and run Optuna study
# study = optuna.create_study(
#     direction="maximize",
#     sampler=optuna.samplers.TPESampler(seed=42)
# )

# study.optimize(objective, n_trials=50)


# # Print best results
# print("\nBest Parameters:", study.best_params)
# print("Best CV R2 Score:", study.best_value)


# # Train the best model on the full training data
# best_model = Pipeline(steps=[
#     ("preprocessor", preprocessor),
#     ("regressor", DecisionTreeRegressor(
#         random_state=42,
#         **study.best_params
#     ))
# ])

# best_model.fit(X_train, y_train)


# # Make predictions on test data
# y_pred_optuna = best_model.predict(X_test)


# # Calculate evaluation metrics
# mae = mean_absolute_error(y_test, y_pred_optuna)
# mse = mean_squared_error(y_test, y_pred_optuna)
# rmse = np.sqrt(mse)
# r2 = r2_score(y_test, y_pred_optuna)


# # Print test results
# print("\nOptuna Decision Tree Results:")
# print("MAE:", mae)
# print("MSE:", mse)
# print("RMSE:", rmse)
# print("R2 Score:", r2)

# # Optuna Decision Tree Results:
# # MAE: 10.8835590834092
# # MSE: 351.94043141243617
# # RMSE: 18.76007546393234
# # R2 Score: 0.7869943018978951
