from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.regression.regression_preprocessing import load_regression_data
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import train_test_split
import pandas as pd

# Load regression data
X_train, X_test, y_train, y_test, preprocessor = load_regression_data()
X_train_sub, X_val, y_train_sub, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    random_state=42
)
print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# Create Random Forest pipeline
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
    random_state=42,
    n_jobs=1
))
])

# Randomized Search
# Define hyperparameters
#param_distributions = {
#    "regressor__n_estimators": [100, 150, 200],
#    "regressor__max_depth": [None, 15, 20, 25],
#    "regressor__min_samples_split": [2, 5, 10],
#    "regressor__min_samples_leaf": [1, 2, 3],
#    "regressor__max_features": [1.0, 0.8, "sqrt"]
#}

# Randomized Search
#random_search = RandomizedSearchCV(
#    estimator=model,
#    param_distributions=param_distributions,
#    n_iter=15,
#    cv=3,
#    scoring="neg_mean_absolute_error",
#    random_state=42,
#    n_jobs=-1,
#    verbose=1
#)

# Fit Randomized Search
#random_search.fit(X_train, y_train)

# Evaluate the best Random Forest model
#best_model = random_search.best_estimator_
#y_pred = best_model.predict(X_test)
#mae = mean_absolute_error(y_test, y_pred)
#mse = mean_squared_error(y_test, y_pred)
#rmse = mse ** 0.5
#r2 = r2_score(y_test, y_pred)
#print("\nTuned Random Forest Test Results")
#print("MAE:", mae)
#print("MSE:", mse)
#print("RMSE:", rmse)
#print("R2 Score:", r2)

# Randomized Search Random Forest Results:
# MAE: 12.459106862200029
# MSE: 428.5576209773988
# RMSE: 20.701633292506145
# R2 Score: 0.743853136970945


# GRID SEARCH 

# Define hyperparameters
#param_grid = {
 #   "regressor__n_estimators": [100, 150],
  #  "regressor__max_depth": [15, 20],
   # "regressor__max_features": [0.8],
    #"regressor__min_samples_leaf": [1],
#    "regressor__min_samples_split": [2]
#}
# Grid Search
# grid_search = GridSearchCV(
#     estimator=model,
#     param_grid=param_grid,
#     cv=2,
#     scoring="neg_mean_absolute_error",
#     n_jobs=-1,
#     verbose=2
# )

# Fit Grid Search
# grid_search.fit(X_train, y_train)
# param_grid = {
#     "regressor__n_estimators": [100, 150],
#     "regressor__max_depth": [15, 20],
#     "regressor__max_features": [0.8],
#     "regressor__min_samples_leaf": [1],
#     "regressor__min_samples_split": [2]
# }
# print("\nGrid Search Random Forest Results")
# print("Best parameters:", grid_search.best_params_)
# print("Best CV MAE:", -grid_search.best_score_)

# # Evaluate the best model
# best_model = grid_search.best_estimator_
# y_pred = best_model.predict(X_test)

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
# MAE: 8.4150
# MSE: 242.4350
# RMSE: 15.5703
# R2 Score: 0.8533

# VALIDATION-BASED TUNING

best_mae = float("inf")
best_model = None
best_n_estimators = None

for n in [50, 100, 150]:

    print(f"\nTraining Random Forest with {n} trees...")

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=n,
            max_depth=None,
            max_features=0.8,
            min_samples_leaf=1,
            min_samples_split=2,
            random_state=42,
            n_jobs=-1
        ))
    ])

    model.fit(X_train_sub, y_train_sub)

    y_val_pred = model.predict(X_val)

    val_mae = mean_absolute_error(y_val, y_val_pred)

    print("Validation MAE:", val_mae)

    if val_mae < best_mae:
        best_mae = val_mae
        best_model = model
        best_n_estimators = n

print("\nBest Validation Results")
print("Best number of trees:", best_n_estimators)
print("Best Validation MAE:", best_mae)
# FINAL MODEL TRAINING

best_model.fit(X_train, y_train)
# FEATURE IMPORTANCE ANALYSIS

# Extract feature names after preprocessing
fitted_preprocessor = best_model.named_steps["preprocessor"]
feature_names = fitted_preprocessor.get_feature_names_out()

# Get Random Forest feature importance
importances = best_model.named_steps["regressor"].feature_importances_

# Combine importance of encoded columns belonging to the same original feature
feature_importance = {}

for feature in X_train.columns:
    matching_indices = [
        i for i, name in enumerate(feature_names)
        if name == f"num__{feature}"
        or name.startswith(f"cat__{feature}_")
    ]

    feature_importance[feature] = sum(importances[i] for i in matching_indices)

# Create and sort the results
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
print(
    importance_df[["Feature", "Importance (%)"]].to_string(index=False)
)

y_pred = best_model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

print("\nFinal Random Forest Test Results")
print("Number of trees:", best_n_estimators)
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# tuned random forest Results:
# MAE: 8.3349
# MSE: 236.8709
# RMSE: 15.3906
# R2 Score: 0.8566 