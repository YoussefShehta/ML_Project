from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.feature_selection import SelectKBest, f_regression
from src.regression.regression_preprocessing import load_regression_data

# Load the data 
X_train, X_test, y_train, y_test, preprocessor = load_regression_data()

# 1-GridSearchCV 

# Create the Linear Regression pipeline
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])

#ADR = b0+b1x1+b2x2+....+bnxn

# Define the hyperparameters to test
param_grid = {
    "regressor__fit_intercept": [True, False], #bias
    "regressor__positive": [True, False] #coeff
}

# GridSearchCV
grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=5,
    scoring="neg_mean_absolute_error",
    n_jobs=1
)

# Perform hyperparameter tuning
grid_search.fit(X_train, y_train)

# Display the best results
print("GridSearchCV Results")
print("Best parameters:", grid_search.best_params_)
print("Best CV MAE:", -grid_search.best_score_)

# 2- Feature Selection Experiment

# Create a new pipeline with feature selection
feature_selection_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("feature_selection", SelectKBest(score_func=f_regression)),
    ("regressor", LinearRegression())
])

# Define the number of features to test
feature_param_grid = {
    "feature_selection__k": [10, 20, 30, 50, "all"]
}

# Configure GridSearchCV for feature selection
feature_grid_search = GridSearchCV(
    estimator=feature_selection_model,
    param_grid=feature_param_grid,
    cv=5,
    scoring="neg_mean_absolute_error",
    n_jobs=1
)

# Perform feature selection and tuning
feature_grid_search.fit(X_train, y_train)

# Display the best results
print("\nFeature Selection Results")
print("Best number of features:", feature_grid_search.best_params_)
print("Best CV MAE:", -feature_grid_search.best_score_)

# 3. Compare Cross-Validation Results

grid_cv_mae = -grid_search.best_score_
feature_cv_mae = -feature_grid_search.best_score_

print("\nModel Comparison")
print("GridSearchCV MAE:", grid_cv_mae)
print("Feature Selection MAE:", feature_cv_mae)

# Select the model with the lower CV MAE
if grid_cv_mae <= feature_cv_mae:
    best_model = grid_search.best_estimator_
    print("\nSelected model: GridSearchCV Linear Regression")
else:
    best_model = feature_grid_search.best_estimator_
    print("\nSelected model: Feature Selection Linear Regression")

# 4. Final Test Set Evaluation

# Make predictions using the selected model
y_pred = best_model.predict(X_test)

# Evaluate the selected model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

print("\nFinal Selected Linear Regression Results")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# tuned linear regression results:
# MAE: 15.157287537523455
# MSE: 478.20859620110275
# RMSE: 21.86798107281746
# R2 Score: 0.7105727368025152