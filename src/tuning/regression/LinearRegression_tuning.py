from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.regression.regression_preprocessing import load_regression_data
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
import optuna

# Load the data and preprocessing steps
X_train, X_test, y_train, y_test, preprocessor = load_regression_data()
# Create the Linear Regression pipeline
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])
param_grid = {
    "regressor__fit_intercept": [True, False],
    "regressor__positive": [True, False] #added because using intercept only didn't make any improvement
}
# Configure GridSearchCV
grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=5,
    scoring="neg_mean_absolute_error",
    n_jobs=1
)
# Perform hyperparameter tuning
grid_search.fit(X_train, y_train)
# Display the best hyperparameter
print("Best parameters:", grid_search.best_params_)

# Display the best cross-validation MAE
print("Best CV MAE:", -grid_search.best_score_)
# Get the best model
best_model = grid_search.best_estimator_

# Make predictions on the testing data
y_pred = best_model.predict(X_test)
# Evaluate the tuned model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

print("\nTuned Linear Regression Results")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# Previous Linear Regression Tuning Trial:
# Tested fit_intercept = [True, False]
# Tested positive = [True, False]
# Best parameters:
# fit_intercept = True
# positive = False
# Best CV MAE = 17.5946
# Test MAE = 17.4084
# Test RMSE = 24.5179
# Test R2 = 0.6407
# Result:
# GridSearchCV selected the default Linear Regression configuration.
# Therefore, tuning did not improve the model's performance.

# Feature Selection Experiment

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

# Configure GridSearchCV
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

# Get the best model
best_feature_model = feature_grid_search.best_estimator_

# Make predictions
feature_y_pred = best_feature_model.predict(X_test)

# Evaluate the model
feature_mae = mean_absolute_error(y_test, feature_y_pred)
feature_mse = mean_squared_error(y_test, feature_y_pred)
feature_rmse = feature_mse ** 0.5
feature_r2 = r2_score(y_test, feature_y_pred)

print("MAE:", feature_mae)
print("MSE:", feature_mse)
print("RMSE:", feature_rmse)
print("R2 Score:", feature_r2)

# Polynomial Regression Experiment

# Identify numerical and categorical features
numerical_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()
# Preprocess numerical features and generate polynomial features
numerical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("polynomial", PolynomialFeatures(degree=2, include_bias=False))
])

# Preprocess categorical features
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

# Combine both preprocessing pipelines
polynomial_preprocessor = ColumnTransformer(transformers=[
    ("num", numerical_transformer, numerical_features),
    ("cat", categorical_transformer, categorical_features)
])
# Create the Polynomial Regression pipeline
polynomial_model = Pipeline(steps=[
    ("preprocessor", polynomial_preprocessor),
    ("regressor", LinearRegression())
])

# Evaluate using 5-fold cross-validation
polynomial_cv_scores = cross_val_score(
    polynomial_model,
    X_train,
    y_train,
    cv=5,
    scoring="neg_mean_absolute_error",
    n_jobs=1
)

print("\nPolynomial Regression Results")
print("Cross-Validation MAE:", -polynomial_cv_scores.mean())

# Train the final model on all training data
polynomial_model.fit(X_train, y_train)

# Make predictions
polynomial_y_pred = polynomial_model.predict(X_test)

print("\nPolynomial Regression Results")
print("Cross-Validation MAE:", -polynomial_cv_scores.mean())

# Make predictions
polynomial_y_pred = polynomial_model.predict(X_test)
# Evaluate the Polynomial Regression model
polynomial_mae = mean_absolute_error(y_test, polynomial_y_pred)
polynomial_mse = mean_squared_error(y_test, polynomial_y_pred)
polynomial_rmse = polynomial_mse ** 0.5
polynomial_r2 = r2_score(y_test, polynomial_y_pred)

print("MAE:", polynomial_mae)
print("MSE:", polynomial_mse)
print("RMSE:", polynomial_rmse)
print("R2 Score:", polynomial_r2)

# Optuna Hyperparameter Tuning for Linear Regression

def objective(trial):

    fit_intercept = trial.suggest_categorical(
        "fit_intercept", [True, False]
    )

    positive = trial.suggest_categorical(
        "positive", [True, False]
    )

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression(
            fit_intercept=fit_intercept,
            positive=positive
        ))
    ])

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=5,
        scoring="neg_mean_absolute_error",
        n_jobs=1
    )

    return -scores.mean()

# Create and run the Optuna study

study = optuna.create_study(direction="minimize")

study.optimize(objective, n_trials=10)

print("\nOptuna Results")
print("Best parameters:", study.best_params)
print("Best CV MAE:", study.best_value)

# Train the best Linear Regression model

best_optuna_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression(**study.best_params))
])

best_optuna_model.fit(X_train, y_train)

# Make predictions on the test set
optuna_y_pred = best_optuna_model.predict(X_test)

# Evaluate the model
optuna_mae = mean_absolute_error(y_test, optuna_y_pred)
optuna_mse = mean_squared_error(y_test, optuna_y_pred)
optuna_rmse = optuna_mse ** 0.5
optuna_r2 = r2_score(y_test, optuna_y_pred)

print("\nOptuna Tuned Linear Regression Test Results")
print("MAE:", optuna_mae)
print("MSE:", optuna_mse)
print("RMSE:", optuna_rmse)
print("R2 Score:", optuna_r2)

# RandomizedSearchCV for Linear Regression

random_param_distributions = {
    "regressor__fit_intercept": [True, False],
    "regressor__positive": [True, False]
}

random_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])

random_search = RandomizedSearchCV(
    estimator=random_model,
    param_distributions=random_param_distributions,
    n_iter=4,
    cv=5,
    scoring="neg_mean_absolute_error",
    random_state=42,
    n_jobs=1
)

random_search.fit(X_train, y_train)

print("\nRandomizedSearchCV Results")
print("Best parameters:", random_search.best_params_)
print("Best CV MAE:", -random_search.best_score_)

# Evaluate the best RandomizedSearchCV model

best_random_model = random_search.best_estimator_

random_y_pred = best_random_model.predict(X_test)

random_mae = mean_absolute_error(y_test, random_y_pred)
random_mse = mean_squared_error(y_test, random_y_pred)
random_rmse = random_mse ** 0.5
random_r2 = r2_score(y_test, random_y_pred)

print("\nRandomizedSearchCV Test Results")
print("MAE:", random_mae)
print("MSE:", random_mse)
print("RMSE:", random_rmse)
print("R2 Score:", random_r2)