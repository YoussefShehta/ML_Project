import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.regression.regression_preprocessing import load_regression_data
from sklearn.model_selection import cross_val_score

# Load data and preprocessing steps
X_train, X_test, y_train, y_test, preprocessor = load_regression_data()

# Create the Linear Regression model pipeline
model = Pipeline(steps=[ #combine preprocessing and model training into one workflow, prevents data leakage during cv
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression()) 
])
# Evaluate the model using 5-fold cross-validation 
cv_scores = cross_val_score(
    model,
    X_train,
    y_train,
    cv=5,
    scoring="neg_mean_absolute_error",
    n_jobs=1 #1 cpu job (Process the five folds sequentially)
)

print("Cross-Validation MAE:", -cv_scores.mean()) #A lower cross-validation MAE indicates better average prediction 

# Train the Linear Regression model on all training data
model.fit(X_train, y_train)
joblib.dump(model, "artifacts/regression_LinearRegression.joblib", compress=3)

# Make predictions on the testing data
y_pred = model.predict(X_test)

print("First 10 predictions:", y_pred[:10])
print("Number of predictions:", len(y_pred))

# Evaluate the model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5 
r2 = r2_score(y_test, y_pred) 

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# Compare actual and predicted values
comparison = pd.DataFrame({
    "Actual ADR": y_test.iloc[:10].values,
    "Predicted ADR": y_pred[:10]
})
print(comparison)

# untuned linear regression results:
# MAE: 15.157287537523455
# MSE: 478.20859620110275
# RMSE: 21.86798107281746
# R2 Score: 0.7105727368025152
