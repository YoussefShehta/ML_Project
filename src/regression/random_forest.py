from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.regression.regression_preprocessing import load_regression_data
import pandas as pd

# Load regression data
X_train, X_test, y_train, y_test, preprocessor = load_regression_data()

# Create Random Forest pipeline
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
    random_state=42, #same results each time 
    n_jobs=-1 #Uses all available CPU cores in parallel 
))
])

# Evaluate the model using 5-fold cross-validation
cv_scores = cross_val_score(
    model,
    X_train,
    y_train,
    cv=5,
    scoring="neg_mean_absolute_error",
    n_jobs=1
)

print("Cross-Validation MAE:", -cv_scores.mean())

# Train the Random Forest model on all training data
model.fit(X_train, y_train)
print("Random Forest model trained successfully!")

# Make predictions on the testing data
y_pred = model.predict(X_test)

# Evaluate the model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

print("\nUntuned Random Forest Results")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# untuned random forest Results:
# MAE: 8.451527405422071
# MSE: 242.75946032895365
# RMSE: 15.580740044328884
# R2 Score: 0.8530741463527347