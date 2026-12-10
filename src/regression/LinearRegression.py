import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.regression.regression_preprocessing import load_regression_data
from sklearn.model_selection import cross_val_score

# Load data and preprocessing steps
X_train, X_test, y_train, y_test, preprocessor = load_regression_data()
# Create the Linear Regression model pipeline
model = Pipeline(steps=[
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
    n_jobs=1
)

print("Cross-Validation MAE:", -cv_scores.mean())

# Train the Linear Regression model on all training data
model.fit(X_train, y_train)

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

# Plot actual vs predicted ADR
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.5)

# Add the perfect prediction line
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red",
    linestyle="--"
)
plt.xlabel("Actual ADR")
plt.ylabel("Predicted ADR")
plt.title("Actual vs Predicted ADR")
plt.show()

# untuned linear regression Results:
# MAE: 15.1573
# MSE: 478.2086
# RMSE: 21.8680
# R2 Score: 0.7106