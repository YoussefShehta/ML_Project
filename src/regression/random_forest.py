from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.regression.regression_preprocessing import load_regression_data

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

# Train the Random Forest model
model.fit(X_train, y_train)
print("Random Forest model trained successfully!")

# Make predictions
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
# MAE: 8.433377263394314
# MSE: 242.71222105100398
# RMSE: 15.57922403846019
# R2 Score: 0.8531027370870732