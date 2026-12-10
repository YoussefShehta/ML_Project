import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline

from src.regression.regression_preprocessing import load_regression_data


# Load data and preprocessing steps
X_train, X_test, y_train, y_test, preprocessor = load_regression_data(
    scale_numeric=True
)

# Untuned KNN
knn_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", KNeighborsRegressor())
])

# Train KNN
knn_model.fit(X_train, y_train)

# Generate predictions
y_pred_knn = knn_model.predict(X_test)

# Evaluate KNN
mae_knn = mean_absolute_error(y_test, y_pred_knn)
mse_knn = mean_squared_error(y_test, y_pred_knn)
rmse_knn = mse_knn ** 0.5
r2_knn = r2_score(y_test, y_pred_knn)

print("KNN Results:")
print("MAE:", mae_knn)
print("MSE:", mse_knn)
print("RMSE:", rmse_knn)
print("R2 Score:", r2_knn)