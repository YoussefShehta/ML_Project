import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.regression.regression_preprocessing import load_regression_data

# Load data and preprocessing steps
X_train, X_test, y_train, y_test, preprocessor = load_regression_data()

# Untuned Decision Tree
#No scaling needed 
#Understandable
decision_tree_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", DecisionTreeRegressor(random_state=42))
])

# Train Decision Tree
decision_tree_model.fit(X_train, y_train)

# Generate predictions
y_pred_dt = decision_tree_model.predict(X_test)

# Evaluate Decision Tree
mae_dt = mean_absolute_error(y_test, y_pred_dt)
mse_dt = mean_squared_error(y_test, y_pred_dt)
rmse_dt = mse_dt ** 0.5
r2_dt = r2_score(y_test, y_pred_dt)

print("Decision Tree Results:")
print("MAE:", mae_dt)
print("MSE:", mse_dt)
print("RMSE:", rmse_dt)
print("R2 Score:", r2_dt)

# Decision Tree Results:
# MAE: 10.919752747599492
# MSE: 472.2764061922737
# RMSE: 21.731921364487626
# R2 Score: 0.7141630894909909