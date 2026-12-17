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
    random_state=42, #ensures we get same results each time because random forest uses randomness but 42 has no specific meaning it can be any number
    n_jobs=-1 #Uses all available CPU cores to build the Random Forest in parallel this can make training faster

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

#----------------------------------------------------------------------------------
# Extract feature names after preprocessing
fitted_preprocessor = model.named_steps["preprocessor"]
feature_names = fitted_preprocessor.get_feature_names_out()

# Get Random Forest feature importance
importances = model.named_steps["regressor"].feature_importances_

# Combine importance of encoded columns belonging to the same original feature
feature_importance = {} #dictionary stores information as key-value pairs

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

print("\nRandom Forest Feature Importance:")
print(importance_df.to_string(index=False))

print("\nFeature Importance Percentages:")
importance_df["Importance (%)"] = importance_df["Importance"] * 100
print(importance_df[["Feature", "Importance (%)"]].to_string(index=False))
#----------------------------------------------------------------------------------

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