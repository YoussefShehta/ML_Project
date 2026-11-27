import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt

# Load preprocessed datasets
train_data = pd.read_csv("data/train_preprocessed.csv")
test_data = pd.read_csv("data/test_preprocessed.csv")

# Display dataset information
print("Training data shape:", train_data.shape)
print("Testing data shape:", test_data.shape) #displays no. of rows and columns

# Select the target variable
y_train = train_data["ADR"]
y_test = test_data["ADR"]

# Remove columns that should not be used for prediction
columns_to_drop = [
    "ADR",
    "IsCanceled",
    "AssignedRoomType",
    "BookingChanges",
    "ReservationStatus",
    "ReservationStatusDate",
    "DaysInWaitingList"
]

# Select input features
X_train = train_data.drop(columns=columns_to_drop)
X_test = test_data.drop(columns=columns_to_drop)

# Display shapes
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)
# Identify numerical and categorical features
numerical_features = X_train.select_dtypes(include=["number"]).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

print("Numerical features:", numerical_features)
print("Categorical features:", categorical_features)
# Preprocess numerical features
numerical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])
# Preprocess categorical features
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])
# Combine numerical and categorical preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)
# Create the Linear Regression model pipeline
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])
# Train the Linear Regression model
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