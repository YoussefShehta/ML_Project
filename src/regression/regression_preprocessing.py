import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def load_regression_data(scale_numeric=False, dense_output=False):

    # Load the datasets
    train_data = pd.read_csv("data/train_preprocessed.csv")
    test_data = pd.read_csv("data/test_preprocessed.csv")

    

    # Select the target variable
    y_train = train_data["ADR"]
    y_test = test_data["ADR"]

    # Remove columns that should not be used for prediction
    columns_to_drop = [
    "ADR",
    "IsCanceled",
    "ReservationStatus",
    "ReservationStatusDate",
    "DepositType",
    "AssignedRoomType"
]

    missing_columns = [
        col for col in columns_to_drop
        if col not in train_data.columns or col not in test_data.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    # Select input features
    X_train = train_data.drop(columns=columns_to_drop)
    X_test = test_data.drop(columns=columns_to_drop)

    # Identify numerical and categorical features
    numerical_features = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
        include=["object", "str", "category"]
    ).columns.tolist()

    print("\nNumerical features:")
    print(numerical_features)

    print("\nCategorical features:")
    print(categorical_features)

    # Preprocess numerical features
    numerical_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]
    if scale_numeric:
        numerical_steps.append(("scaler", StandardScaler()))
    numerical_transformer = Pipeline(steps=numerical_steps)

    # Preprocess categorical features
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=not dense_output
            )
        )
    ])

    # Combine both preprocessing steps
    preprocessor = ColumnTransformer(transformers=[
        ("num", numerical_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ])

    return X_train, X_test, y_train, y_test, preprocessor