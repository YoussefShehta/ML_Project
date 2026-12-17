import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

def load_regression_data():

    # Load the datasets
    train_data = pd.read_csv("data/train_preprocessed.csv")
    test_data = pd.read_csv("data/test_preprocessed.csv")

    # Select the target variable 
    y_train = train_data["ADR"]
    y_test = test_data["ADR"]

    # Remove columns that should not be used for prediction
    columns_to_drop = [
    "ADR",  #Target leakage: ADR is the value we want to predict
    "IsCanceled", #reveal the reservation's  outcome
    "ReservationStatus", #reveal the reservation's eventual outcome
    "ReservationStatusDate", #reveal the reservation's eventual outcome
    "DepositType", #a customer choosing a non-refundable booking does not necessarily tell us the ADR
    "AssignedRoomType" #Target leakage: may be determined after the initial reservation rather than being known at prediction time
]

    missing_columns = [
        col for col in columns_to_drop
        if col not in train_data.columns or col not in test_data.columns
    ] #If either condition is true add that column name to missing_columns
      #we need consistent feature columns in both datasets

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    # Select input features
    X_train = train_data.drop(columns=columns_to_drop)
    X_test = test_data.drop(columns=columns_to_drop)

    # Identify numerical and categorical features, they need different preprocessings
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
    numerical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")) #replaces missing values
         # median is less affected by the extreme value
    ])

    # Preprocess categorical features
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")) #creates a separate binary column for each category
        #1 means that the observation belongs to that category 0 means it does not
        #handle_unknown="ignore" -> handles an unseen category by representing it with zeros
    ])

    # Combine both preprocessing steps
    preprocessor = ColumnTransformer(transformers=[
        ("num", numerical_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ])

    return X_train, X_test, y_train, y_test, preprocessor