import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def load_regression_data(scale_numeric=False, dense_output=False):

    # Load the preprocessed train/test CSV files. The function keeps train and
    # test data separate so preprocessing is fitted only from training values.
    train_data = pd.read_csv("data/train_preprocessed.csv")
    test_data = pd.read_csv("data/test_preprocessed.csv")

    

    # ADR is the continuous target to predict.
    y_train = train_data["ADR"]
    y_test = test_data["ADR"]

    # Drop the target and columns that would leak outcomes or identify
    # reservation status. These fields are not valid predictors for ADR.
    columns_to_drop = [
    "ADR", #Target leakage: ADR is the value we want to predict
    "IsCanceled", #reveal the reservation's  outcome
    "ReservationStatus", #reveal the reservation's eventual outcome
    "ReservationStatusDate", #reveal the reservation's eventual outcome
    "DepositType", #malhash 3elaka be ADR prediction
    "AssignedRoomType" #Target leakage: may be determined after the initial reservation
]

    missing_columns = [
        col for col in columns_to_drop
        if col not in train_data.columns or col not in test_data.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    # Keep all remaining columns as model inputs.
    X_train = train_data.drop(columns=columns_to_drop)
    X_test = test_data.drop(columns=columns_to_drop)

    # Identify feature types from the training schema. This determines which
    # imputation and encoding transformations are applied.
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

    # Numerical preprocessing: median imputation handles missing values.
    # Standardization is optional because tree models are scale-invariant,
    # while distance-based models such as KNN require comparable feature scales.
    numerical_steps = [
        ("imputer", SimpleImputer(strategy="median")) #meadian byt2sar bel outliers a2l mn el mean
    ]
    if scale_numeric:
        numerical_steps.append(("scaler", StandardScaler())) #mean close to 0 and std close to 1,
    numerical_transformer = Pipeline(steps=numerical_steps)  #lw 3ndna col with sale kbeer 0:1000 
                                            #w col with scale 0:5 el col el kbeer hy8aty 3la el distance 
    # Categorical preprocessing: unseen or missing categories are represented
    # by a constant value, then one-hot encoded into binary indicator columns.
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

    # Apply the appropriate transformer to each feature group in one object.
    # ColumnTransformer preserves feature-group separation and prevents the
    # categorical encoder from receiving numerical columns.
    preprocessor = ColumnTransformer(transformers=[
        ("num", numerical_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ])

    return X_train, X_test, y_train, y_test, preprocessor