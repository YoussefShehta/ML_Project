
# Imports 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score

# reading the training data
train_bookings = pd.read_csv("data/train_preprocessed.csv")

# keeping the needed columns 
columns_to_keep = [
    "LeadTime",             # Model
    "ArrivalDateMonth",     # Derivation ArrivalMonthSin and ArrivalMonthCos
    "StaysInWeekNights",    # Derivation TotalNights
    "StaysInWeekendNights", # Derivation TotalNights and WeekendNightRatio
    "Adults",               # Derivation= TotalGuests
    "Children",             # Derivation: TotalGuests and HasChildren
    "Babies",               # Derivation: TotalGuests and HasChildren
    "Meal",                 # Model
    "MarketSegment",        # Model
    "CustomerType",         # Model
    "IsRepeatedGuest",      # Model
    "ReservedRoomType",     # Model
    ]

clustering_train_data = train_bookings[columns_to_keep].copy()


# Feature Engineering
def engineer_features(data: pd.DataFrame):
    data = data.copy()
    data["TotalNights"] = data["StaysInWeekNights"] + data["StaysInWeekendNights"]
    data["WeekendNightRatio"] = (data["StaysInWeekendNights"] / data["TotalNights"]).fillna(0)  # 0/0 gives 0
    childrens = data["Children"] + data["Babies"]
    data["TotalGuests"] = data["Adults"] + childrens
    data["HasChildren"] = (childrens > 0).astype(int)

    # Put months on a circle so December and January are close
    month = pd.to_datetime(data["ArrivalDateMonth"].str.strip(), format="%B").dt.month      # January -> Timestamp -> 1
    angle = 2 * np.pi * (month - 1) / 12
    data["ArrivalMonthSin"] = np.sin(angle)
    data["ArrivalMonthCos"] = np.cos(angle)

    # Removing spaces
    for column in ["Meal", "MarketSegment", "CustomerType", "ReservedRoomType"]:
        data[column] = data[column].str.strip() 


    # drop the derivation cols and return
    return data.drop(columns=[
        "StaysInWeekNights",
        "StaysInWeekendNights",
        "Adults",
        "Children",
        "Babies",
        "ArrivalDateMonth",
    ])

feature_step = FunctionTransformer(engineer_features)
# converts a normal Python function into a Scikit-learn transformer.
# allow you to use your own functions inside a Scikit-learn Pipeline.


# Preprocessing and pipelining
log_and_scale = Pipeline([                  # ("name", transformer)
    ("log", FunctionTransformer(np.log1p)),
    ("scale", StandardScaler()),
])

categorical_columns = [
    "Meal",
    "MarketSegment",
    "CustomerType",
    "ReservedRoomType"
    ]

preprocessor = ColumnTransformer([          # ("name", transformer, columns)
    ("log_and_scale", log_and_scale, ["LeadTime", "TotalNights"]),
    ("scale", StandardScaler(), ["TotalGuests"]),
    ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_columns) ]
    , remainder="passthrough")     # ColumnTransformer drops any column that you haven't assigned to a transformer.                 
                                    # passthrough keep these columns


baseline_pipeline = Pipeline([
    ("features", feature_step),
    ("preprocessing", preprocessor),
    ("cluster", AgglomerativeClustering(n_clusters=2, linkage="ward")),
])

# Running the baseline model 
X_sample = clustering_train_data.sample(n=2000, random_state=42)
labels = baseline_pipeline.fit_predict(X_sample) # This doesn't affect X_sample itself

X_processed = baseline_pipeline[:-1].transform(X_sample)

print("Bookings per cluster:")
print(pd.Series(labels).value_counts())
print("Silhouette score:", silhouette_score(X_processed, labels))
print("Davies-Bouldin index:",davies_bouldin_score(X_processed, labels))
