import pandas as pd

NUMERIC = [
    "LeadTime",
    "StaysInWeekNights",
    "StaysInWeekendNights",
    "TotalGuests",
    "ADR",
    "TotalOfSpecialRequests",
]
BINARY = ["BookingChanged"]
CATEGORICAL = ["MarketSegment"]

SELECTED = NUMERIC + BINARY + CATEGORICAL

# never used as clustering inputs: the target and columns written after the outcome
LEAKY = ["IsCanceled", "ReservationStatus", "ReservationStatusDate"]

RARE_SEGMENTS = ["Complementary", "Aviation"]


def add_engineered(df):
    df = df.copy()
    df["TotalGuests"] = df["Adults"] + df["Children"].fillna(0) + df["Babies"]
    df["BookingChanged"] = (df["BookingChanges"] > 0).astype(int)
    df["MarketSegment"] = df["MarketSegment"].replace(RARE_SEGMENTS, "Other")
    return df


def get_features(df):
    full = add_engineered(df)
    assert not set(SELECTED) & set(LEAKY)
    return full[SELECTED], full