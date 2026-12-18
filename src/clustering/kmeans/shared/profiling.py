import pandas as pd

from shared.features import NUMERIC

SUMMER = ["June", "July", "August"]


def _share(s, value):
    return (s == value).mean() * 100


def _top(s):
    vc = s.value_counts(normalize=True)
    return f"{vc.index[0]} ({vc.iloc[0] * 100:.0f}%)"


def describe_clusters(full_df, labels):
    """What each cluster is made of (selected numeric features, medians)."""
    d = full_df.assign(Cluster=labels)
    out = d.groupby("Cluster")[NUMERIC].median()
    out["BookingChanged_%"] = d.groupby("Cluster")["BookingChanged"].mean() * 100
    out["top_MarketSegment"] = d.groupby("Cluster")["MarketSegment"].agg(_top)
    return out.round(1)


def profile_clusters(full_df, labels):
    """Profiles clusters with IsCanceled and features NOT used for clustering."""
    d = full_df.assign(Cluster=labels)
    g = d.groupby("Cluster")
    overall_cancel = d["IsCanceled"].mean()

    prof = pd.DataFrame(
        {
            "size": g.size(),
            "share_%": g.size() / len(d) * 100,
            "cancel_rate_%": g["IsCanceled"].mean() * 100,
            "cancel_lift": g["IsCanceled"].mean() / overall_cancel,
            "share_of_all_cancels_%": g["IsCanceled"].sum() / d["IsCanceled"].sum() * 100,
            "non_refund_%": g["DepositType"].apply(_share, "Non Refund"),
            "transient_%": g["CustomerType"].apply(_share, "Transient"),
            "repeat_guest_%": g["IsRepeatedGuest"].mean() * 100,
            "prev_cancel_%": g["PreviousCancellations"].apply(lambda s: (s > 0).mean() * 100),
            "parking_%": g["RequiredCarParkingSpaces"].apply(lambda s: (s > 0).mean() * 100),
            "waitlist_%": g["DaysInWaitingList"].apply(lambda s: (s > 0).mean() * 100),
            "summer_%": g["ArrivalDateMonth"].apply(lambda s: s.isin(SUMMER).mean() * 100),
            "top_customer_type": g["CustomerType"].agg(_top),
            "top_channel": g["DistributionChannel"].agg(_top),
            "top_meal": g["Meal"].agg(_top),
            "top_country": g["Country"].agg(_top),
        }
    )
    return prof.round(2)


def cancel_spread(full_df, labels):
    """Canceled vs not-canceled counts per cluster."""
    d = full_df.assign(Cluster=labels)
    ct = pd.crosstab(d["Cluster"], d["IsCanceled"], margins=True)
    ct.columns = ["not_canceled", "canceled", "total"]
    ct["cancel_rate_%"] = (ct["canceled"] / ct["total"] * 100).round(1)
    return ct