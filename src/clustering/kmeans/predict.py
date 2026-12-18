import glob
import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree

from shared.features import NUMERIC, get_features

SEGMENTS = ["Online TA", "Offline TA/TO", "Groups", "Direct", "Corporate"]


def load_model():
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "final")
    paths = [f"{folder}/kmeans_tuned.joblib", "artifacts/clustering_KMeans.joblib"]
    paths = [p for p in paths if os.path.exists(p)]
    if not paths:
        raise SystemExit("No saved model. Run this first: python -m kmeans.kmeans_final")
    saved = joblib.load(paths[0])
    medians = pd.read_csv(f"{folder}/cluster_medians.csv", index_col=0)
    profile = pd.read_csv(f"{folder}/cluster_profile.csv", index_col=0)
    return saved["preprocessor"], saved["model"], medians, profile, folder


def name_clusters(medians):
    names = {c: "Typical couples" for c in medians.index}
    names[medians["TotalOfSpecialRequests"].idxmax()] = "Special requests"
    names[medians["TotalGuests"].idxmin()] = "Solo, last minute"
    names[medians["TotalGuests"].idxmax()] = "3+ guests, high price"
    names[medians["LeadTime"].idxmax()] = "Early planners"
    return names


def ask(text, low, high, kind=int):
    while True:
        try:
            value = kind(input(f"{text} ({low}-{high}): "))
            if low <= value <= high:
                return value
        except ValueError:
            pass
        print("  Not valid, try again")


def ask_booking():
    booking = {
        "LeadTime": ask("Days booked in advance", 0, 700),
        "StaysInWeekNights": ask("Week nights", 0, 30),
        "StaysInWeekendNights": ask("Weekend nights", 0, 15),
        "Adults": ask("Adults", 1, 4),
        "Children": ask("Children", 0, 3),
        "Babies": ask("Babies", 0, 2),
        "ADR": ask("Price per night", 0, 500, float),
        "TotalOfSpecialRequests": ask("Special requests", 0, 5),
        "BookingChanges": 0,  # a new booking has no changes yet
    }
    for i, s in enumerate(SEGMENTS, 1):
        print(f"  {i}. {s}")
    booking["MarketSegment"] = SEGMENTS[ask("Market segment", 1, len(SEGMENTS)) - 1]
    return booking


def predict(booking, pre, model):
    X, _ = get_features(pd.DataFrame([booking]))
    X = pre.transform(X)
    point = model.space(X)
    return int(model.predict(X)[0]), point[0], model.kmeans.transform(point)[0]


def plot_prediction(space, labels, names, point, cluster, distances, out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 6))
    for c in names:
        m = labels == c
        a.scatter(space[m, 0], space[m, 1], s=4, alpha=0.3, label=names[c], color=f"C{c}")
    a.scatter(*point[:2], marker="*", s=500, color="yellow", edgecolor="black", label="New booking")
    a.set(title="Where the new booking lands", xlabel="PC1", ylabel="PC2")
    a.legend(loc="upper right")
    b.barh([names[c] for c in names], [distances[c] for c in names],
           color=["red" if c == cluster else "lightgray" for c in names])
    b.set(title="Distance to each cluster center (shortest wins)", xlabel="Distance")
    fig.tight_layout()
    fig.savefig(f"{out}/prediction.png", dpi=120)


def plot_rules(X, labels, names, booking, out):
    tree = DecisionTreeClassifier(max_leaf_nodes=6, random_state=42).fit(X[NUMERIC], labels)
    row, _ = get_features(pd.DataFrame([booking]))
    row = row[NUMERIC]
    path = list(tree.decision_path(row).indices)
    guess = int(tree.predict(row)[0])

    print("\nDecision tree path:")
    t = tree.tree_
    for node in path:
        if t.children_left[node] != -1:
            feature = NUMERIC[t.feature[node]]
            value = row[feature].iloc[0]
            answer = "yes" if value <= t.threshold[node] else "no"
            print(f"  {feature} = {value:g}, is it <= {t.threshold[node]:g}? {answer}")
    print(f"  Tree says: {names[guess]}")

    fig = plt.figure(figsize=(16, 9))
    boxes = plot_tree(tree, feature_names=NUMERIC, class_names=[names[c] for c in tree.classes_],
                      impurity=False, proportion=True, node_ids=True, fontsize=9)
    for box in boxes:
        text = box.get_text()
        if not text.startswith("node #"):
            continue
        first, rest = text.split("\n", 1)
        lines = [line for line in rest.split("\n") if not line.startswith("value")]
        box.set_text("\n".join(lines))
        if int(first.replace("node #", "")) in path:
            box.get_bbox_patch().set(facecolor="yellow", edgecolor="red", linewidth=3)
    plt.title(f"Path of the new booking: {names[guess]}")
    fig.tight_layout()
    fig.savefig(f"{out}/cluster_rules.png", dpi=120)
    return tree


def main():
    pre, model, medians, profile, out = load_model()
    names = name_clusters(medians)
    booking = ask_booking()
    cluster, point, distances = predict(booking, pre, model)

    print(f"\nCluster {cluster}: {names[cluster]}")
    print(f"Share of bookings: {profile.loc[cluster, 'share_%']:.1f}%")
    print(f"Past cancel rate of this group: {profile.loc[cluster, 'cancel_rate_%']:.1f}%")

    X, _ = get_features(pd.read_csv("data/train_preprocessed.csv"))
    Z = pre.transform(X)
    labels = model.predict(Z)
    plot_prediction(model.space(Z), labels, names, point, cluster, distances, out)
    tree = plot_rules(X, labels, names, booking, out)
    test, _ = get_features(pd.read_csv("data/test_preprocessed.csv"))
    match = tree.score(test[NUMERIC], model.predict(pre.transform(test))) * 100
    print(f"Decision tree matches K-Means on {match:.1f}% of test bookings")
    print(f"Plots saved in {out}")
    plt.show()


if __name__ == "__main__":
    main()
