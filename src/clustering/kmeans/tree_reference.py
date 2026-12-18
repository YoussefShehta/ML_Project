import matplotlib.pyplot as plt
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree

from kmeans.predict import load_model, name_clusters
from shared.features import NUMERIC, get_features


def main():
    pre, model, medians, _, out = load_model()
    names = name_clusters(medians)
    X, _ = get_features(pd.read_csv("data/train_preprocessed.csv"))
    labels = model.predict(pre.transform(X))
    tree = DecisionTreeClassifier(max_leaf_nodes=6, random_state=42).fit(X[NUMERIC], labels)

    fig = plt.figure(figsize=(16, 9))
    boxes = plot_tree(tree, feature_names=NUMERIC, class_names=[names[c] for c in tree.classes_],
                      impurity=False, proportion=True, fontsize=10)
    for box in boxes:
        lines = box.get_text().split("\n")
        if len(lines) < 2:
            continue
        question = "<=" in lines[0]
        keep = [l for l in lines if not l.startswith("value") and not (question and l.startswith("class"))]
        box.set_text("\n".join(keep).replace("class = ", "").replace("samples = ", "bookings: "))
        box.get_bbox_patch().set(facecolor="white" if question else "lightgreen")
    plt.title("Reference tree: start at the top, True = left, False = right")
    fig.tight_layout()
    fig.savefig(f"{out}/tree_reference.png", dpi=120)
    print(f"Saved {out}/tree_reference.png")
    plt.show()


if __name__ == "__main__":
    main()