from dataclasses import dataclass
from typing import Optional, Union

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


@dataclass
class KMeansConfig:
    n_clusters: int = 4
    init: str = "k-means++"
    n_init: int = 10
    max_iter: int = 300
    random_state: int = 42
    pca_components: Optional[Union[int, float]] = None  # e.g. 0.90 = keep 90% variance


class KMeansModel:
    def __init__(self, config):
        self.config = config
        self.pca = None
        self.kmeans = None

    def _reduce(self, X, fit=False):
        if self.pca is None:
            return X
        return self.pca.fit_transform(X) if fit else self.pca.transform(X)

    def fit(self, X):
        cfg = self.config
        if cfg.pca_components:
            self.pca = PCA(n_components=cfg.pca_components, random_state=cfg.random_state)
        Z = self._reduce(X, fit=True)
        self.kmeans = KMeans(
            n_clusters=cfg.n_clusters,
            init=cfg.init,
            n_init=cfg.n_init,
            max_iter=cfg.max_iter,
            random_state=cfg.random_state,
        ).fit(Z)
        return self

    def space(self, X):
        """The space K-Means actually clusters in (after PCA if used)."""
        return self._reduce(X)

    def predict(self, X):
        return self.kmeans.predict(self._reduce(X))

    @property
    def labels_(self):
        return self.kmeans.labels_

    @property
    def inertia_(self):
        return self.kmeans.inertia_

    @property
    def n_dims(self):
        return self.pca.n_components_ if self.pca is not None else self.kmeans.n_features_in_


def make_and_fit(X_train, **config):
    return KMeansModel(KMeansConfig(**config)).fit(X_train)