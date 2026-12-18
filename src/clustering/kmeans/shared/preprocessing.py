import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MinMaxScaler,
    OneHotEncoder,
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
)

from shared.features import BINARY, CATEGORICAL, NUMERIC


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Clips each column to its [lower, upper] quantiles learned on train."""

    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.low_ = np.quantile(X, self.lower, axis=0)
        self.high_ = np.quantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features)


def log1p():
    return FunctionTransformer(np.log1p, feature_names_out="one-to-one")


NUMERIC_SCALERS = {
    "standard": lambda: StandardScaler(),
    "robust": lambda: RobustScaler(),
    "log1p": lambda: log1p(),
    "log1p_robust": lambda: Pipeline([("log", log1p()), ("robust", RobustScaler())]),
    "quantile": lambda: QuantileTransformer(
        output_distribution="normal", n_quantiles=1000, random_state=42
    ),
    "minmax": lambda: MinMaxScaler(),
    "clip_yeojohnson": lambda: Pipeline(
        [("clip", QuantileClipper(0.01, 0.99)), ("yj", PowerTransformer(method="yeo-johnson"))]
    ),
}


def build_preprocessor(scaler_name):
    return ColumnTransformer(
        [
            ("num", NUMERIC_SCALERS[scaler_name](), NUMERIC),
            ("bin", "passthrough", BINARY),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ]
    )


def preprocess(scaler_name, X_train, X_test, balance=True):
    """balance=True weights the binary + one-hot blocks by the average numeric
    std (learned on train) so 0/1 columns can't outweigh the numeric ones.
    For standard / yeo-johnson the weight is 1, i.e. nothing changes."""
    pre = build_preprocessor(scaler_name)
    Xtr = pre.fit_transform(X_train)
    weight = 1.0
    if balance:
        weight = float(Xtr[:, : len(NUMERIC)].std(axis=0).mean())
        pre.transformer_weights = {"bin": weight, "cat": weight}
        Xtr = pre.transform(X_train)
    Xte = pre.transform(X_test)
    pre.nonnumeric_weight_ = weight
    return pre, Xtr, Xte