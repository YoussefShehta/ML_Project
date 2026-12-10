from sklearn import set_config
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline

from src.regression.regression_preprocessing import load_regression_data


PCA_VARIANCE_TARGET = 0.95

set_config(working_memory=256)

X_train, X_test, y_train, y_test, preprocessor = load_regression_data(
    scale_numeric=True,
    dense_output=True
)

models = {
    "Linear Regression": LinearRegression(),
    "KNN": KNeighborsRegressor(algorithm="brute", n_jobs=-1)
}

pca_summary = None

for model_name, estimator in models.items():
    for use_pca in (False, True):
        steps = [("preprocessor", clone(preprocessor))]
        if use_pca:
            steps.append(
                ("pca", PCA(n_components=PCA_VARIANCE_TARGET, svd_solver="full"))
            )
        steps.append(("regressor", clone(estimator)))
        model = Pipeline(steps=steps)

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        rmse = mean_squared_error(y_test, predictions) ** 0.5
        r2 = r2_score(y_test, predictions)
        variant = "with PCA" if use_pca else "without PCA"
        print(f"{model_name} ({variant}): ")
        print(f"MAE={mae:.3f}")
        print(f"RMSE={rmse:.3f}")
        print(f"R2={r2:.3f}","\n")

        if use_pca and pca_summary is None:
            pca = model.named_steps["pca"]
            pca_summary = (
                pca.n_components_,
                pca.explained_variance_ratio_.sum()
            )

if pca_summary is not None:
    component_count, explained_variance = pca_summary
    print(
        f"PCA retained {component_count} components to explain "
        f"{explained_variance:.1%} of training-feature variance "
        f"(target: {PCA_VARIANCE_TARGET:.0%})."
    )
