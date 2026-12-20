import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

from weather_forecast_agent.training.dataset import TargetDataset
from weather_forecast_agent.training.evaluate import ModelResult, regression_metrics


def _select_exogenous_features(dataset: TargetDataset) -> tuple[str, ...]:
    numeric_train = dataset.train_x.astype("float64")
    nonconstant_columns = numeric_train.columns[
        numeric_train.nunique(dropna=True) > 1
    ]
    numeric_train = numeric_train.loc[:, nonconstant_columns]
    if numeric_train.empty:
        raise ValueError(
            f"No varying SARIMAX predictors are available for {dataset.target}."
        )
    target_correlations = numeric_train.corrwith(dataset.train_y).abs().fillna(0.0)
    feature_correlations = numeric_train.corr().fillna(0.0).abs()
    ranked_features = target_correlations.sort_values(
        ascending=False,
        kind="stable",
    ).index
    selected: list[str] = []
    feature_limit = min(12, max(1, len(dataset.train_y) // 10))
    for column in ranked_features:
        if all(feature_correlations.loc[column, chosen] < 0.98 for chosen in selected):
            selected.append(column)
        if len(selected) == feature_limit:
            break
    if not selected:
        raise ValueError(
            f"No usable SARIMAX predictors are available for {dataset.target}."
        )
    return tuple(selected)


def train_sarimax(dataset: TargetDataset) -> ModelResult:
    feature_columns = _select_exogenous_features(dataset)
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = StandardScaler()
    train_x = scaler.fit_transform(
        imputer.fit_transform(dataset.train_x.loc[:, feature_columns])
    )
    validation_x = scaler.transform(
        imputer.transform(dataset.validation_x.loc[:, feature_columns])
    )
    forecast_x = (
        scaler.transform(
            imputer.transform(dataset.forecast_x.loc[:, feature_columns])
        )
        if not dataset.forecast_x.empty
        else np.empty((0, train_x.shape[1]), dtype="float64")
    )

    fitted_model = SARIMAX(
        endog=dataset.train_y.to_numpy(dtype="float64"),
        exog=train_x,
        order=(0, 0, 0),
        trend="c",
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False, maxiter=500, method="powell")
    if not fitted_model.mle_retvals.get("converged", False):
        raise RuntimeError(f"SARIMAX training did not converge for {dataset.target}.")

    validation_predictions = np.asarray(
        fitted_model.get_forecast(
            steps=len(dataset.validation_y),
            exog=validation_x,
        ).predicted_mean,
        dtype="float64",
    )
    forecast_predictions = (
        np.asarray(
            fitted_model.get_forecast(
                steps=len(forecast_x),
                exog=forecast_x,
            ).predicted_mean,
            dtype="float64",
        )
        if len(forecast_x)
        else np.empty(0, dtype="float64")
    )
    model_bundle = {
        "model": fitted_model,
        "imputer": imputer,
        "scaler": scaler,
        "feature_columns": feature_columns,
        "order": (0, 0, 0),
    }
    return ModelResult(
        family="sarimax",
        model=model_bundle,
        validation_predictions=validation_predictions,
        forecast_predictions=forecast_predictions,
        validation_metrics=regression_metrics(
            dataset.validation_y,
            validation_predictions,
        ),
    )