import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from weather_forecast_agent.training.dataset import TargetDataset
from weather_forecast_agent.training.evaluate import ModelResult, regression_metrics


def train_random_forest(
    dataset: TargetDataset,
    random_state: int = 42,
) -> ModelResult:
    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=200,
                    min_samples_leaf=2,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(dataset.train_x, dataset.train_y)
    validation_predictions = model.predict(dataset.validation_x)
    forecast_predictions = (
        model.predict(dataset.forecast_x)
        if not dataset.forecast_x.empty
        else np.empty(0, dtype="float64")
    )
    return ModelResult(
        family="random_forest",
        model=model,
        validation_predictions=np.asarray(validation_predictions, dtype="float64"),
        forecast_predictions=np.asarray(forecast_predictions, dtype="float64"),
        validation_metrics=regression_metrics(
            dataset.validation_y,
            validation_predictions,
        ),
    )