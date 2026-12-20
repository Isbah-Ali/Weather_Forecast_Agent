from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from weather_forecast_agent.training.dataset import (
    SEQUENCE_LENGTH_HOURS,
    TargetDataset,
)
from weather_forecast_agent.training.evaluate import ModelResult, regression_metrics


class WeatherLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 32) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        sequence_output, _ = self.lstm(inputs)
        return self.output(sequence_output[:, -1, :]).squeeze(-1)


def _sequences(
    dataset: TargetDataset,
    timestamps: pd.DatetimeIndex,
    preprocessor: Pipeline,
    skip_incomplete: bool = False,
) -> np.ndarray:
    transformed_history = preprocessor.transform(dataset.feature_history)
    history_index = pd.DatetimeIndex(dataset.feature_history.index)
    sequences = []
    for timestamp in timestamps:
        expected_times = pd.date_range(
            end=timestamp,
            periods=SEQUENCE_LENGTH_HOURS,
            freq="h",
        )
        positions = history_index.get_indexer(expected_times)
        if (positions < 0).any():
            if skip_incomplete:
                continue
            missing_times = expected_times[positions < 0]
            raise ValueError(
                f"Missing hourly LSTM history at {timestamp}: "
                f"{missing_times.tolist()}"
            )
        sequences.append(transformed_history[positions])
    return np.asarray(sequences, dtype="float32")


def _predict(model: WeatherLSTM, sequences: np.ndarray) -> np.ndarray:
    if len(sequences) == 0:
        return np.empty(0, dtype="float64")
    model.eval()
    with torch.inference_mode():
        predictions = model(torch.from_numpy(sequences)).cpu().numpy()
    return np.asarray(predictions, dtype="float64")


def train_lstm(
    dataset: TargetDataset,
    random_state: int = 42,
    epochs: int = 20,
    patience: int = 5,
) -> ModelResult:
    if epochs < 1 or patience < 1:
        raise ValueError("epochs and patience must be positive.")
    torch.manual_seed(random_state)
    np.random.seed(random_state)

    preprocessor = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]
    )
    preprocessor.fit(dataset.train_x)
    train_sequences = _sequences(dataset, dataset.train_timestamps, preprocessor)
    validation_sequences = _sequences(
        dataset,
        dataset.validation_timestamps,
        preprocessor,
    )
    forecast_sequences = _sequences(
        dataset,
        dataset.forecast_timestamps,
        preprocessor,
        skip_incomplete=True,
    )

    model = WeatherLSTM(input_size=train_sequences.shape[2])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_function = nn.MSELoss()
    generator = torch.Generator().manual_seed(random_state)
    training_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(train_sequences),
            torch.from_numpy(dataset.train_y.to_numpy(dtype="float32")),
        ),
        batch_size=64,
        shuffle=True,
        generator=generator,
    )
    validation_tensor = torch.from_numpy(validation_sequences)
    validation_targets = torch.from_numpy(
        dataset.validation_y.to_numpy(dtype="float32")
    )

    best_loss = float("inf")
    best_state: dict[str, Any] | None = None
    epochs_without_improvement = 0
    for _ in range(epochs):
        model.train()
        for batch_x, batch_y in training_loader:
            optimizer.zero_grad()
            loss = loss_function(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.inference_mode():
            validation_loss = float(
                loss_function(model(validation_tensor), validation_targets).item()
            )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = {
                name: value.detach().clone()
                for name, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    if best_state is None:
        raise RuntimeError("LSTM training did not produce a validation checkpoint.")
    model.load_state_dict(best_state)
    validation_predictions = _predict(model, validation_sequences)
    forecast_predictions = _predict(model, forecast_sequences)
    model_bundle = {
        "state_dict": {
            name: value.detach().cpu()
            for name, value in model.state_dict().items()
        },
        "input_size": train_sequences.shape[2],
        "hidden_size": 32,
        "lookback_hours": SEQUENCE_LENGTH_HOURS,
        "preprocessor": preprocessor,
        "feature_columns": dataset.feature_columns,
    }
    return ModelResult(
        family="pytorch_lstm",
        model=model_bundle,
        validation_predictions=validation_predictions,
        forecast_predictions=forecast_predictions,
        validation_metrics=regression_metrics(
            dataset.validation_y,
            validation_predictions,
        ),
    )