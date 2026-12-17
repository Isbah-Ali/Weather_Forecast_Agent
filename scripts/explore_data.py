from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "features.csv"
METRICS = (
    "aqi",
    "temp_c",
    "precipitation_1h_mm",
    "precipitation_3h_mm",
    "rain_probability",
    "humidity_pct",
    "uv_index",
    "wind_speed_mps",
    "wind_direction_deg",
)


def main() -> None:
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Feature data not found at {FEATURES_PATH}. "
            "Run `python scripts/run_ingestion.py` first."
        )

    data = pd.read_csv(FEATURES_PATH, parse_dates=["timestamp_utc"])
    if data.empty:
        raise ValueError(f"No observations found in {FEATURES_PATH}.")

    available_metrics = [
        metric
        for metric in METRICS
        if metric in data.columns and data[metric].notna().any()
    ]

    print(f"Loaded {len(data)} hourly snapshots from {FEATURES_PATH}")
    print("\nLatest observations:")
    print(data.tail().to_string(index=False))

    if not available_metrics:
        print("\nNo populated metric columns are available to summarize or plot yet.")
        return

    print("\nMetric summary:")
    print(data[available_metrics].describe().T.to_string())

    figure, axes = plt.subplots(
        len(available_metrics),
        1,
        figsize=(12, 3 * len(available_metrics)),
        sharex=True,
        squeeze=False,
    )
    for axis, metric in zip(axes[:, 0], available_metrics):
        axis.plot(data["timestamp_utc"], data[metric], marker=".")
        axis.set_ylabel(metric)
        axis.grid(True, alpha=0.3)

    figure.tight_layout()
    plot_path = PROJECT_ROOT / "reports" / "eda_metrics.png"
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(plot_path, dpi=150)
    plt.close(figure)
    print(f"\nSaved metric plots to {plot_path}")


if __name__ == "__main__":
    main()
