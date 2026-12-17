## First step: collect and engineer observations

The repeatable pipeline lives in `src/weather_forecast_agent`; `scripts/explore_data.py` is the command-line EDA tool.

1. Copy the variable names from `.env.example` into the existing local `.env`, then fill in your AQICN token, the UID of the live station, and your OpenWeather key. Never commit `.env` or paste keys into chat.
2. Create a Hopsworks project and an API key with the `PROJECT`, `FEATURESTORE`, `JOB`, and `KAFKA` scopes. Add the project name and key as `HOPSWORKS_PROJECT` and `HOPSWORKS_API_KEY` in `.env`. Leave both blank to run with local CSV storage only.
3. From the repository root, install the project and analysis/test tools:

   ```powershell
   python -m pip install -r requirements.txt
   ```

4. Fetch one snapshot, build the feature table, and upsert the latest raw and engineered rows to Hopsworks when configured:

   ```powershell
   python scripts/run_ingestion.py
   ```

5. Explore collected data and generate metric summaries plus `reports/eda_metrics.png`:

   ```powershell
   python scripts/explore_data.py
   ```

6. Run the focused tests:

   ```powershell
   python -m pytest tests/unit
   ```

## Scheduled data collection

The `Hourly weather ingestion` GitHub Actions workflow collects one snapshot at the start of each UTC hour and writes it to Hopsworks. It can also be started manually with `workflow_dispatch`. Scheduled runs begin after the workflow is present on the repository's default branch; GitHub may delay scheduled jobs during high load.

Before running it, add these repository secrets under **Settings → Secrets and variables → Actions**:

- `AQICN_TOKEN`
- `AQICN_STATION_UID`
- `OPENWEATHER_API_KEY`
- `HOPSWORKS_PROJECT`
- `HOPSWORKS_API_KEY`

The Hopsworks key needs the `PROJECT`, `FEATURESTORE`, `JOB`, and `KAFKA` scopes. The workflow fails before ingestion if any required secret is missing, and it does not print secret values. Local runner files are ephemeral, so Hopsworks is required for scheduled snapshots to persist.

The current local dataset contains only a few snapshots and has gaps; keep collecting before training or evaluating a forecasting model.

The pipeline keeps source observation timestamps separately from the hourly snapshot timestamp. Old or future-dated source readings are marked stale and excluded from features; they are never relabeled as current. For short gaps, features use past-only forward fill for up to two hours and add a `*_was_imputed` indicator; longer gaps remain missing. OpenWeather values are requested in metric units. Its current-weather endpoint does not supply UV index or rain probability, so those fields remain unavailable until a forecast-capable source is added. Existing local variable names `AQICN_API` and `OpenWeather_API` are also accepted.