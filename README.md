## First step: collect and engineer observations

The repeatable pipeline lives in `src/weather_forecast_agent`; `scripts/explore_data.py` is the command-line EDA tool.

1. Copy the variable names from `.env.example` into the existing local `.env`, then fill in your AQICN token, the UID of the live station, and your OpenWeather key. Never commit `.env` or paste keys into chat.
2. Create a Hopsworks project and an API key with the `PROJECT` and `FEATURESTORE` scopes. Add the project name and key as `HOPSWORKS_PROJECT` and `HOPSWORKS_API_KEY` in `.env`. Leave both blank to run with local CSV storage only.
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

The pipeline keeps source observation timestamps separately from the hourly snapshot timestamp. Old or future-dated source readings are marked stale and excluded from features; they are never relabeled as current. For short gaps, features use past-only forward fill for up to two hours and add a `*_was_imputed` indicator; longer gaps remain missing. OpenWeather values are requested in metric units. Its current-weather endpoint does not supply UV index or rain probability, so those fields remain unavailable until a forecast-capable source is added. Existing local variable names `AQICN_API` and `OpenWeather_API` are also accepted.