# Implementation and decision report

This is the ongoing project change log. For each code change, record the affected files, what changed, and why the implementation decision was made. Do not put credentials or other secrets in this report.

## 2026-12-15 — Initial Hopsworks Feature Store integration

### Goal

Persist raw observations and engineered features in Hopsworks so scheduled ingestion does not rely on ephemeral runner storage. Keep local CSV copies for development and diagnosis.

### Files changed and decisions

| File | Change and reasoning |
|---|---|
| `src/weather_forecast_agent/config.py` | Added optional Hopsworks project/key settings. Both must be supplied together; allowing both to be absent keeps local development working while making partial configuration an explicit error. |
| `src/weather_forecast_agent/pipeline/feature_store.py` | Added the Hopsworks Python SDK connection and two feature groups: `weather_observations` for source snapshots and `weather_features` for engineered rows. Both use `city` as the entity key and `timestamp_utc` as event time so each hourly sample remains historical. Upserts make retries for the same city/hour idempotent. Online storage is disabled because this first integration is for offline training data, avoiding an unnecessary online store. |
| `src/weather_forecast_agent/pipeline/ingest.py` | After local CSV persistence, sends only the current raw snapshot and latest engineered row to Hopsworks. If credentials are absent, it explicitly reports that only local storage was used; if Hopsworks is configured but writing fails, the error is allowed to surface instead of being hidden. |
| `.env.example` | Added variable names for the Hopsworks project and API key; no secret values are included. |
| `pyproject.toml` | Added the Hopsworks Python SDK dependency. The SDK documentation currently supports Python 3.14, matching this development environment. |
| `README.md` | Documented Hopsworks setup, the required `PROJECT` and `FEATURESTORE` key scopes, and the local-only behavior when credentials are not configured. |
| `tests/unit/test_feature_store.py` | Added an isolated test for row normalization, feature-group metadata, upsert behavior, and connection cleanup without contacting Hopsworks. |

### Validation and limitations

- Automated tests use a mocked Hopsworks SDK and do not require credentials or make network calls.
- A live Feature Store write still needs a Hopsworks project and API key configured in the local `.env`.
- Local CSVs remain available if Hopsworks has not yet been configured.

## 2026-12-16 — Fix Hopsworks Delta-format initialization error

### Observed failure

Running ingestion connected successfully to the Hopsworks project, but failed while initializing a feature group with `Cannot use time_travel_format='DELTA': delta library is not installed.` The installed 5.3.0 client also warned that the remote Hopsworks backend is 5.2.5. On Windows, the `hopsworks[python]` extra does not install Hopsworks' patched `hops-deltalake` package, which is not published for this platform.

### Files changed and decisions

| File | Change and reasoning |
|---|---|
| `pyproject.toml` | Pinned `hopsworks[python]` to 5.2.5 to match the server backend and remove the explicit client/server minor-version mismatch. |
| `src/weather_forecast_agent/pipeline/feature_store.py` | Set both feature groups to Hudi and streaming writes. The Python SDK routes Hudi writes through Hopsworks' server-side materialization job, avoiding a local Delta-RS dependency while preserving time-travel support and hourly event history. Upsert remains enabled so rerunning an hour is intended to be idempotent. |
| `README.md` | Documented the `JOB` and `KAFKA` API-key scopes needed for the streamed Hudi write path, in addition to project and feature-store scopes. |
| `tests/unit/test_feature_store.py` | Added assertions that both groups use Hudi and stream writes, guarding against accidentally restoring the unsupported local Delta path. |

### Validation and limitations

- The original failure was reproduced locally; Hopsworks authentication succeeded before feature-group setup failed.
- Installed Hopsworks client 5.2.5 and confirmed the expected Hudi/stream API arguments; all 8 unit tests pass.
- A live retry confirmed the Delta error is gone and the `weather_observations` feature group was created. Hopsworks then rejected access to the Kafka subject endpoint with HTTP 403 because the API key lacks the `KAFKA` scope; no observation rows were written, and processing did not reach `weather_features`.
- At that point, the next step was to add `KAFKA` (and `JOB`) to the API key and retry; the later user-reported ingestion succeeded, with both materialization jobs finishing successfully. The original feature group was retained.

## 2026-12-16 — Prepare scheduled hourly collection

### Goal

After a successful live Hopsworks ingestion, configure repeatable hourly collection so the project can build enough historical observations before model training.

### Files changed and decisions

| File | Change and reasoning |
|---|---|
| `.github/workflows/hourly_pipeline.yml` | Added an hourly UTC schedule and manual dispatch. The workflow validates required AQICN, OpenWeather, and Hopsworks repository secrets without printing their values, then installs the project and runs the existing ingestion command. Hopsworks is required here because GitHub-hosted runner files are ephemeral. |
| `README.md` | Documented the repository secrets, Hopsworks key scopes, how the schedule activates, and why more history is needed before training. |

### Validation and limitations

- Refreshed EDA from the current local feature table: 7 snapshots are present, including a long gap and missing weather data in some rows.
- `python -m pytest tests/unit` passed (8 tests).
- The subsequent live ingestion output reported successful Hopsworks materialization for both feature groups and fresh AQI/weather data.
- The workflow requires the five documented repository secrets and becomes active for scheduled runs only after it is present on the default branch. A GitHub-hosted run has not yet been triggered from this workspace.
