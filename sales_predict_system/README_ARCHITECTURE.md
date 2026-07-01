# Sales Predict System Architecture

## 1. Request Flow

The runtime path is:

1. `app.py`
2. `config.py`
3. `web/app_factory.py`
4. `web/routes/*`
5. `services/*`
6. `pipeline.py`
7. `ml/*`
8. `db.py`
9. `templates/*` / `static/*`

This means HTTP handling, business orchestration, model logic, and data access are now separated.

## 2. Web Layer

- `config.py`
  Shared app-level paths and scheduler settings used by Flask setup and training orchestration.
- `web/app_factory.py`
  Creates the Flask app, binds templates/static folders, registers blueprints, and enforces login.
- `web/routes/auth_routes.py`
  Login, logout, and homepage rendering.
- `web/routes/admin_routes.py`
  Admin settings, user management, model training, sync/backfill, and train status.
- `web/routes/prediction_routes.py`
  Store forecast, category forecast, and SKU forecast endpoints.
- `web/routes/annotation_routes.py`
  Anomaly submission and annotation pages.
- `web/routes/report_routes.py`
  Daily AI report endpoints.

## 3. Service Layer

- `services/settings_service.py`
  Application settings and default values.
- `services/auth_service.py`
  Authentication, authorization, and user CRUD helpers.
- `services/asset_service.py`
  Lazy loading and in-memory caching of trained models.
- `services/training_service.py`
  Training orchestration, progress tracking, and daily scheduler.
- `services/prediction_service.py`
  Prediction snapshots, anomaly storage, and LLM commentary.
- `services/report_service.py`
  Daily report data extraction and AI summary generation.

## 4. ML Layer

- `ml/config.py`
  Central model paths, training hyperparameters, and shared constants.
- `ml/common.py`
  Shared data loaders, weather/holiday utilities, store mapping, and public helpers.
- `ml/store.py`
  Store-level sales model training and tomorrow-feature generation.
- `ml/category.py`
  Category-level GMV model training and category forecast payload generation.
- `ml/sku.py`
  Main SKU V2 training and prediction flow.
- `ml/sku_legacy.py`
  Deprecated SKU compatibility path kept for older helpers and backtest utilities.
- `ml/legacy_pipeline_impl.py`
  Compatibility shim only. It re-exports the split modules and should not hold new business logic.

## 5. Public ML API

`pipeline.py` is the stable facade used by the web and service layers.

Currently exported:

- `HOLIDAY_CHOICES`
- `build_tomorrow_features`
- `fetch_order_amount_range`
- `get_feature_importance`
- `get_store_list_from_db`
- `get_store_map`
- `get_store_sales_presets`
- `load_category_model_and_cache`
- `load_model_and_cache`
- `load_sku_model_v2`
- `make_category_forecast_payload`
- `make_prediction_payload`
- `predict_sku_next_day_v2`
- `run_daily_backfill_jobs`
- `seconds_until_next_run`
- `train_and_cache`
- `train_category_and_cache`
- `train_sku_and_cache_v2`

Anything outside this list should be treated as internal implementation detail.

## 6. Persistence

- `db.py`
  Shared SQLAlchemy connection entrypoint.
- `models/*.cbm`
  Trained CatBoost model binaries.
- `models/*metadata.json`
  Model metadata and feature configuration.
- `models/*cache.pkl`
  Cached training datasets and lookup data.

## 7. Maintenance Rules

- New routes go into `web/routes/`.
- New orchestration logic goes into `services/`.
- New model/data logic goes into `ml/`.
- Shared project paths and scheduler settings go into `config.py`.
- New code should depend on `pipeline.py` or explicit `ml/*` modules, not on `legacy_pipeline_impl.py`.
- No new feature work should be added to `sku_legacy.py`.

## 8. Self Check

Run this before or after larger refactors:

```bash
python3 scripts/self_check.py
```

It validates:

- required project files still exist
- all Python files can be compiled
- `pipeline.py` still exposes the expected public API
