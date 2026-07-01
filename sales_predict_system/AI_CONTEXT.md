# AI Context For New Chats

## 1. Project Summary

This project is a Flask-based retail sales prediction system for fresh-food stores.

Core goals:

- predict next-day store sales
- predict next-day category GMV after store total is confirmed
- predict next-day SKU sales volume
- allow admins to manage users, database config, model training, and master data
- generate daily operation reports with DeepSeek
- collect anomaly annotations for prediction review

This is not a generic demo app. It is tightly coupled to Chinese retail order data and Chinese-named database tables.

## 2. Real Stack

- Backend: Flask 3
- Data processing: pandas, numpy
- ML: CatBoostRegressor, scikit-learn metrics
- DB access: SQLAlchemy + PyMySQL
- Database: MySQL is the real target
- LLM integration: DeepSeek Chat API
- Templates: Jinja2 server-rendered HTML
- Frontend assets: plain templates + static files, no frontend framework

Important:

- Some comments or old naming still mention "SQLite", but the actual runtime code is written for MySQL.
- SQL uses MySQL syntax such as `AUTO_INCREMENT`, `ON DUPLICATE KEY`, `information_schema`, `DATE_SUB`.

## 3. Entry And Runtime

Main entry:

- `app.py` creates the Flask app via `web.create_app()`

App factory:

- `web/app_factory.py`
  - binds templates/static folders
  - registers all blueprints
  - enforces login in `before_request`
  - injects current user into templates
  - starts the background backfill scheduler

Config:

- `config.py`
  - `BASE_DIR`, `TEMPLATE_DIR`, `STATIC_DIR`, `MODELS_DIR`
  - `TRAIN_PROGRESS_PATH`
  - `RUNTIME_SETTINGS_PATH`
  - scheduled backfill target hour/minute

Run command:

```bash
cd sales_predict_system
python3 app.py
```

Default port:

- `5011`

## 4. Directory Map

- `app.py`: runtime entry
- `config.py`: filesystem paths and scheduler config
- `db.py`: shared database connection and query helpers
- `pipeline.py`: stable ML facade used by web/services
- `web/`: Flask app factory and routes
- `services/`: business orchestration and app services
- `ml/`: model training, feature engineering, prediction logic
- `templates/`: server-rendered pages
- `static/`: images and frontend assets
- `models/`: trained CatBoost models, metadata, caches, training progress
- `scripts/self_check.py`: compile/API self-check script

## 5. Layered Architecture

The intended request flow is:

1. route in `web/routes/*`
2. service in `services/*`
3. stable ML API in `pipeline.py`
4. implementation in `ml/*`
5. database via `db.py`
6. render via `templates/*`

Practical rule:

- web layer handles HTTP and page/API responses
- service layer handles orchestration and persistence rules
- ml layer handles dataset loading, features, training, prediction
- `pipeline.py` is the public ML boundary

## 6. Main Web Modules

- `web/routes/auth_routes.py`
  - login/logout
  - homepage
  - model readiness display
  - store preset API

- `web/routes/admin_routes.py`
  - user management
  - admin settings
  - database URL update
  - sync/update store/product/category master data
  - trigger training
  - trigger backfill
  - training progress page/json

- `web/routes/prediction_routes.py`
  - store-level prediction
  - category-level prediction
  - SKU prediction page and JSON run endpoint

- `web/routes/annotation_routes.py`
  - save anomaly annotations
  - list annotations
  - seed test annotations

- `web/routes/report_routes.py`
  - daily report page
  - daily report generation API

## 7. Service Responsibilities

- `services/auth_service.py`
  - user CRUD
  - login verification
  - current user / admin checks

- `services/settings_service.py`
  - initializes auth/settings tables
  - stores admin password
  - stores DeepSeek API key
  - stores LLM prompt template

- `services/asset_service.py`
  - in-memory cache for store/category/SKU model assets

- `services/training_service.py`
  - async threaded training job
  - training progress JSON
  - daily scheduler loop

- `services/prediction_service.py`
  - save store prediction snapshots
  - anomaly detection candidates
  - annotation persistence
  - LLM advice for prediction page

- `services/report_service.py`
  - fetch daily report aggregates from MySQL
  - compose DeepSeek prompt
  - generate the final daily report

- `services/store_service.py`
  - maintain `store_master`
  - sync discovered stores from order data
  - control train/predict enable flags

- `services/product_service.py`
  - maintain `product_master`
  - sync product master from `订单明细.商品条码`
  - sync `unit_price` into `product_master` from order data
  - control train/predict/eval product filters

- `services/category_service.py`
  - maintain `category_master`
  - control train/predict/eval category filters

## 8. ML Modules

- `ml/common.py`
  - shared loaders and normalization
  - loads weather / holiday / order-derived data
  - store code mapping
  - common helper functions

- `ml/store.py`
  - store-level T+1 sales model
  - trains CatBoost on daily store sales features
  - builds tomorrow feature row for prediction

- `ml/category.py`
  - category-level T+1 GMV model
  - predicts category GMV split after store total is known
  - raw category predictions are rescaled to the confirmed store total before rendering

- `ml/sku.py`
  - SKU-level V2 model
  - predicts next-day and multi-day SKU sales
  - builds trend payload for SKU detail charting
  - attaches SKU GMV estimates using `product_master.unit_price` first, category fallback second
  - supports drill-down category GMV constraint as a post-process, not as a model feature

- `ml/sku_legacy.py`
  - legacy compatibility code
  - do not add new feature work here unless absolutely necessary

- `ml/legacy_pipeline_impl.py`
  - compatibility shim
  - should not become a new logic center

## 9. Public ML API Boundary

When app/service code needs ML logic, prefer importing from `pipeline.py`, not directly from deep internals.

Current public API includes:

- store model: `train_and_cache`, `load_model_and_cache`, `build_tomorrow_features`, `make_prediction_payload`
- category model: `train_category_and_cache`, `load_category_model_and_cache`, `make_category_forecast_payload`
- sku model: `train_sku_and_cache_v2`, `load_sku_model_v2`, `predict_sku_multi_day_v2`, `predict_sku_next_day_v2`, `build_sku_trend_map_v2`
- shared helpers: `get_store_list_from_db`, `get_store_map`, `get_store_sales_presets`, `fetch_order_amount_range`, `get_feature_importance`
- scheduler/backfill: `run_daily_backfill_jobs`, `seconds_until_next_run`

## 10. Data And Persistence

Key runtime tables created/used by the app:

- `auth_users`: login users, hashed passwords, admin flag
- `app_settings`: admin password, DeepSeek API key, prompt template
- `store_master`: store code/name and enable flags
- `product_master`: product barcode/name/category/unit_price and enable flags
- `category_master`: category enable flags
- `store_predictions`: saved store prediction snapshots
- `sales_annotations`: prediction anomaly annotations

Core business source tables expected in MySQL:

- `订单明细`: main sales/order fact table
- `weather`: daily weather source
- `holiday`: holiday factor source
- `商品时段全品类`: hourly feature source used by some ML helpers

Model artifacts under `models/`:

- `catboost.cbm`, `metadata.json`, `data_cache.pkl`
- `category_catboost.cbm`, `category_metadata.json`, `category_cache.pkl`
- `sku_catboost.cbm`, `sku_metadata.json`, `sku_cache.pkl`
- `train_progress.json`

## 11. Core Business Flows

### Login And Boot

1. Request enters Flask app
2. `before_request` checks session login
3. `init_auth_db()` ensures base auth/settings tables exist
4. homepage loads cached models and metadata

### Training

1. admin posts to `/train`
2. `services/training_service.start_training_job()` starts a background thread
3. training order is store model -> category model -> SKU model
4. artifacts are written to `models/`
5. in-memory asset cache is refreshed
6. progress is written to `models/train_progress.json`

### Store Prediction

1. route loads cached store model
2. today sales + target store + holiday factor are read from form
3. `pipeline.build_tomorrow_features()` builds tomorrow row
4. CatBoost predicts next-day store sales
5. snapshot saved to `store_predictions`
6. plot payload and optional DeepSeek advice are rendered

### Category Prediction

1. route receives confirmed store total
2. category model predicts category GMV allocation for that store/date
3. raw per-category GMV is rescaled so category sum tracks the confirmed store total
4. output is rendered in `category_predict.html`

### SKU Prediction

1. route receives target date and forecast horizon
2. SKU model predicts per-store per-category per-SKU rows
3. for drill-down from category page, the target category GMV is passed to the SKU page as a parameter
4. SKU rows get `预测GMV` estimates from `预测销售量 * unit_price`
5. if a drill-down category target GMV is present, SKU rows for that category are post-scaled to the target GMV
6. the page summary should show the real gap using `原始预测GMV`, not the post-constrained `预测GMV`
7. results are filtered by enabled stores
8. trend payload is built for chart drill-down
9. response is JSON

### Daily Report

1. route receives date
2. service queries multiple MySQL aggregates from `订单明细`
3. service formats a prompt
4. DeepSeek returns an operation summary in Chinese

## 12. Important Domain Rules

- store/product/category master tables act as enable/disable filters for training, prediction, and evaluation
- all newly synced product identifiers should be treated as barcode-driven internally, even if some legacy variable names still say `product_code` / `商品代码`
- order-table product extraction has been unified to use `订单明细.商品条码 AS 商品代码` across sync/training/prediction/report paths
- prediction pages only expose stores marked as `is_predict_enabled=1` and not closed
- training only uses stores/products/categories marked as train-enabled
- some evaluation metrics are filtered by `is_eval_enabled`
- order rows with names containing `退` or `赠` are excluded in many training queries
- store code normalization is important; many functions pad store IDs to 3 digits
- product identifier normalization is important; legacy code paths may still use names like `product_code`, but the active business identifier is the product barcode

## 13. External Integrations

DeepSeek:

- used in prediction interpretation and daily report generation
- API key is stored in `app_settings`
- model constant is currently `deepseek-chat`

Database URL priority:

1. `runtime_settings.json`
2. env `DATABASE_URL`
3. fallback default in `db.py`

Default fallback DB URL in code:

- `mysql+pymysql://root:1234@localhost:3306/youdiantuijian?charset=utf8mb4`

## 14. Files Safe To Change First

Usually safe/normal places for feature work:

- `web/routes/*`
- `services/*`
- `templates/*`
- `ml/store.py`
- `ml/category.py`
- `ml/sku.py`
- `pipeline.py`

Be cautious with:

- `db.py`: affects all persistence
- `ml/common.py`: shared loader logic used widely
- `web/app_factory.py`: affects auth and app startup

Avoid adding new logic to:

- `ml/sku_legacy.py`
- `ml/legacy_pipeline_impl.py`

## 15. Known Technical Realities

- there is no ORM model layer; SQL is handwritten
- training is thread-based, not queue-based
- training state is file-based JSON, not Redis/celery
- pages are server-rendered, with some JSON endpoints for async features
- model/cache loading is process-local in-memory caching
- background scheduler starts inside Flask app startup, so multi-process deployment would need care
- some old architecture docs are cleaner than the live code; trust the current code paths first

## 16. Recommended Prompt To Give A New AI

Use this at the start of a new chat:

```md
You are working on a Flask retail sales prediction system in `sales_predict_system/`.

Please treat these as the key architecture rules:
- Flask app entry is `app.py`, app factory is `web/app_factory.py`
- Web routes live in `web/routes/*`
- Business orchestration lives in `services/*`
- ML logic lives in `ml/*`
- `pipeline.py` is the stable public ML facade
- Database access is centralized in `db.py`
- Runtime database is MySQL, not SQLite
- Core source table is `订单明细`; auxiliary tables include `weather` and `holiday`
- Models are CatBoost models stored in `models/`
- There are 3 prediction layers: store, category, SKU
- Admin pages also manage users, DB config, master data, and training
- DeepSeek is used for prediction commentary and daily reports
- Do not add new feature logic into `ml/sku_legacy.py` or `ml/legacy_pipeline_impl.py`

Before changing code, first inspect the route -> service -> pipeline -> ml path relevant to the requested feature.
```

## 17. Fast Start Checklist For Any AI

Before editing, check:

1. which route or page owns the feature
2. which service is orchestrating it
3. whether the ML call should go through `pipeline.py`
4. whether enable/disable master tables affect the result
5. whether store/product/category code normalization matters
6. whether the change also needs template updates

## 18. Local Validation

Basic self-check:

```bash
cd sales_predict_system
python3 scripts/self_check.py
```

If editing runtime behavior, also verify:

- app can start
- target page renders
- relevant training/prediction/report endpoint still works

## 19. Current Order-Plan Workflow

As of the current codebase, prediction pages are no longer only transient forecast viewers. They now support a draft order-plan workflow.

### Business Intent

The intended flow is:

1. system gives a store-level forecast suggestion
2. user adjusts confirmed store GMV on the store result page
3. system generates or refreshes a draft order plan
4. user adjusts category allocation on the category page
5. user drills into SKU and adjusts SKU quantities / GMV
6. user confirms and saves the order plan

Practical rule:

- if confirmed GMV changes for the same store/date, category and SKU forecast results should be rebuilt from the new GMV
- if confirmed GMV is unchanged, the existing draft should be reused

### New Persistence Tables

`services/prediction_service.py` now creates and uses:

- `order_plan_header`
  - one row per draft/confirmed order plan
  - stores `store_id`, `target_date`, `base_store_pred`, `adjusted_store_gmv`, `status`
  - also stores cached `category_trend_map_json`, `sku_trend_map_json`, `sku_future_rows_json`

- `order_plan_category_lines`
  - one row per category in a plan
  - stores both `base_pred_gmv` and `adjusted_gmv`

- `order_plan_sku_lines`
  - one row per SKU in a plan
  - stores both `base_pred_qty/base_pred_gmv` and `adjusted_qty/adjusted_gmv`

There is still an older `prediction_workspaces` cache table in the service layer, but the active editing flow should be treated as order-plan based.

### Active Prediction Routes

`web/routes/prediction_routes.py` now contains these important paths:

- store result page still starts from `/predict`
- `/category_predict`
  - creates or reuses a draft order plan
  - if GMV changed, rebuilds category + SKU predictions before replacing the draft
- `/sku_predict`
  - opens SKU editing view based on `plan_id`
- `/order_plan/category_adjust`
  - scales one category by a percentage, currently used by `+5% / -5%`
- `/order_plan/sku_adjust`
  - scales one SKU by a percentage, currently used by `+5% / -5%`
- `/order_plan/confirm`
  - marks a draft as `confirmed`
- `/order_plan/snapshot`
  - returns latest category/SKU rows for a plan, used for cross-iframe refresh

Important:

- these endpoints live under the `prediction` blueprint, so templates must use names like `url_for('prediction.order_plan_category_adjust')`

### Current UI Behavior

Store result page: `templates/predict.html`

- confirmed GMV section has `+5%` and `-5%` buttons
- those buttons update the input and the plotted tomorrow point in real time
- the actual plan is created/refreshed only after clicking `确认GMV`
- confirming GMV shows a large loading overlay

Category page: `templates/category_predict.html`

- shows both forecast GMV and adjusted GMV
- top summary is compact and single-line:
  - current category total
  - target / predicted GMV
  - gap
- has `+5%` and `-5%` buttons above the trend chart
- adjusting a category updates:
  - category line adjusted GMV
  - top summary
  - current trend chart tomorrow point
  - SKU drill link GMV param

SKU page: `templates/sku_predict.html`

- top summary is compact and single-line
- has `+5%` and `-5%` buttons above the trend chart
- adjusting a SKU updates:
  - adjusted SKU qty / GMV in DB
  - SKU table adjusted values
  - current trend chart tomorrow point
- page has a `保存订货单` button that confirms the draft

### Cross-Iframe Sync

The current store/category/SKU workspace uses embedded iframes inside `predict.html`.

Current sync mechanism:

- SKU page posts `order-plan-updated` to parent after SKU adjustment
- parent page forwards that message to the category iframe
- category page also refreshes from `/order_plan/snapshot?plan_id=...` when it becomes visible

This is important because direct iframe message delivery can be missed; the snapshot fetch is the fallback that should make category totals catch up after returning from SKU.

### Current Data Semantics

Important distinction:

- `forecast_gmv` / `base_pred_*` = model suggestion
- `adjusted_gmv` / `adjusted_qty` = current order-plan decision value

For SKU drill-down:

- category target GMV is passed into the SKU page
- SKU summary currently uses adjusted values
- category totals should reflect SKU adjustments after sync

### Known Implementation Reality

- the order-plan workflow is implemented on top of server-rendered templates and iframe coordination, not a SPA state store
- some summary refresh behavior depends on postMessage + snapshot reload rather than a single central frontend state
- if a page seems stale, inspect both the DB rows and the iframe refresh path before changing ML logic
