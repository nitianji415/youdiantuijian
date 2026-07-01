import pipeline
from .settings_service import get_category_prediction_engine, get_store_prediction_engine

_STORE_ASSETS = {}
_CATEGORY_ASSETS = {}
_SKU_MODELS = None  # dict {'t1': model, ..., 't5': model}
_SKU_METAS = None   # dict {'t1': meta, ..., 't5': meta}
_SKU_CACHE = None


def _refresh_dynamic_cache(cache):
    if not cache:
        return cache
    from ml.common import load_holiday_from_sqlite, load_weather_from_sqlite

    cache["weather_df"] = load_weather_from_sqlite()
    cache["holiday_df"] = load_holiday_from_sqlite()
    return cache


def load_store_assets(engine=None):
    engine = str(engine or get_store_prediction_engine()).strip().lower()
    model, meta, cache = _STORE_ASSETS.get(engine, (None, None, None))
    if model is None or cache is None:
        model, meta, cache = pipeline.load_model_and_cache(engine=engine)
    else:
        cache = _refresh_dynamic_cache(cache)
    _STORE_ASSETS[engine] = (model, meta, cache)
    return model, meta, cache


def load_category_assets(engine=None):
    engine = str(engine or get_category_prediction_engine()).strip().lower()
    model, meta, cache = _CATEGORY_ASSETS.get(engine, (None, None, None))
    if model is None or cache is None:
        model, meta, cache = pipeline.load_category_model_and_cache(engine=engine)
    else:
        cache = _refresh_dynamic_cache(cache)
    _CATEGORY_ASSETS[engine] = (model, meta, cache)
    return model, meta, cache


def load_sku_assets():
    global _SKU_MODELS, _SKU_METAS, _SKU_CACHE
    if _SKU_MODELS and _SKU_CACHE:
        _SKU_CACHE = _refresh_dynamic_cache(_SKU_CACHE)
        return _SKU_MODELS, _SKU_METAS, _SKU_CACHE
    models, metas, cache = pipeline.load_sku_model_v3()
    if models:
        _SKU_MODELS, _SKU_METAS, _SKU_CACHE = models, metas, cache
        _SKU_CACHE = _refresh_dynamic_cache(_SKU_CACHE)
    return _SKU_MODELS, _SKU_METAS, _SKU_CACHE


def set_store_assets(model, meta, cache, engine=None):
    engine = str(engine or (meta or {}).get("engine") or get_store_prediction_engine()).strip().lower()
    _STORE_ASSETS[engine] = (model, meta, cache)


def set_category_assets(model, meta, cache, engine=None):
    engine = str(engine or (meta or {}).get("engine") or get_category_prediction_engine()).strip().lower()
    _CATEGORY_ASSETS[engine] = (model, meta, cache)


def set_sku_assets(models, metas, cache):
    global _SKU_MODELS, _SKU_METAS, _SKU_CACHE
    _SKU_MODELS, _SKU_METAS, _SKU_CACHE = models, metas, cache
