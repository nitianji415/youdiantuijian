import os
from config import BASE_DIR, MODELS_DIR

MODEL_DIR = MODELS_DIR
MODEL_PATH = MODEL_DIR / "catboost.cbm"
META_PATH = MODEL_DIR / "metadata.json"
CACHE_PATH = MODEL_DIR / "data_cache.pkl"
STORE_PROPHET_MODEL_PATH = MODEL_DIR / "store_prophet.pkl"
STORE_PROPHET_META_PATH = MODEL_DIR / "store_prophet_metadata.json"
STORE_PROPHET_CACHE_PATH = MODEL_DIR / "store_prophet_cache.pkl"
STORE_CATBOOST_MODEL_PATH = MODEL_DIR / "store_catboost.cbm"
STORE_CATBOOST_META_PATH = MODEL_DIR / "store_catboost_metadata.json"
STORE_CATBOOST_CACHE_PATH = MODEL_DIR / "store_catboost_cache.pkl"
SKU_MODEL_PATH = MODEL_DIR / "sku_catboost.cbm"
SKU_META_PATH = MODEL_DIR / "sku_metadata.json"
SKU_CACHE_PATH = MODEL_DIR / "sku_cache.pkl"
SKU_T1_MODEL_PATH = MODEL_DIR / "sku_t1_catboost.cbm"
SKU_T2_MODEL_PATH = MODEL_DIR / "sku_t2_catboost.cbm"
SKU_T3_MODEL_PATH = MODEL_DIR / "sku_t3_catboost.cbm"
SKU_T4_MODEL_PATH = MODEL_DIR / "sku_t4_catboost.cbm"
SKU_T5_MODEL_PATH = MODEL_DIR / "sku_t5_catboost.cbm"
SKU_T1_META_PATH = MODEL_DIR / "sku_t1_metadata.json"
SKU_T2_META_PATH = MODEL_DIR / "sku_t2_metadata.json"
SKU_T3_META_PATH = MODEL_DIR / "sku_t3_metadata.json"
SKU_T4_META_PATH = MODEL_DIR / "sku_t4_metadata.json"
SKU_T5_META_PATH = MODEL_DIR / "sku_t5_metadata.json"
CATEGORY_MODEL_PATH = MODEL_DIR / "category_catboost.cbm"
CATEGORY_META_PATH = MODEL_DIR / "category_metadata.json"
CATEGORY_CACHE_PATH = MODEL_DIR / "category_cache.pkl"
CATEGORY_PROPHET_MODEL_PATH = MODEL_DIR / "category_prophet.pkl"
CATEGORY_PROPHET_META_PATH = MODEL_DIR / "category_prophet_metadata.json"
CATEGORY_PROPHET_CACHE_PATH = MODEL_DIR / "category_prophet_cache.pkl"
CATEGORY_CATBOOST_MODEL_PATH = MODEL_DIR / "category_catboost_v2.cbm"
CATEGORY_CATBOOST_META_PATH = MODEL_DIR / "category_catboost_metadata.json"
CATEGORY_CATBOOST_CACHE_PATH = MODEL_DIR / "category_catboost_cache.pkl"

STORE_MODEL_CONFIG = {
    "seasonality_mode": os.getenv("STORE_MODEL_SEASONALITY_MODE", "additive"),
    "changepoint_prior_scale": float(os.getenv("STORE_MODEL_CHANGEPOINT_PRIOR_SCALE", "0.05")),
    "seasonality_prior_scale": float(os.getenv("STORE_MODEL_SEASONALITY_PRIOR_SCALE", "10.0")),
    "holidays_prior_scale": float(os.getenv("STORE_MODEL_HOLIDAYS_PRIOR_SCALE", "10.0")),
    "yearly_seasonality": os.getenv("STORE_MODEL_YEARLY_SEASONALITY", "auto"),
    "weekly_seasonality": os.getenv("STORE_MODEL_WEEKLY_SEASONALITY", "true"),
    "target_transform": os.getenv("STORE_MODEL_TARGET_TRANSFORM", "log1p"),
}

# 门店日 GMV 模型超参。
# 经 35 天 walk-forward 回测：单门店仅 128 天历史，旧的 depth=8/iterations=1200/92特征
# 配置严重过拟合（metadata 里 14% WMAPE 是 8 天 holdout 的假象，真实 ~19%）。
# 改为浅层强正则 + log1p 目标 + 精简特征（见 store.STORE_LEAN_FEATURES），
# 真实 walk-forward WMAPE 降到 ~18%，且不再过拟合、预测稳定可信。
STORE_CATBOOST_MODEL_CONFIG = {
    "iterations": int(os.getenv("STORE_CATBOOST_ITERATIONS", "400")),
    "learning_rate": float(os.getenv("STORE_CATBOOST_LEARNING_RATE", "0.04")),
    "depth": int(os.getenv("STORE_CATBOOST_DEPTH", "4")),
    "l2_leaf_reg": float(os.getenv("STORE_CATBOOST_L2_LEAF_REG", "8")),
    "loss_function": os.getenv("STORE_CATBOOST_LOSS_FUNCTION", "RMSE"),
    "eval_metric": os.getenv("STORE_CATBOOST_EVAL_METRIC", "RMSE"),
    "target_transform": os.getenv("STORE_CATBOOST_TARGET_TRANSFORM", "ratio_sw4"),
    "feature_set": os.getenv("STORE_CATBOOST_FEATURE_SET", "lean"),
    "weekend_sample_weight": float(os.getenv("STORE_CATBOOST_WEEKEND_SAMPLE_WEIGHT", "1.20")),
    "holiday_sample_weight": float(os.getenv("STORE_CATBOOST_HOLIDAY_SAMPLE_WEIGHT", "1.15")),
    "peak_sample_weight": float(os.getenv("STORE_CATBOOST_PEAK_SAMPLE_WEIGHT", "1.30")),
    "peak_quantile": float(os.getenv("STORE_CATBOOST_PEAK_QUANTILE", "0.80")),
}

SKU_MODEL_CONFIG = {
    "iterations": int(os.getenv("SKU_MODEL_ITERATIONS", "1200")),
    "learning_rate": float(os.getenv("SKU_MODEL_LEARNING_RATE", "0.05")),
    "depth": int(os.getenv("SKU_MODEL_DEPTH", "8")),
    "l2_leaf_reg": float(os.getenv("SKU_MODEL_L2_LEAF_REG", "6")),
    "loss_function": os.getenv("SKU_MODEL_LOSS_FUNCTION", "RMSE"),
    "eval_metric": os.getenv("SKU_MODEL_EVAL_METRIC", "RMSE"),
}

CATEGORY_MODEL_CONFIG = {
    "seasonality_mode": os.getenv("CATEGORY_MODEL_SEASONALITY_MODE", "additive"),
    "changepoint_prior_scale": float(os.getenv("CATEGORY_MODEL_CHANGEPOINT_PRIOR_SCALE", "0.05")),
    "seasonality_prior_scale": float(os.getenv("CATEGORY_MODEL_SEASONALITY_PRIOR_SCALE", "10.0")),
    "holidays_prior_scale": float(os.getenv("CATEGORY_MODEL_HOLIDAYS_PRIOR_SCALE", "10.0")),
    "yearly_seasonality": os.getenv("CATEGORY_MODEL_YEARLY_SEASONALITY", "auto"),
    "weekly_seasonality": os.getenv("CATEGORY_MODEL_WEEKLY_SEASONALITY", "true"),
}

CATEGORY_CATBOOST_MODEL_CONFIG = {
    "iterations": int(os.getenv("CATEGORY_CATBOOST_ITERATIONS", "1200")),
    "learning_rate": float(os.getenv("CATEGORY_CATBOOST_LEARNING_RATE", "0.05")),
    "depth": int(os.getenv("CATEGORY_CATBOOST_DEPTH", "8")),
    "l2_leaf_reg": float(os.getenv("CATEGORY_CATBOOST_L2_LEAF_REG", "6")),
    "loss_function": os.getenv("CATEGORY_CATBOOST_LOSS_FUNCTION", "RMSE"),
    "eval_metric": os.getenv("CATEGORY_CATBOOST_EVAL_METRIC", "RMSE"),
}

RANDOM_SEED = 42
TEST_SIZE = 0.15
HOURLY_SALES_TABLE = "商品时段全品类"
HOURLY_COLUMNS = [f"{hour}点" for hour in range(8, 23)]
SKU_HOUR_COLUMNS = ["8点", "9点", "10点", "11点", "12点", "13点", "14点", "15点", "16点", "17点", "18点", "19点", "20点", "21点", "22点"]
