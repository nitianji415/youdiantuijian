import json
import os
from datetime import datetime, time, timedelta
from time import monotonic as _monotonic

import pandas as pd

import db
from services.store_service import (
    get_store_code_to_name_map,
    get_store_master_df,
    get_store_name_to_code_map,
    sync_store_master_from_sources,
)
from services.category_service import (
    get_eval_enabled_categories as _svc_get_eval_enabled_categories,
    get_predict_enabled_categories as _svc_get_predict_enabled_categories,
    get_train_enabled_categories as _svc_get_train_enabled_categories,
)
from services.product_service import (
    get_eval_enabled_product_codes as _svc_get_eval_enabled_product_codes,
    get_predict_enabled_product_codes as _svc_get_predict_enabled_product_codes,
    get_train_enabled_product_codes as _svc_get_train_enabled_product_codes,
)
from .config import (
    CATEGORY_CACHE_PATH,
    CATEGORY_META_PATH,
    CATEGORY_MODEL_CONFIG,
    CATEGORY_MODEL_PATH,
    CACHE_PATH,
    HOURLY_COLUMNS,
    HOURLY_SALES_TABLE,
    META_PATH,
    MODEL_DIR,
    MODEL_PATH,
    RANDOM_SEED,
    SKU_CACHE_PATH,
    SKU_META_PATH,
    SKU_MODEL_CONFIG,
    SKU_MODEL_PATH,
    SKU_T1_MODEL_PATH,
    SKU_T2_MODEL_PATH,
    SKU_T3_MODEL_PATH,
    SKU_T4_MODEL_PATH,
    SKU_T5_MODEL_PATH,
    SKU_T1_META_PATH,
    SKU_T2_META_PATH,
    SKU_T3_META_PATH,
    SKU_T4_META_PATH,
    SKU_T5_META_PATH,
    SKU_HOUR_COLUMNS as _HOUR_COLS,
    STORE_MODEL_CONFIG,
    TEST_SIZE,
)

HOLIDAY_CHOICES = [
    "普通日",
    "短假第一天",
    "短假第二天",
    "短假第三天",
    "调休日",
    "长假前段",
    "长假中段",
    "长假后段",
    "长假后第一天",
    "单天节日",
    "短假后第一天",
    "开学周",
    "短假前一天",
    "周年庆前段",
    "周年庆中段",
    "周年庆后段",
]

def _get_db_engine():
    return db.get_engine()


def _normalize_store_no(value, width=3):
    s = str(value or "").strip()
    if not s:
        return ""
    try:
        return str(int(float(s))).zfill(width)
    except Exception:
        return s.zfill(width) if s.isdigit() else s


def _normalize_p_no(value):
    return str(value or "").strip()


def fetch_order_amount_range(store_id, start_date, end_date):
    return pd.DataFrame(columns=["日期", "门店编号", "订货金额"])


def run_daily_backfill_jobs():
    pass


def seconds_until_next_run(target_hour=7, target_minute=0):
    now = datetime.now()
    today_target = datetime.combine(now.date(), time(hour=target_hour, minute=target_minute))
    next_target = today_target if now < today_target else today_target + timedelta(days=1)
    return max((next_target - now).total_seconds(), 1.0)


def fetch_weather(future_days=14):
    return load_weather_from_sqlite()


def load_weather_from_sqlite():
    df = pd.read_sql(
        """
        SELECT
            store_code AS 门店编号,
            weather_date AS 日期,
            max_temperature AS 最大温度,
            min_temperature AS 最小温度,
            precipitation AS 降水量,
            temp_diff AS 温差
        FROM store_weather_daily
        ORDER BY store_code, weather_date
        """,
        _get_db_engine(),
    )
    if df.empty:
        return pd.DataFrame(columns=["门店编号", "日期", "最大温度", "最小温度", "降水量", "温差"])
    df["门店编号"] = df["门店编号"].astype(str).apply(_normalize_store_no)
    df["日期"] = pd.to_datetime(df["日期"])
    df["最大温度"] = pd.to_numeric(df["最大温度"], errors="coerce")
    df["最小温度"] = pd.to_numeric(df["最小温度"], errors="coerce")
    df["降水量"] = pd.to_numeric(df["降水量"], errors="coerce")
    df["温差"] = df["最大温度"] - df["最小温度"]
    return (
        df[["门店编号", "日期", "最大温度", "最小温度", "降水量", "温差"]]
        .drop_duplicates(["门店编号", "日期"])
        .sort_values(["门店编号", "日期"])
        .reset_index(drop=True)
    )


def load_holiday(path=None):
    return load_holiday_from_sqlite()


def load_holiday_from_sqlite():
    df = pd.read_sql(
        """
        SELECT DISTINCT
            DATE(date_name) AS 日期,
            CASE
                WHEN TRIM(COALESCE(if_holiday, '')) IN ('', '0', 'common') THEN '普通日'
                ELSE COALESCE(NULLIF(TRIM(holiday_flag), ''), NULLIF(TRIM(holiday_name), ''), '节假日')
            END AS 节假日因素
        FROM holiday
        ORDER BY DATE(date_name)
        """,
        _get_db_engine(),
    )
    df["日期"] = pd.to_datetime(df["日期"])
    df["节假日因素"] = (
        df["节假日因素"].fillna("普通日").astype(str).str.strip().replace({"": "普通日", "nan": "普通日", "None": "普通日"})
    )
    return df[["日期", "节假日因素"]].drop_duplicates("日期").sort_values("日期").reset_index(drop=True)


def normalize_weather_df(weather_df):
    if weather_df is None:
        return pd.DataFrame(columns=["门店编号", "日期", "最大温度", "最小温度", "降水量", "温差"])
    df = weather_df.copy()
    if df.empty:
        return pd.DataFrame(columns=["门店编号", "日期", "最大温度", "最小温度", "降水量", "温差"])
    if "门店编号" in df.columns:
        df["门店编号"] = df["门店编号"].astype(str).apply(_normalize_store_no)
    df["日期"] = pd.to_datetime(df["日期"]).dt.tz_localize(None).dt.normalize()
    subset = ["日期"]
    if "门店编号" in df.columns:
        subset.insert(0, "门店编号")
    return df.sort_values(subset).drop_duplicates(subset, keep="last").reset_index(drop=True)


def _scope_weather_df(weather_df, store_id=None):
    df = normalize_weather_df(weather_df)
    if df.empty:
        return df
    if "门店编号" not in df.columns or store_id is None:
        return df
    target_store_id = _normalize_store_no(store_id)
    scoped = df[df["门店编号"] == target_store_id].copy()
    if not scoped.empty:
        return scoped
    return df.iloc[0:0].copy()


def _build_weather_fallback_row(weather_df, target_date, store_id=None):
    df = _scope_weather_df(weather_df, store_id=store_id)
    if df.empty:
        raise ValueError("天气数据为空，无法构造预测输入")
    target_ts = pd.Timestamp(target_date).normalize()
    same_weekday = df[df["日期"].dt.weekday == target_ts.weekday()].tail(4)
    base = same_weekday if not same_weekday.empty else df.tail(7)
    if base.empty:
        base = df.tail(1)
    max_temp = float(pd.to_numeric(base["最大温度"], errors="coerce").mean())
    min_temp = float(pd.to_numeric(base["最小温度"], errors="coerce").mean())
    rain = float(pd.to_numeric(base["降水量"], errors="coerce").mean())
    if pd.isna(max_temp):
        max_temp = float(pd.to_numeric(df["最大温度"], errors="coerce").dropna().iloc[-1])
    if pd.isna(min_temp):
        min_temp = float(pd.to_numeric(df["最小温度"], errors="coerce").dropna().iloc[-1])
    if pd.isna(rain):
        rain = float(pd.to_numeric(df["降水量"], errors="coerce").fillna(0.0).iloc[-1])
    row = {
        "日期": target_ts,
        "最大温度": round(max_temp, 2),
        "最小温度": round(min_temp, 2),
        "降水量": round(max(rain, 0.0), 2),
        "温差": round(max_temp - min_temp, 2),
        "_weather_fallback": 1,
    }
    if "门店编号" in df.columns:
        row["门店编号"] = _normalize_store_no(store_id)
    return row


def ensure_weather_coverage(weather_df, start_date, horizon=1, store_id=None):
    df = _scope_weather_df(weather_df, store_id=store_id)
    start_ts = pd.Timestamp(start_date).normalize()
    horizon = max(int(horizon or 1), 1)
    required = pd.date_range(start=start_ts, periods=horizon, freq="D").normalize()
    available = set(df["日期"].tolist())
    additions = []
    for d in required:
        if d not in available:
            additions.append(_build_weather_fallback_row(df, d, store_id=store_id))
            available.add(d)
    if additions:
        df = pd.concat([df, pd.DataFrame(additions)], ignore_index=True, sort=False)
        df = df.sort_values("日期").drop_duplicates("日期", keep="last").reset_index(drop=True)
    return df


def require_weather_coverage(weather_df, start_date, horizon=1):
    return ensure_weather_coverage(weather_df, start_date, horizon=horizon)


def get_weather_row_for_date(weather_df, target_date, store_id=None):
    df = ensure_weather_coverage(weather_df, target_date, horizon=1, store_id=store_id)
    target_ts = pd.Timestamp(target_date).normalize()
    row = df.loc[df["日期"] == target_ts]
    if row.empty:
        raise ValueError(f"缺少 {target_ts.strftime('%Y-%m-%d')} 的天气数据")
    return row.iloc[0]


def merge_store_weather(df, weather_df, store_col="门店编号", date_col="日期"):
    left = df.copy()
    right = normalize_weather_df(weather_df)
    weather_cols = ["最大温度", "最小温度", "降水量", "温差"]
    if left.empty or right.empty:
        for col in weather_cols:
            if col not in left.columns:
                left[col] = pd.NA
        return left
    if store_col not in left.columns or "门店编号" not in right.columns:
        merged = left.merge(right.drop(columns=["门店编号"], errors="ignore"), on=[date_col], how="left")
        for col in weather_cols:
            if col not in merged.columns:
                merged[col] = pd.NA
        return merged
    left[store_col] = left[store_col].astype(str).apply(_normalize_store_no)
    right["门店编号"] = right["门店编号"].astype(str).apply(_normalize_store_no)
    left[date_col] = pd.to_datetime(left[date_col]).dt.tz_localize(None)
    right["日期"] = pd.to_datetime(right["日期"]).dt.tz_localize(None)
    merged = left.merge(
        right,
        left_on=[store_col, date_col],
        right_on=["门店编号", "日期"],
        how="left",
        suffixes=("", "_weather"),
    ).drop(columns=["门店编号_weather"], errors="ignore")
    for col in weather_cols:
        if col not in merged.columns:
            merged[col] = pd.NA
    return merged


_STORE_NO_MAP = {}
_STORE_NAME_BY_NO = {}


def _set_store_maps(name_to_no):
    global _STORE_NO_MAP, _STORE_NAME_BY_NO
    normalized = {}
    for name, store_no in (name_to_no or {}).items():
        key = str(name or "").strip()
        if not key:
            continue
        normalized[key] = _normalize_store_no(store_no)
    _STORE_NO_MAP = normalized
    _STORE_NAME_BY_NO = {store_no: name for name, store_no in normalized.items()}


def _load_store_maps_from_sqlite():
    sync_store_master_from_sources()
    _set_store_maps(get_store_name_to_code_map())
    return _STORE_NO_MAP


def _ensure_store_maps():
    if _STORE_NO_MAP:
        return _STORE_NO_MAP
    if META_PATH.exists():
        try:
            meta = json.loads(META_PATH.read_text(encoding="utf-8"))
            if meta.get("store_no_map"):
                _set_store_maps(meta["store_no_map"])
        except Exception:
            pass
    if not _STORE_NO_MAP:
        try:
            _load_store_maps_from_sqlite()
        except Exception:
            _set_store_maps({})
    return _STORE_NO_MAP


def resolve_store_name(store_id_or_name):
    value = str(store_id_or_name or "").strip()
    if not value:
        return ""
    _ensure_store_maps()
    if value in _STORE_NO_MAP:
        return value
    return _STORE_NAME_BY_NO.get(_normalize_store_no(value), value)


def resolve_store_id(store_id_or_name):
    store_name = resolve_store_name(store_id_or_name)
    if not store_name:
        return ""
    _ensure_store_maps()
    return _STORE_NO_MAP.get(store_name, _normalize_store_no(store_id_or_name))


def load_sales_data():
    return load_sales_data_from_sqlite()


# 门店日销售额(订单明细全表聚合，单次约 25s)。预测页只读不改，opt-in 短 TTL 缓存：
# 默认 use_cache=False 保持原行为(训练等需实时)；/predict 路由传 True 让连点近乎秒开。订单/支付导入后失效。
_SALES_SQLITE_CACHE = {"ts": 0.0, "df": None}
_SALES_SQLITE_TTL = float(os.getenv("SALES_SQLITE_CACHE_TTL", "120"))


def invalidate_sales_data_cache():
    _SALES_SQLITE_CACHE["df"] = None
    _SALES_SQLITE_CACHE["ts"] = 0.0


def load_sales_data_from_sqlite(use_cache=False):
    if use_cache and _SALES_SQLITE_CACHE["df"] is not None and (_monotonic() - _SALES_SQLITE_CACHE["ts"]) < _SALES_SQLITE_TTL:
        return _SALES_SQLITE_CACHE["df"]
    df = pd.read_sql(
        """
        SELECT
            门店编码,
            商品条码 AS 商品代码,
            DATE(日期) AS 日期,
            SUM(实际销售金额) AS 商品日销售额
        FROM 订单明细
        WHERE 日期 IS NOT NULL
          AND 商品条码 IS NOT NULL
          AND TRIM(商品条码) <> ''
          AND 商品名称 NOT LIKE '%%赠%%'
        GROUP BY 门店编码, 商品条码, DATE(日期)
        ORDER BY 门店编码, 商品条码, DATE(日期)
        """,
        _get_db_engine(),
    )
    allowed_product_codes = _svc_get_train_enabled_product_codes()
    if allowed_product_codes:
        df["商品代码"] = df["商品代码"].astype(str).apply(_normalize_p_no)
        df = df[df["商品代码"].isin(allowed_product_codes)].copy()
    allowed_categories = _svc_get_train_enabled_categories()
    if allowed_categories:
        raw_cat = pd.read_sql(
            """
            SELECT DISTINCT 门店编码, 商品条码 AS 商品代码, DATE(日期) AS 日期, 商品类别
            FROM 订单明细
            WHERE 日期 IS NOT NULL
              AND 商品条码 IS NOT NULL
              AND TRIM(商品条码) <> ''
              AND 商品类别 IS NOT NULL
              AND 商品名称 NOT LIKE '%%赠%%'
            """,
            _get_db_engine(),
        )
        # 性能：先用向量化按品类过滤并对 (门店,商品,日期) 去重，再对去重后的小集合
        # 做编码规范化。原实现在百万行原始明细上逐行 apply(_normalize_*)，单次约 95 秒。
        # 规范化是逐值确定性映射，"去重后再规范化(并再次去重)" 与 "全表规范化后去重"
        # 得到的 valid_keys 集合完全一致，因此语义不变、仅大幅加速。
        raw_cat["商品类别"] = raw_cat["商品类别"].astype(str).str.strip()
        raw_cat = raw_cat[raw_cat["商品类别"].isin(allowed_categories)]
        valid_keys = raw_cat[["门店编码", "商品代码", "日期"]].drop_duplicates().copy()
        valid_keys["门店编码"] = valid_keys["门店编码"].astype(str).apply(_normalize_store_no)
        valid_keys["商品代码"] = valid_keys["商品代码"].astype(str).apply(_normalize_p_no)
        valid_keys["日期"] = pd.to_datetime(valid_keys["日期"])
        valid_keys = valid_keys.drop_duplicates()
        df["门店编码"] = df["门店编码"].astype(str).apply(_normalize_store_no)
        df["日期"] = pd.to_datetime(df["日期"])
        df = df.merge(valid_keys.assign(_keep=1), on=["门店编码", "商品代码", "日期"], how="inner")
        df = df.drop(columns=["_keep"], errors="ignore")
    df = (
        df.groupby(["门店编码", "日期"], as_index=False)["商品日销售额"]
        .sum()
        .rename(columns={"商品日销售额": "门店当天销售额"})
    )
    allowed_store_map = get_store_name_to_code_map(train_only=True)
    if allowed_store_map:
        allowed_store_codes = {_normalize_store_no(v) for v in allowed_store_map.values()}
        df["门店编码"] = df["门店编码"].astype(str).apply(_normalize_store_no)
        df = df[df["门店编码"].isin(allowed_store_codes)].copy()
    df["日期"] = pd.to_datetime(df["日期"])
    df["当日销售额"] = pd.to_numeric(df["门店当天销售额"], errors="coerce")
    df["平均断货时间"] = pd.to_timedelta(pd.Series([pd.NaT] * len(df), dtype="timedelta64[ns]"))
    code_to_name = get_store_code_to_name_map()
    _set_store_maps(get_store_name_to_code_map())
    df["门店编号"] = df["门店编码"].astype(str).apply(_normalize_store_no)
    df["门店"] = df["门店编号"].map(code_to_name).fillna(df["门店编号"])
    result = df[["日期", "门店", "门店编号", "当日销售额", "平均断货时间"]]
    if use_cache:
        _SALES_SQLITE_CACHE["df"] = result
        _SALES_SQLITE_CACHE["ts"] = _monotonic()
    return result


def _get_store_map(df):
    if "门店" in df.columns:
        store_map = df[["门店编号", "门店"]].astype(str).drop_duplicates().sort_values("门店编号")
    else:
        store_map = df[["门店编号"]].astype(str).drop_duplicates().sort_values("门店编号")
        store_map["门店"] = store_map["门店编号"]
    store_map["门店编号"] = store_map["门店编号"].apply(_normalize_store_no)
    return store_map


def get_store_map(df):
    return _get_store_map(df)


def get_store_list_from_db():
    try:
        sync_store_master_from_sources()
        store_df = get_store_master_df(predict_only=True)
        rows = [{"门店编号": row.store_code, "门店": row.store_name} for row in store_df.itertuples(index=False)]
        return pd.DataFrame(rows).sort_values("门店编号").reset_index(drop=True)
    except Exception:
        return pd.DataFrame(columns=["门店编号", "门店"])


def get_store_sales_presets():
    try:
        # 预设按钮仅用于“快速填值”，无需全量历史聚合；只取最近 4 天的门店日销售额即可。
        start_date = (datetime.now().date() - timedelta(days=3)).isoformat()
        df = pd.read_sql(
            """
            SELECT
                门店编码,
                DATE(日期) AS 日期,
                SUM(实际销售金额) AS 门店当天销售额
            FROM 订单明细
            WHERE 日期 IS NOT NULL
              AND 商品名称 NOT LIKE '%%赠%%'
              AND DATE(日期) >= :start_date
            GROUP BY 门店编码, DATE(日期)
            """,
            _get_db_engine(),
            params={"start_date": start_date},
        )
        if df.empty:
            return {}

        df["门店编码"] = df["门店编码"].astype(str).apply(_normalize_store_no)
        allowed_store_codes = get_predict_enabled_store_codes()
        if allowed_store_codes:
            df = df[df["门店编码"].isin(allowed_store_codes)].copy()
        df["门店当天销售额"] = pd.to_numeric(df["门店当天销售额"], errors="coerce")
        df = df.dropna(subset=["门店当天销售额"])
        presets = {}
        for store_code, sdf in df.groupby("门店编码"):
            # 最近 4 天门店日销售额（四舍五入到百位），去重后用于按钮候选。
            values = (
                sdf.sort_values("日期")["门店当天销售额"]
                .tail(4)
                .astype(float)
                .tolist()
            )
            suggested = sorted({max(0, int(round(v / 100.0) * 100)) for v in values if pd.notna(v)})
            if suggested:
                presets[_normalize_store_no(store_code)] = suggested[:5]
        return presets
    except Exception:
        return {}


def get_hourly_category_list():
    df = pd.read_sql(
        "SELECT DISTINCT 商品条码 AS 商品代码, 商品类别 FROM 订单明细 WHERE 商品类别 IS NOT NULL AND 商品条码 IS NOT NULL AND TRIM(商品条码) <> '' ORDER BY 商品类别",
        _get_db_engine(),
    )
    if df.empty:
        return []
    allowed_product_codes = _svc_get_predict_enabled_product_codes()
    if allowed_product_codes:
        df["商品代码"] = df["商品代码"].astype(str).apply(_normalize_p_no)
        df = df[df["商品代码"].isin(allowed_product_codes)].copy()
    allowed_categories = _svc_get_predict_enabled_categories()
    if allowed_categories:
        df["商品类别"] = df["商品类别"].astype(str).str.strip()
        df = df[df["商品类别"].isin(allowed_categories)].copy()
    return sorted({str(v).strip() for v in df["商品类别"].tolist() if str(v).strip()})


def get_train_enabled_store_codes():
    df = get_store_master_df(train_only=True)
    if df.empty:
        return set()
    return set(df["store_code"].astype(str).apply(_normalize_store_no).tolist())


def get_predict_enabled_store_codes():
    df = get_store_master_df(predict_only=True)
    if df.empty:
        return set()
    return set(df["store_code"].astype(str).apply(_normalize_store_no).tolist())


def get_eval_enabled_product_codes():
    return _svc_get_eval_enabled_product_codes()


def get_train_enabled_product_codes():
    return _svc_get_train_enabled_product_codes()


def get_predict_enabled_product_codes():
    return _svc_get_predict_enabled_product_codes()


def get_train_enabled_categories():
    return _svc_get_train_enabled_categories()


def get_predict_enabled_categories():
    return _svc_get_predict_enabled_categories()


def get_eval_enabled_categories():
    return _svc_get_eval_enabled_categories()


def get_store_no_from_name(store_name: str) -> str:
    return resolve_store_id(store_name) or "001"


def get_feature_importance(model):
    try:
        values = model.get_feature_importance()
        names = model.feature_names_
        pairs = [{"name": n, "value": float(v)} for n, v in zip(names, values)]
        pairs.sort(key=lambda x: x["value"], reverse=True)
        return pairs
    except Exception:
        return []


def _feature_importance(model):
    return get_feature_importance(model)
