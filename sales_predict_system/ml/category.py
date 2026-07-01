import json
import os
import pickle
from datetime import date, timedelta
from time import monotonic as _monotonic

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .common import (
    CATEGORY_CACHE_PATH,
    CATEGORY_META_PATH,
    CATEGORY_MODEL_CONFIG,
    CATEGORY_MODEL_PATH,
    MODEL_DIR,
    RANDOM_SEED,
    get_eval_enabled_categories,
    get_feature_importance,
    get_predict_enabled_categories,
    _get_db_engine,
    _normalize_store_no,
    fetch_weather,
    get_train_enabled_categories,
    get_train_enabled_store_codes,
    get_train_enabled_product_codes,
    get_predict_enabled_product_codes,
    _normalize_p_no,
    get_hourly_category_list,
    get_weather_row_for_date,
    load_holiday,
    merge_store_weather,
    resolve_store_id,
)
from .config import (
    CATEGORY_CATBOOST_CACHE_PATH,
    CATEGORY_CATBOOST_META_PATH,
    CATEGORY_CATBOOST_MODEL_PATH,
    CATEGORY_PROPHET_CACHE_PATH,
    CATEGORY_PROPHET_META_PATH,
    CATEGORY_PROPHET_MODEL_PATH,
)
from .prophet_bundle import MultiSeriesProphetBundle, build_prophet_model

_CATEGORY_PROPHET_REGRESSORS = [
    "门店当天销售额",
    "是否周末",
    "是否节假日",
    "cat_昨日GMV",
    "cat_近7天均GMV",
    "cat_上周同周几GMV",
]

_CATEGORY_BASE_COLS = [
    "门店",
    "门店编号",
    "日期",
    "商品类别",
    "品类销售",
    "品类销售额",
    "门店当天销售额",
    "白天温度",
    "晚上温度",
    "当天天气情况",
    "节假日因素",
]


def _normalize_engine(engine):
    return "catboost" if str(engine or "").strip().lower() == "catboost" else "prophet"


def _category_artifact_paths(engine="prophet"):
    engine = _normalize_engine(engine)
    if engine == "catboost":
        return CATEGORY_CATBOOST_MODEL_PATH, CATEGORY_CATBOOST_META_PATH, CATEGORY_CATBOOST_CACHE_PATH
    return CATEGORY_PROPHET_MODEL_PATH, CATEGORY_PROPHET_META_PATH, CATEGORY_PROPHET_CACHE_PATH


def _category_prophet_frame(df, include_target=True):
    frame = df.copy()
    frame["门店编号"] = frame["门店编号"].astype(str).apply(_normalize_store_no)
    frame["商品类别"] = frame["商品类别"].astype(str).str.strip()
    frame["ds"] = pd.to_datetime(frame["日期"]).dt.tz_localize(None).dt.normalize()
    if include_target:
        frame["y"] = pd.to_numeric(frame["品类销售额"], errors="coerce")
    for col in _CATEGORY_PROPHET_REGRESSORS:
        frame[col] = pd.to_numeric(frame.get(col), errors="coerce").fillna(0.0)
    cols = ["门店编号", "商品类别", "ds", *_CATEGORY_PROPHET_REGRESSORS]
    if include_target:
        cols.insert(3, "y")
    frame = frame[cols].copy()
    if include_target:
        frame = frame.dropna(subset=["ds", "y"])
    return frame.sort_values(["门店编号", "商品类别", "ds"]).reset_index(drop=True)


def load_product_sales_data():
    return load_category_sales_data()


_CAT_SALES_CACHE = {}  # since_date(str) -> {"ts":, "df":}
_CAT_SALES_TTL = float(os.getenv("CATEGORY_SALES_CACHE_TTL", "120"))


def invalidate_category_sales_cache():
    _CAT_SALES_CACHE.clear()


def load_category_sales_data(since_date=None):
    # 与 SKU 同理：订单明细全表 GROUP BY ~20s，预测补数只需 cache_max_date 之后的少数新日期。
    # 带 since_date 的预测路径加短 TTL 缓存(多步钻取/重复预测复用)；训练(None)始终实时不缓存。
    cache_key = None
    if since_date is not None:
        cache_key = str(pd.Timestamp(since_date).date())
        hit = _CAT_SALES_CACHE.get(cache_key)
        if hit is not None and (_monotonic() - hit["ts"]) < _CAT_SALES_TTL:
            return hit["df"]
    since_clause = ""
    params = None
    if since_date is not None:
        since_clause = "AND DATE(日期) > %(since_date)s\n"
        params = {"since_date": cache_key}
    df = pd.read_sql(
        """
        SELECT
            门店编码,
            DATE(日期) AS 日期,
            商品条码 AS 商品代码,
            商品类别,
            SUM(数量) AS 品类销售,
            SUM(实际销售金额) AS 品类销售额
        FROM 订单明细
        WHERE 日期 IS NOT NULL
          AND 商品类别 IS NOT NULL
          AND 商品条码 IS NOT NULL
          AND TRIM(商品条码) <> ''
          AND 商品名称 NOT LIKE '%%赠%%'
          """
        + since_clause
        + """
        GROUP BY 门店编码, DATE(日期), 商品条码, 商品类别
        ORDER BY 门店编码, 商品类别, 商品条码, DATE(日期)
        """,
        _get_db_engine(),
        params=params,
    )
    if df.empty:
        return df
    df["日期"] = pd.to_datetime(df["日期"]).dt.tz_localize(None)
    df["门店编号"] = df["门店编码"].astype(str).apply(_normalize_store_no)
    from services.store_service import get_store_code_to_name_map
    code_to_name = get_store_code_to_name_map(train_only=True) or get_store_code_to_name_map()
    df["门店"] = df["门店编号"].map(code_to_name).fillna(df["门店编号"])
    allowed_store_codes = get_train_enabled_store_codes()
    if allowed_store_codes:
        df = df[df["门店编号"].astype(str).isin(allowed_store_codes)].copy()
    allowed_product_codes = get_train_enabled_product_codes()
    if allowed_product_codes:
        df["商品代码"] = df["商品代码"].astype(str).apply(_normalize_p_no)
        df = df[df["商品代码"].isin(allowed_product_codes)].copy()
    allowed_categories = get_train_enabled_categories()
    if allowed_categories:
        df = df[df["商品类别"].astype(str).str.strip().isin(allowed_categories)].copy()
    df["商品类别"] = df["商品类别"].astype(str).str.strip()
    for col in ["品类销售", "品类销售额"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["品类销售"] = df["品类销售"].fillna(0.0)
    df["品类销售额"] = df["品类销售额"].fillna(0.0)
    df = (
        df.groupby(["门店", "门店编号", "日期", "商品类别"], as_index=False)[["品类销售", "品类销售额"]]
        .sum()
    )
    store_daily = (
        df.groupby(["门店编号", "日期"], as_index=False)["品类销售额"]
        .sum()
        .rename(columns={"品类销售额": "门店当天销售额"})
    )
    df = df.merge(store_daily, on=["门店编号", "日期"], how="left")
    weather_df = fetch_weather()
    weather_df = merge_store_weather(df, weather_df, store_col="门店编号", date_col="日期")
    weather_df = weather_df.rename(columns={"最大温度": "白天温度", "最小温度": "晚上温度"})
    weather_df["当天天气情况"] = weather_df["降水量"].apply(lambda v: "雨" if pd.notna(v) and float(v) > 0 else "晴")
    df = weather_df
    holiday_df = load_holiday()
    holiday_df["日期"] = pd.to_datetime(holiday_df["日期"]).dt.tz_localize(None)
    df = df.merge(holiday_df[["日期", "节假日因素"]], on="日期", how="left")
    df["节假日因素"] = df["节假日因素"].fillna("普通日").astype(str).str.strip().replace({"": "普通日"})
    df["当天天气情况"] = df["当天天气情况"].fillna("").astype(str).str.strip()
    if cache_key is not None:
        _CAT_SALES_CACHE[cache_key] = {"ts": _monotonic(), "df": df}
    return df


def supplement_category_feature_history(df_hist, target_date=None, live_category_df=None):
    hist = df_hist.copy()
    if hist.empty:
        return hist
    hist["日期"] = pd.to_datetime(hist["日期"]).dt.tz_localize(None)
    cache_max_date = hist["日期"].max()
    target_ts = pd.Timestamp(target_date or (date.today() + timedelta(days=1))).normalize()
    # 增量补数：只查缓存快照之后的明细(下面本就只用 > cache_max_date 的行)，避免全表聚合 ~20s
    live_df = (
        load_category_sales_data(since_date=cache_max_date)
        if live_category_df is None
        else live_category_df.copy()
    )
    if live_df is None or live_df.empty:
        return hist
    live_df["日期"] = pd.to_datetime(live_df["日期"]).dt.tz_localize(None)
    live_new = live_df[(live_df["日期"] > cache_max_date) & (live_df["日期"] < target_ts)].copy()
    if live_new.empty:
        return hist
    hist_raw = hist[[c for c in _CATEGORY_BASE_COLS if c in hist.columns]].copy()
    live_raw = live_new[[c for c in _CATEGORY_BASE_COLS if c in live_new.columns]].copy()
    combined = pd.concat([hist_raw, live_raw], ignore_index=True, sort=False)
    combined = combined.sort_values(["门店编号", "商品类别", "日期"]).drop_duplicates(
        subset=["门店编号", "商品类别", "日期"], keep="last"
    )
    return create_category_features(combined)


def _safe_cat_ratio(num, denom, fallback=1.0):
    try:
        d = float(denom)
        return float(num) / d if abs(d) > 1e-6 else float(fallback)
    except Exception:
        return float(fallback)


def _compute_cat_rolling_masked_mean(df, value_col, mask_col, mask_value, window, min_periods):
    result = pd.Series(index=df.index, dtype=float)
    for _, group in df.groupby(["门店编号", "商品类别"], sort=False):
        masked = group[value_col].shift(1).where(group[mask_col] == mask_value)
        rolled = masked.rolling(window, min_periods=min_periods).mean()
        result.loc[group.index] = rolled.to_numpy(dtype=float)
    return result


def _compute_cat_rolling_peak_mean(df, value_col, weekday_values, window, min_periods):
    result = pd.Series(index=df.index, dtype=float)
    for _, group in df.groupby(["门店编号", "商品类别"], sort=False):
        shifted = group[value_col].shift(1)
        masked = shifted.where(group["周几"].isin(list(weekday_values)))
        rolled = masked.rolling(window, min_periods=min_periods).mean()
        result.loc[group.index] = rolled.to_numpy(dtype=float)
    return result


def _compute_cat_weekend_peak_shift_features(df):
    latest_ratio = pd.Series(index=df.index, dtype=float)
    trend_ratio = pd.Series(index=df.index, dtype=float)
    for _, group in df.groupby(["门店编号", "商品类别"], sort=False):
        group = group.copy()
        group["日期"] = pd.to_datetime(group["日期"]).dt.tz_localize(None)
        weekend_daily = (
            group[group["周几"].isin([6, 7])][["日期", "品类销售额"]]
            .set_index("日期")
            .sort_index()
        )
        if weekend_daily.empty:
            latest_ratio.loc[group.index] = 1.0
            trend_ratio.loc[group.index] = 1.0
            continue
        weekend_weekly = weekend_daily["品类销售额"].resample("W-SUN").max().dropna().sort_index()
        for idx, row in group.iterrows():
            cutoff = pd.Timestamp(row["日期"]).normalize() - pd.Timedelta(days=1)
            hist = weekend_weekly[weekend_weekly.index <= cutoff]
            if hist.empty:
                latest_ratio.loc[idx] = 1.0
                trend_ratio.loc[idx] = 1.0
                continue
            latest = float(hist.iloc[-1])
            prev = float(hist.iloc[-2]) if len(hist) >= 2 else latest
            base = float(hist.tail(4).mean())
            latest_ratio.loc[idx] = _safe_cat_ratio(latest, base)
            trend_ratio.loc[idx] = _safe_cat_ratio(latest, prev)
    return latest_ratio.fillna(1.0), trend_ratio.fillna(1.0)


def create_category_features(df):
    df = df.copy()
    if df.empty:
        raise ValueError("品类销售数据为空")
    df["日期"] = pd.to_datetime(df["日期"]).dt.tz_localize(None)
    df["门店编号"] = df["门店编号"].astype(str)
    df["门店"] = df["门店"].astype(str)
    df["商品类别"] = df["商品类别"].astype(str)
    df["品类销售"] = pd.to_numeric(df["品类销售"], errors="coerce").fillna(0.0)
    df["品类销售额"] = pd.to_numeric(df["品类销售额"], errors="coerce").fillna(0.0)
    df["门店当天销售额"] = pd.to_numeric(df["门店当天销售额"], errors="coerce").fillna(0.0)
    df["最大温度"] = pd.to_numeric(df["白天温度"], errors="coerce")
    df["最小温度"] = pd.to_numeric(df["晚上温度"], errors="coerce")
    df["降水量"] = df["当天天气情况"].apply(lambda x: 5.0 if isinstance(x, str) and "雨" in x else 0.0)
    df["温差"] = df["最大温度"] - df["最小温度"]
    df["周几"] = df["日期"].dt.weekday + 1
    df["月份"] = df["日期"].dt.month
    df["季度"] = df["日期"].dt.quarter
    df["年"] = df["日期"].dt.year
    df["周序号"] = df["日期"].dt.isocalendar().week.astype(int)
    df["是否下雨"] = (df["降水量"].fillna(0) > 0).astype(int)
    df["是否周末"] = df["周几"].isin([6, 7]).astype(int)
    df["是否节假日"] = (df["节假日因素"] != "普通日").astype(int)
    df["雨天_周末"] = df["降水量"].fillna(0) * df["是否周末"]
    df["节假日_下雨"] = df["是否节假日"] * df["是否下雨"]
    df["节假日_周末"] = df["是否节假日"] * df["是否周末"]
    df["节假日_下雨_周末"] = df["节假日_下雨"] * df["是否周末"]
    df["节假日_下雨_周末_cat"] = df["节假日因素"] + "_" + df["是否下雨"].astype(str) + "_" + df["是否周末"].astype(str)
    df = df.sort_values(["门店编号", "商品类别", "日期"]).reset_index(drop=True)
    df["品类销售占比"] = df["品类销售额"] / (df["门店当天销售额"] + 1e-6)
    df["品类均价"] = df["品类销售额"] / (df["品类销售"] + 1e-6)
    g_store = df.groupby("门店编号")["门店当天销售额"]
    df["门店_昨日总额"] = g_store.shift(1)
    df["门店_近7天总额"] = g_store.shift(1).transform(lambda s: s.rolling(7, min_periods=1).sum())
    df["门店_近14天总额"] = g_store.shift(1).transform(lambda s: s.rolling(14, min_periods=1).sum())
    df["门店_近28天总额"] = g_store.shift(1).transform(lambda s: s.rolling(28, min_periods=1).sum())
    df["门店_近7天均总额"] = df["门店_近7天总额"] / 7.0
    df["门店_近14天均总额"] = df["门店_近14天总额"] / 14.0
    df["门店_近28天均总额"] = df["门店_近28天总额"] / 28.0
    df["门店_周几长期均总额"] = df.groupby(["门店编号", "周几"])["门店当天销售额"].transform(lambda s: s.shift(1).expanding(min_periods=3).mean()).fillna(0.0)

    g_cat_gmv = df.groupby(["门店编号", "商品类别"])["品类销售额"]
    g_cat_qty = df.groupby(["门店编号", "商品类别"])["品类销售"]
    g_cat_share = df.groupby(["门店编号", "商品类别"])["品类销售占比"]
    g_cat_price = df.groupby(["门店编号", "商品类别"])["品类均价"]
    df["cat_昨日GMV"] = g_cat_gmv.shift(1)
    df["cat_近3天GMV"] = g_cat_gmv.shift(1).transform(lambda s: s.rolling(3, min_periods=1).sum())
    df["cat_近7天GMV"] = g_cat_gmv.shift(1).transform(lambda s: s.rolling(7, min_periods=1).sum())
    df["cat_近14天GMV"] = g_cat_gmv.shift(1).transform(lambda s: s.rolling(14, min_periods=1).sum())
    df["cat_近28天GMV"] = g_cat_gmv.shift(1).transform(lambda s: s.rolling(28, min_periods=1).sum())
    df["cat_近7天均GMV"] = df["cat_近7天GMV"] / 7.0
    df["cat_近14天均GMV"] = df["cat_近14天GMV"] / 14.0
    df["cat_近28天均GMV"] = df["cat_近28天GMV"] / 28.0
    df["cat_上周同周几GMV"] = g_cat_gmv.shift(7)
    df["cat_上上周同周几GMV"] = g_cat_gmv.shift(14)
    df["cat_上上上周同周几GMV"] = g_cat_gmv.shift(21)
    df["cat_近4周同周几均GMV"] = df[["cat_上周同周几GMV", "cat_上上周同周几GMV", "cat_上上上周同周几GMV"]].mean(axis=1)
    df["cat_同周几趋势"] = df["cat_上周同周几GMV"] - df["cat_上上周同周几GMV"]
    df["cat_昨日偏离7均GMV"] = df["cat_昨日GMV"] - df["cat_近7天均GMV"]
    df["cat_近7日波动GMV"] = g_cat_gmv.shift(1).transform(lambda s: s.rolling(7, min_periods=2).std())
    df["cat_相对波动率GMV"] = df["cat_近7日波动GMV"] / (df["cat_近7天均GMV"] + 1e-6)
    df["cat_长期均GMV"] = g_cat_gmv.transform(lambda s: s.shift(1).expanding(min_periods=7).mean()).fillna(0.0)
    df["cat_周几长期均GMV"] = df.groupby(["门店编号", "商品类别", "周几"])["品类销售额"].transform(lambda s: s.shift(1).expanding(min_periods=3).mean()).fillna(0.0)
    df["cat_周几偏好强度GMV"] = df["cat_周几长期均GMV"] / (df["cat_长期均GMV"] + 1e-6)
    df["cat_昨日销量"] = g_cat_qty.shift(1)
    df["cat_近7天销量"] = g_cat_qty.shift(1).transform(lambda s: s.rolling(7, min_periods=1).sum())
    df["cat_近14天销量"] = g_cat_qty.shift(1).transform(lambda s: s.rolling(14, min_periods=1).sum())
    df["cat_近28天销量"] = g_cat_qty.shift(1).transform(lambda s: s.rolling(28, min_periods=1).sum())
    df["cat_近7天均销量"] = df["cat_近7天销量"] / 7.0
    df["cat_昨日占比"] = g_cat_share.shift(1)
    df["cat_近7天均占比"] = g_cat_share.shift(1).transform(lambda s: s.rolling(7, min_periods=1).mean())
    df["cat_近28天均占比"] = g_cat_share.shift(1).transform(lambda s: s.rolling(28, min_periods=1).mean())
    df["cat_昨日均价"] = g_cat_price.shift(1)
    df["cat_近7天均价"] = g_cat_price.shift(1).transform(lambda s: s.rolling(7, min_periods=1).mean())
    df["cat_近28天均价"] = g_cat_price.shift(1).transform(lambda s: s.rolling(28, min_periods=1).mean())
    df["cat_GMV强度_相对门店"] = df["cat_近7天均GMV"] / (df["门店_近7天均总额"] + 1e-6)

    # Group 1: 月份节奏
    df["月内日"] = df["日期"].dt.day
    df["是否月初窗口"] = df["月内日"].between(1, 5).astype(int)
    df["是否月末窗口"] = df["月内日"].between(26, 31).astype(int)
    df["是否10号窗口"] = df["月内日"].between(8, 11).astype(int)
    df["是否15号窗口"] = df["月内日"].between(13, 16).astype(int)
    df["是否发薪窗口"] = ((df["月内日"].between(13, 17)) | (df["月内日"].between(25, 31))).astype(int)

    # 节假日邻近窗口（从 df 的节假日因素列反推）
    _date_hol = df[["日期", "节假日因素"]].drop_duplicates("日期").sort_values("日期").copy()
    _date_range = pd.date_range(_date_hol["日期"].min(), _date_hol["日期"].max(), freq="D")
    _date_hol = _date_hol.set_index("日期").reindex(_date_range).reset_index()
    _date_hol.columns = ["日期", "节假日因素"]
    _date_hol["节假日因素"] = _date_hol["节假日因素"].fillna("普通日")
    _date_hol["_h"] = (_date_hol["节假日因素"] != "普通日").astype(int)
    _date_hol["前1天是否节假日"] = _date_hol["_h"].shift(-1).fillna(0).astype(int)
    _date_hol["前2天是否节假日"] = _date_hol["_h"].shift(-2).fillna(0).astype(int)
    _date_hol["后1天是否节假日"] = _date_hol["_h"].shift(1).fillna(0).astype(int)
    _date_hol["后2天是否节假日"] = _date_hol["_h"].shift(2).fillna(0).astype(int)
    df = df.merge(
        _date_hol[["日期", "前1天是否节假日", "前2天是否节假日", "后1天是否节假日", "后2天是否节假日"]],
        on="日期", how="left",
    )
    for _c in ["前1天是否节假日", "前2天是否节假日", "后1天是否节假日", "后2天是否节假日"]:
        df[_c] = pd.to_numeric(df[_c], errors="coerce").fillna(0).astype(int)
    df["节假日前窗口"] = ((df["前1天是否节假日"] == 1) | (df["前2天是否节假日"] == 1)).astype(int)
    df["节假日后窗口"] = ((df["后1天是否节假日"] == 1) | (df["后2天是否节假日"] == 1)).astype(int)
    df["是否稀有组合"] = ((df["是否节假日"] == 1) & (df["是否下雨"] == 1)).astype(int)
    df["连续雨天后首晴"] = (
        (df["是否下雨"] == 0)
        & (df.groupby(["门店编号", "商品类别"])["是否下雨"].shift(1).fillna(0) == 1)
        & (df.groupby(["门店编号", "商品类别"])["是否下雨"].shift(2).fillna(0) == 1)
    ).astype(int)

    # Group 2: 品类维度周末/峰值特征
    _wkend_gmv = df["品类销售额"].where(df["是否周末"] == 1, np.nan)
    _wkday_gmv = df["品类销售额"].where(df["是否周末"] == 0, np.nan)
    _sat_gmv = df["品类销售额"].where(df["周几"] == 6, np.nan)
    _sun_gmv = df["品类销售额"].where(df["周几"] == 7, np.nan)
    _g2 = [df["门店编号"], df["商品类别"]]
    df["cat_周末均值_截至昨天"] = _wkend_gmv.groupby(_g2).transform(lambda s: s.shift(1).expanding(min_periods=4).mean()).fillna(0.0)
    df["cat_工作日均值_截至昨天"] = _wkday_gmv.groupby(_g2).transform(lambda s: s.shift(1).expanding(min_periods=8).mean()).fillna(0.0)
    df["cat_周六均值_截至昨天"] = _sat_gmv.groupby(_g2).transform(lambda s: s.shift(1).expanding(min_periods=3).mean()).fillna(0.0)
    df["cat_周日均值_截至昨天"] = _sun_gmv.groupby(_g2).transform(lambda s: s.shift(1).expanding(min_periods=3).mean()).fillna(0.0)
    df["cat_周末_vs_工作日倍数"] = df["cat_周末均值_截至昨天"] / (df["cat_工作日均值_截至昨天"] + 1e-6)
    df["cat_周六_vs_工作日倍数"] = df["cat_周六均值_截至昨天"] / (df["cat_工作日均值_截至昨天"] + 1e-6)
    df["cat_周日_vs_工作日倍数"] = df["cat_周日均值_截至昨天"] / (df["cat_工作日均值_截至昨天"] + 1e-6)
    df["cat_近4周周末均值"] = _compute_cat_rolling_masked_mean(df, "品类销售额", "是否周末", 1, window=28, min_periods=4)
    df["cat_近4周工作日均值"] = _compute_cat_rolling_masked_mean(df, "品类销售额", "是否周末", 0, window=28, min_periods=8)
    df["cat_近4周周末放大倍数"] = df["cat_近4周周末均值"] / (df["cat_近4周工作日均值"] + 1e-6)
    df["cat_近4次周六均值"] = _compute_cat_rolling_peak_mean(df, "品类销售额", {6}, window=56, min_periods=2)
    df["cat_近4次周日均值"] = _compute_cat_rolling_peak_mean(df, "品类销售额", {7}, window=56, min_periods=2)
    df["cat_近4次周末峰值均值"] = _compute_cat_rolling_peak_mean(df, "品类销售额", {6, 7}, window=56, min_periods=3)
    _g_cat = df.groupby(["门店编号", "商品类别"])["品类销售额"]
    df["cat_近2周峰值"] = _g_cat.transform(lambda s: s.shift(1).rolling(14, min_periods=4).max())
    df["cat_近4周峰值"] = _g_cat.transform(lambda s: s.shift(1).rolling(28, min_periods=7).max())
    df["cat_近2周峰值_vs_近28天均值"] = df["cat_近2周峰值"] / (df["cat_长期均GMV"] + 1e-6)
    df["cat_近4周峰值_vs_近28天均值"] = df["cat_近4周峰值"] / (df["cat_长期均GMV"] + 1e-6)
    df["cat_最近周末峰值_vs_工作日均值"] = df["cat_近4次周末峰值均值"] / (df["cat_工作日均值_截至昨天"] + 1e-6)
    df["cat_近4次周末峰值趋势"] = df["cat_近4次周末峰值均值"] / (df["cat_周末均值_截至昨天"] + 1e-6)
    _cat_latest_ratio, _cat_trend_ratio = _compute_cat_weekend_peak_shift_features(df)
    df["cat_最近一轮周末峰值相对近四轮"] = _cat_latest_ratio
    df["cat_最近两轮周末峰值变化率"] = _cat_trend_ratio

    # Group 3: 节假日精细特征
    _normal_cat_gmv = df["品类销售额"].where(df["节假日因素"] == "普通日", np.nan)
    df["cat_普通日均GMV"] = _normal_cat_gmv.groupby(_g2).transform(lambda s: s.shift(1).expanding(min_periods=5).mean()).fillna(0.0)
    df["cat_节假日因素均GMV"] = df.groupby(["门店编号", "商品类别", "节假日因素"])["品类销售额"].transform(lambda s: s.shift(1).expanding(min_periods=3).mean()).fillna(0.0)
    df["cat_节假日相对普通日比值"] = df["cat_节假日因素均GMV"] / (df["cat_普通日均GMV"] + 1e-6)
    _global_cat_mean = df.groupby(["门店编号", "商品类别"])["品类销售额"].transform("mean")
    _grp_hr = df.groupby(["门店编号", "商品类别", "节假日因素", "是否下雨"])["品类销售额"]
    df["cat_节假日_下雨_历史均值"] = _grp_hr.transform(lambda s: s.shift(1).expanding(min_periods=2).mean())
    df["cat_节假日_下雨_历史样本数"] = _grp_hr.transform(lambda s: s.shift(1).expanding(min_periods=2).count())
    df["cat_节假日_下雨_平滑均值"] = (
        (df["cat_节假日_下雨_历史样本数"] * df["cat_节假日_下雨_历史均值"] + 10 * _global_cat_mean)
        / (df["cat_节假日_下雨_历史样本数"] + 10)
    )
    df["cat_节假日_下雨_相对强度"] = df["cat_节假日_下雨_平滑均值"] / (df["cat_长期均GMV"] + 1e-6)

    # Group 4: 天气敏感度
    _rain_cat_gmv = df["品类销售额"].where(df["是否下雨"] == 1, np.nan)
    df["cat_雨天均值"] = _rain_cat_gmv.groupby(_g2).transform(lambda s: s.shift(1).expanding(min_periods=3).mean()).fillna(0.0)
    df["cat_雨天敏感度"] = df["cat_雨天均值"] / (df["cat_长期均GMV"] + 1e-6)

    # Group 5: 同周几波动
    df["cat_同周几历史波动"] = df.groupby(["门店编号", "商品类别", "周几"])["品类销售额"].transform(lambda s: s.shift(1).rolling(4, min_periods=2).std())
    df["cat_前4同周几均值_语义"] = df.groupby(["门店编号", "商品类别", "周几"])["品类销售额"].transform(lambda s: s.shift(1).rolling(4, min_periods=1).mean())
    df["cat_同周几移动斜率_3周"] = (df["cat_上周同周几GMV"] - df["cat_上上上周同周几GMV"]) / 2.0
    df["cat_昨日偏离同周几常态"] = df["cat_昨日GMV"] - df.groupby(["门店编号", "商品类别"])["cat_前4同周几均值_语义"].shift(1)
    df["cat_昨日是否异常"] = (
        (df["cat_昨日偏离同周几常态"].abs() > 1.5 * df["cat_同周几历史波动"].fillna(1.0)).astype(float)
    ).fillna(0).astype(int)

    return df.drop(columns=["cat_前4同周几均值_语义", "_h", "前1天是否节假日", "前2天是否节假日", "后1天是否节假日", "后2天是否节假日"], errors="ignore")


def prepare_category_model_data(df, train_ratio=0.85):
    target = "品类销售额"
    df = df.copy()
    df["日期"] = pd.to_datetime(df["日期"]).dt.tz_localize(None)
    split_idx = max(1, min(len(df) - 1, int(len(df) * float(train_ratio))))
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    leakage_cols = {
        target,
        "日期",
        "门店名称",
        "白天温度",
        "晚上温度",
        "品类销售",
        "品类销售占比",
        "品类均价",
    }
    feature_cols = [c for c in df.columns if c not in leakage_cols]
    cat_candidates = ["门店编号", "门店", "商品类别", "节假日因素", "节假日_下雨_周末_cat", "当天天气情况"]
    cat_cols = [c for c in cat_candidates if c in feature_cols]
    if "cat_昨日GMV" in train_df.columns:
        train_df = train_df[train_df["cat_昨日GMV"].notna()].copy()
    if "cat_昨日GMV" in test_df.columns:
        test_df = test_df[test_df["cat_昨日GMV"].notna()].copy()
    return train_df, test_df, feature_cols, cat_cols, target


def _prepare_category_inference_frame(frame, feature_cols, cat_cols):
    prepared = frame.copy()
    for col in feature_cols:
        if col not in prepared.columns:
            prepared[col] = 0
    prepared = prepared[feature_cols].copy()
    for col in cat_cols:
        if col in prepared.columns:
            prepared.loc[:, col] = prepared[col].astype(str)
    return prepared


def _build_category_catboost_model(train_df, test_df, feature_cols, cat_cols, target, model_config=None):
    cfg = dict(model_config or {})
    model = CatBoostRegressor(
        iterations=int(cfg.get("iterations", 1200) or 1200),
        learning_rate=float(cfg.get("learning_rate", 0.05) or 0.05),
        depth=int(cfg.get("depth", 8) or 8),
        l2_leaf_reg=float(cfg.get("l2_leaf_reg", 6.0) or 6.0),
        loss_function=str(cfg.get("loss_function", "RMSE") or "RMSE"),
        eval_metric=str(cfg.get("eval_metric", "RMSE") or "RMSE"),
        random_seed=RANDOM_SEED,
        verbose=False,
        allow_writing_files=False,
    )
    X_train = _prepare_category_inference_frame(train_df, feature_cols, cat_cols)
    X_test = _prepare_category_inference_frame(test_df, feature_cols, cat_cols)
    y_train = pd.to_numeric(train_df[target], errors="coerce").fillna(0.0)
    y_test = pd.to_numeric(test_df[target], errors="coerce").fillna(0.0)
    eval_set = (X_test, y_test) if len(X_test) and len(y_test) else None
    model.fit(X_train, y_train, cat_features=cat_cols, eval_set=eval_set, use_best_model=False)
    return model


def train_category_model(train_df, test_df, feature_cols, cat_cols, target, model_config=None, engine="prophet"):
    if _normalize_engine(engine) == "catboost":
        model = _build_category_catboost_model(train_df, test_df, feature_cols, cat_cols, target, model_config=model_config)
        X_test = _prepare_category_inference_frame(test_df, feature_cols, cat_cols)
        y_test = pd.to_numeric(test_df[target], errors="coerce").fillna(0.0)
        return model, X_test, y_test, None
    train_frame = _category_prophet_frame(train_df, include_target=True)
    test_frame = _category_prophet_frame(test_df, include_target=True)
    models = {}
    for keys, group in train_frame.groupby(["门店编号", "商品类别"], sort=False):
        if len(group) < 10:
            continue
        models[tuple(str(v) for v in keys)] = build_prophet_model(group, _CATEGORY_PROPHET_REGRESSORS, model_config=model_config)
    model = MultiSeriesProphetBundle(models, ["门店编号", "商品类别"], _CATEGORY_PROPHET_REGRESSORS)
    return model, test_frame[["门店编号", "商品类别", "ds", *_CATEGORY_PROPHET_REGRESSORS]], test_frame["y"], None


def evaluate_category_model(model, X_test, y_test):
    pred = model.predict(X_test)
    y_true = np.asarray(y_test, dtype=float)
    abs_err = np.abs(y_true - np.asarray(pred, dtype=float))
    actual_abs = np.abs(y_true)
    return {
        "mae": float(mean_absolute_error(y_true, pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, pred))),
        "r2": float(r2_score(y_true, pred)) if len(y_true) >= 2 else 0.0,
        "mape": float(np.mean(abs_err / (actual_abs + 1e-6))),
        "wmape": float(abs_err.sum() / (actual_abs.sum() + 1e-6)),
    }


def save_category_artifacts(model, df, weather_df, holiday_df, metrics, feature_cols, cat_cols, test_days, engine="prophet", importance=None, train_ratio=None, backtest_pred_df=None):
    model_path, meta_path, cache_path = _category_artifact_paths(engine=engine)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if _normalize_engine(engine) == "catboost":
        model.save_model(str(model_path))
    else:
        with model_path.open("wb") as fh:
            pickle.dump(model, fh)
    meta = {
        "trained_at": pd.Timestamp.now().isoformat(),
        "model_type": _normalize_engine(engine),
        "engine": _normalize_engine(engine),
        "feature_cols": feature_cols,
        "cat_cols": list(cat_cols or []),
        "regressor_cols": list(_CATEGORY_PROPHET_REGRESSORS) if _normalize_engine(engine) == "prophet" else [],
        "train_ratio": float(train_ratio) if train_ratio is not None else None,
        "test_ratio": float(1.0 - train_ratio) if train_ratio is not None else None,
        "test_days": int(test_days),
        "metrics": metrics,
        "importance_top": list((importance or [])[:15]),
        "importance_full": list(importance or []),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.to_pickle(
        {
            "df": df,
            "weather_df": weather_df,
            "holiday_df": holiday_df,
            "backtest_pred_df": backtest_pred_df if backtest_pred_df is not None else pd.DataFrame(),
        },
        cache_path,
    )
    return meta


def train_category_and_cache(future_days=14, train_ratio=0.85, start_date=None, cutoff_date=None, model_config=None, engine="prophet"):
    engine = _normalize_engine(engine)
    weather_df = fetch_weather(future_days=future_days)
    holiday_df = load_holiday()
    category_df = load_category_sales_data()
    if start_date is not None:
        category_df = category_df[pd.to_datetime(category_df["日期"]) >= pd.Timestamp(start_date)].copy()
    if cutoff_date is not None:
        category_df = category_df[pd.to_datetime(category_df["日期"]) <= pd.Timestamp(cutoff_date)].copy()
    category_model_df = create_category_features(category_df)
    backtest_days = 14
    if engine == "catboost":
        train_df, test_df, feature_cols, cat_cols, target = prepare_category_model_data(category_model_df, train_ratio=train_ratio)
        if train_df.empty or len(train_df) < 10:
            raise ValueError("品类数据不足，无法训练 CatBoost 模型")
        test_model = _build_category_catboost_model(train_df, test_df, feature_cols, cat_cols, target, model_config=model_config)
        X_test = _prepare_category_inference_frame(test_df, feature_cols, cat_cols)
        y_test = pd.to_numeric(test_df[target], errors="coerce").fillna(0.0)
        test_pred_arr = np.clip(np.asarray(test_model.predict(X_test), dtype=float), a_min=0.0, a_max=None)
        metrics = evaluate_category_model(test_model, X_test, y_test)
        backtest_pred_df = test_df[["日期", "门店编号", "商品类别", "品类销售额"]].copy().reset_index(drop=True)
        backtest_pred_df["预测GMV"] = test_pred_arr
        full_X = _prepare_category_inference_frame(category_model_df, feature_cols, cat_cols)
        full_y = pd.to_numeric(category_model_df[target], errors="coerce").fillna(0.0)
        model = CatBoostRegressor(
            iterations=int((model_config or {}).get("iterations", 1200) or 1200),
            learning_rate=float((model_config or {}).get("learning_rate", 0.05) or 0.05),
            depth=int((model_config or {}).get("depth", 8) or 8),
            l2_leaf_reg=float((model_config or {}).get("l2_leaf_reg", 6.0) or 6.0),
            loss_function=str((model_config or {}).get("loss_function", "RMSE") or "RMSE"),
            eval_metric=str((model_config or {}).get("eval_metric", "RMSE") or "RMSE"),
            random_seed=RANDOM_SEED,
            verbose=False,
            allow_writing_files=False,
        )
        model.fit(full_X, full_y, cat_features=cat_cols)
        importance = get_feature_importance(model)
        meta = save_category_artifacts(
            model,
            category_model_df,
            weather_df,
            holiday_df,
            metrics,
            feature_cols,
            cat_cols,
            backtest_days,
            engine=engine,
            importance=importance,
            train_ratio=train_ratio,
            backtest_pred_df=backtest_pred_df,
        )
    else:
        prophet_df = _category_prophet_frame(category_model_df, include_target=True)
        preds = []
        actuals = []
        full_models = {}
        for keys, group in prophet_df.groupby(["门店编号", "商品类别"], sort=False):
            group = group.sort_values("ds").reset_index(drop=True)
            if len(group) < 10:
                continue
            split_idx = max(1, min(len(group) - 1, int(len(group) * float(train_ratio))))
            train_group = group.iloc[:split_idx].copy()
            test_group = group.iloc[split_idx:].copy()
            if len(test_group):
                test_model = build_prophet_model(train_group, _CATEGORY_PROPHET_REGRESSORS, model_config=model_config)
                preds.extend(test_model.predict(test_group[["ds", *_CATEGORY_PROPHET_REGRESSORS]])["yhat"].clip(lower=0.0).tolist())
                actuals.extend(test_group["y"].astype(float).tolist())
            full_models[tuple(str(v) for v in keys)] = build_prophet_model(group, _CATEGORY_PROPHET_REGRESSORS, model_config=model_config)
        if not full_models:
            raise ValueError("品类数据不足，无法训练 Prophet 模型")
        model = MultiSeriesProphetBundle(full_models, ["门店编号", "商品类别"], _CATEGORY_PROPHET_REGRESSORS)
        if actuals:
            y_true = np.asarray(actuals, dtype=float)
            y_pred = np.asarray(preds, dtype=float)
            abs_err = np.abs(y_true - y_pred)
            actual_abs = np.abs(y_true)
            metrics = {
                "mae": float(mean_absolute_error(y_true, y_pred)),
                "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
                "r2": float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else 0.0,
                "mape": float(np.mean(abs_err / (actual_abs + 1e-6))),
                "wmape": float(abs_err.sum() / (actual_abs.sum() + 1e-6)),
            }
        else:
            metrics = {"mae": 0.0, "rmse": 0.0, "r2": 0.0, "mape": 0.0, "wmape": 0.0}
        feature_cols = ["门店编号", "商品类别", "ds", *_CATEGORY_PROPHET_REGRESSORS]
        meta = save_category_artifacts(
            model,
            category_model_df,
            weather_df,
            holiday_df,
            metrics,
            feature_cols,
            [],
            backtest_days,
            engine=engine,
            importance=[],
            train_ratio=train_ratio,
        )
    return model, meta, category_model_df, None


def load_category_model_and_cache(engine="prophet"):
    model_path, meta_path, cache_path = _category_artifact_paths(engine=engine)
    if not model_path.exists() or not cache_path.exists():
        return None, None, None
    try:
        if _normalize_engine(engine) == "catboost":
            model = CatBoostRegressor()
            model.load_model(str(model_path))
        else:
            with model_path.open("rb") as fh:
                model = pickle.load(fh)
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        cache = pd.read_pickle(cache_path)
        cache["weather_df"] = fetch_weather()
        cache["holiday_df"] = load_holiday()
        if isinstance(cache, dict):
            meta["_backtest_pred_df"] = cache.get("backtest_pred_df")
    except Exception:
        return None, None, None
    return model, meta, cache


def build_category_tomorrow_features(df_hist, store_id, predicted_store_sales, target_date=None, weather_df=None, holiday_df=None, feature_cols=None, cat_cols=None, engine="prophet"):
    target_store_id = resolve_store_id(store_id)
    target_ts = pd.Timestamp(target_date or (date.today() + timedelta(days=1))).normalize()
    df_hist = df_hist.copy()
    df_hist["日期"] = pd.to_datetime(df_hist["日期"]).dt.tz_localize(None)
    store_hist = df_hist[df_hist["门店编号"].apply(_normalize_store_no) == target_store_id].copy()
    if store_hist.empty:
        raise ValueError(f"未找到门店 {target_store_id} 的品类历史数据")

    holiday_factor = "普通日"
    if holiday_df is not None and not holiday_df.empty:
        holiday_df = holiday_df.copy()
        holiday_df["日期"] = pd.to_datetime(holiday_df["日期"]).dt.tz_localize(None)
        row = holiday_df.loc[holiday_df["日期"] == target_ts, "节假日因素"]
        if not row.empty:
            holiday_factor = str(row.iloc[0])

    categories = store_hist["商品类别"].dropna().astype(str).unique().tolist()
    weather_row = get_weather_row_for_date(weather_df, target_ts, store_id=target_store_id) if weather_df is not None and not weather_df.empty else None
    rows = []
    store_daily = store_hist[["日期", "门店当天销售额"]].drop_duplicates("日期").sort_values("日期").reset_index(drop=True)
    store_same_wd = store_daily[store_daily["日期"].dt.weekday + 1 == target_ts.weekday() + 1]["门店当天销售额"]
    # Pre-compute shared date/store-level values for all categories
    _tom_day = target_ts.day
    _tom_holiday_before = 0
    _tom_holiday_after = 0
    if holiday_df is not None and not holiday_df.empty:
        _hdf_n = holiday_df.copy()
        _hdf_n["日期"] = pd.to_datetime(_hdf_n["日期"]).dt.tz_localize(None)
        for _nd in [1, 2]:
            _r = _hdf_n.loc[_hdf_n["日期"] == target_ts + pd.Timedelta(days=_nd), "节假日因素"]
            if not _r.empty and str(_r.iloc[0]) != "普通日":
                _tom_holiday_before = 1
            _r = _hdf_n.loc[_hdf_n["日期"] == target_ts - pd.Timedelta(days=_nd), "节假日因素"]
            if not _r.empty and str(_r.iloc[0]) != "普通日":
                _tom_holiday_after = 1
    _store_rain_hist = (
        store_hist[["日期", "是否下雨"]].drop_duplicates("日期").sort_values("日期")
        if "是否下雨" in store_hist.columns else pd.DataFrame()
    )
    _store_yd_rain = float(_store_rain_hist["是否下雨"].iloc[-1]) if len(_store_rain_hist) >= 1 else 0.0
    _store_d2_rain = float(_store_rain_hist["是否下雨"].iloc[-2]) if len(_store_rain_hist) >= 2 else 0.0
    for category in categories:
        cat_hist = store_hist[store_hist["商品类别"] == category].sort_values("日期").copy()
        if cat_hist.empty:
            continue
        gmvs = cat_hist["品类销售额"].astype(float)
        qtys = cat_hist["品类销售"].astype(float)
        shares = (gmvs / (cat_hist["门店当天销售额"].astype(float) + 1e-6)).astype(float)
        prices = (gmvs / (qtys + 1e-6)).astype(float)
        row = {
            "日期": target_ts,
            "门店编号": str(cat_hist["门店编号"].iloc[-1]),
            "门店": str(cat_hist["门店"].iloc[-1]),
            "商品类别": str(category),
            "门店当天销售额": float(predicted_store_sales),
            "品类销售": float(qtys.iloc[-1]) if len(qtys) else 0.0,
            "品类销售占比": float(shares.iloc[-1]) if len(shares) else 0.0,
            "品类均价": float(prices.iloc[-1]) if len(prices) else 0.0,
            "节假日因素": holiday_factor,
            "周几": target_ts.weekday() + 1,
            "月份": target_ts.month,
            "季度": target_ts.quarter,
            "年": target_ts.year,
            "周序号": int(target_ts.isocalendar().week),
            "白天温度": float(weather_row["最大温度"]) if weather_row is not None and pd.notna(weather_row.get("最大温度")) else np.nan,
            "晚上温度": float(weather_row["最小温度"]) if weather_row is not None and pd.notna(weather_row.get("最小温度")) else np.nan,
            "当天天气情况": ("雨" if weather_row is not None and pd.notna(weather_row.get("降水量")) and float(weather_row.get("降水量") or 0.0) > 0 else "晴"),
        }
        row["是否周末"] = 1 if row["周几"] in [6, 7] else 0
        row["是否节假日"] = 0 if holiday_factor == "普通日" else 1
        row["降水量"] = 5.0 if row["当天天气情况"] == "雨" else 0.0
        row["温差"] = (
            float(row["白天温度"] - row["晚上温度"])
            if pd.notna(row["白天温度"]) and pd.notna(row["晚上温度"])
            else np.nan
        )
        row["是否下雨"] = 1 if row["降水量"] > 0 else 0
        row["雨天_周末"] = row["降水量"] * row["是否周末"]
        row["节假日_下雨"] = row["是否节假日"] * row["是否下雨"]
        row["节假日_周末"] = row["是否节假日"] * row["是否周末"]
        row["节假日_下雨_周末"] = row["节假日_下雨"] * row["是否周末"]
        row["节假日_下雨_周末_cat"] = f"{holiday_factor}_{row['是否下雨']}_{row['是否周末']}"
        row["门店_昨日总额"] = float(store_daily["门店当天销售额"].iloc[-1])
        row["门店_近7天总额"] = float(store_daily["门店当天销售额"].tail(7).sum())
        row["门店_近14天总额"] = float(store_daily["门店当天销售额"].tail(14).sum())
        row["门店_近28天总额"] = float(store_daily["门店当天销售额"].tail(28).sum())
        row["门店_近7天均总额"] = row["门店_近7天总额"] / 7.0
        row["门店_近14天均总额"] = row["门店_近14天总额"] / 14.0
        row["门店_近28天均总额"] = row["门店_近28天总额"] / 28.0
        row["门店_周几长期均总额"] = float(store_same_wd.mean()) if len(store_same_wd) else row["门店_近7天均总额"]
        row["cat_昨日GMV"] = float(gmvs.iloc[-1])
        row["cat_近3天GMV"] = float(gmvs.tail(3).sum())
        row["cat_近7天GMV"] = float(gmvs.tail(7).sum())
        row["cat_近14天GMV"] = float(gmvs.tail(14).sum())
        row["cat_近28天GMV"] = float(gmvs.tail(28).sum())
        row["cat_近7天均GMV"] = row["cat_近7天GMV"] / 7.0
        row["cat_近14天均GMV"] = row["cat_近14天GMV"] / 14.0
        row["cat_近28天均GMV"] = row["cat_近28天GMV"] / 28.0
        row["cat_上周同周几GMV"] = float(gmvs.iloc[-7]) if len(gmvs) >= 7 else row["cat_近7天均GMV"]
        row["cat_上上周同周几GMV"] = float(gmvs.iloc[-14]) if len(gmvs) >= 14 else row["cat_近14天均GMV"]
        row["cat_上上上周同周几GMV"] = float(gmvs.iloc[-21]) if len(gmvs) >= 21 else row["cat_近28天均GMV"]
        row["cat_近4周同周几均GMV"] = float(np.mean([row["cat_上周同周几GMV"], row["cat_上上周同周几GMV"], row["cat_上上上周同周几GMV"]]))
        row["cat_同周几趋势"] = row["cat_上周同周几GMV"] - row["cat_上上周同周几GMV"]
        row["cat_昨日偏离7均GMV"] = row["cat_昨日GMV"] - row["cat_近7天均GMV"]
        row["cat_近7日波动GMV"] = float(gmvs.tail(7).std()) if len(gmvs) >= 2 else 0.0
        row["cat_相对波动率GMV"] = row["cat_近7日波动GMV"] / (row["cat_近7天均GMV"] + 1e-6)
        row["cat_长期均GMV"] = float(gmvs.mean())
        same_wd_gmvs = cat_hist[cat_hist["日期"].dt.weekday + 1 == row["周几"]]["品类销售额"].astype(float)
        row["cat_周几长期均GMV"] = float(same_wd_gmvs.mean()) if len(same_wd_gmvs) else row["cat_长期均GMV"]
        row["cat_周几偏好强度GMV"] = row["cat_周几长期均GMV"] / (row["cat_长期均GMV"] + 1e-6)
        row["cat_昨日销量"] = float(qtys.iloc[-1]) if len(qtys) else 0.0
        row["cat_近7天销量"] = float(qtys.tail(7).sum())
        row["cat_近14天销量"] = float(qtys.tail(14).sum())
        row["cat_近28天销量"] = float(qtys.tail(28).sum())
        row["cat_近7天均销量"] = row["cat_近7天销量"] / 7.0
        row["cat_昨日占比"] = float(shares.iloc[-1]) if len(shares) else 0.0
        row["cat_近7天均占比"] = float(shares.tail(7).mean()) if len(shares) else 0.0
        row["cat_近28天均占比"] = float(shares.tail(28).mean()) if len(shares) else 0.0
        row["cat_昨日均价"] = float(prices.iloc[-1]) if len(prices) else 0.0
        row["cat_近7天均价"] = float(prices.tail(7).mean()) if len(prices) else 0.0
        row["cat_近28天均价"] = float(prices.tail(28).mean()) if len(prices) else 0.0
        row["cat_GMV强度_相对门店"] = row["cat_近7天均GMV"] / (row["门店_近7天均总额"] + 1e-6)

        # Group 1: 月份节奏
        row["月内日"] = _tom_day
        row["是否月初窗口"] = int(1 <= _tom_day <= 5)
        row["是否月末窗口"] = int(26 <= _tom_day <= 31)
        row["是否10号窗口"] = int(8 <= _tom_day <= 11)
        row["是否15号窗口"] = int(13 <= _tom_day <= 16)
        row["是否发薪窗口"] = int(13 <= _tom_day <= 17 or 25 <= _tom_day <= 31)
        row["节假日前窗口"] = _tom_holiday_before
        row["节假日后窗口"] = _tom_holiday_after
        row["是否稀有组合"] = row["是否节假日"] * row["是否下雨"]
        row["连续雨天后首晴"] = int(row["是否下雨"] == 0 and _store_yd_rain > 0 and _store_d2_rain > 0)

        # Group 2: 品类周末/峰值特征
        _wk_ch = cat_hist[cat_hist["日期"].dt.weekday.isin([5, 6])]["品类销售额"].astype(float)
        _wd_ch = cat_hist[~cat_hist["日期"].dt.weekday.isin([5, 6])]["品类销售额"].astype(float)
        _sat_ch = cat_hist[cat_hist["日期"].dt.weekday == 5]["品类销售额"].astype(float)
        _sun_ch = cat_hist[cat_hist["日期"].dt.weekday == 6]["品类销售额"].astype(float)
        _cwm = float(_wk_ch.tail(12).mean()) if not _wk_ch.empty else float(gmvs.mean())
        _cdm = float(_wd_ch.tail(20).mean()) if not _wd_ch.empty else float(gmvs.mean())
        _csm = float(_sat_ch.tail(8).mean()) if not _sat_ch.empty else _cwm
        _cum = float(_sun_ch.tail(8).mean()) if not _sun_ch.empty else _cwm
        row["cat_周末均值_截至昨天"] = _cwm
        row["cat_工作日均值_截至昨天"] = _cdm
        row["cat_周末_vs_工作日倍数"] = _cwm / (_cdm + 1e-6)
        row["cat_周六均值_截至昨天"] = _csm
        row["cat_周日均值_截至昨天"] = _cum
        row["cat_周六_vs_工作日倍数"] = _csm / (_cdm + 1e-6)
        row["cat_周日_vs_工作日倍数"] = _cum / (_cdm + 1e-6)
        _r28 = cat_hist.tail(28)
        _r14 = cat_hist.tail(14)
        _r28_wk = _r28[_r28["日期"].dt.weekday.isin([5, 6])]["品类销售额"].astype(float)
        _r28_wd = _r28[~_r28["日期"].dt.weekday.isin([5, 6])]["品类销售额"].astype(float)
        row["cat_近4周周末均值"] = float(_r28_wk.mean()) if not _r28_wk.empty else 0.0
        row["cat_近4周工作日均值"] = float(_r28_wd.mean()) if not _r28_wd.empty else 0.0
        row["cat_近4周周末放大倍数"] = row["cat_近4周周末均值"] / (row["cat_近4周工作日均值"] + 1e-6)
        row["cat_近4次周六均值"] = float(_sat_ch.tail(4).mean()) if not _sat_ch.empty else _csm
        row["cat_近4次周日均值"] = float(_sun_ch.tail(4).mean()) if not _sun_ch.empty else _cum
        row["cat_近4次周末峰值均值"] = float(_wk_ch.tail(4).mean()) if not _wk_ch.empty else _cwm
        row["cat_近2周峰值"] = float(_r14["品类销售额"].max()) if not _r14.empty else float(gmvs.max())
        row["cat_近4周峰值"] = float(_r28["品类销售额"].max()) if not _r28.empty else float(gmvs.max())
        _r28_mean = float(_r28["品类销售额"].mean()) if not _r28.empty else float(gmvs.mean())
        row["cat_近2周峰值_vs_近28天均值"] = row["cat_近2周峰值"] / (_r28_mean + 1e-6)
        row["cat_近4周峰值_vs_近28天均值"] = row["cat_近4周峰值"] / (_r28_mean + 1e-6)
        row["cat_最近周末峰值_vs_工作日均值"] = row["cat_近4次周末峰值均值"] / (_cdm + 1e-6)
        row["cat_近4次周末峰值趋势"] = row["cat_近4次周末峰值均值"] / (_cwm + 1e-6)
        _wk_sdf = cat_hist[cat_hist["日期"].dt.weekday.isin([5, 6])][["日期", "品类销售额"]].set_index("日期").sort_index()
        if not _wk_sdf.empty:
            _wk_peaks = _wk_sdf["品类销售额"].resample("W-SUN").max().dropna().sort_index()
            _wk_hist_f = _wk_peaks[_wk_peaks.index <= (target_ts - pd.Timedelta(days=1))]
            if len(_wk_hist_f) >= 1:
                _lp = float(_wk_hist_f.iloc[-1])
                _pp = float(_wk_hist_f.iloc[-2]) if len(_wk_hist_f) >= 2 else _lp
                _bp = float(_wk_hist_f.tail(4).mean())
                row["cat_最近一轮周末峰值相对近四轮"] = _lp / (_bp + 1e-6)
                row["cat_最近两轮周末峰值变化率"] = _lp / (_pp + 1e-6)
            else:
                row["cat_最近一轮周末峰值相对近四轮"] = 1.0
                row["cat_最近两轮周末峰值变化率"] = 1.0
        else:
            row["cat_最近一轮周末峰值相对近四轮"] = 1.0
            row["cat_最近两轮周末峰值变化率"] = 1.0

        # Group 3: 节假日精细特征
        _clm = row["cat_长期均GMV"]
        _norm_g = cat_hist.loc[cat_hist["节假日因素"] == "普通日", "品类销售额"].astype(float) if "节假日因素" in cat_hist.columns else gmvs
        _cat_nm = float(_norm_g.mean()) if not _norm_g.empty else _clm
        _hol_g = cat_hist.loc[cat_hist["节假日因素"].astype(str) == str(holiday_factor), "品类销售额"].astype(float) if "节假日因素" in cat_hist.columns else pd.Series(dtype=float)
        _cat_hm = float(_hol_g.mean()) if not _hol_g.empty else _cat_nm
        row["cat_普通日均GMV"] = _cat_nm
        row["cat_节假日因素均GMV"] = _cat_hm
        row["cat_节假日相对普通日比值"] = _cat_hm / (_cat_nm + 1e-6)
        if "节假日因素" in cat_hist.columns and "是否下雨" in cat_hist.columns:
            _rh = cat_hist.loc[(cat_hist["节假日因素"].astype(str) == str(holiday_factor)) & (cat_hist["是否下雨"] == row["是否下雨"]), "品类销售额"].astype(float)
            _rh_n, _rh_m = len(_rh), float(_rh.mean()) if len(_rh) > 0 else _clm
        else:
            _rh_n, _rh_m = 0, _clm
        row["cat_节假日_下雨_平滑均值"] = float((_rh_n * _rh_m + 10 * _clm) / (_rh_n + 10))
        row["cat_节假日_下雨_相对强度"] = row["cat_节假日_下雨_平滑均值"] / (_clm + 1e-6)

        # Group 4: 天气敏感度
        _rain_g = cat_hist.loc[cat_hist["是否下雨"] == 1, "品类销售额"].astype(float) if "是否下雨" in cat_hist.columns else pd.Series(dtype=float)
        row["cat_雨天均值"] = float(_rain_g.mean()) if not _rain_g.empty else _clm
        row["cat_雨天敏感度"] = row["cat_雨天均值"] / (_clm + 1e-6)

        # Group 5: 同周几波动
        _wd_g = cat_hist[cat_hist["日期"].dt.weekday + 1 == row["周几"]]["品类销售额"].astype(float)
        row["cat_同周几历史波动"] = float(_wd_g.std()) if len(_wd_g) >= 2 else 0.0
        row["cat_同周几移动斜率_3周"] = (row["cat_上周同周几GMV"] - row["cat_上上上周同周几GMV"]) / 2.0
        row["cat_昨日偏离同周几常态"] = row["cat_昨日GMV"] - row["cat_周几长期均GMV"]
        row["cat_昨日是否异常"] = int(abs(row["cat_昨日偏离同周几常态"]) > 1.5 * row["cat_同周几历史波动"] if row["cat_同周几历史波动"] > 0 else False)

        rows.append(row)
    tomorrow_df = pd.DataFrame(rows)
    if tomorrow_df.empty:
        raise ValueError(f"门店 {target_store_id} 没有可用的品类历史数据")
    if _normalize_engine(engine) == "catboost":
        feature_df = _prepare_category_inference_frame(tomorrow_df, feature_cols or [], cat_cols or [])
    else:
        feature_df = _category_prophet_frame(tomorrow_df, include_target=False)
        if feature_cols:
            for col in feature_cols:
                if col not in feature_df.columns:
                    feature_df[col] = 0
            feature_df = feature_df[feature_cols]
    return tomorrow_df.reset_index(drop=True), feature_df.reset_index(drop=True), target_ts


def predict_category_gmv_tomorrow(model, df_hist, feature_cols, store_id, predicted_store_sales, weather_df, holiday_df, target_date=None, cat_cols=None, engine="prophet"):
    tomorrow_rows, tomorrow_features, target_ts = build_category_tomorrow_features(
        df_hist,
        store_id,
        predicted_store_sales,
        target_date=target_date,
        weather_df=weather_df,
        holiday_df=holiday_df,
        feature_cols=feature_cols,
        cat_cols=cat_cols,
        engine=engine,
    )
    raw_pred = np.clip(np.asarray(model.predict(tomorrow_features), dtype=float), a_min=0.0, a_max=None)
    result = tomorrow_rows[["门店编号", "门店", "商品类别"]].copy()
    result["预测GMV_raw"] = raw_pred
    result["预测GMV"] = result["预测GMV_raw"]
    result["预测GMV"] = result["预测GMV"].clip(lower=0).round(2)
    result["预测占比"] = (result["预测GMV"] / (float(predicted_store_sales) + 1e-6)).round(4)
    result["预测日期"] = target_ts.strftime("%Y-%m-%d")
    return result.sort_values("预测GMV", ascending=False).reset_index(drop=True)


def fetch_product_sales_range(store_id, product_id, start_date, end_date):
    resolved_store_id = resolve_store_id(store_id)
    df = pd.read_sql(
        f"""
        SELECT
            DATE(日期) AS 日期,
            门店编码,
            商品类别 AS 产品编号,
            商品类别 AS 产品名,
            SUM(数量) AS 当日销售量
        FROM 订单明细
        WHERE DATE(日期) BETWEEN '{start_date}' AND '{end_date}'
          AND 门店编码 = '{resolved_store_id}'
          AND 商品类别 = '{product_id}'
          AND 商品名称 NOT LIKE '%%赠%%'
        GROUP BY DATE(日期), 门店编码, 商品类别
        ORDER BY DATE(日期)
        """,
        _get_db_engine(),
    )
    df["日期"] = pd.to_datetime(df["日期"])
    df["门店编号"] = df["门店编码"].astype(str).apply(_normalize_store_no)
    from services.store_service import get_store_code_to_name_map
    code_to_name = get_store_code_to_name_map() or {}
    df["门店"] = df["门店编号"].map(code_to_name).fillna(df["门店编号"])
    return df


def fetch_store_sales_range(store_id, start_date, end_date):
    resolved_store_id = resolve_store_id(store_id)
    df = pd.read_sql(
        f"""
        SELECT
            DATE(日期) AS 日期,
            门店编码,
            SUM(实际销售金额) AS 当日总销售额
        FROM 订单明细
        WHERE DATE(日期) BETWEEN '{start_date}' AND '{end_date}'
          AND 门店编码 = '{resolved_store_id}'
          AND 商品名称 NOT LIKE '%%赠%%'
        GROUP BY DATE(日期), 门店编码
        ORDER BY DATE(日期)
        """,
        _get_db_engine(),
    )
    if df.empty:
        return df
    df["日期"] = pd.to_datetime(df["日期"])
    df["门店编号"] = df["门店编码"].astype(str).apply(_normalize_store_no)
    from services.store_service import get_store_code_to_name_map
    code_to_name = get_store_code_to_name_map() or {}
    df["门店"] = df["门店编号"].map(code_to_name).fillna(df["门店编号"])
    df["当日总销售额"] = pd.to_numeric(df["当日总销售额"], errors="coerce")
    return df[["日期", "门店", "门店编号", "当日总销售额"]]


def fetch_category_hourly_sales_range(product_id, start_date=None, end_date=None):
    from .common import HOURLY_COLUMNS
    select_cols = ", ".join([f"SUM(`{col}`) AS `{col}`" for col in HOURLY_COLUMNS])
    sql = (
        f"SELECT DATE(日期) AS 日期, 商品类别 AS 产品编号, 商品类别 AS 产品名, {select_cols} "
        f"FROM ("
        f"SELECT 日期, 商品类别, "
        f"CASE WHEN HOUR(收款时间)=8 THEN 数量 ELSE 0 END AS `8点`, "
        f"CASE WHEN HOUR(收款时间)=9 THEN 数量 ELSE 0 END AS `9点`, "
        f"CASE WHEN HOUR(收款时间)=10 THEN 数量 ELSE 0 END AS `10点`, "
        f"CASE WHEN HOUR(收款时间)=11 THEN 数量 ELSE 0 END AS `11点`, "
        f"CASE WHEN HOUR(收款时间)=12 THEN 数量 ELSE 0 END AS `12点`, "
        f"CASE WHEN HOUR(收款时间)=13 THEN 数量 ELSE 0 END AS `13点`, "
        f"CASE WHEN HOUR(收款时间)=14 THEN 数量 ELSE 0 END AS `14点`, "
        f"CASE WHEN HOUR(收款时间)=15 THEN 数量 ELSE 0 END AS `15点`, "
        f"CASE WHEN HOUR(收款时间)=16 THEN 数量 ELSE 0 END AS `16点`, "
        f"CASE WHEN HOUR(收款时间)=17 THEN 数量 ELSE 0 END AS `17点`, "
        f"CASE WHEN HOUR(收款时间)=18 THEN 数量 ELSE 0 END AS `18点`, "
        f"CASE WHEN HOUR(收款时间)=19 THEN 数量 ELSE 0 END AS `19点`, "
        f"CASE WHEN HOUR(收款时间)=20 THEN 数量 ELSE 0 END AS `20点`, "
        f"CASE WHEN HOUR(收款时间)=21 THEN 数量 ELSE 0 END AS `21点`, "
        f"CASE WHEN HOUR(收款时间)=22 THEN 数量 ELSE 0 END AS `22点` "
        f"FROM 订单明细 "
        f"WHERE 商品类别 = '{product_id}' "
        f"  AND 收款时间 IS NOT NULL "
        f"  AND 商品名称 NOT LIKE '%%赠%%'"
        f") t WHERE 1=1"
    )
    if start_date is not None and end_date is not None:
        sql += f" AND 日期 BETWEEN '{start_date}' AND '{end_date}'"
    sql += " GROUP BY DATE(日期), 商品类别 ORDER BY DATE(日期)"
    df = pd.read_sql(sql, _get_db_engine())
    if df.empty:
        return df
    df["日期"] = pd.to_datetime(df["日期"]).dt.tz_localize(None).dt.normalize()
    for col in HOURLY_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return df


def make_category_hourly_forecast_payload(product_id, tomorrow_qty=None, target_date=None):
    from .common import HOURLY_COLUMNS

    target_ts = pd.Timestamp(target_date or (date.today() + timedelta(days=1))).normalize()
    lookback_start = (target_ts - pd.Timedelta(days=56)).strftime("%Y-%m-%d")
    lookback_end = (target_ts - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    hist = fetch_category_hourly_sales_range(product_id, lookback_start, lookback_end)
    if hist.empty:
        raise ValueError(f"未找到商品类别 {product_id} 的时段历史数据")

    hist["总销量"] = hist[HOURLY_COLUMNS].sum(axis=1)
    hist = hist[hist["总销量"] > 0].copy()
    if hist.empty:
        raise ValueError(f"商品类别 {product_id} 的时段历史数据为空")

    hist["周几"] = hist["日期"].dt.weekday
    tomorrow_wd = target_ts.weekday()
    same_weekday = hist[hist["周几"] == tomorrow_wd].sort_values("日期").tail(8)
    recent = hist.sort_values("日期").tail(14)
    overall = hist.sort_values("日期").tail(28)

    def _mean_share(df):
        if df.empty:
            return None
        shares = df[HOURLY_COLUMNS].div(df["总销量"], axis=0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        share = shares.mean(axis=0)
        total = float(share.sum())
        if total <= 0:
            return None
        return (share / total).values.astype(float)

    parts = []
    weights = []
    for share, weight in [(_mean_share(same_weekday), 0.55), (_mean_share(recent), 0.30), (_mean_share(overall), 0.15)]:
        if share is not None:
            parts.append(share)
            weights.append(weight)
    if not parts:
        raise ValueError(f"商品类别 {product_id} 缺少有效时段分布")

    weight_arr = np.array(weights, dtype=float)
    weight_arr = weight_arr / weight_arr.sum()
    blended_share = np.average(np.vstack(parts), axis=0, weights=weight_arr)
    blended_share = blended_share / blended_share.sum()

    totals = []
    total_weights = []
    if not same_weekday.empty:
        totals.append(float(same_weekday["总销量"].mean()))
        total_weights.append(0.55)
    if not recent.empty:
        totals.append(float(recent["总销量"].mean()))
        total_weights.append(0.30)
    if not overall.empty:
        totals.append(float(overall["总销量"].mean()))
        total_weights.append(0.15)
    inferred_total = float(np.average(np.array(totals, dtype=float), weights=np.array(total_weights, dtype=float))) if totals else 0.0
    tomorrow_qty = inferred_total if tomorrow_qty is None else max(float(tomorrow_qty or 0.0), 0.0)
    forecast = np.round(blended_share * tomorrow_qty, 1)
    if len(forecast):
        diff = round(tomorrow_qty - float(forecast.sum()), 1)
        forecast[-1] = round(float(forecast[-1]) + diff, 1)

    same_avg = same_weekday[HOURLY_COLUMNS].mean(axis=0).fillna(0.0) if not same_weekday.empty else pd.Series([0.0] * len(HOURLY_COLUMNS), index=HOURLY_COLUMNS)
    recent_avg = recent[HOURLY_COLUMNS].mean(axis=0).fillna(0.0) if not recent.empty else pd.Series([0.0] * len(HOURLY_COLUMNS), index=HOURLY_COLUMNS)
    latest_actual = hist.sort_values("日期").iloc[-1][HOURLY_COLUMNS].astype(float)
    peak_idx = int(np.argmax(forecast)) if len(forecast) else 0
    peak_hour = HOURLY_COLUMNS[peak_idx]

    return {
        "product_id": str(product_id),
        "product_name": str(hist["产品名"].iloc[-1]) if "产品名" in hist.columns else str(product_id),
        "target_date": target_ts.strftime("%Y-%m-%d"),
        "hours": HOURLY_COLUMNS,
        "forecast_qty": [float(v) for v in forecast.tolist()],
        "same_weekday_avg": [float(v) for v in same_avg.tolist()],
        "recent_avg": [float(v) for v in recent_avg.tolist()],
        "latest_actual": [float(v) for v in latest_actual.tolist()],
        "tomorrow_qty": tomorrow_qty,
        "peak_hour": peak_hour,
        "peak_qty": float(forecast[peak_idx]) if len(forecast) else 0.0,
        "same_weekday_days": int(len(same_weekday)),
        "recent_days": int(len(recent)),
    }


def make_category_forecast_payload(model, meta, cache, store_id, predicted_store_sales, target_date=None):
    if model is None or cache is None:
        return None
    df_hist = supplement_category_feature_history(cache["df"], target_date=target_date)
    weather_df = cache.get("weather_df")
    holiday_df = cache.get("holiday_df")
    feature_cols = list((meta or {}).get("feature_cols") or getattr(model, "feature_names_", []))
    cat_cols = list((meta or {}).get("cat_cols") or [])
    engine = _normalize_engine((meta or {}).get("engine") or (meta or {}).get("model_type"))
    forecast_df = predict_category_gmv_tomorrow(
        model=model,
        df_hist=df_hist,
        feature_cols=feature_cols,
        cat_cols=cat_cols,
        store_id=store_id,
        predicted_store_sales=predicted_store_sales,
        weather_df=weather_df,
        holiday_df=holiday_df,
        target_date=target_date,
        engine=engine,
    )
    allowed_categories = get_predict_enabled_categories()
    if allowed_categories:
        forecast_df = forecast_df[forecast_df["商品类别"].astype(str).isin(allowed_categories)].copy()

    hist = df_hist[df_hist["门店编号"].apply(_normalize_store_no) == resolve_store_id(store_id)].copy()
    hist["日期"] = pd.to_datetime(hist["日期"]).dt.tz_localize(None)
    target_date = pd.Timestamp(target_date or (date.today() + timedelta(days=1))).normalize()
    target_weekday = target_date.weekday() + 1
    store_same_weekday_last_gmv = 0.0
    store_last_week_date = target_date - pd.Timedelta(days=7)
    if "门店当天销售额" in hist.columns:
        store_daily = (
            hist[["日期", "门店当天销售额"]]
            .dropna(subset=["日期"])
            .sort_values("日期")
            .drop_duplicates(["日期"], keep="last")
        )
    else:
        store_daily = (
            hist.groupby("日期", as_index=False)["品类销售额"]
            .sum()
            .rename(columns={"品类销售额": "门店当天销售额"})
            .sort_values("日期")
        )
    if not store_daily.empty:
        store_last_week = store_daily[store_daily["日期"].dt.normalize() == store_last_week_date]
        if not store_last_week.empty:
            store_same_weekday_last_gmv = float(store_last_week["门店当天销售额"].astype(float).iloc[-1])
        else:
            store_same_weekday = store_daily[store_daily["日期"].dt.weekday + 1 == target_weekday]
            if not store_same_weekday.empty:
                store_same_weekday_last_gmv = float(store_same_weekday["门店当天销售额"].astype(float).iloc[-1])
    rows = []
    for _, row in forecast_df.iterrows():
        category = str(row["商品类别"])
        cat_hist = hist[hist["商品类别"] == category].sort_values("日期")
        last_week_date = target_date - pd.Timedelta(days=7)
        last_week_match = cat_hist[cat_hist["日期"].dt.normalize() == last_week_date]
        if not last_week_match.empty:
            same_weekday_last_gmv = float(last_week_match["品类销售额"].astype(float).iloc[-1])
        else:
            same_weekday_last = cat_hist[cat_hist["日期"].dt.weekday + 1 == target_weekday]["品类销售额"].astype(float).tail(1)
            same_weekday_last_gmv = float(same_weekday_last.iloc[-1]) if len(same_weekday_last) else 0.0
        same_weekday = cat_hist[cat_hist["日期"].dt.weekday + 1 == target_weekday]["品类销售额"].astype(float).tail(4)
        recent = cat_hist["品类销售额"].astype(float).tail(14)
        yesterday = float(cat_hist["品类销售额"].iloc[-1]) if not cat_hist.empty else 0.0
        # 同周几基线融合：品类在不同星期几的占比不同(如卤味周末更强)，纯 catboost 抓不准，
        # 会把周末峰值压低。用近 5 次同周几的【中位数】(对一次性暴跌鲁棒)作为基线，与模型融合，
        # 让"周末该品类更强"这一规律落到预测里。回测显示同周几基线优于 106 特征 catboost。
        sw_series = cat_hist[cat_hist["日期"].dt.weekday + 1 == target_weekday]["品类销售额"].astype(float).tail(5)
        sw_median = float(sw_series.median()) if len(sw_series) >= 2 else 0.0
        model_gmv = float(row["预测GMV"])
        if sw_median > 0:
            blended_gmv = round(0.65 * sw_median + 0.35 * model_gmv, 2)
        else:
            blended_gmv = model_gmv
        blended_share = round(blended_gmv / (float(predicted_store_sales) + 1e-6), 4)
        rows.append(
            {
                "category": category,
                "forecast_gmv": blended_gmv,
                "forecast_share": blended_share,
                "model_gmv": model_gmv,
                "same_weekday_last_gmv": same_weekday_last_gmv,
                "same_weekday_avg_gmv": float(same_weekday.mean()) if len(same_weekday) else 0.0,
                "same_weekday_median_gmv": sw_median,
                "recent_avg_gmv": float(recent.mean()) if len(recent) else 0.0,
                "yesterday_gmv": yesterday,
            }
        )
    # 融合后按预测 GMV 重新排序，使展示/Top 反映融合结果
    rows.sort(key=lambda r: r.get("forecast_gmv", 0.0), reverse=True)
    total = float(sum(item["forecast_gmv"] for item in rows))
    # 恢复"门店总额 = 品类合计"硬约束：同周几基线融合掺入了未缩放的历史中位，会让品类合计偏离
    # 门店确认总额(出现"差额")。按比例缩放回门店总额——保留融合得到的相对占比(各品类强弱),
    # 把绝对总额锚定到门店确认总额。这样品类页默认 差额=0；只有用户手动调品类后才出现差额。
    if total > 0 and float(predicted_store_sales) > 0:
        _scale = float(predicted_store_sales) / total
        for _item in rows:
            _item["forecast_gmv"] = round(float(_item["forecast_gmv"]) * _scale, 2)
            _item["forecast_share"] = round(float(_item["forecast_gmv"]) / (float(predicted_store_sales) + 1e-6), 4)
        total = float(sum(item["forecast_gmv"] for item in rows))
    top_rows = rows[:10]
    trend_map = {}
    hourly_map = {}
    # Build true holdout backtest map: category -> {date_ts -> pred_val}
    _cat_backtest_map = {}
    if isinstance(meta, dict) and meta.get("_backtest_pred_df") is not None:
        _bt_df = meta["_backtest_pred_df"]
        if isinstance(_bt_df, pd.DataFrame) and not _bt_df.empty:
            _bt = _bt_df.copy()
            _bt["日期"] = pd.to_datetime(_bt["日期"]).dt.tz_localize(None).dt.normalize()
            _bt["门店编号"] = _bt["门店编号"].astype(str).apply(_normalize_store_no)
            _bt = _bt[_bt["门店编号"] == resolve_store_id(store_id)]
            for _, _r in _bt.iterrows():
                _cat_backtest_map.setdefault(str(_r["商品类别"]), {})[_r["日期"]] = (
                    float(_r["预测GMV"]) if pd.notna(_r.get("预测GMV")) else np.nan
                )

    def _scale_curve_to_total(values, total_value):
        arr = np.asarray(values, dtype=float)
        arr = np.clip(arr, a_min=0.0, a_max=None)
        current_sum = float(arr.sum())
        if current_sum <= 0 or float(total_value) <= 0:
            return [0.0 for _ in arr.tolist()]
        scaled = arr * (float(total_value) / current_sum)
        return [float(v) for v in scaled.tolist()]

    for item in rows:
        category = item["category"]
        cat_hist = hist[hist["商品类别"] == category].sort_values("日期").copy()
        if cat_hist.empty:
            continue
        cat_recent = cat_hist.tail(60).copy()
        test_days = int((meta or {}).get("test_days", 14) or 14)
        test_cutoff = hist["日期"].max() - pd.Timedelta(days=test_days)
        cat_dates_norm = pd.to_datetime(cat_recent["日期"]).dt.tz_localize(None).dt.normalize()
        _cat_bt = _cat_backtest_map.get(category, {})
        hist_pred = np.full(len(cat_recent), np.nan, dtype=float)
        if _cat_bt:
            hist_pred = np.array([float(_cat_bt.get(d, np.nan)) for d in cat_dates_norm], dtype=float)
            _bt_valid = [d for d, v in _cat_bt.items() if not np.isnan(v)]
            if _bt_valid:
                test_cutoff = min(_bt_valid) - pd.Timedelta(days=1)
        else:
            pred_mask = cat_recent["日期"] > test_cutoff
            if pred_mask.any():
                hist_features = cat_recent.loc[pred_mask].copy()
                if engine == "catboost":
                    hist_frame = _prepare_category_inference_frame(hist_features, feature_cols, cat_cols)
                else:
                    hist_frame = _category_prophet_frame(hist_features, include_target=False)
                    if feature_cols:
                        for col in feature_cols:
                            if col not in hist_frame.columns:
                                hist_frame[col] = 0
                        hist_frame = hist_frame[feature_cols]
                hist_pred[pred_mask.to_numpy()] = np.asarray(model.predict(hist_frame), dtype=float)
        same_weekday_points = cat_hist[cat_hist["日期"].dt.weekday + 1 == target_weekday].tail(6)
        trend_map[category] = {
            "category": category,
            "dates_recent": pd.to_datetime(cat_recent["日期"]).dt.strftime("%Y-%m-%d").tolist(),
            "actual_gmv": [float(v) for v in cat_recent["品类销售额"].astype(float).tolist()],
            "pred_gmv": [float(v) if not np.isnan(v) else None for v in hist_pred.tolist()],
            "same_wd_dates": pd.to_datetime(same_weekday_points["日期"]).dt.strftime("%Y-%m-%d").tolist(),
            "same_wd_gmv": [float(v) for v in same_weekday_points["品类销售额"].astype(float).tolist()],
            "today_date": pd.to_datetime(cat_recent["日期"].iloc[-1]).strftime("%Y-%m-%d"),
            "today_gmv": float(cat_recent["品类销售额"].astype(float).iloc[-1]),
            "tomorrow_date": target_date.strftime("%Y-%m-%d"),
            "tomorrow_pred": float(item["forecast_gmv"]),
            "test_cutoff_date": test_cutoff.strftime("%Y-%m-%d"),
        }
        try:
            hourly_payload = make_category_hourly_forecast_payload(
                product_id=category,
                tomorrow_qty=float(item["forecast_gmv"]),
                target_date=target_date.strftime("%Y-%m-%d"),
            )
            hourly_map[category] = {
                "category": category,
                "hours": hourly_payload["hours"],
                "forecast_gmv": hourly_payload["forecast_qty"],
                "same_weekday_avg_gmv": _scale_curve_to_total(hourly_payload["same_weekday_avg"], float(item["same_weekday_avg_gmv"])),
                "recent_avg_gmv": _scale_curve_to_total(hourly_payload["recent_avg"], float(item["recent_avg_gmv"])),
                "latest_actual_gmv": _scale_curve_to_total(hourly_payload["latest_actual"], float(item["yesterday_gmv"])),
                "target_date": hourly_payload["target_date"],
                "peak_hour": hourly_payload["peak_hour"],
                "peak_gmv": hourly_payload["peak_qty"],
                "same_weekday_days": hourly_payload["same_weekday_days"],
                "recent_days": hourly_payload["recent_days"],
            }
        except Exception:
            continue
    return {
        "target_date": target_date.strftime("%Y-%m-%d"),
        "store_id": str(store_id),
        "predicted_store_sales": float(predicted_store_sales),
        "store_same_weekday_last_gmv": store_same_weekday_last_gmv,
        "total_category_gmv": total,
        "rows": rows,
        "top_rows": top_rows,
        "trend_map": trend_map,
        "hourly_map": hourly_map,
    }
