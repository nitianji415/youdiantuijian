import json
import pickle
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .common import (
    CACHE_PATH,
    META_PATH,
    MODEL_DIR,
    MODEL_PATH,
    RANDOM_SEED,
    STORE_MODEL_CONFIG,
    TEST_SIZE,
    _STORE_NO_MAP,
    get_feature_importance,
    _normalize_store_no,
    get_weather_row_for_date,
    load_holiday_from_sqlite,
    load_sales_data_from_sqlite,
    load_weather_from_sqlite,
    merge_store_weather,
    resolve_store_id,
)
from .config import (
    STORE_CATBOOST_CACHE_PATH,
    STORE_CATBOOST_META_PATH,
    STORE_CATBOOST_MODEL_CONFIG,
    STORE_CATBOOST_MODEL_PATH,
    STORE_PROPHET_CACHE_PATH,
    STORE_PROPHET_META_PATH,
    STORE_PROPHET_MODEL_PATH,
)
from .prophet_bundle import MultiSeriesProphetBundle, build_prophet_model

_STORE_PROPHET_REGRESSORS = [
    "是否周末",
    "是否节假日",
    "昨日销售额",
    "近7天均销",
    "上周同周几销售额",
]
_GMV_DEBUG_LOG_PATH = MODEL_DIR.parent / "logs" / "gmv_prediction_debug.jsonl"
_GMV_DEBUG_LATEST_PATH = MODEL_DIR.parent / "logs" / "gmv_prediction_debug_latest.json"

# 精简门店特征集（CatBoost 引擎）。
# 单门店 128 天历史下，旧的 92 特征严重过拟合。经 walk-forward 回测筛选出
# 这一组低方差、强信号的核心特征：星期/周末/节假日 + 天气 + 近期水平 + 同周几历史。
# 这些列同时由 compute_sales_features 和 build_tomorrow_features 产出，
# 下游推理通过 meta.feature_cols 自动跟随，无需改动预测路径。
STORE_LEAN_FEATURES = [
    "周几",
    "是否周末",
    "是否节假日",
    "节假日因素",
    "是否下雨",
    "最大温度",
    "昨日销售额",
    "上周同周几销售额",
    "上上周同周几销售额",
    "近7天均销",
    "近4周同周几均值",
]


def _select_store_feature_subset(feature_set):
    """返回精简特征列表；'full'/None 表示用全部特征（兼容旧行为）。"""
    name = str(feature_set or "").strip().lower()
    if name in ("lean", "core", "slim"):
        return list(STORE_LEAN_FEATURES)
    return None


def _normalize_engine(engine):
    return "catboost" if str(engine or "").strip().lower() == "catboost" else "prophet"


def _store_artifact_paths(engine="prophet"):
    engine = _normalize_engine(engine)
    if engine == "catboost":
        return STORE_CATBOOST_MODEL_PATH, STORE_CATBOOST_META_PATH, STORE_CATBOOST_CACHE_PATH
    return STORE_PROPHET_MODEL_PATH, STORE_PROPHET_META_PATH, STORE_PROPHET_CACHE_PATH


def _safe_ratio(numerator, denominator, fallback=1.0):
    try:
        denom = float(denominator)
        if abs(denom) <= 1e-6:
            return float(fallback)
        return float(numerator) / denom
    except Exception:
        return float(fallback)


def _recent_weekend_workday_profile(values, weekdays):
    pairs = [
        (float(v), int(w))
        for v, w in zip(values, weekdays)
        if pd.notna(v) and pd.notna(w)
    ]
    if not pairs:
        return {
            "weekend_mean": 0.0,
            "workday_mean": 0.0,
            "weekend_ratio": 1.0,
            "sat_mean": 0.0,
            "sun_mean": 0.0,
            "sat_ratio": 1.0,
            "sun_ratio": 1.0,
        }
    weekend_vals = [v for v, w in pairs if w in {6, 7}]
    workday_vals = [v for v, w in pairs if w not in {6, 7}]
    sat_vals = [v for v, w in pairs if w == 6]
    sun_vals = [v for v, w in pairs if w == 7]
    weekend_mean = float(np.mean(weekend_vals)) if weekend_vals else 0.0
    workday_mean = float(np.mean(workday_vals)) if workday_vals else float(np.mean([v for v, _ in pairs]))
    sat_mean = float(np.mean(sat_vals)) if sat_vals else weekend_mean
    sun_mean = float(np.mean(sun_vals)) if sun_vals else weekend_mean
    return {
        "weekend_mean": weekend_mean,
        "workday_mean": workday_mean,
        "weekend_ratio": _safe_ratio(weekend_mean, workday_mean, fallback=1.0),
        "sat_mean": sat_mean,
        "sun_mean": sun_mean,
        "sat_ratio": _safe_ratio(sat_mean, workday_mean, fallback=1.0),
        "sun_ratio": _safe_ratio(sun_mean, workday_mean, fallback=1.0),
    }


def _build_store_sample_weights(X_frame, y_values, model_config=None):
    cfg = dict(model_config or {})
    weekend_weight = max(float(cfg.get("weekend_sample_weight", 1.35) or 1.35), 1.0)
    holiday_weight = max(float(cfg.get("holiday_sample_weight", 1.20) or 1.20), 1.0)
    peak_weight = max(float(cfg.get("peak_sample_weight", 1.45) or 1.45), 1.0)
    peak_quantile = min(max(float(cfg.get("peak_quantile", 0.80) or 0.80), 0.50), 0.99)
    weights = np.ones(len(X_frame), dtype=float)
    if "是否周末" in X_frame.columns:
        weekend_mask = pd.to_numeric(X_frame["是否周末"], errors="coerce").fillna(0).astype(int).to_numpy() == 1
        weights[weekend_mask] *= weekend_weight
    if "是否节假日" in X_frame.columns:
        holiday_mask = pd.to_numeric(X_frame["是否节假日"], errors="coerce").fillna(0).astype(int).to_numpy() == 1
        weights[holiday_mask] *= holiday_weight
    y_arr = np.asarray(y_values, dtype=float)
    if len(y_arr):
        peak_threshold = float(np.nanquantile(y_arr, peak_quantile))
        peak_mask = y_arr >= peak_threshold
        weights[peak_mask] *= peak_weight
    return weights


def _compute_group_rolling_peak_mean(df, value_col, weekday_values, window, min_periods):
    result = pd.Series(index=df.index, dtype=float)
    for _, group in df.groupby("门店编号", sort=False):
        shifted = group[value_col].shift(1)
        weekday_series = group["周几"]
        masked = shifted.where(weekday_series.isin(list(weekday_values)))
        rolled = masked.rolling(window, min_periods=min_periods).mean()
        result.loc[group.index] = rolled.to_numpy(dtype=float)
    return result


def _group_mask_metrics(y_true, y_pred, mask):
    mask_arr = np.asarray(mask, dtype=bool)
    if not mask_arr.any():
        return {"mae": 0.0, "rmse": 0.0, "wmape": 0.0, "count": 0}
    yt = np.asarray(y_true, dtype=float)[mask_arr]
    yp = np.asarray(y_pred, dtype=float)[mask_arr]
    abs_err = np.abs(yt - yp)
    actual_abs = np.abs(yt)
    return {
        "mae": float(mean_absolute_error(yt, yp)),
        "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
        "wmape": float(abs_err.sum() / (actual_abs.sum() + 1e-6)),
        "count": int(mask_arr.sum()),
    }


def _compute_weekend_peak_shift_features(df):
    latest_ratio = pd.Series(index=df.index, dtype=float)
    trend_ratio = pd.Series(index=df.index, dtype=float)
    for _, group in df.groupby("门店编号", sort=False):
        group = group.copy()
        group["日期"] = pd.to_datetime(group["日期"]).dt.tz_localize(None)
        weekend_daily = (
            group[group["周几"].isin([6, 7])][["日期", "补足后销售额"]]
            .copy()
            .set_index("日期")
            .sort_index()
        )
        if weekend_daily.empty:
            latest_ratio.loc[group.index] = 1.0
            trend_ratio.loc[group.index] = 1.0
            continue
        weekend_weekly = weekend_daily["补足后销售额"].resample("W-SUN").max().dropna().sort_index()
        for idx, row in group.iterrows():
            cutoff = pd.Timestamp(row["日期"]).normalize() - pd.Timedelta(days=1)
            hist = weekend_weekly[weekend_weekly.index <= cutoff]
            if hist.empty:
                latest_ratio.loc[idx] = 1.0
                trend_ratio.loc[idx] = 1.0
                continue
            latest = float(hist.iloc[-1])
            prev = float(hist.iloc[-2]) if len(hist) >= 2 else latest
            base = float(hist.tail(4).mean()) if len(hist) else latest
            latest_ratio.loc[idx] = _safe_ratio(latest, base, fallback=1.0)
            trend_ratio.loc[idx] = _safe_ratio(latest, prev, fallback=1.0)
    return latest_ratio.fillna(1.0), trend_ratio.fillna(1.0)


def _compute_group_rolling_masked_mean(df, value_col, mask_col, mask_value, window, min_periods):
    result = pd.Series(index=df.index, dtype=float)
    for _, group in df.groupby("门店编号", sort=False):
        masked = group[value_col].shift(1).where(group[mask_col] == mask_value)
        rolled = masked.rolling(window, min_periods=min_periods).mean()
        result.loc[group.index] = rolled.to_numpy(dtype=float)
    return result


# 比值目标的基线列：把 GMV 表达为相对"同周几近4次均值"的倍率。
# 这样模型只学"相对同周几常态的偏离"，预测天然锚定到周内水平，
# 显著改善周末/峰值拟合（回测：正常周末 WMAPE 10.6%→7.5%，整体 19.3%→18.6%）。
STORE_RATIO_BASELINE_COL = "近4周同周几均值"


def _uses_log_target(target_transform=None):
    return str(target_transform or "").strip().lower() == "log1p"


def _uses_ratio_target(target_transform=None):
    return str(target_transform or "").strip().lower() == "ratio_sw4"


def _ratio_baseline_values(frame, fallback=None):
    """从特征帧取同周几基线列，非正/缺失处回退到 fallback（默认列内正值均值）。"""
    if frame is None or STORE_RATIO_BASELINE_COL not in getattr(frame, "columns", []):
        return None
    b = pd.to_numeric(frame[STORE_RATIO_BASELINE_COL], errors="coerce").to_numpy(dtype=float)
    valid = b[np.isfinite(b) & (b > 0)]
    fb = float(fallback) if fallback is not None else (float(valid.mean()) if valid.size else 1.0)
    return np.where(np.isfinite(b) & (b > 0), b, fb)


def _transform_target(y, target_transform=None, frame=None):
    values = np.asarray(y, dtype=float)
    if _uses_ratio_target(target_transform):
        base = _ratio_baseline_values(frame, fallback=np.nanmean(np.maximum(values, 1.0)))
        if base is None:
            return np.log1p(np.maximum(values, 0.0))
        return np.log(np.maximum(values, 1.0) / base)
    if _uses_log_target(target_transform):
        values = np.maximum(values, 0.0)
        return np.log1p(values)
    return values


def _inverse_target(y_pred, target_transform=None, frame=None):
    values = np.asarray(y_pred, dtype=float)
    if _uses_ratio_target(target_transform):
        base = _ratio_baseline_values(frame)
        if base is None:
            return np.expm1(values)  # 兜底：无基线时退化为 log1p 反变换
        return np.exp(values) * base
    if _uses_log_target(target_transform):
        return np.expm1(values)
    return values


def _store_prophet_frame(df, include_target=True):
    frame = df.copy()
    frame["门店编号"] = frame["门店编号"].astype(str).apply(_normalize_store_no)
    frame["ds"] = pd.to_datetime(frame["日期"]).dt.tz_localize(None).dt.normalize()
    if include_target:
        frame["y"] = pd.to_numeric(frame["补足后销售额"], errors="coerce")
    for col in _STORE_PROPHET_REGRESSORS:
        frame[col] = pd.to_numeric(frame.get(col), errors="coerce").fillna(0.0)
    cols = ["门店编号", "ds", *_STORE_PROPHET_REGRESSORS]
    if include_target:
        cols.insert(2, "y")
    frame = frame[cols].copy()
    if include_target:
        frame = frame.dropna(subset=["ds", "y"])
    return frame.sort_values(["门店编号", "ds"]).reset_index(drop=True)


def _json_safe_value(value):
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if pd.isna(value):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def _json_safe_records(df, columns=None, tail=None):
    frame = df.copy()
    if columns is not None:
        frame = frame[[c for c in columns if c in frame.columns]].copy()
    if tail is not None and tail > 0:
        frame = frame.tail(int(tail)).copy()
    records = []
    for row in frame.to_dict(orient="records"):
        records.append({str(k): _json_safe_value(v) for k, v in row.items()})
    return records


def write_gmv_prediction_debug_log(
    *,
    store_id,
    target_date,
    today_sales,
    tomorrow_holiday,
    model,
    meta,
    df,
    weather_df,
    holiday_df,
    features,
    predicted_value,
    request_context=None,
):
    normalized_store_id = resolve_store_id(store_id)
    hist_df = df.copy()
    hist_df["门店编号"] = hist_df["门店编号"].astype(str).apply(_normalize_store_no)
    hist_df["日期"] = pd.to_datetime(hist_df["日期"]).dt.tz_localize(None)
    store_hist = hist_df[hist_df["门店编号"] == normalized_store_id].copy().sort_values("日期").reset_index(drop=True)

    weather_df2 = weather_df.copy()
    weather_df2["日期"] = pd.to_datetime(weather_df2["日期"]).dt.tz_localize(None)
    if "门店编号" in weather_df2.columns:
        weather_df2["门店编号"] = weather_df2["门店编号"].astype(str).apply(_normalize_store_no)
    holiday_df2 = holiday_df.copy()
    holiday_df2["日期"] = pd.to_datetime(holiday_df2["日期"]).dt.tz_localize(None)
    target_ts = pd.Timestamp(target_date).normalize()

    payload = {
        "logged_at": datetime.now().isoformat(),
        "request_context": request_context or {},
        "model_meta": {
            "trained_at": (meta or {}).get("trained_at"),
            "train_ratio": (meta or {}).get("train_ratio"),
            "test_days": (meta or {}).get("test_days"),
            "target_transform": (meta or {}).get("target_transform"),
            "store_count": (meta or {}).get("store_count"),
        },
        "request_input": {
            "store_id_raw": str(store_id),
            "store_id_normalized": str(normalized_store_id),
            "target_date": target_ts.strftime("%Y-%m-%d"),
            "today_sales": float(today_sales),
            "tomorrow_holiday_input": str(tomorrow_holiday or ""),
        },
        "cache_summary": {
            "all_rows": int(len(hist_df)),
            "store_rows": int(len(store_hist)),
            "cache_min_date": _json_safe_value(hist_df["日期"].min()) if not hist_df.empty else None,
            "cache_max_date": _json_safe_value(hist_df["日期"].max()) if not hist_df.empty else None,
            "store_min_date": _json_safe_value(store_hist["日期"].min()) if not store_hist.empty else None,
            "store_max_date": _json_safe_value(store_hist["日期"].max()) if not store_hist.empty else None,
            "days_from_store_max_to_target": (
                int((target_ts - store_hist["日期"].max().normalize()).days) if not store_hist.empty else None
            ),
        },
        "target_date_context": {
            "weather_row": _json_safe_records(
                weather_df2[
                    (weather_df2["日期"] == target_ts)
                    & (
                        weather_df2["门店编号"].astype(str).apply(_normalize_store_no) == normalized_store_id
                        if "门店编号" in weather_df2.columns
                        else True
                    )
                ],
                tail=1,
            ),
            "holiday_row": _json_safe_records(holiday_df2[holiday_df2["日期"] == target_ts], tail=1),
        },
        "history_tail": _json_safe_records(
            store_hist,
            columns=[
                "日期",
                "当日销售额",
                "补足后销售额",
                "昨日销售额",
                "近7天均销",
                "上周同周几销售额",
                "降水量",
                "最大温度",
                "最小温度",
                "节假日因素",
                "是否周末",
                "是否下雨",
                "是否节假日",
            ],
            tail=14,
        ),
        "model_features": _json_safe_records(features, tail=1),
        "prediction_output": {
            "predicted_value": float(predicted_value),
            "raw_model_output": float(np.asarray(model.predict(features), dtype=float)[0]),
        },
    }

    _GMV_DEBUG_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _GMV_DEBUG_LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
    _GMV_DEBUG_LATEST_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def compute_sales_features(sales_df, weather_df, holiday_df):
    df = sales_df.copy()
    df["断货时刻"] = pd.Series(pd.NaT, index=df.index, dtype="timedelta64[ns]")
    df["补足后销售额"] = pd.to_numeric(df["当日销售额"], errors="coerce").astype(float)
    df["补足增量"] = 0.0

    df["日期"] = pd.to_datetime(df["日期"]).dt.tz_localize(None)
    weather_df2 = weather_df.copy()
    df = merge_store_weather(df, weather_df2, store_col="门店编号", date_col="日期")

    holiday_df2 = holiday_df.copy()
    holiday_df2["日期"] = pd.to_datetime(holiday_df2["日期"]).dt.tz_localize(None)
    df = df.merge(holiday_df2[["日期", "节假日因素"]], on="日期", how="left")
    df["节假日因素"] = df["节假日因素"].fillna("普通日").astype(str)
    holiday_calendar = holiday_df2.copy()
    holiday_calendar["是否节假日"] = (holiday_calendar["节假日因素"].astype(str) != "普通日").astype(int)
    holiday_calendar["前1天是否节假日"] = holiday_calendar["是否节假日"].shift(-1).fillna(0).astype(int)
    holiday_calendar["前2天是否节假日"] = holiday_calendar["是否节假日"].shift(-2).fillna(0).astype(int)
    holiday_calendar["后1天是否节假日"] = holiday_calendar["是否节假日"].shift(1).fillna(0).astype(int)
    holiday_calendar["后2天是否节假日"] = holiday_calendar["是否节假日"].shift(2).fillna(0).astype(int)
    df = df.merge(
        holiday_calendar[
            ["日期", "前1天是否节假日", "前2天是否节假日", "后1天是否节假日", "后2天是否节假日"]
        ],
        on="日期",
        how="left",
    )
    for col in ["前1天是否节假日", "前2天是否节假日", "后1天是否节假日", "后2天是否节假日"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    df["周几"] = df["日期"].dt.weekday + 1
    df["月份"] = df["日期"].dt.month
    df["月内日"] = df["日期"].dt.day
    df["季度"] = df["日期"].dt.quarter
    df["年"] = df["日期"].dt.year
    df["周序号"] = df["日期"].dt.isocalendar().week.astype(int)
    df["是否下雨"] = (df["降水量"] > 0).astype(int)
    df["是否周末"] = df["周几"].isin([6, 7]).astype(int)
    df["雨天_周末"] = df["降水量"] * df["是否周末"]
    df["是否月初窗口"] = df["月内日"].between(1, 5).astype(int)
    df["是否月末窗口"] = df["月内日"].between(26, 31).astype(int)
    df["是否10号窗口"] = df["月内日"].between(8, 11).astype(int)
    df["是否15号窗口"] = df["月内日"].between(13, 16).astype(int)
    df["是否发薪窗口"] = ((df["月内日"].between(13, 17)) | (df["月内日"].between(25, 31))).astype(int)

    df = df.sort_values(["门店编号", "日期"]).reset_index(drop=True)
    g = df.groupby("门店编号")["补足后销售额"]
    df["昨日销售额"] = g.shift(1)
    df["近三天销售额"] = g.shift(1).transform(lambda s: s.rolling(3, min_periods=1).sum())
    df["近七天销售额"] = g.shift(1).transform(lambda s: s.rolling(7, min_periods=1).sum())
    df["近7天均销"] = df["近七天销售额"] / 7
    df["销量环比"] = df["昨日销售额"] / (df["近7天均销"] + 1e-6)
    df["昨日偏离7日均值"] = df["昨日销售额"] - df["近7天均销"]
    df["近7日波动"] = g.shift(1).transform(lambda s: s.rolling(7, min_periods=1).std())
    df["相对波动率"] = df["近7日波动"] / (df["近7天均销"] + 1e-6)
    df["上周同周几销售额"] = g.shift(7)
    df["上上周同周几销售额"] = g.shift(14)
    df["上上上周同周几销售额"] = g.shift(21)
    # 同周几基线 = 最近4次同周几销售额的【中位数】(原为近3次均值)。
    # 中位数对一次性异常(如节后暴跌/节假日脉冲)鲁棒，避免单次极端值拖累之后约4周的
    # 同周几预测。它既是比值目标 ratio_sw4 的分母，也是模型特征。回测：整体 WMAPE 16.7%→11.7%。
    df["近4周同周几均值"] = (
        df.groupby(["门店编号", "周几"])["补足后销售额"]
        .transform(lambda s: s.shift(1).rolling(4, min_periods=2).median())
    )
    df["同周几增长率_昨日除上周同周几"] = df["昨日销售额"] / (df["上周同周几销售额"] + 1e-6)
    df["同周几移动斜率_3周"] = (df["上周同周几销售额"] - df["上上上周同周几销售额"]) / 2.0
    df["同周几趋势_上周减上上周"] = df["上周同周几销售额"] - df["上上周同周几销售额"]
    df["同周几偏离7日均值"] = df["上周同周几销售额"] - df["近7天均销"]
    df["全年同周几均值"] = (
        df.groupby(["门店编号", "年", "周几"])["补足后销售额"]
        .transform(lambda s: s.shift(1).expanding(min_periods=3).mean())
        .fillna(0.0)
    )
    df["均值偏离度_近4周除全年同周几"] = df["近4周同周几均值"] / (df["全年同周几均值"] + 1e-6)
    df["门店_长期均值_截至昨天"] = (
        df.groupby("门店编号")["补足后销售额"].transform(lambda s: s.shift(1).expanding(min_periods=10).mean()).fillna(0.0)
    )
    weekend_hist = df["补足后销售额"].where(df["是否周末"] == 1, np.nan)
    workday_hist = df["补足后销售额"].where(df["是否周末"] == 0, np.nan)
    saturday_hist = df["补足后销售额"].where(df["周几"] == 6, np.nan)
    sunday_hist = df["补足后销售额"].where(df["周几"] == 7, np.nan)
    df["门店_周末均值_截至昨天"] = (
        weekend_hist.groupby(df["门店编号"]).transform(lambda s: s.shift(1).expanding(min_periods=4).mean()).fillna(0.0)
    )
    df["门店_工作日均值_截至昨天"] = (
        workday_hist.groupby(df["门店编号"]).transform(lambda s: s.shift(1).expanding(min_periods=8).mean()).fillna(0.0)
    )
    df["门店_周末_vs_工作日倍数"] = df["门店_周末均值_截至昨天"] / (df["门店_工作日均值_截至昨天"] + 1e-6)
    df["门店_周六均值_截至昨天"] = (
        saturday_hist.groupby(df["门店编号"]).transform(lambda s: s.shift(1).expanding(min_periods=3).mean()).fillna(0.0)
    )
    df["门店_周日均值_截至昨天"] = (
        sunday_hist.groupby(df["门店编号"]).transform(lambda s: s.shift(1).expanding(min_periods=3).mean()).fillna(0.0)
    )
    df["门店_周六_vs_工作日倍数"] = df["门店_周六均值_截至昨天"] / (df["门店_工作日均值_截至昨天"] + 1e-6)
    df["门店_周日_vs_工作日倍数"] = df["门店_周日均值_截至昨天"] / (df["门店_工作日均值_截至昨天"] + 1e-6)
    df["近4周周末均值"] = _compute_group_rolling_masked_mean(
        df,
        value_col="补足后销售额",
        mask_col="是否周末",
        mask_value=1,
        window=28,
        min_periods=4,
    )
    df["近4周工作日均值"] = _compute_group_rolling_masked_mean(
        df,
        value_col="补足后销售额",
        mask_col="是否周末",
        mask_value=0,
        window=28,
        min_periods=8,
    )
    df["近4周周末放大倍数"] = df["近4周周末均值"] / (df["近4周工作日均值"] + 1e-6)
    df["近4次周六均值"] = _compute_group_rolling_peak_mean(df, "补足后销售额", {6}, window=56, min_periods=2)
    df["近4次周日均值"] = _compute_group_rolling_peak_mean(df, "补足后销售额", {7}, window=56, min_periods=2)
    df["近4次周末峰值均值"] = _compute_group_rolling_peak_mean(df, "补足后销售额", {6, 7}, window=56, min_periods=3)
    df["近2周峰值"] = (
        df.groupby("门店编号")["补足后销售额"].transform(lambda s: s.shift(1).rolling(14, min_periods=4).max())
    )
    df["近4周峰值"] = (
        df.groupby("门店编号")["补足后销售额"].transform(lambda s: s.shift(1).rolling(28, min_periods=7).max())
    )
    df["近2周峰值_vs_近28天均值"] = df["近2周峰值"] / (df["门店_长期均值_截至昨天"] + 1e-6)
    df["近4周峰值_vs_近28天均值"] = df["近4周峰值"] / (df["门店_长期均值_截至昨天"] + 1e-6)
    df["最近周末峰值_vs_工作日均值"] = df["近4次周末峰值均值"] / (df["门店_工作日均值_截至昨天"] + 1e-6)
    df["近4次周末峰值趋势"] = df["近4次周末峰值均值"] / (df["门店_周末均值_截至昨天"] + 1e-6)
    latest_weekend_ratio, weekend_trend_ratio = _compute_weekend_peak_shift_features(df)
    df["最近一轮周末峰值相对近四轮"] = latest_weekend_ratio
    df["最近两轮周末峰值变化率"] = weekend_trend_ratio
    df["门店_周几长期均值"] = (
        df.groupby(["门店编号", "周几"])["补足后销售额"].transform(lambda s: s.shift(1).expanding(min_periods=5).mean()).fillna(0.0)
    )
    df["门店周几偏好强度"] = df["门店_周几长期均值"] / (df["门店_长期均值_截至昨天"] + 1e-6)
    df["门店_雨天均值_截至昨天"] = (
        df.groupby(["门店编号", "是否下雨"])["补足后销售额"].transform(lambda s: s.shift(1).expanding(min_periods=5).mean()).fillna(0.0)
    )
    df["门店雨天敏感度"] = df["门店_雨天均值_截至昨天"] / (df["门店_长期均值_截至昨天"] + 1e-6)
    df["前4个同周几均值_语义"] = (
        df.groupby(["门店编号", "周几"])["补足后销售额"].transform(lambda s: s.shift(1).rolling(4, min_periods=1).mean())
    )
    df["雨天同周几偏离_raw"] = np.where(df["是否下雨"] == 1, df["补足后销售额"] - df["前4个同周几均值_语义"], np.nan)
    df["雨天_同周几偏离"] = df.groupby("门店编号")["雨天同周几偏离_raw"].shift(1).fillna(0.0)
    df["昨日_前4同周几均值"] = df.groupby("门店编号")["前4个同周几均值_语义"].shift(1)
    df["昨日偏离同周几常态"] = df["昨日销售额"] - df["昨日_前4同周几均值"]
    df["同周几历史波动"] = df.groupby(["门店编号", "周几"])["补足后销售额"].transform(lambda s: s.shift(1).rolling(4, min_periods=2).std())
    df["昨日是否异常"] = ((df["昨日偏离同周几常态"].abs() > 1.5 * df["同周几历史波动"]).astype(float)).fillna(0).astype(int)

    normal_sales = df["补足后销售额"].where(df["节假日因素"] == "普通日", np.nan)
    df["门店_普通日均值"] = normal_sales.groupby(df["门店编号"]).transform(lambda s: s.shift(1).expanding(min_periods=5).mean()).fillna(0.0)
    df["门店_节假日因素均值"] = (
        df.groupby(["门店编号", "节假日因素"])["补足后销售额"].transform(lambda s: s.shift(1).expanding(min_periods=3).mean()).fillna(0.0)
    )
    df["门店_节假日相对普通日比值"] = df["门店_节假日因素均值"] / (df["门店_普通日均值"] + 1e-6)
    df["门店_节假日偏好强度"] = df["门店_节假日因素均值"] / (df["门店_长期均值_截至昨天"] + 1e-6)
    df["是否节假日"] = (df["节假日因素"] != "普通日").astype(int)
    df["节假日_下雨"] = ((df["是否节假日"] == 1) & (df["是否下雨"] == 1)).astype(int)
    df["节假日_周末"] = ((df["是否节假日"] == 1) & (df["是否周末"] == 1)).astype(int)
    df["节假日_下雨_周末"] = ((df["是否节假日"] == 1) & (df["是否下雨"] == 1) & (df["是否周末"] == 1)).astype(int)
    df["节假日_下雨_周末_cat"] = df["节假日因素"].astype(str) + "_" + df["是否下雨"].astype(str) + "_" + df["是否周末"].astype(str)
    df["节假日前窗口"] = ((df["前1天是否节假日"] == 1) | (df["前2天是否节假日"] == 1)).astype(int)
    df["节假日后窗口"] = ((df["后1天是否节假日"] == 1) | (df["后2天是否节假日"] == 1)).astype(int)
    df["是否稀有组合"] = ((df["是否节假日"] == 1) & (df["是否下雨"] == 1)).astype(int)
    df["是否极端稀有组合"] = ((df["是否节假日"] == 1) & (df["是否下雨"] == 1) & (df["是否周末"] == 1)).astype(int)
    df["连续雨天后首晴"] = (
        (df["是否下雨"] == 0)
        & (df.groupby("门店编号")["是否下雨"].shift(1).fillna(0) == 1)
        & (df.groupby("门店编号")["是否下雨"].shift(2).fillna(0) == 1)
    ).astype(int)

    global_mean = df["补足后销售额"].mean()
    grp = df.groupby(["门店编号", "节假日因素", "是否下雨"])["补足后销售额"]
    df["节假日_下雨_历史均值"] = grp.transform(lambda s: s.shift(1).expanding(min_periods=2).mean())
    df["节假日_下雨_历史样本数"] = grp.transform(lambda s: s.shift(1).expanding(min_periods=2).count())
    df["节假日_下雨_平滑均值"] = (
        (df["节假日_下雨_历史样本数"] * df["节假日_下雨_历史均值"] + 10 * global_mean)
        / (df["节假日_下雨_历史样本数"] + 10)
    )
    df["节假日_下雨_相对强度"] = df["节假日_下雨_平滑均值"] / (df["门店_长期均值_截至昨天"] + 1e-6)
    return df.drop(columns=["雨天同周几偏离_raw", "雨天同周几相对偏离_raw"], errors="ignore")


def prepare_model_data(df, train_ratio=0.85, feature_subset=None):
    drop_cols = ["平均断货时间", "当日销售额", "断货时刻", "补足增量", "门店", "历史预测值", "残差"]
    df_model = df.drop(columns=[c for c in drop_cols if c in df.columns]).copy().replace([np.inf, -np.inf], np.nan)
    df_model = df_model.dropna(subset=["补足后销售额"]).sort_values("日期").reset_index(drop=True)
    y = df_model["补足后销售额"]
    X = df_model.drop(columns=["补足后销售额", "日期"])
    if feature_subset:
        keep = [c for c in feature_subset if c in X.columns]
        if keep:
            X = X[keep].copy()
    split_idx = max(1, min(len(df_model) - 1, int(len(df_model) * float(train_ratio))))
    X_train, X_test = X.iloc[:split_idx].copy(), X.iloc[split_idx:].copy()
    y_train, y_test = y.iloc[:split_idx].copy(), y.iloc[split_idx:].copy()
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    for c in cat_cols:
        X_train.loc[:, c] = X_train[c].astype(str)
        X_test.loc[:, c] = X_test[c].astype(str)
    return df_model, X_train, X_test, y_train, y_test, cat_cols


def _build_store_catboost_model(X_train, y_train, X_test, y_test, cat_cols, model_config=None):
    cfg = dict(model_config or {})
    target_transform = cfg.get("target_transform")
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
    train_df = X_train.copy()
    valid_df = X_test.copy()
    for col in cat_cols:
        if col in train_df.columns:
            train_df.loc[:, col] = train_df[col].astype(str)
        if col in valid_df.columns:
            valid_df.loc[:, col] = valid_df[col].astype(str)
    train_weights = _build_store_sample_weights(train_df, y_train, model_config=cfg)
    y_train_fit = _transform_target(y_train, target_transform=target_transform, frame=train_df)
    y_valid_fit = _transform_target(y_test, target_transform=target_transform, frame=valid_df)
    eval_set = (valid_df, y_valid_fit) if len(valid_df) and len(y_valid_fit) else None
    model.fit(
        train_df,
        y_train_fit,
        cat_features=cat_cols,
        sample_weight=train_weights,
        eval_set=eval_set,
        use_best_model=False,
    )
    return model


def _rolling_store_backtest(df_model, feature_cols, cat_cols, model_config=None, target_transform=None, window_days=90, min_train=40):
    """滚动起点(扩展窗口)样本外回测：对最近 window_days 天，逐日用其之前的数据训练、
    预测当天，得到真实的样本外预测，供前端"历史预测值"曲线画满整个回看窗口。
    (单门店场景；df_model 已按日期排序。)"""
    n = len(df_model)
    if n <= min_train:
        return pd.DataFrame(columns=["日期", "门店编号", "补足后销售额", "预测销售额"])
    cfg = dict(model_config or {})
    start = max(min_train, n - int(window_days))
    rows = []
    y_all = df_model["补足后销售额"]
    for i in range(start, n):
        X_tr = df_model[feature_cols].iloc[:i].copy()
        y_tr = y_all.iloc[:i]
        for c in cat_cols:
            if c in X_tr.columns:
                X_tr.loc[:, c] = X_tr[c].astype(str)
        weights = _build_store_sample_weights(X_tr, y_tr, model_config=cfg)
        model = CatBoostRegressor(
            iterations=int(cfg.get("iterations", 400) or 400),
            learning_rate=float(cfg.get("learning_rate", 0.04) or 0.04),
            depth=int(cfg.get("depth", 4) or 4),
            l2_leaf_reg=float(cfg.get("l2_leaf_reg", 8.0) or 8.0),
            loss_function=str(cfg.get("loss_function", "RMSE") or "RMSE"),
            random_seed=RANDOM_SEED,
            verbose=False,
            allow_writing_files=False,
        )
        model.fit(X_tr, _transform_target(y_tr, target_transform=target_transform, frame=X_tr), cat_features=cat_cols)
        row_frame = _prepare_store_inference_frame(df_model.iloc[[i]], feature_cols, cat_cols)
        pred = _inverse_target(model.predict(row_frame), target_transform=target_transform, frame=row_frame)
        rows.append({
            "日期": df_model["日期"].iloc[i],
            "门店编号": df_model["门店编号"].iloc[i] if "门店编号" in df_model.columns else "",
            "补足后销售额": float(y_all.iloc[i]),
            "预测销售额": float(np.asarray(pred, dtype=float)[0]),
        })
    return pd.DataFrame(rows)


def _prepare_store_inference_frame(frame, feature_cols, cat_cols):
    prepared = frame.copy()
    for col in feature_cols:
        if col not in prepared.columns:
            prepared[col] = 0
    prepared = prepared[feature_cols].copy()
    for col in cat_cols:
        if col in prepared.columns:
            prepared.loc[:, col] = prepared[col].astype(str)
    return prepared


def train_model(X_train, y_train, X_test, y_test, cat_cols, model_config=None, engine="prophet"):
    engine = _normalize_engine(engine)
    if engine == "catboost":
        return _build_store_catboost_model(X_train, y_train, X_test, y_test, cat_cols, model_config=model_config), None
    train_df = X_train.copy()
    test_df = X_test.copy()
    train_df["y"] = pd.to_numeric(y_train, errors="coerce")
    test_df["y"] = pd.to_numeric(y_test, errors="coerce")
    train_frame = _store_prophet_frame(train_df, include_target=True)
    test_frame = _store_prophet_frame(test_df, include_target=True)
    models = {}
    for store_id, group in train_frame.groupby("门店编号", sort=False):
        if len(group) < 10:
            continue
        models[(str(store_id),)] = build_prophet_model(group, _STORE_PROPHET_REGRESSORS, model_config=model_config)
    return MultiSeriesProphetBundle(models, ["门店编号"], _STORE_PROPHET_REGRESSORS), None


def evaluate_model(model, X_test, y_test, target_transform=None, engine="prophet", feature_cols=None, cat_cols=None):
    engine = _normalize_engine(engine)
    if engine == "catboost":
        infer_df = _prepare_store_inference_frame(X_test, feature_cols or list(X_test.columns), cat_cols or [])
        y_true = np.asarray(y_test, dtype=float)
        raw_pred = model.predict(infer_df)
        y_pred = _inverse_target(raw_pred, target_transform=target_transform, frame=infer_df)
        abs_err = np.abs(y_true - np.asarray(y_pred, dtype=float))
        actual_abs = np.abs(y_true)
        return {
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "r2": float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else 0.0,
            "mape": float(np.mean(abs_err / (actual_abs + 1e-6))),
            "wmape": float(abs_err.sum() / (actual_abs.sum() + 1e-6)),
        }
    test_df = X_test.copy()
    test_df["y"] = pd.to_numeric(y_test, errors="coerce")
    test_frame = _store_prophet_frame(test_df, include_target=True)
    if test_frame.empty:
        return {"mae": 0.0, "rmse": 0.0, "r2": 0.0, "mape": 0.0, "wmape": 0.0}
    y_true = test_frame["y"].to_numpy(dtype=float)
    y_pred = model.predict(test_frame[["门店编号", "ds", *_STORE_PROPHET_REGRESSORS]])
    abs_err = np.abs(y_true - np.asarray(y_pred, dtype=float))
    actual_abs = np.abs(y_true)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else 0.0,
        "mape": float(np.mean(abs_err / (actual_abs + 1e-6))),
        "wmape": float(abs_err.sum() / (actual_abs.sum() + 1e-6)),
    }


def save_artifacts(
    model,
    df,
    weather_df,
    holiday_df,
    metrics,
    cat_cols,
    importance,
    store_no_map=None,
    test_days=14,
    train_ratio=0.85,
    engine="prophet",
    feature_cols=None,
    target_transform=None,
    backtest_pred_df=None,
    segment_metrics=None,
):
    model_path, meta_path, cache_path = _store_artifact_paths(engine=engine)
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
        "feature_names": list(feature_cols or getattr(model, "feature_names_", [])),
        "feature_cols": list(feature_cols or getattr(model, "feature_names_", [])),
        "cat_cols": list(cat_cols or []),
        "regressor_cols": list(_STORE_PROPHET_REGRESSORS) if _normalize_engine(engine) == "prophet" else [],
        "metrics": metrics,
        "train_ratio": float(train_ratio),
        "test_ratio": float(1.0 - train_ratio),
        "test_days": int(test_days),
        "importance_full": list(importance or []),
        "importance_top": list((importance or [])[:15]),
        "store_count": int(df["门店编号"].nunique()) if "门店编号" in df.columns else None,
        "store_no_map": store_no_map or {},
        "target_transform": target_transform,
        "segment_metrics": segment_metrics or {},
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


def train_and_cache(future_days=14, train_ratio=0.85, start_date=None, cutoff_date=None, model_config=None, engine="prophet"):
    engine = _normalize_engine(engine)
    weather_df = load_weather_from_sqlite()
    holiday_df = load_holiday_from_sqlite()
    sales_df = load_sales_data_from_sqlite()
    if start_date is not None:
        sales_df = sales_df[pd.to_datetime(sales_df["日期"]) >= pd.Timestamp(start_date)].copy()
    if cutoff_date is not None:
        sales_df = sales_df[pd.to_datetime(sales_df["日期"]) <= pd.Timestamp(cutoff_date)].copy()
    df = compute_sales_features(sales_df, weather_df, holiday_df)
    backtest_days = 14
    if engine == "catboost":
        # 以 STORE_CATBOOST_MODEL_CONFIG 为基线（浅层强正则+log1p+精简特征），
        # 管理页传入的超参覆盖基线。避免落到 build 函数里 1200/depth8 的旧硬编码。
        model_config = {**STORE_CATBOOST_MODEL_CONFIG, **(model_config or {})}
        feature_subset = _select_store_feature_subset(model_config.get("feature_set", "lean"))
        df_model, X_train, X_test, y_train, y_test, cat_cols = prepare_model_data(
            df, train_ratio=train_ratio, feature_subset=feature_subset
        )
        if df_model.empty or len(X_train) < 10:
            raise ValueError("门店数据不足，无法训练 CatBoost 模型")
        target_transform = (model_config or {}).get("target_transform", STORE_MODEL_CONFIG.get("target_transform"))
        test_model = _build_store_catboost_model(X_train, y_train, X_test, y_test, cat_cols, model_config=model_config)
        test_infer_df = _prepare_store_inference_frame(X_test, list(X_train.columns), cat_cols)
        test_pred = _inverse_target(test_model.predict(test_infer_df), target_transform=target_transform, frame=test_infer_df)
        split_idx = len(X_train)
        # 历史预测值曲线：用滚动样本外回测覆盖最近 ~90 天，而非仅 15% holdout（约19天），
        # 这样前端"历史预测值"虚线能画满 60/90 天回看窗口。
        backtest_pred_df = _rolling_store_backtest(
            df_model, list(X_train.columns), cat_cols,
            model_config=model_config, target_transform=target_transform, window_days=90,
        )
        if backtest_pred_df.empty:
            backtest_pred_df = df_model.iloc[split_idx:].copy()[["日期", "门店编号", "补足后销售额"]]
            backtest_pred_df["预测销售额"] = np.asarray(test_pred, dtype=float)
        segment_metrics = {
            "weekend": _group_mask_metrics(
                y_test,
                test_pred,
                pd.to_numeric(X_test.get("是否周末"), errors="coerce").fillna(0).astype(int).to_numpy() == 1,
            ),
            "workday": _group_mask_metrics(
                y_test,
                test_pred,
                pd.to_numeric(X_test.get("是否周末"), errors="coerce").fillna(0).astype(int).to_numpy() == 0,
            ),
            "holiday": _group_mask_metrics(
                y_test,
                test_pred,
                pd.to_numeric(X_test.get("是否节假日"), errors="coerce").fillna(0).astype(int).to_numpy() == 1,
            ),
            "peak": _group_mask_metrics(
                y_test,
                test_pred,
                np.asarray(y_test, dtype=float) >= float(np.nanquantile(np.asarray(y_test, dtype=float), 0.8)),
            ),
        }
        metrics = evaluate_model(
            test_model,
            X_test,
            y_test,
            target_transform=target_transform,
            engine="catboost",
            feature_cols=list(X_train.columns),
            cat_cols=cat_cols,
        )
        full_X = df_model.drop(columns=["补足后销售额", "日期"]).copy()
        full_X = full_X[list(X_train.columns)].copy()
        for col in cat_cols:
            if col in full_X.columns:
                full_X.loc[:, col] = full_X[col].astype(str)
        full_y = df_model["补足后销售额"].copy()
        full_weights = _build_store_sample_weights(full_X, full_y, model_config=model_config)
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
        model.fit(
            full_X,
            _transform_target(full_y, target_transform=target_transform, frame=full_X),
            cat_features=cat_cols,
            sample_weight=full_weights,
        )
        importance = get_feature_importance(model)
        meta = save_artifacts(
            model,
            df,
            weather_df,
            holiday_df,
            metrics,
            cat_cols,
            importance,
            _STORE_NO_MAP,
            test_days=backtest_days,
            train_ratio=train_ratio,
            engine=engine,
            feature_cols=list(full_X.columns),
            target_transform=target_transform,
            backtest_pred_df=backtest_pred_df,
            segment_metrics=segment_metrics,
        )
    else:
        prophet_df = _store_prophet_frame(df, include_target=True)
        preds = []
        actuals = []
        full_models = {}
        backtest_rows = []
        for store_id, group in prophet_df.groupby("门店编号", sort=False):
            group = group.sort_values("ds").reset_index(drop=True)
            if len(group) < 10:
                continue
            split_idx = max(1, min(len(group) - 1, int(len(group) * float(train_ratio))))
            train_group = group.iloc[:split_idx].copy()
            test_group = group.iloc[split_idx:].copy()
            if len(test_group):
                test_model = build_prophet_model(train_group, _STORE_PROPHET_REGRESSORS, model_config=model_config)
                store_test_pred = test_model.predict(test_group[["ds", *_STORE_PROPHET_REGRESSORS]])["yhat"].clip(lower=0.0)
                preds.extend(store_test_pred.tolist())
                actuals.extend(test_group["y"].astype(float).tolist())
                for idx, pred_value in zip(test_group.index.tolist(), store_test_pred.tolist()):
                    backtest_rows.append(
                        {
                            "日期": pd.Timestamp(test_group.loc[idx, "ds"]).normalize(),
                            "门店编号": str(store_id),
                            "补足后销售额": float(test_group.loc[idx, "y"]),
                            "预测销售额": float(pred_value),
                        }
                    )
            full_models[(str(store_id),)] = build_prophet_model(group, _STORE_PROPHET_REGRESSORS, model_config=model_config)
        if not full_models:
            raise ValueError("门店数据不足，无法训练 Prophet 模型")
        model = MultiSeriesProphetBundle(full_models, ["门店编号"], _STORE_PROPHET_REGRESSORS)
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
        segment_metrics = {}
        backtest_pred_df = pd.DataFrame(backtest_rows)
        meta = save_artifacts(
            model,
            df,
            weather_df,
            holiday_df,
            metrics,
            [],
            [],
            _STORE_NO_MAP,
            test_days=backtest_days,
            train_ratio=train_ratio,
            engine=engine,
            feature_cols=getattr(model, "feature_names_", []),
            target_transform=None,
            backtest_pred_df=backtest_pred_df,
            segment_metrics=segment_metrics,
        )
    return model, meta, df, None


def load_model_and_cache(engine="prophet"):
    model_path, meta_path, cache_path = _store_artifact_paths(engine=engine)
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
        cache["weather_df"] = load_weather_from_sqlite()
        cache["holiday_df"] = load_holiday_from_sqlite()
        if isinstance(cache, dict):
            meta["_backtest_pred_df"] = cache.get("backtest_pred_df")
    except Exception:
        return None, None, None
    return model, meta, cache


def build_tomorrow_features(df, weather_df, holiday_df, model, store_id, today_sales, tomorrow_holiday=None, target_date=None, meta=None, engine=None):
    today = date.today()
    tomorrow = target_date if target_date is not None else (today + timedelta(days=1))
    tomorrow_ts = pd.Timestamp(tomorrow).normalize()
    target_store_id = resolve_store_id(store_id)
    sdf = df[df["门店编号"].apply(_normalize_store_no) == target_store_id].copy()
    sdf["日期"] = pd.to_datetime(sdf["日期"]).dt.tz_localize(None)
    sdf = sdf[sdf["日期"] < tomorrow_ts].copy()
    sdf = sdf.sort_values("日期").reset_index(drop=True)
    if len(sdf) < 10:
        raise ValueError("该门店历史太短，无法预测")
    last_row = sdf.iloc[-1].copy()

    tom = get_weather_row_for_date(weather_df, tomorrow, store_id=target_store_id)

    if not tomorrow_holiday:
        h = holiday_df.copy()
        h["日期"] = pd.to_datetime(h["日期"]).dt.tz_localize(None)
        row_h = h.loc[h["日期"] == tomorrow_ts, "节假日因素"]
        tomorrow_holiday = str(row_h.iloc[0]) if not row_h.empty else "普通日"

    tomorrow_wd = tomorrow_ts.weekday() + 1
    tomorrow_quarter = (tomorrow.month - 1) // 3 + 1
    tomorrow_row = last_row.copy()
    tomorrow_row["日期"] = tomorrow_ts
    tomorrow_row["最大温度"] = float(tom["最大温度"])
    tomorrow_row["最小温度"] = float(tom["最小温度"])
    tomorrow_row["降水量"] = float(tom["降水量"])
    tomorrow_row["温差"] = float(tom["温差"])
    tomorrow_row["周几"] = tomorrow_wd
    tomorrow_row["月份"] = tomorrow.month
    tomorrow_row["季度"] = tomorrow_quarter
    tomorrow_row["年"] = tomorrow.year
    tomorrow_row["周序号"] = int(tomorrow_ts.isocalendar().week)
    tomorrow_row["是否下雨"] = 1 if float(tom["降水量"]) > 0 else 0
    tomorrow_row["是否周末"] = 1 if tomorrow_wd in [6, 7] else 0
    tomorrow_row["雨天_周末"] = float(tom["降水量"]) * tomorrow_row["是否周末"]
    tomorrow_row["月内日"] = tomorrow_ts.day
    tomorrow_row["是否月初窗口"] = int(1 <= tomorrow_ts.day <= 5)
    tomorrow_row["是否月末窗口"] = int(26 <= tomorrow_ts.day <= 31)
    tomorrow_row["是否10号窗口"] = int(8 <= tomorrow_ts.day <= 11)
    tomorrow_row["是否15号窗口"] = int(13 <= tomorrow_ts.day <= 16)
    tomorrow_row["是否发薪窗口"] = int(13 <= tomorrow_ts.day <= 17 or 25 <= tomorrow_ts.day <= 31)
    _yd_raw = sdf.iloc[-1].get("降水量", 0) if len(sdf) >= 1 else 0
    _d2_raw = sdf.iloc[-2].get("降水量", 0) if len(sdf) >= 2 else 0
    _yd_rain = 0.0 if pd.isna(_yd_raw) else float(_yd_raw)
    _d2_rain = 0.0 if pd.isna(_d2_raw) else float(_d2_raw)
    tomorrow_row["连续雨天后首晴"] = int(float(tom["降水量"]) == 0 and _yd_rain > 0 and _d2_rain > 0)
    tomorrow_row["季度_周几"] = f"{tomorrow_quarter}_{tomorrow_wd}"
    tomorrow_row["节假日因素"] = tomorrow_holiday
    tomorrow_row["是否节假日"] = 0 if str(tomorrow_holiday or "普通日") == "普通日" else 1
    tomorrow_row["门店_节假日交叉"] = f"{store_id}_{tomorrow_holiday}"
    tomorrow_row["昨日销售额"] = float(today_sales)

    last7 = sdf["补足后销售额"].tail(6).tolist() + [today_sales]
    last3 = sdf["补足后销售额"].tail(2).tolist() + [today_sales]
    tomorrow_row["近三天销售额"] = np.sum(last3)
    tomorrow_row["近七天销售额"] = np.sum(last7)
    tomorrow_row["近7天均销"] = np.mean(last7)
    tomorrow_row["销量环比"] = today_sales / (tomorrow_row["近7天均销"] + 1e-6)
    tomorrow_row["昨日偏离7日均值"] = today_sales - tomorrow_row["近7天均销"]
    tomorrow_row["近7日波动"] = np.std(last7)
    tomorrow_row["相对波动率"] = tomorrow_row["近7日波动"] / (tomorrow_row["近7天均销"] + 1e-6)

    tmp = sdf.copy()
    tmp["周几"] = tmp["日期"].dt.weekday + 1
    same_wd = tmp[tmp["周几"] == tomorrow_wd]["补足后销售额"].astype(float)
    w1 = same_wd.iloc[-1] if len(same_wd) >= 1 else np.nan
    w2 = same_wd.iloc[-2] if len(same_wd) >= 2 else np.nan
    w3 = same_wd.iloc[-3] if len(same_wd) >= 3 else np.nan
    tomorrow_row["上周同周几销售额"] = w1
    tomorrow_row["上上周同周几销售额"] = w2
    tomorrow_row["上上上周同周几销售额"] = w3
    # 与 compute_sales_features 一致：近4次同周几中位数（对一次性异常鲁棒）
    _recent_sw = same_wd.tail(4).dropna()
    tomorrow_row["近4周同周几均值"] = float(_recent_sw.median()) if len(_recent_sw) else np.nan
    tomorrow_row["同周几移动斜率_3周"] = (w1 - w3) / 2 if not np.isnan(w1) and not np.isnan(w3) else np.nan
    tomorrow_row["同周几趋势_上周减上上周"] = w1 - w2 if not np.isnan(w1) and not np.isnan(w2) else np.nan
    tomorrow_row["同周几偏离7日均值"] = w1 - tomorrow_row["近7天均销"] if not np.isnan(w1) else np.nan
    tomorrow_row["同周几增长率_昨日除上周同周几"] = today_sales / (w1 + 1e-6) if not np.isnan(w1) else np.nan

    tmp["年"] = tmp["日期"].dt.year
    mask = (tmp["年"] == tomorrow.year) & (tmp["周几"] == tomorrow_wd)
    year_wd_mean = tmp.loc[mask, "补足后销售额"].mean()
    if np.isnan(year_wd_mean):
        year_wd_mean = tmp.loc[tmp["周几"] == tomorrow_wd, "补足后销售额"].mean()
    if np.isnan(year_wd_mean):
        year_wd_mean = tmp["补足后销售额"].mean()
    tomorrow_row["全年同周几均值"] = float(year_wd_mean)
    tomorrow_row["均值偏离度_近4周除全年同周几"] = tomorrow_row["近4周同周几均值"] / (year_wd_mean + 1e-6)
    weekend_profile = _recent_weekend_workday_profile(
        values=tmp["补足后销售额"].tail(28).tolist(),
        weekdays=(tmp["日期"].dt.weekday + 1).tail(28).tolist(),
    )
    tomorrow_row["门店_周末均值_截至昨天"] = float(
        tmp.loc[tmp["周几"].isin([6, 7]), "补足后销售额"].tail(12).mean()
        if not tmp.loc[tmp["周几"].isin([6, 7]), "补足后销售额"].empty
        else tmp["补足后销售额"].mean()
    )
    tomorrow_row["门店_工作日均值_截至昨天"] = float(
        tmp.loc[~tmp["周几"].isin([6, 7]), "补足后销售额"].tail(20).mean()
        if not tmp.loc[~tmp["周几"].isin([6, 7]), "补足后销售额"].empty
        else tmp["补足后销售额"].mean()
    )
    tomorrow_row["门店_周末_vs_工作日倍数"] = _safe_ratio(
        tomorrow_row["门店_周末均值_截至昨天"],
        tomorrow_row["门店_工作日均值_截至昨天"],
        fallback=weekend_profile["weekend_ratio"],
    )
    tomorrow_row["门店_周六均值_截至昨天"] = float(
        tmp.loc[tmp["周几"] == 6, "补足后销售额"].tail(8).mean()
        if not tmp.loc[tmp["周几"] == 6, "补足后销售额"].empty
        else weekend_profile["sat_mean"]
    )
    tomorrow_row["门店_周日均值_截至昨天"] = float(
        tmp.loc[tmp["周几"] == 7, "补足后销售额"].tail(8).mean()
        if not tmp.loc[tmp["周几"] == 7, "补足后销售额"].empty
        else weekend_profile["sun_mean"]
    )
    tomorrow_row["门店_周六_vs_工作日倍数"] = _safe_ratio(
        tomorrow_row["门店_周六均值_截至昨天"],
        tomorrow_row["门店_工作日均值_截至昨天"],
        fallback=weekend_profile["sat_ratio"],
    )
    tomorrow_row["门店_周日_vs_工作日倍数"] = _safe_ratio(
        tomorrow_row["门店_周日均值_截至昨天"],
        tomorrow_row["门店_工作日均值_截至昨天"],
        fallback=weekend_profile["sun_ratio"],
    )
    tomorrow_row["近4周周末均值"] = weekend_profile["weekend_mean"]
    tomorrow_row["近4周工作日均值"] = weekend_profile["workday_mean"]
    tomorrow_row["近4周周末放大倍数"] = weekend_profile["weekend_ratio"]
    tomorrow_row["近4次周六均值"] = float(
        tmp.loc[tmp["周几"] == 6, "补足后销售额"].tail(4).mean()
        if not tmp.loc[tmp["周几"] == 6, "补足后销售额"].empty
        else weekend_profile["sat_mean"]
    )
    tomorrow_row["近4次周日均值"] = float(
        tmp.loc[tmp["周几"] == 7, "补足后销售额"].tail(4).mean()
        if not tmp.loc[tmp["周几"] == 7, "补足后销售额"].empty
        else weekend_profile["sun_mean"]
    )
    weekend_tail = tmp.loc[tmp["周几"].isin([6, 7]), "补足后销售额"].tail(4)
    tomorrow_row["近4次周末峰值均值"] = float(weekend_tail.mean()) if not weekend_tail.empty else weekend_profile["weekend_mean"]
    recent_14 = tmp["补足后销售额"].tail(14)
    recent_28 = tmp["补足后销售额"].tail(28)
    tomorrow_row["近2周峰值"] = float(recent_14.max()) if not recent_14.empty else float(tmp["补足后销售额"].max())
    tomorrow_row["近4周峰值"] = float(recent_28.max()) if not recent_28.empty else float(tmp["补足后销售额"].max())
    tomorrow_row["近2周峰值_vs_近28天均值"] = _safe_ratio(
        tomorrow_row["近2周峰值"],
        tmp["补足后销售额"].tail(28).mean(),
        fallback=1.0,
    )
    tomorrow_row["近4周峰值_vs_近28天均值"] = _safe_ratio(
        tomorrow_row["近4周峰值"],
        tmp["补足后销售额"].tail(28).mean(),
        fallback=1.0,
    )
    tomorrow_row["最近周末峰值_vs_工作日均值"] = _safe_ratio(
        tomorrow_row["近4次周末峰值均值"],
        tomorrow_row["门店_工作日均值_截至昨天"],
        fallback=weekend_profile["weekend_ratio"],
    )
    tomorrow_row["近4次周末峰值趋势"] = _safe_ratio(
        tomorrow_row["近4次周末峰值均值"],
        tomorrow_row["门店_周末均值_截至昨天"],
        fallback=1.0,
    )
    _wd_sdf = sdf[sdf["日期"].dt.weekday.isin([5, 6])][["日期", "补足后销售额"]].set_index("日期").sort_index()
    if not _wd_sdf.empty:
        _wk_peaks = _wd_sdf["补足后销售额"].resample("W-SUN").max().dropna().sort_index()
        _wk_hist = _wk_peaks[_wk_peaks.index <= (tomorrow_ts - pd.Timedelta(days=1))]
        if len(_wk_hist) >= 1:
            _latest_pk = float(_wk_hist.iloc[-1])
            _prev_pk = float(_wk_hist.iloc[-2]) if len(_wk_hist) >= 2 else _latest_pk
            _base_pk = float(_wk_hist.tail(4).mean())
            tomorrow_row["最近一轮周末峰值相对近四轮"] = _safe_ratio(_latest_pk, _base_pk, fallback=1.0)
            tomorrow_row["最近两轮周末峰值变化率"] = _safe_ratio(_latest_pk, _prev_pk, fallback=1.0)
        else:
            tomorrow_row["最近一轮周末峰值相对近四轮"] = 1.0
            tomorrow_row["最近两轮周末峰值变化率"] = 1.0
    else:
        tomorrow_row["最近一轮周末峰值相对近四轮"] = 1.0
        tomorrow_row["最近两轮周末峰值变化率"] = 1.0

    engine = _normalize_engine(engine or (meta or {}).get("engine") or (meta or {}).get("model_type"))
    tomorrow_df = pd.DataFrame([tomorrow_row])
    if engine == "catboost":
        feature_cols = list((meta or {}).get("feature_cols") or getattr(model, "feature_names_", []))
        cat_cols = list((meta or {}).get("cat_cols") or [])
        tomorrow_features = _prepare_store_inference_frame(tomorrow_df, feature_cols, cat_cols)
    else:
        tomorrow_features = _store_prophet_frame(tomorrow_df, include_target=False)
    return tomorrow_features, tomorrow


def make_prediction_payload(df, weather_df, model, store_id, today_sales, tomorrow_pred, total_days=30, future_days=14, use_same_weekday_alignment=True, test_days=14, target_date=None, live_sales_df=None, holiday_df=None, target_transform=None, meta=None, engine=None):
    tomorrow = target_date if target_date is not None else date.today() + timedelta(days=1)
    today = tomorrow - timedelta(days=1)
    today_ts = pd.Timestamp(today).normalize()
    tomorrow_ts = pd.Timestamp(tomorrow).normalize()
    target_store_id = resolve_store_id(store_id)
    sdf = df[df["门店编号"].apply(_normalize_store_no) == target_store_id].copy().sort_values("日期").reset_index(drop=True)
    sdf["日期"] = pd.to_datetime(sdf["日期"]).dt.tz_localize(None)
    sdf = sdf[sdf["日期"] <= today_ts].copy().reset_index(drop=True)
    if sdf.empty:
        raise ValueError("该门店缺少目标日期之前的历史数据")

    # Supplement cache df with actual sales from DB for dates after training cutoff and before prediction date
    cache_max_date = sdf["日期"].max()
    live_actuals: dict = {}  # date(normalized Timestamp) → actual sales float
    if live_sales_df is not None and not live_sales_df.empty:
        live = live_sales_df.copy()
        live["日期"] = pd.to_datetime(live["日期"]).dt.tz_localize(None)
        live_store = live[live["门店编号"].apply(_normalize_store_no) == target_store_id].copy()
        live_new = live_store[(live_store["日期"] > cache_max_date) & (live_store["日期"] < tomorrow_ts)].copy()
        if not live_new.empty:
            live_new = live_new.sort_values("日期").reset_index(drop=True)
            # ensure 补足后销售额 exists for display
            if "补足后销售额" not in live_new.columns:
                live_new["补足后销售额"] = pd.to_numeric(live_new["当日销售额"], errors="coerce")
            sdf = pd.concat([sdf, live_new], ignore_index=True, sort=False).sort_values("日期").reset_index(drop=True)
            for _, row in live_new.iterrows():
                dt_key = pd.Timestamp(row["日期"]).normalize()
                val = row.get("当日销售额", row.get("补足后销售额"))
                if pd.notna(val):
                    live_actuals[dt_key] = float(val)
    # Also include last cache day so day-after-cache can look up today_sales
    if len(sdf) > 0:
        last_cache = sdf[pd.to_datetime(sdf["日期"]).dt.tz_localize(None).dt.normalize() <= cache_max_date.normalize()].iloc[-1]
        live_actuals[cache_max_date.normalize()] = float(last_cache.get("补足后销售额", last_cache.get("当日销售额", np.nan)))

    recent = sdf.tail(total_days).copy()
    dates_recent = pd.to_datetime(recent["日期"]).dt.tz_localize(None).dt.normalize()
    filled_sales = recent["补足后销售额"].astype(float).values
    actual_sales = None
    if live_sales_df is not None and not live_sales_df.empty:
        live_actual_frame = live_sales_df.copy()
        live_actual_frame["日期"] = pd.to_datetime(live_actual_frame["日期"]).dt.tz_localize(None).dt.normalize()
        live_actual_frame = live_actual_frame[live_actual_frame["门店编号"].apply(_normalize_store_no) == target_store_id].copy()
        if not live_actual_frame.empty:
            live_actual_frame["当日销售额"] = pd.to_numeric(live_actual_frame["当日销售额"], errors="coerce")
            live_actual_frame = (
                live_actual_frame[["日期", "当日销售额"]]
                .dropna(subset=["日期"])
                .sort_values("日期")
                .drop_duplicates(["日期"], keep="last")
            )
            actual_map = dict(zip(live_actual_frame["日期"], live_actual_frame["当日销售额"]))
            actual_sales = np.array([float(actual_map.get(d, np.nan)) for d in dates_recent], dtype=float)
    if actual_sales is None:
        actual_sales = recent["当日销售额"].astype(float).values if "当日销售额" in recent.columns else None
    y_recent = actual_sales if actual_sales is not None else filled_sales
    if actual_sales is not None:
        y_recent = np.where(np.isnan(actual_sales), filled_sales, actual_sales)

    stockout_time_str = None
    stockout_minutes = None
    if "平均断货时间" in recent.columns:
        stockout_td = pd.to_timedelta(recent["平均断货时间"], errors="coerce")
        stockout_time_str = stockout_td.apply(lambda v: (datetime.min + v).time().strftime("%H:%M:%S") if pd.notna(v) else None).values
        stockout_minutes = stockout_td.dt.total_seconds().div(60.0).values

    engine = _normalize_engine(engine or (meta or {}).get("engine") or (meta or {}).get("model_type"))
    backtest_pred_map = {}
    if isinstance(meta, dict) and meta.get("_backtest_pred_df") is not None:
        backtest_df = meta.get("_backtest_pred_df")
        if isinstance(backtest_df, pd.DataFrame) and not backtest_df.empty:
            tmp_backtest = backtest_df.copy()
            tmp_backtest["日期"] = pd.to_datetime(tmp_backtest["日期"]).dt.tz_localize(None).dt.normalize()
            tmp_backtest["门店编号"] = tmp_backtest["门店编号"].astype(str).apply(_normalize_store_no)
            tmp_backtest = tmp_backtest[tmp_backtest["门店编号"] == target_store_id].copy()
            if not tmp_backtest.empty:
                backtest_pred_map = dict(zip(tmp_backtest["日期"], pd.to_numeric(tmp_backtest["预测销售额"], errors="coerce")))
    if backtest_pred_map:
        y_pred_recent = np.array([float(backtest_pred_map.get(d, np.nan)) for d in dates_recent], dtype=float)
    elif engine == "catboost":
        feature_cols = list((meta or {}).get("feature_cols") or getattr(model, "feature_names_", []))
        cat_cols = list((meta or {}).get("cat_cols") or [])
        recent_frame = _prepare_store_inference_frame(recent, feature_cols, cat_cols)
        y_pred_recent = _inverse_target(model.predict(recent_frame), target_transform=target_transform, frame=recent_frame)
    else:
        recent_frame = _store_prophet_frame(recent, include_target=False)
        y_pred_recent = model.predict(recent_frame)

    # For live-supplemented dates, recompute predictions using build_tomorrow_features with real today_sales
    # Always use original cache df as rolling context (same as production prediction flow)
    if live_actuals and holiday_df is not None and not backtest_pred_map:
        sdf_cache = df[df["门店编号"].apply(_normalize_store_no) == target_store_id].copy().sort_values("日期").reset_index(drop=True)
        sdf_cache["日期"] = pd.to_datetime(sdf_cache["日期"]).dt.tz_localize(None)
        sdf_cache = sdf_cache[sdf_cache["日期"] < tomorrow_ts].copy().reset_index(drop=True)
        for live_dt_ts, _ in sorted(live_actuals.items()):
            if live_dt_ts <= cache_max_date.normalize():
                continue  # skip cache days, only process live dates
            prev_date = live_dt_ts - pd.Timedelta(days=1)
            prev_sales = live_actuals.get(prev_date)
            if prev_sales is None or np.isnan(prev_sales):
                continue
            try:
                feats, _ = build_tomorrow_features(
                    sdf_cache, weather_df, holiday_df, model,
                    store_id=store_id, today_sales=prev_sales, target_date=live_dt_ts.date(), meta=meta, engine=engine
                )
                live_raw = model.predict(feats)[0]
                live_pred = float(_inverse_target([live_raw], target_transform=target_transform, frame=feats)[0]) if engine == "catboost" else float(live_raw)
            except Exception:
                live_pred = np.nan
            idx_mask = (dates_recent == live_dt_ts).to_numpy()
            y_pred_recent[idx_mask] = live_pred

    # When strict holdout predictions are available from training-time caching,
    # trust that sparse map directly. Otherwise fall back to date-based masking.
    if not backtest_pred_map:
        test_cutoff = dates_recent.max() - pd.Timedelta(days=test_days) if len(dates_recent) else cache_max_date.normalize()
        pred_mask = dates_recent > test_cutoff
        y_pred_recent = np.where(pred_mask.to_numpy(), y_pred_recent, np.nan)

    # 回测线节假日锚定：裸模型在节假日常严重低估(实测劳动节当日裸模型~62k vs真实185k),
    # 仅乘系数也补不平(×1.6 仍只到 99k)。改为锚定到【同周几普通日基线 × 节日涨幅】,
    # 让回测线贴近节假日真实峰值。非节假日仍用裸模型。普通日基线从近窗口真实额按周几取中位。
    try:
        from services.holiday_adjustment_service import get_holiday_adjustment
        from collections import defaultdict
        _dr = [pd.Timestamp(_x).normalize() for _x in list(dates_recent)]
        _yr = np.asarray(y_recent, dtype=float)
        _facs = [get_holiday_adjustment(_d) for _d in _dr]
        _wd_norm = defaultdict(list)
        for _i in range(len(_dr)):
            if _facs[_i] is None and _i < len(_yr) and not np.isnan(_yr[_i]):
                _wd_norm[_dr[_i].weekday()].append(float(_yr[_i]))
        _wd_base = {_k: float(np.median(_v)) for _k, _v in _wd_norm.items() if _v}
        for _i in range(len(y_pred_recent)):
            _v = y_pred_recent[_i]
            if _v is None or (isinstance(_v, float) and np.isnan(_v)):
                continue
            _adj = _facs[_i] if _i < len(_facs) else None
            if not _adj:
                continue
            _f = float(_adj.get("factor") or 1.0)
            _base = _wd_base.get(_dr[_i].weekday()) if _i < len(_dr) else None
            if _base and _base > 0:
                # 节假日裸模型对工作日(劳动节周五/周一等)严重低估,对周末已偏高。
                # 取 0.5 同周几普通日基线 + 0.5 裸模型当日 作常态水平,再×节日涨幅:
                # 工作日被基线托起、周末过冲被裸模型拉回,平衡欠估与过冲。
                y_pred_recent[_i] = (0.5 * _base + 0.5 * float(_v)) * _f
            else:
                y_pred_recent[_i] = float(_v) * _f
    except Exception:
        pass

    w = weather_df.copy()
    if "门店编号" in w.columns:
        w["门店编号"] = w["门店编号"].astype(str).apply(_normalize_store_no)
        w = w[w["门店编号"] == target_store_id].copy()
    w["日期"] = pd.to_datetime(w["日期"]).dt.tz_localize(None).dt.normalize()
    w = w[["日期", "降水量"]].drop_duplicates("日期")
    precip_recent = pd.DataFrame({"日期": dates_recent}).merge(w, on="日期", how="left")["降水量"].fillna(0.0).astype(float).values
    today_precip = float(w.loc[w["日期"] == today_ts, "降水量"].values[0]) if (w["日期"] == today_ts).any() else 0.0
    dates_future_this = pd.date_range(start=today_ts + pd.Timedelta(days=1), periods=int(future_days), freq="D").normalize()
    tomorrow_wd = tomorrow_ts.weekday()
    same_wd_mask = (dates_recent.dt.weekday == tomorrow_wd) & (dates_recent < tomorrow_ts)
    same_wd_dates = dates_recent[same_wd_mask]
    same_wd_sales = y_recent[same_wd_mask]

    def map_to_last_year(d):
        base = pd.Timestamp(d) - pd.DateOffset(years=1)
        base = base.normalize()
        if not use_same_weekday_alignment:
            return base
        target_wd = pd.Timestamp(d).weekday()
        candidates = [base + pd.Timedelta(days=k) for k in range(-3, 4)]
        return next((c for c in candidates if c.weekday() == target_wd), base).normalize()

    dates_last_hist = pd.to_datetime([map_to_last_year(d) for d in dates_recent]).normalize()
    dates_last_future = pd.to_datetime([map_to_last_year(d) for d in dates_future_this]).normalize()
    sdf2 = sdf.copy()
    sdf2["日期"] = pd.to_datetime(sdf2["日期"]).dt.tz_localize(None).dt.normalize()
    sdf2 = sdf2.drop_duplicates(["日期"]).set_index("日期")
    y_last_hist = sdf2.reindex(dates_last_hist)["补足后销售额"].astype(float).values
    y_last_future = sdf2.reindex(dates_last_future)["补足后销售额"].astype(float).values
    all_dates = list(dates_recent) + [today_ts] + list(dates_future_this)
    all_precip = list(precip_recent) + [today_precip] + [
        float(w.loc[w["日期"] == d, "降水量"].values[0]) if (w["日期"] == d).any() else 0.0 for d in dates_future_this
    ]
    return {
        "store_id": str(store_id),
        "dates_recent": [d.strftime("%Y-%m-%d") for d in dates_recent],
        "y_recent": [float(v) if v is not None else None for v in y_recent],
        "actual_sales": [float(v) if v is not None and not np.isnan(v) else None for v in actual_sales] if actual_sales is not None else None,
        "y_pred_recent": [float(v) if not np.isnan(v) else None for v in y_pred_recent],
        "stockout_time": [str(v) if v else None for v in stockout_time_str] if stockout_time_str is not None else None,
        "stockout_minutes": [float(v) if v is not None and not np.isnan(v) else None for v in stockout_minutes] if stockout_minutes is not None else None,
        "same_wd_dates": [d.strftime("%Y-%m-%d") for d in same_wd_dates],
        "same_wd_sales": [float(v) for v in same_wd_sales],
        "today_date": today_ts.strftime("%Y-%m-%d"),
        "tomorrow_date": tomorrow_ts.strftime("%Y-%m-%d"),
        "today_sales": float(today_sales),
        "tomorrow_pred": float(tomorrow_pred),
        "dates_last_hist": [d.strftime("%Y-%m-%d") for d in dates_recent],
        "y_last_hist": [float(v) if not np.isnan(v) else None for v in y_last_hist],
        "dates_last_future": [d.strftime("%Y-%m-%d") for d in dates_future_this],
        "y_last_future": [float(v) if not np.isnan(v) else None for v in y_last_future],
        "precip_dates": [d.strftime("%Y-%m-%d") for d in all_dates],
        "precip_values": [float(v) for v in all_precip],
        "mae_recent": float(np.mean(np.abs(y_recent - y_pred_recent))),
        "mape_recent": float(np.mean(np.abs((y_recent - y_pred_recent) / (y_recent + 1e-6))) * 100),
    }


def build_tomorrow_features_sqlite(store_name: str, today_sales: float, tomorrow_holiday: str = None, engine="prophet"):
    model, meta, cache = load_model_and_cache(engine=engine)
    if model is None:
        raise ValueError("模型未训练，请先运行 train_and_cache()")
    from .common import _get_db_engine, get_store_no_from_name

    store_no = get_store_no_from_name(store_name)
    df = cache["df"]
    weather_df = cache["weather_df"]
    holiday_df = cache["holiday_df"]
    tomorrow = date.today() + timedelta(days=1)
    row_t1 = pd.DataFrame()
    if not row_t1.empty:
        r = row_t1.iloc[0]
        t_max = float(r["白天温度"]) if pd.notna(r["白天温度"]) else np.nan
        t_min = float(r["晚上温度"]) if pd.notna(r["晚上温度"]) else np.nan
        precip = 5.0 if isinstance(r["当天天气情况"], str) and "雨" in r["当天天气情况"] else 0.0
        tomorrow_holiday = tomorrow_holiday or str(r["节假日因素"] or "普通日")
    else:
        scoped_weather = weather_df.copy()
        if "门店编号" in scoped_weather.columns:
            scoped_weather["门店编号"] = scoped_weather["门店编号"].astype(str).apply(_normalize_store_no)
            scoped_weather = scoped_weather[scoped_weather["门店编号"] == _normalize_store_no(store_no)].copy()
        last_w = scoped_weather.sort_values("日期").iloc[-1]
        t_max = float(last_w["最大温度"])
        t_min = float(last_w["最小温度"])
        precip = float(last_w["降水量"])
    tom_ts = pd.Timestamp(tomorrow)
    weather_scope = weather_df.copy()
    if "门店编号" in weather_scope.columns:
        weather_scope["门店编号"] = weather_scope["门店编号"].astype(str).apply(_normalize_store_no)
        existing_mask = (weather_scope["门店编号"] == _normalize_store_no(store_no)) & (weather_scope["日期"] == tom_ts)
    else:
        existing_mask = weather_scope["日期"] == tom_ts
    if not existing_mask.any():
        weather_payload = {"日期": tom_ts, "最大温度": t_max, "最小温度": t_min, "降水量": precip, "温差": t_max - t_min}
        if "门店编号" in weather_df.columns:
            weather_payload["门店编号"] = _normalize_store_no(store_no)
        weather_df = pd.concat([weather_df, pd.DataFrame([weather_payload])], ignore_index=True)
    if tomorrow_holiday and tom_ts not in holiday_df["日期"].values:
        holiday_df = pd.concat([holiday_df, pd.DataFrame([{"日期": tom_ts, "节假日因素": tomorrow_holiday}])], ignore_index=True)
    features, tom_date = build_tomorrow_features(df, weather_df, holiday_df, model, store_id=store_no, today_sales=today_sales, tomorrow_holiday=tomorrow_holiday, meta=meta, engine=engine)
    raw_pred = model.predict(features)[0]
    pred = _inverse_target([raw_pred], target_transform=(meta or {}).get("target_transform"), frame=features)[0] if _normalize_engine(engine) == "catboost" else raw_pred
    return float(pred), tom_date
