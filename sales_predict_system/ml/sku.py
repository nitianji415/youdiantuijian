import json
import os
from time import monotonic as _monotonic

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .common import (
    MODEL_DIR,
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
    _HOUR_COLS,
    get_eval_enabled_categories,
    get_eval_enabled_product_codes,
    get_feature_importance,
    get_predict_enabled_categories,
    get_train_enabled_store_codes,
    get_train_enabled_categories,
    _get_db_engine,
    _normalize_store_no,
    _normalize_p_no,
    fetch_weather,
    load_holiday,
    merge_store_weather,
)
from services.product_service import get_predict_enabled_product_codes, get_product_price_map, get_train_enabled_product_codes
from .sku_legacy import (
    build_sku_backtest_maps,
    build_sku_dataset,
    create_sku_features,
    evaluate_sku_model,
    load_sku_model_and_cache,
    make_sku_trend_payload,
    predict_sku_tomorrow,
    prepare_sku_tomorrow_features,
    save_sku_artifacts,
    train_sku_and_cache,
    train_sku_model,
)

_SKU_BASE_COLS = ["门店", "门店编码", "商品代码", "商品类别", "商品名称", "日期", "当日销售量"]


def _parse_sku_dates(values):
    return pd.to_datetime(values, format="mixed", errors="coerce").dt.tz_localize(None).dt.normalize()


def _select_canonical_sku_names(df):
    if df.empty:
        return df.assign(商品名称标准=df.get("商品名称", pd.Series(dtype=object)))
    name_stats = (
        df.groupby(["门店编码", "商品代码", "商品类别", "商品名称"], as_index=False)
        .agg(
            名称累计销量=("当日销售量", "sum"),
            名称最新日期=("日期", "max"),
        )
    )
    name_stats["名称长度"] = name_stats["商品名称"].astype(str).str.len()
    name_stats = name_stats.sort_values(
        ["门店编码", "商品代码", "商品类别", "名称累计销量", "名称最新日期", "名称长度", "商品名称"],
        ascending=[True, True, True, False, False, True, True],
    )
    canonical = (
        name_stats.drop_duplicates(subset=["门店编码", "商品代码", "商品类别"], keep="first")
        [["门店编码", "商品代码", "商品类别", "商品名称"]]
        .rename(columns={"商品名称": "商品名称标准"})
    )
    return df.merge(canonical, on=["门店编码", "商品代码", "商品类别"], how="left")


def _dedupe_sku_prediction_rows(df):
    if df.empty:
        return df
    ranked = df.copy()
    ranked["名称长度"] = ranked["商品名称"].astype(str).str.len()
    ranked = ranked.sort_values(
        ["门店编码", "商品类别", "商品代码", "预测销售量", "近7天均销", "名称长度", "商品名称"],
        ascending=[True, True, True, False, False, True, True],
    )
    ranked = ranked.drop_duplicates(subset=["门店编码", "商品类别", "商品代码"], keep="first").copy()
    return ranked.drop(columns=["名称长度"], errors="ignore").reset_index(drop=True)


def apply_sku_weekday_baseline_blend(result_df, hist_df, w_model=0.25, lookback=5, min_points=2,
                                     trend_clip=(0.7, 1.35)):
    """SKU 多日预测校正：用【同周几历史水平】把 CatBoost 对峰值日(尤其周六)的系统性低估抬回来。

    背景：CatBoost(RMSE/偏态目标)对强周期 SKU 的峰值日会"向均值收缩"——实测某周六同周几
    近期实际 334/364/369，模型只给 252，且模型把周六(252)压到周日(305)之下，与历史(周六>周日)
    相反。光纠正"周内谁高谁低"不够，必须把整体水平也抬起来。

    设计：同周几历史定【水平+周内形态】，CatBoost 通过权重 w_model 贡献【趋势/天气/节假日的偏移】。
      shape[d] = 该(门店,SKU,周几)近 lookback 次同周几销量的"近 3 次加权值"(权重 0.5/0.3/0.2,
                 新→旧；不足 3 次取均值)，抗离群(丢掉偶发大日/缺货日)、且对近期趋势敏感。
      trend    = clip( 近14天实际 / 近14天同周几期望 , trend_clip )  反映该 SKU 整体水平漂移。
      baseline[d] = shape[d] × trend
      预测[d]  = round( w_model·模型[d] + (1−w_model)·baseline[d] )   有同周几历史的天；否则模型原值
    要点：
      • 不再把形态锚定到"模型总量"——那样会原样继承模型的整体低估，周六照旧偏低(旧 bug)。
      • w_model 越小越信历史(峰值抬得越高)；默认 0.25 偏历史，因模型对峰值低估明显。
      • 因每天用各自周几的 baseline，周六/周日倒挂被自动纠正；单日预测也会被抬(目标日通常是峰值)。
      • 缺足量同周几历史的天/SKU 保持模型原值。"""
    if result_df is None or result_df.empty or hist_df is None or len(hist_df) == 0:
        return result_df
    w = max(0.0, min(1.0, float(w_model)))
    tlo, thi = float(trend_clip[0]), float(trend_clip[1])
    h = hist_df.copy()
    h["日期"] = _parse_sku_dates(h["日期"])
    h = h.dropna(subset=["日期"])
    if h.empty:
        return result_df
    h["wd"] = h["日期"].dt.weekday
    h["当日销售量"] = pd.to_numeric(h["当日销售量"], errors="coerce").fillna(0.0)
    h["_store"] = h["门店编码"].astype(str) if "门店编码" in h.columns else ""
    h["_code"] = h["商品代码"].astype(str)

    def _recency_weighted(vals):
        # vals 已按日期升序；取最近 3 次，权重 新→旧 = 0.5/0.3/0.2；不足 3 次退化为均值
        v = [float(x) for x in vals][-3:]
        if not v:
            return None
        if len(v) == 1:
            return v[0]
        if len(v) == 2:
            return 0.4 * v[0] + 0.6 * v[1]
        return 0.2 * v[0] + 0.3 * v[1] + 0.5 * v[2]

    # shape[(store, code, wd)] = 同周几近 3 次加权水平
    shape = {}
    for (store, code, wd), g in h.sort_values("日期").groupby(["_store", "_code", "wd"], sort=False):
        vals = g["当日销售量"].tail(int(lookback))
        if len(vals) >= int(min_points):
            shape[(store, code, int(wd))] = float(_recency_weighted(vals.tolist()))
    # trend[(store, code)] = 近14天实际 / 近14天同周几期望(clip)，反映整体水平漂移
    trend = {}
    for (store, code), g in h.groupby(["_store", "_code"], sort=False):
        last14 = g.sort_values("日期").tail(14)
        act = exp = 0.0
        for _, hr in last14.iterrows():
            sv = shape.get((store, code, int(hr["wd"])))
            if sv and sv > 0:
                act += float(hr["当日销售量"]); exp += sv
        trend[(store, code)] = max(tlo, min(thi, act / exp)) if exp > 0 else 1.0

    out = result_df.copy()
    out["_store"] = out["门店编码"].astype(str) if "门店编码" in out.columns else ""
    out["_code"] = out["商品代码"].astype(str)
    new_qty = {}
    for (store, code), grp in out.groupby(["_store", "_code"], sort=False):
        tr = trend.get((store, code), 1.0)
        for idx, r in grp.iterrows():
            m = float(r.get("预测销售量") or 0.0)
            try:
                wd = int(pd.Timestamp(r["预测日期"]).weekday())
            except Exception:
                wd = None
            sv = shape.get((store, code, wd)) if wd is not None else None
            if sv is not None and sv > 0:
                baseline = sv * tr
                new_qty[idx] = int(max(0, round(w * m + (1.0 - w) * baseline)))
            else:
                new_qty[idx] = int(max(0, round(m)))  # 无同周几历史 → 模型原值
    out["预测销售量"] = [new_qty.get(idx, int(max(0, round(float(out.loc[idx, "预测销售量"] or 0))))) for idx in out.index]
    out = out.drop(columns=["_store", "_code"], errors="ignore")
    return out


def attach_sku_gmv_estimates(result_df, target_date_str, lookback_days=28):
    if result_df is None or result_df.empty:
        return result_df
    target_ts = pd.Timestamp(target_date_str).normalize()
    start_ts = target_ts - pd.Timedelta(days=max(int(lookback_days), 1))
    product_price_map = get_product_price_map()
    sku_price_df = pd.DataFrame(
        [{"商品代码": code, "近28天均价": price} for code, price in product_price_map.items()],
        columns=["商品代码", "近28天均价"],
    )
    if not sku_price_df.empty:
        sku_price_df["商品代码"] = sku_price_df["商品代码"].astype(str).apply(_normalize_p_no)
        sku_price_df["近28天均价"] = pd.to_numeric(sku_price_df["近28天均价"], errors="coerce").fillna(0.0)

    try:
        cat_price_df = pd.read_sql(
            """
            SELECT
                门店编码,
                商品类别,
                SUM(实际销售金额) AS 销售额,
                SUM(数量) AS 销量
            FROM 订单明细
            WHERE DATE(日期) >= :start_date
              AND DATE(日期) < :target_date
              AND 商品类别 IS NOT NULL
              AND 商品名称 NOT LIKE '%%赠%%'
            GROUP BY 门店编码, 商品类别
            """,
            _get_db_engine(),
            params={
                "start_date": start_ts.strftime("%Y-%m-%d"),
                "target_date": target_ts.strftime("%Y-%m-%d"),
            },
        )
    except Exception:
        cat_price_df = pd.DataFrame(columns=["门店编码", "商品类别", "销售额", "销量"])
    if not cat_price_df.empty:
        cat_price_df["门店编码"] = cat_price_df["门店编码"].astype(str).apply(_normalize_store_no)
        cat_price_df["商品类别"] = cat_price_df["商品类别"].astype(str).str.strip()
        cat_price_df["销售额"] = pd.to_numeric(cat_price_df["销售额"], errors="coerce").fillna(0.0)
        cat_price_df["销量"] = pd.to_numeric(cat_price_df["销量"], errors="coerce").fillna(0.0)
        cat_price_df["品类近28天均价"] = cat_price_df["销售额"] / cat_price_df["销量"].replace(0, np.nan)
        cat_price_df["品类近28天均价"] = cat_price_df["品类近28天均价"].replace([np.inf, -np.inf], np.nan)
        cat_price_df = cat_price_df[["门店编码", "商品类别", "品类近28天均价"]]

    result = result_df.copy()
    result["商品代码"] = result["商品代码"].astype(str).apply(_normalize_p_no)
    result["商品类别"] = result["商品类别"].astype(str).str.strip()
    if not sku_price_df.empty:
        result = result.merge(sku_price_df, on=["商品代码"], how="left")
    else:
        result["近28天均价"] = np.nan
    if not cat_price_df.empty:
        result = result.merge(cat_price_df, on=["门店编码", "商品类别"], how="left")
    else:
        result["品类近28天均价"] = np.nan
    result["估算均价"] = result["近28天均价"].fillna(result["品类近28天均价"]).fillna(0.0)
    result["预测GMV"] = (pd.to_numeric(result["预测销售量"], errors="coerce").fillna(0.0) * result["估算均价"]).round(2)
    result["原始预测GMV"] = result["预测GMV"]
    result["估算均价"] = result["估算均价"].round(2)
    return result


def apply_category_gmv_constraint(result_df, category_name, target_gmv):
    if result_df is None or result_df.empty:
        return result_df
    category = str(category_name or "").strip()
    try:
        target = float(target_gmv)
    except Exception:
        return result_df
    if not category or target <= 0:
        return result_df

    result = result_df.copy()
    mask = result["商品类别"].astype(str).str.strip() == category
    if not mask.any():
        return result

    scoped = result.loc[mask].copy()
    scoped["预测销售量"] = pd.to_numeric(scoped["预测销售量"], errors="coerce").fillna(0.0)
    scoped["估算均价"] = pd.to_numeric(scoped.get("估算均价"), errors="coerce").fillna(0.0)
    scoped["预测GMV"] = pd.to_numeric(scoped.get("预测GMV"), errors="coerce").fillna(0.0)
    scoped["原始预测GMV"] = pd.to_numeric(scoped.get("原始预测GMV"), errors="coerce").fillna(scoped["预测GMV"])

    raw_gmv_sum = float(scoped["预测GMV"].sum())
    if raw_gmv_sum > 0:
        scale = target / raw_gmv_sum
        scoped["约束后预测GMV"] = (scoped["预测GMV"] * scale).clip(lower=0.0)
        fallback_qty = np.clip(np.round(scoped["预测销售量"] * scale), a_min=0, a_max=None)
        qty_from_price = np.where(
            scoped["估算均价"] > 0,
            np.round(scoped["约束后预测GMV"] / scoped["估算均价"]),
            fallback_qty,
        )
        scoped["预测销售量"] = np.maximum(qty_from_price, 0).astype(int)
        scoped["预测GMV"] = np.where(
            scoped["估算均价"] > 0,
            scoped["预测销售量"] * scoped["估算均价"],
            scoped["约束后预测GMV"],
        )
    else:
        raw_qty_sum = float(scoped["预测销售量"].sum())
        if raw_qty_sum <= 0:
            return result
        scale = 1.0
        fallback_price = float(scoped["估算均价"].replace(0, np.nan).mean()) if len(scoped) else 0.0
        if fallback_price > 0:
            scale = target / max(raw_qty_sum * fallback_price, 1e-6)
        scoped["预测销售量"] = np.maximum(np.round(scoped["预测销售量"] * scale), 0).astype(int)
        scoped["预测GMV"] = scoped["预测销售量"] * scoped["估算均价"]

    current_total = float(scoped["预测GMV"].sum())
    diff = round(target - current_total, 2)
    if abs(diff) >= 0.01 and not scoped.empty:
        adjust_idx = scoped["估算均价"].astype(float).idxmax()
        scoped.loc[adjust_idx, "预测GMV"] = round(float(scoped.loc[adjust_idx, "预测GMV"]) + diff, 2)

    scoped["GMV约束目标"] = float(target)
    scoped["GMV约束后差额"] = round(float(target) - float(scoped["预测GMV"].sum()), 2)
    result.loc[mask, scoped.columns] = scoped
    return result


_SKU_SALES_CACHE = {}  # since_date(str) -> {"ts":, "df":}
_SKU_SALES_TTL = float(os.getenv("SKU_SALES_CACHE_TTL", "120"))


def invalidate_sku_sales_cache():
    _SKU_SALES_CACHE.clear()


def load_sku_sales_data(since_date=None):
    # since_date: 只取该日期之后的明细(供预测时增量补数用)。订单明细是百万级全表，
    # GROUP BY 全量聚合单次约 20s；预测只需补"缓存快照之后的少数新日期"，加 since_date
    # 后仅聚合近几天 → 较快。订单明细 日期 列无可用索引(且 DATE() 包裹无法走索引)，全表扫描仍有成本，
    # 故对带 since_date 的预测路径再加短 TTL 缓存(多步钻取复用)；训练(since_date=None)始终实时、不缓存。
    cache_key = None
    if since_date is not None:
        cache_key = str(pd.Timestamp(since_date).date())
        hit = _SKU_SALES_CACHE.get(cache_key)
        if hit is not None and (_monotonic() - hit["ts"]) < _SKU_SALES_TTL:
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
            商品条码 AS 商品代码,
            商品类别,
            商品名称,
            DATE(日期) AS 日期,
            SUM(数量) AS 当日销售量
        FROM 订单明细
        WHERE 日期 IS NOT NULL
          AND 商品条码 IS NOT NULL
          AND TRIM(商品条码) <> ''
          AND 商品名称 NOT LIKE '%%赠%%'
          """
        + since_clause
        + """
        GROUP BY 门店编码, 商品条码, 商品类别, 商品名称, DATE(日期)
        ORDER BY 门店编码, 商品类别, 商品条码, DATE(日期)
        """,
        _get_db_engine(),
        params=params,
    )
    df["门店编码"] = df["门店编码"].astype(str).apply(_normalize_store_no)
    allowed_store_codes = get_train_enabled_store_codes()
    if allowed_store_codes:
        df = df[df["门店编码"].isin(allowed_store_codes)].copy()
    df["日期"] = _parse_sku_dates(df["日期"])
    df = df[df["日期"].notna()].copy()
    df["门店编码"] = df["门店编码"].astype(str).apply(_normalize_store_no)
    df["商品代码"] = df["商品代码"].astype(str).apply(_normalize_p_no)
    allowed_product_codes = get_train_enabled_product_codes()
    if allowed_product_codes:
        df = df[df["商品代码"].isin(allowed_product_codes)].copy()
    df["商品类别"] = df["商品类别"].astype(str).str.strip()
    allowed_categories = get_train_enabled_categories()
    if allowed_categories:
        df = df[df["商品类别"].isin(allowed_categories)].copy()
    df["商品名称"] = df["商品名称"].astype(str).str.strip()
    df = _select_canonical_sku_names(df)
    from services.store_service import get_store_code_to_name_map
    code_to_name = get_store_code_to_name_map(train_only=True) or get_store_code_to_name_map()
    df["门店"] = df["门店编码"].map(code_to_name).fillna(df["门店编码"])
    df["当日销售量"] = pd.to_numeric(df["当日销售量"], errors="coerce").fillna(0.0)
    df["商品名称"] = df["商品名称标准"].fillna(df["商品名称"])
    df = (
        df.groupby(["门店", "门店编码", "商品代码", "商品类别", "商品名称", "日期"], as_index=False)["当日销售量"]
        .sum()
    )
    result = df[["门店", "门店编码", "商品代码", "商品类别", "商品名称", "日期", "当日销售量"]]
    if cache_key is not None:
        _SKU_SALES_CACHE[cache_key] = {"ts": _monotonic(), "df": result}
    return result


def supplement_sku_feature_history(df_hist, weather_df, holiday_df, target_date=None, live_sku_df=None):
    hist = df_hist.copy()
    if hist.empty:
        return hist
    hist["日期"] = _parse_sku_dates(hist["日期"])
    cache_max_date = hist["日期"].max()
    target_ts = pd.Timestamp(target_date).normalize() if target_date is not None else None
    # 增量补数：只查缓存快照日期之后的明细(下面本就只用 > cache_max_date 的行)，避免全表聚合 ~20s
    live_df = (
        load_sku_sales_data(since_date=cache_max_date)
        if live_sku_df is None
        else live_sku_df.copy()
    )
    if live_df is None or live_df.empty:
        return hist
    live_df["日期"] = _parse_sku_dates(live_df["日期"])
    live_new = live_df[live_df["日期"] > cache_max_date].copy()
    if target_ts is not None:
        live_new = live_new[live_new["日期"] < target_ts].copy()
    if live_new.empty:
        return hist
    hist_raw = hist[[c for c in _SKU_BASE_COLS if c in hist.columns]].copy()
    live_raw = live_new[[c for c in _SKU_BASE_COLS if c in live_new.columns]].copy()
    combined = pd.concat([hist_raw, live_raw], ignore_index=True, sort=False)
    combined = combined.sort_values(["门店编码", "商品代码", "日期"]).drop_duplicates(
        subset=["门店编码", "商品代码", "日期"], keep="last"
    )
    return create_sku_model_features(combined, weather_df, holiday_df)


def create_sku_model_features(df, weather_df, holiday_df):
    df = df.copy()
    w = weather_df.copy()
    if "门店编号" in w.columns and "门店编码" not in w.columns:
        w["门店编码"] = w["门店编号"].astype(str).apply(_normalize_store_no)
    w["日期"] = _parse_sku_dates(w["日期"])
    df = merge_store_weather(df, w, store_col="门店编码", date_col="日期")
    h = holiday_df.copy()
    h["日期"] = _parse_sku_dates(h["日期"])
    df = df.merge(h[["日期", "节假日因素"]], on="日期", how="left")
    df["节假日因素"] = df["节假日因素"].fillna("普通日").astype(str)
    df["周几"] = df["日期"].dt.weekday + 1
    df["月份"] = df["日期"].dt.month
    df["是否周末"] = df["周几"].isin([6, 7]).astype(int)
    df["是否节假日"] = (df["节假日因素"] != "普通日").astype(int)
    df["是否下雨"] = (df["降水量"].fillna(0) > 0).astype(int)
    df["节假日_下雨"] = df["是否节假日"] * df["是否下雨"]
    df["节假日_周末"] = df["是否节假日"] * df["是否周末"]
    df["节假日_下雨_周末_cat"] = df["节假日因素"] + "_" + df["是否下雨"].astype(str) + "_" + df["是否周末"].astype(str)
    df = df.sort_values(["门店编码", "商品代码", "日期"]).reset_index(drop=True)
    g = df.groupby(["门店编码", "商品代码"])["当日销售量"]
    df["sku_昨日销量"] = g.shift(1)
    df["sku_近3天销量"] = g.shift(1).transform(lambda s: s.rolling(3, min_periods=1).sum())
    df["sku_近7天销量"] = g.shift(1).transform(lambda s: s.rolling(7, min_periods=1).sum())
    df["sku_近14天销量"] = g.shift(1).transform(lambda s: s.rolling(14, min_periods=1).sum())
    df["sku_近7天均销"] = df["sku_近7天销量"] / 7.0
    df["sku_近14天均销"] = df["sku_近14天销量"] / 14.0
    df["sku_近7日波动"] = g.shift(1).transform(lambda s: s.rolling(7, min_periods=2).std())
    df["sku_相对波动率"] = df["sku_近7日波动"] / (df["sku_近7天均销"] + 1e-6)
    df["sku_昨日偏离7均"] = df["sku_昨日销量"] - df["sku_近7天均销"]
    df["sku_环比_昨日除7均"] = df["sku_昨日销量"] / (df["sku_近7天均销"] + 1e-6)
    df["sku_上周同周几"] = g.shift(7)
    df["sku_上上周同周几"] = g.shift(14)
    df["sku_近4周同周几均值"] = df[["sku_上周同周几", "sku_上上周同周几"]].mean(axis=1)
    df["sku_同周几趋势"] = df["sku_上周同周几"] - df["sku_上上周同周几"]
    df["sku_长期均销"] = g.transform(lambda s: s.shift(1).expanding(min_periods=5).mean()).fillna(0.0)
    df["sku_周几长期均销"] = df.groupby(["门店编码", "商品代码", "周几"])["当日销售量"].transform(lambda s: s.shift(1).expanding(min_periods=2).mean()).fillna(0.0)
    df["sku_周几偏好强度"] = df["sku_周几长期均销"] / (df["sku_长期均销"] + 1e-6)
    cat_daily = df.groupby(["门店编码", "商品类别", "日期"])["当日销售量"].sum().reset_index().rename(columns={"当日销售量": "cat_当日总销量"})
    df = df.merge(cat_daily, on=["门店编码", "商品类别", "日期"], how="left")
    g_cat = df.groupby(["门店编码", "商品类别"])["cat_当日总销量"]
    df["cat_昨日总销量"] = g_cat.shift(1)
    df["cat_近7天均销"] = g_cat.shift(1).transform(lambda s: s.rolling(7, min_periods=1).mean())
    df["cat_近14天均销"] = g_cat.shift(1).transform(lambda s: s.rolling(14, min_periods=1).mean())
    df["sku_昨日品类占比"] = df["sku_昨日销量"] / (df["cat_昨日总销量"] + 1e-6)
    return df


def prepare_sku_model_data(df, train_ratio=0.85):
    target = "当日销售量"
    df = df.copy()
    df["日期"] = _parse_sku_dates(df["日期"])
    split_idx = max(1, min(len(df) - 1, int(len(df) * float(train_ratio))))
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    exclude = {
        target,
        "日期",
        "门店",
        "商品名称",
        "降水量",
        "最大温度",
        "最小温度",
        "温差",
        "是否下雨",
        "节假日_下雨",
        "节假日_下雨_周末_cat",
        "cat_当日总销量",
    }
    feature_cols = [c for c in df.columns if c not in exclude]
    cat_candidates = ["门店编码", "商品代码", "商品类别", "节假日因素"]
    cat_cols = [c for c in cat_candidates if c in feature_cols]
    train_df = train_df[train_df["sku_昨日销量"].notna()].copy()
    test_df = test_df[test_df["sku_昨日销量"].notna()].copy()
    return train_df, test_df, feature_cols, cat_cols, target


def train_sku_model_v2(train_df, test_df, feature_cols, cat_cols, target, model_config=None):
    cfg = {**SKU_MODEL_CONFIG, **(model_config or {})}
    X_train = train_df[feature_cols].copy()
    y_train = train_df[target].astype(float)
    X_test = test_df[feature_cols].copy()
    y_test = test_df[target].astype(float)
    for c in cat_cols:
        X_train[c] = X_train[c].astype("object")
        X_test[c] = X_test[c].astype("object")
        X_train[c] = X_train[c].fillna("未知").astype(str)
        X_test[c] = X_test[c].fillna("未知").astype(str)
    model = CatBoostRegressor(
        loss_function=str(cfg["loss_function"]),
        eval_metric=str(cfg["eval_metric"]),
        iterations=int(cfg["iterations"]),
        learning_rate=float(cfg["learning_rate"]),
        depth=int(cfg["depth"]),
        l2_leaf_reg=float(cfg["l2_leaf_reg"]),
        random_seed=RANDOM_SEED,
        verbose=False,
    )
    model.fit(X_train, y_train, eval_set=(X_test, y_test), cat_features=cat_cols, plot=False)
    return model, X_test, y_test, model.get_evals_result()


def evaluate_sku_model_v2(model, X_test, y_test):
    pred = model.predict(X_test)
    abs_err = np.abs(np.asarray(y_test, dtype=float) - np.asarray(pred, dtype=float))
    actual_abs = np.abs(np.asarray(y_test, dtype=float))
    return {
        "mae": float(mean_absolute_error(y_test, pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
        "r2": float(r2_score(y_test, pred)),
        "mape": float(np.mean(abs_err / (actual_abs + 1e-6))),
        "wmape": float(abs_err.sum() / (actual_abs.sum() + 1e-6)),
    }


def save_sku_artifacts_v2(model, df, weather_df, holiday_df, metrics, feature_cols, cat_cols, train_ratio=0.85):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_model(SKU_MODEL_PATH)
    meta = {
        "trained_at": pd.Timestamp.now().isoformat(),
        "feature_cols": feature_cols,
        "cat_cols": cat_cols,
        "train_ratio": float(train_ratio),
        "test_ratio": float(1.0 - train_ratio),
        "test_days": 14,
        "metrics": metrics,
        "importance_top": get_feature_importance(model)[:15],
        "importance_full": get_feature_importance(model),
        "sku_count": int(df["商品代码"].nunique()) if "商品代码" in df.columns else None,
        "category_count": int(df["商品类别"].nunique()) if "商品类别" in df.columns else None,
    }
    SKU_META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.to_pickle({"df": df, "weather_df": weather_df, "holiday_df": holiday_df}, SKU_CACHE_PATH)
    return meta


def train_sku_and_cache_v2(future_days=14, train_ratio=0.85):
    weather_df = fetch_weather(future_days=future_days)
    holiday_df = load_holiday()
    sku_df = load_sku_sales_data()
    feat_df = create_sku_model_features(sku_df, weather_df, holiday_df)
    train_df, test_df, feature_cols, cat_cols, target = prepare_sku_model_data(feat_df, train_ratio=train_ratio)
    model, X_test, y_test, evals = train_sku_model_v2(train_df, test_df, feature_cols, cat_cols, target)
    eval_mask = pd.Series([True] * len(test_df), index=test_df.index)
    eval_product_codes = get_eval_enabled_product_codes()
    if eval_product_codes:
        eval_mask &= test_df["商品代码"].astype(str).apply(_normalize_p_no).isin(eval_product_codes)
    eval_categories = get_eval_enabled_categories()
    if eval_categories:
        eval_mask &= test_df["商品类别"].astype(str).isin(eval_categories)
    X_eval = X_test.loc[eval_mask].copy() if eval_mask.any() else X_test
    y_eval = y_test.loc[eval_mask].copy() if eval_mask.any() else y_test
    metrics = evaluate_sku_model_v2(model, X_eval, y_eval)
    meta = save_sku_artifacts_v2(model, feat_df, weather_df, holiday_df, metrics, feature_cols, cat_cols, train_ratio=train_ratio)
    return model, meta, feat_df, evals


def load_sku_model_v2():
    if not SKU_MODEL_PATH.exists() or not SKU_CACHE_PATH.exists():
        return None, None, None
    model = CatBoostRegressor()
    model.load_model(SKU_MODEL_PATH)
    meta = json.loads(SKU_META_PATH.read_text(encoding="utf-8")) if SKU_META_PATH.exists() else {}
    cache = pd.read_pickle(SKU_CACHE_PATH)
    return model, meta, cache


def build_sku_trend_map_v2(model, df_hist, result_df, feature_cols, cat_cols, target_date_str, days_back=60):
    target_date = pd.Timestamp(target_date_str).normalize()
    hist = df_hist.copy()
    hist["日期"] = _parse_sku_dates(hist["日期"])
    trend_map = {}
    for row in result_df.itertuples(index=False):
        store_code = str(getattr(row, "门店编码"))
        category = str(getattr(row, "商品类别"))
        sku_code = str(getattr(row, "商品代码"))
        sku_name = str(getattr(row, "商品名称"))
        sku_key = f"{store_code}::{category}::{sku_code}"
        sku_hist = hist[
            (hist["门店编码"].astype(str) == store_code)
            & (hist["商品类别"].astype(str) == category)
            & (hist["商品代码"].astype(str) == sku_code)
        ].sort_values("日期").copy()
        if sku_hist.empty:
            continue
        end_date = min(target_date - pd.Timedelta(days=1), sku_hist["日期"].max())
        sku_recent = sku_hist[sku_hist["日期"] <= end_date].tail(days_back).copy()
        if sku_recent.empty:
            continue
        hist_features = sku_recent.copy()
        for col in feature_cols:
            if col not in hist_features.columns:
                hist_features[col] = np.nan
        X_hist = hist_features[feature_cols].copy()
        for c in cat_cols:
            if c in X_hist.columns:
                X_hist[c] = X_hist[c].astype("object")
                X_hist[c] = X_hist[c].fillna("未知").astype(str)
        hist_pred = np.asarray(model.predict(X_hist), dtype=float)
        test_cutoff = pd.to_datetime(hist["日期"]).max().normalize() - pd.Timedelta(days=14)
        pred_mask = _parse_sku_dates(sku_recent["日期"]) > test_cutoff
        hist_pred = np.where(pred_mask.to_numpy(), hist_pred, np.nan)
        same_wd_dates = []
        same_wd_sales = []
        for d in _parse_sku_dates(sku_recent["日期"]):
            if d.weekday() != target_date.weekday():
                continue
            value = sku_recent.loc[sku_recent["日期"] == d, "当日销售量"]
            if value.empty:
                continue
            same_wd_dates.append(d.strftime("%Y-%m-%d"))
            same_wd_sales.append(float(value.iloc[-1]))
        avg7 = getattr(row, "近7天均销")
        last_week = getattr(row, "上周同周几")
        # 目标日真实销量：当预测的是历史某天且该天有真实数据时，回填用于"预测 vs 实际"对照
        # (对齐品类页：品类 cat_recent=tail(60) 天然含目标日实际；SKU 历史被截到 target-1，需显式补)
        target_actual_match = sku_hist.loc[sku_hist["日期"] == target_date, "当日销售量"]
        target_actual = float(target_actual_match.astype(float).iloc[-1]) if not target_actual_match.empty else None
        trend_map[sku_key] = {
            "sku_key": sku_key,
            "store_code": store_code,
            "category": category,
            "sku_code": sku_code,
            "sku_name": sku_name,
            "dates_recent": _parse_sku_dates(sku_recent["日期"]).dt.strftime("%Y-%m-%d").tolist(),
            "actual_recent": [float(v) for v in sku_recent["当日销售量"].astype(float).tolist()],
            "pred_recent": [float(v) if not np.isnan(v) else None for v in hist_pred.tolist()],
            "same_wd_dates": same_wd_dates,
            "same_wd_sales": same_wd_sales,
            "today_date": pd.Timestamp(sku_recent["日期"].iloc[-1]).strftime("%Y-%m-%d"),
            "today_sales": float(sku_recent["当日销售量"].astype(float).iloc[-1]),
            "target_date": target_date.strftime("%Y-%m-%d"),
            "target_pred": float(getattr(row, "预测销售量")),
            "target_actual": target_actual,
            "avg7": float(avg7) if pd.notna(avg7) else None,
            "last_week_same_day": float(last_week) if pd.notna(last_week) else None,
        }
    return trend_map


def predict_sku_next_day_v2(model, df_hist, feature_cols, cat_cols, weather_df, holiday_df, target_date_str):
    target_date = pd.Timestamp(target_date_str).normalize()
    df_hist = df_hist.copy()
    df_hist["日期"] = _parse_sku_dates(df_hist["日期"])
    skus = df_hist[["门店", "门店编码", "商品代码", "商品类别", "商品名称"]].drop_duplicates()
    pred_rows = skus.copy()
    pred_rows["日期"] = target_date.tz_localize(None)
    pred_rows["当日销售量"] = np.nan
    combined = pd.concat([df_hist[["门店", "门店编码", "商品代码", "商品类别", "商品名称", "日期", "当日销售量"]], pred_rows], ignore_index=True)
    combined = combined.sort_values(["门店编码", "商品代码", "日期"]).reset_index(drop=True)
    feat = create_sku_model_features(combined, weather_df, holiday_df)
    pred_feat = feat[feat["日期"] == target_date.tz_localize(None)].copy()
    X_pred = pred_feat[feature_cols].copy()
    for c in cat_cols:
        if c in X_pred.columns:
            X_pred[c] = X_pred[c].astype("object")
            X_pred[c] = X_pred[c].fillna("未知").astype(str)
    preds = np.maximum(model.predict(X_pred), 0)
    result = pred_feat[["门店编码", "商品代码", "商品类别", "商品名称"]].copy()
    result["预测销售量"] = np.round(preds).astype(int)
    stats = (
        df_hist.groupby(["门店编码", "商品代码"])["当日销售量"]
        .agg(近7天均销=lambda x: round(float(x.tail(7).mean()), 1), 上周同周几=lambda x: round(float(x.iloc[-7]), 1) if len(x) >= 7 else None)
        .reset_index()
    )
    result = result.merge(stats, on=["门店编码", "商品代码"], how="left").sort_values(["商品类别", "商品名称"]).reset_index(drop=True)
    result = _dedupe_sku_prediction_rows(result)
    allowed_product_codes = get_predict_enabled_product_codes()
    if allowed_product_codes:
        result = result[result["商品代码"].astype(str).apply(_normalize_p_no).isin(allowed_product_codes)].copy()
    allowed_categories = get_predict_enabled_categories()
    if allowed_categories:
        result = result[result["商品类别"].astype(str).isin(allowed_categories)].copy()
    result["sku_key"] = (
        result["门店编码"].astype(str)
        + "::"
        + result["商品类别"].astype(str)
        + "::"
        + result["商品代码"].astype(str)
    )
    return result


def predict_sku_multi_day_v2(model, df_hist, feature_cols, cat_cols, weather_df, holiday_df, start_date_str, horizon=7):
    start_date = pd.Timestamp(start_date_str).normalize()
    horizon = max(1, min(int(horizon), 7))
    hist = df_hist.copy()
    hist["日期"] = _parse_sku_dates(hist["日期"])
    store_name_map = (
        hist[["门店编码", "门店"]]
        .dropna(subset=["门店编码"])
        .drop_duplicates(subset=["门店编码"], keep="last")
        .set_index("门店编码")["门店"]
        .astype(str)
        .to_dict()
    )
    results = []
    for day_offset in range(horizon):
        target_ts = start_date + pd.Timedelta(days=day_offset)
        day_result = predict_sku_next_day_v2(
            model,
            hist,
            feature_cols,
            cat_cols,
            weather_df,
            holiday_df,
            target_ts.strftime("%Y-%m-%d"),
        ).copy()
        day_result["预测日期"] = target_ts.strftime("%Y-%m-%d")
        results.append(day_result)
        next_hist = day_result[["门店编码", "商品代码", "商品类别", "商品名称", "预测销售量"]].copy()
        next_hist["门店编码"] = next_hist["门店编码"].astype(str)
        next_hist["门店"] = next_hist["门店编码"].map(store_name_map).fillna(next_hist["门店编码"])
        next_hist["日期"] = target_ts
        next_hist["当日销售量"] = pd.to_numeric(next_hist["预测销售量"], errors="coerce").fillna(0.0)
        hist = pd.concat(
            [
                hist[["门店", "门店编码", "商品代码", "商品类别", "商品名称", "日期", "当日销售量"]],
                next_hist[["门店", "门店编码", "商品代码", "商品类别", "商品名称", "日期", "当日销售量"]],
            ],
            ignore_index=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# V3: DirRec multi-horizon SKU models (T+1 ... T+5)
# ─────────────────────────────────────────────────────────────────────────────

_SKU_HORIZON_PATHS = {
    "t1": (SKU_T1_MODEL_PATH, SKU_T1_META_PATH),
    "t2": (SKU_T2_MODEL_PATH, SKU_T2_META_PATH),
    "t3": (SKU_T3_MODEL_PATH, SKU_T3_META_PATH),
    "t4": (SKU_T4_MODEL_PATH, SKU_T4_META_PATH),
    "t5": (SKU_T5_MODEL_PATH, SKU_T5_META_PATH),
}


def _add_dirrec_horizon_features(df, weather_df, holiday_df):
    """Add target-day calendar/holiday features for T+2 through T+5.

    Each row's 日期 is the base day D (= T+1 target). Higher-horizon targets fall
    on D+1 through D+4. Adding their weekday / weekend / holiday features lets
    each horizon model see the actual day it is predicting for.
    """
    df = df.copy()
    h = holiday_df.copy()
    h["日期"] = _parse_sku_dates(h["日期"])
    holiday_map = (
        h[["日期", "节假日因素"]]
        .drop_duplicates("日期")
        .set_index("日期")["节假日因素"]
        .to_dict()
    )
    for offset, prefix in [(1, "t2"), (2, "t3"), (3, "t4"), (4, "t5")]:
        target_dates = df["日期"] + pd.Timedelta(days=offset)
        weekday = target_dates.dt.weekday + 1  # 1=Mon … 7=Sun
        holiday_factor = target_dates.map(holiday_map).fillna("普通日").astype(str)
        weekend_flag = weekday.isin([6, 7]).astype(int)
        holiday_flag = (holiday_factor != "普通日").astype(int)
        df[f"{prefix}_周几"] = weekday.values
        df[f"{prefix}_是否周末"] = weekend_flag.values
        df[f"{prefix}_是否节假日"] = holiday_flag.values
        df[f"{prefix}_节假日因素"] = holiday_factor.values
        df[f"{prefix}_节假日_周末"] = (holiday_flag * weekend_flag).values
    return df


def _sku_prep_cat_cols(X, cat_cols):
    for c in cat_cols:
        if c in X.columns:
            X[c] = X[c].fillna("未知").astype(str)
    return X


def _build_sku_eval_mask(df):
    mask = pd.Series([True] * len(df), index=df.index)
    eval_product_codes = get_eval_enabled_product_codes()
    if eval_product_codes:
        mask &= df["商品代码"].astype(str).apply(_normalize_p_no).isin(eval_product_codes)
    eval_categories = get_eval_enabled_categories()
    if eval_categories:
        mask &= df["商品类别"].astype(str).isin(eval_categories)
    return mask


def _filter_predict_enabled(result):
    allowed_product_codes = get_predict_enabled_product_codes()
    if allowed_product_codes:
        result = result[result["商品代码"].astype(str).apply(_normalize_p_no).isin(allowed_product_codes)].copy()
    allowed_categories = get_predict_enabled_categories()
    if allowed_categories:
        result = result[result["商品类别"].astype(str).isin(allowed_categories)].copy()
    return result


def _dirrec_horizon_cols(prefix):
    return [
        f"{prefix}_周几",
        f"{prefix}_是否周末",
        f"{prefix}_是否节假日",
        f"{prefix}_节假日因素",
        f"{prefix}_节假日_周末",
    ]


def _build_dirrec_horizon_dependencies(hz):
    idx = int(str(hz).replace("t", ""))
    pred_cols = [f"sku_t{i}_pred" for i in range(1, idx)]
    horizon_cols = []
    for i in range(2, idx + 1):
        horizon_cols.extend(_dirrec_horizon_cols(f"t{i}"))
    cat_cols = []
    for i in range(2, idx + 1):
        cat_cols.extend([f"t{i}_节假日因素"])
    target_col = "当日销售量" if idx == 1 else f"target_t{idx}"
    return pred_cols, horizon_cols, cat_cols, target_col


def save_sku_artifacts_v3(models, feat_df, weather_df, holiday_df, metrics_map, feature_cols_map, cat_cols_map, train_ratio=0.85):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    metas = {}
    for hz, model in models.items():
        model_path, meta_path = _SKU_HORIZON_PATHS[hz]
        model.save_model(str(model_path))
        meta = {
            "horizon": hz,
            "trained_at": pd.Timestamp.now().isoformat(),
            "feature_cols": feature_cols_map[hz],
            "cat_cols": cat_cols_map[hz],
            "train_ratio": float(train_ratio),
            "metrics": metrics_map[hz],
            "importance_top": get_feature_importance(model)[:15],
            "importance_full": get_feature_importance(model),
            "sku_count": int(feat_df["商品代码"].nunique()) if "商品代码" in feat_df.columns else None,
            "category_count": int(feat_df["商品类别"].nunique()) if "商品类别" in feat_df.columns else None,
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        metas[hz] = meta
    pd.to_pickle({"df": feat_df, "weather_df": weather_df, "holiday_df": holiday_df}, SKU_CACHE_PATH)
    return metas


def load_sku_model_v3():
    if not SKU_CACHE_PATH.exists():
        return None, None, None
    for hz, (model_path, _) in _SKU_HORIZON_PATHS.items():
        if not model_path.exists():
            return None, None, None
    models = {}
    metas = {}
    for hz, (model_path, meta_path) in _SKU_HORIZON_PATHS.items():
        m = CatBoostRegressor()
        m.load_model(str(model_path))
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        models[hz] = m
        metas[hz] = meta
    cache = pd.read_pickle(SKU_CACHE_PATH)
    cache["weather_df"] = fetch_weather()
    cache["holiday_df"] = load_holiday()
    return models, metas, cache


# OOF 折数。blocked K-fold 用来给高阶 horizon 生成"模型没见过该行"的 sku_t{j}_pred 特征，
# 消除 in-sample 偏乐观造成的 training-serving skew(T+2 起系统性低估)。
# 折数越多 OOF 越准但训练越慢(≈ 折数×4 倍 SKU 训练量)；设 1 则退化为旧的 in-sample 行为。
SKU_OOF_FOLDS = max(1, int(os.getenv("SKU_OOF_FOLDS", "4")))


def _oof_blocked_kfold(df, feature_cols, cat_cols, target_col, n_folds=4, model_config=None):
    """Blocked K-fold 的 out-of-fold 预测：每行由"未在其上训练"的模型预测。

    按【日期】排成 n_folds 个连续时间块；每块用其余块训练的模型预测，避免 in-sample 偏乐观。
    返回与 df 同索引、>=0 的 OOF 预测 Series。n_folds<2 或样本过少时退化为单模型 in-sample。"""
    n = len(df)
    if n == 0:
        return pd.Series(dtype=float)
    if int(n_folds) < 2 or n < int(n_folds) * 2:
        X = _sku_prep_cat_cols(df[feature_cols].copy(), cat_cols)
        m, _x, _y, _e = train_sku_model_v2(df, df, feature_cols, cat_cols, target_col, model_config=model_config)
        return pd.Series(np.maximum(m.predict(X), 0), index=df.index)
    d = df.sort_values("日期")
    fold_id = (np.arange(n) * int(n_folds)) // n  # 0..n_folds-1 连续时间块
    oof = pd.Series(np.nan, index=d.index, dtype=float)
    for k in range(int(n_folds)):
        tr = d[fold_id != k]
        va = d[fold_id == k]
        if tr.empty or va.empty:
            continue
        model, _x, _y, _e = train_sku_model_v2(tr, va, feature_cols, cat_cols, target_col, model_config=model_config)
        Xv = _sku_prep_cat_cols(va[feature_cols].copy(), cat_cols)
        oof.loc[va.index] = np.maximum(model.predict(Xv), 0)
    if oof.isna().any():  # 极少数空块兜底：全量 in-sample
        X = _sku_prep_cat_cols(d[feature_cols].copy(), cat_cols)
        m, _x, _y, _e = train_sku_model_v2(d, d, feature_cols, cat_cols, target_col, model_config=model_config)
        oof = oof.fillna(pd.Series(np.maximum(m.predict(X), 0), index=d.index))
    return oof.reindex(df.index)


def train_sku_and_cache_v3(future_days=5, train_ratio=0.85, start_date=None, cutoff_date=None, model_config=None):
    weather_df = fetch_weather(future_days=future_days)
    holiday_df = load_holiday()
    sku_df = load_sku_sales_data()
    if start_date is not None:
        sku_df = sku_df[pd.to_datetime(sku_df["日期"]) >= pd.Timestamp(start_date)].copy()
    if cutoff_date is not None:
        sku_df = sku_df[pd.to_datetime(sku_df["日期"]) <= pd.Timestamp(cutoff_date)].copy()
    feat_df = create_sku_model_features(sku_df, weather_df, holiday_df)

    # Derive base feature columns from prepare_sku_model_data (col exclusion logic lives there)
    _, _, feature_cols, cat_cols, _ = prepare_sku_model_data(feat_df, train_ratio)

    # ── T+1 model ────────────────────────────────────────────────────────────
    df_t1 = feat_df[feat_df["sku_昨日销量"].notna()].copy()
    split_t1 = max(1, min(len(df_t1) - 1, int(len(df_t1) * float(train_ratio))))
    train_t1, test_t1 = df_t1.iloc[:split_t1].copy(), df_t1.iloc[split_t1:].copy()
    model_t1, X_test_t1, y_test_t1, evals_t1 = train_sku_model_v2(train_t1, test_t1, feature_cols, cat_cols, "当日销售量", model_config=model_config)
    eval_mask_t1 = _build_sku_eval_mask(test_t1)
    metrics_t1 = evaluate_sku_model_v2(
        model_t1,
        X_test_t1.loc[eval_mask_t1] if eval_mask_t1.any() else X_test_t1,
        y_test_t1.loc[eval_mask_t1] if eval_mask_t1.any() else y_test_t1,
    )

    # ── Add T+1 OUT-OF-FOLD predictions as the augmented feature ─────────────
    # 关键：高阶模型(T+2..)训练时的 sku_t1_pred 必须是"模型没见过该行"的 OOF 预测，而非
    # in-sample(过拟合偏乐观)。否则训练输入偏高、上线输入是真实(偏低)预测 → training-serving
    # skew，使 T+2 起系统性低估。改用 blocked K-fold OOF 对齐训练/上线分布。
    feat_aug = feat_df.copy()
    df_t1_all = feat_aug[feat_aug["sku_昨日销量"].notna()]
    feat_aug["sku_t1_pred"] = (
        _oof_blocked_kfold(df_t1_all, feature_cols, cat_cols, "当日销售量",
                           n_folds=SKU_OOF_FOLDS, model_config=model_config)
        .reindex(feat_aug.index)
        .fillna(0.0)
    )

    # ── Add target-day calendar features for higher horizons ───────────────
    feat_aug = _add_dirrec_horizon_features(feat_aug, weather_df, holiday_df)

    # Pre-shift targets for T+2 through T+5
    grp_key = ["门店编码", "商品代码"]
    for i in range(2, 6):
        feat_aug[f"target_t{i}"] = feat_aug.groupby(grp_key)["当日销售量"].shift(-(i - 1))

    models = {"t1": model_t1}
    metrics_map = {"t1": metrics_t1}
    feature_cols_map = {"t1": feature_cols}
    cat_cols_map = {"t1": cat_cols}
    evals_map = {"t1": evals_t1}

    for i in range(2, 6):
        hz = f"t{i}"
        pred_cols, horizon_cols, extra_cat_cols, target_col = _build_dirrec_horizon_dependencies(hz)
        feature_cols_hz = feature_cols + pred_cols + horizon_cols
        cat_cols_hz = cat_cols + extra_cat_cols
        df_hz = feat_aug[feat_aug[target_col].notna() & feat_aug["sku_昨日销量"].notna()].copy()
        split_hz = max(1, min(len(df_hz) - 1, int(len(df_hz) * float(train_ratio))))
        train_hz, test_hz = df_hz.iloc[:split_hz].copy(), df_hz.iloc[split_hz:].copy()
        model_hz, X_test_hz, y_test_hz, evals_hz = train_sku_model_v2(
            train_hz,
            test_hz,
            feature_cols_hz,
            cat_cols_hz,
            target_col,
            model_config=model_config,
        )
        eval_mask_hz = _build_sku_eval_mask(test_hz)
        metrics_hz = evaluate_sku_model_v2(
            model_hz,
            X_test_hz.loc[eval_mask_hz] if eval_mask_hz.any() else X_test_hz,
            y_test_hz.loc[eval_mask_hz] if eval_mask_hz.any() else y_test_hz,
        )
        # 为下一阶 horizon 生成 OOF 的 sku_t{i}_pred 特征(同样消 skew)。
        # t5_pred 不被任何 horizon 当特征用，跳过以省算力。
        if i <= 4:
            feat_aug[f"sku_t{i}_pred"] = (
                _oof_blocked_kfold(df_hz, feature_cols_hz, cat_cols_hz, target_col,
                                   n_folds=SKU_OOF_FOLDS, model_config=model_config)
                .reindex(feat_aug.index)
                .fillna(0.0)
            )
        models[hz] = model_hz
        metrics_map[hz] = metrics_hz
        feature_cols_map[hz] = feature_cols_hz
        cat_cols_map[hz] = cat_cols_hz
        evals_map[hz] = evals_hz

    metas = save_sku_artifacts_v3(models, feat_df, weather_df, holiday_df, metrics_map, feature_cols_map, cat_cols_map, train_ratio)
    return models, metas, feat_df, evals_map


def predict_sku_multi_day_v3(models, metas, df_hist, weather_df, holiday_df, start_date_str, horizon=5):
    """DirRec prediction for T+1 through T+5.

    All horizon models share the same base feature row (the T+1 synthetic row
    built with real history). Higher horizons augment that row with lower-
    horizon predictions, matching the training-time construction.
    """
    available_horizon = max(int(str(k).replace("t", "")) for k in metas.keys() if str(k).startswith("t"))
    horizon = max(1, min(int(horizon), available_horizon))
    start_date = pd.Timestamp(start_date_str).normalize()
    feature_cols_t1 = metas["t1"]["feature_cols"]
    cat_cols = metas["t1"]["cat_cols"]

    # ── Build the shared base feature row for start_date ─────────────────────
    hist = df_hist.copy()
    hist["日期"] = _parse_sku_dates(hist["日期"])
    skus = hist[["门店", "门店编码", "商品代码", "商品类别", "商品名称"]].drop_duplicates()
    pred_rows = skus.copy()
    pred_rows["日期"] = start_date.tz_localize(None)
    pred_rows["当日销售量"] = np.nan
    combined = pd.concat(
        [hist[["门店", "门店编码", "商品代码", "商品类别", "商品名称", "日期", "当日销售量"]], pred_rows],
        ignore_index=True,
    )
    combined = combined.sort_values(["门店编码", "商品代码", "日期"]).reset_index(drop=True)
    feat = create_sku_model_features(combined, weather_df, holiday_df)
    pred_feat = feat[feat["日期"] == start_date.tz_localize(None)].copy()
    # Add higher-horizon target-day calendar features for multi-horizon prediction
    pred_feat = _add_dirrec_horizon_features(pred_feat, weather_df, holiday_df)

    base_info = pred_feat[["门店编码", "商品代码", "商品类别", "商品名称"]].copy()
    history_map = {}
    for keys, group in hist.groupby(["门店编码", "商品代码"], sort=False):
        normalized_rows = (
            group[["日期", "当日销售量"]]
            .copy()
            .dropna(subset=["日期"])
            .sort_values("日期")
        )
        history_map[(str(keys[0]), str(keys[1]))] = [
            {
                "date": pd.Timestamp(row["日期"]).normalize(),
                "qty": float(row["当日销售量"] or 0.0),
            }
            for _, row in normalized_rows.iterrows()
        ]

    def _attach_horizon_stats(result_df, predict_ts):
        frame = result_df.copy()
        avg7_values = []
        last_week_values = []
        for _, row in frame.iterrows():
            key = (str(row["门店编码"]), str(row["商品代码"]))
            series = sorted(history_map.get(key, []), key=lambda item: item["date"])
            recent_rows = [item["qty"] for item in series if item["date"] < predict_ts]
            last7 = recent_rows[-7:]
            avg7_values.append(round(float(sum(last7) / len(last7)), 1) if last7 else None)
            target_last_week = predict_ts - pd.Timedelta(days=7)
            last_week_item = next((item for item in reversed(series) if item["date"] == target_last_week), None)
            last_week_values.append(round(float(last_week_item["qty"]), 1) if last_week_item else None)
        frame["近7天均销"] = avg7_values
        frame["上周同周几"] = last_week_values
        return frame

    def _append_predictions_to_history(result_df, predict_ts):
        for _, row in result_df.iterrows():
            key = (str(row["门店编码"]), str(row["商品代码"]))
            history_map.setdefault(key, []).append(
                {
                    "date": predict_ts,
                    "qty": float(row["预测销售量"] or 0.0),
                }
            )

    results = []

    # ── T+1 ──────────────────────────────────────────────────────────────────
    X_t1 = _sku_prep_cat_cols(pred_feat[feature_cols_t1].copy(), cat_cols)
    t1_preds = np.maximum(models["t1"].predict(X_t1), 0)
    r1 = base_info.copy()
    r1["预测销售量"] = np.round(t1_preds).astype(int)
    r1["预测日期"] = start_date.strftime("%Y-%m-%d")
    r1 = _attach_horizon_stats(r1, start_date)
    r1 = _dedupe_sku_prediction_rows(r1)
    r1 = _filter_predict_enabled(r1)
    r1["sku_key"] = r1["门店编码"].astype(str) + "::" + r1["商品类别"].astype(str) + "::" + r1["商品代码"].astype(str)
    results.append(r1)
    _append_predictions_to_history(r1, start_date)

    pred_map = {"t1": t1_preds}
    for i in range(2, horizon + 1):
        hz = f"t{i}"
        feature_cols_hz = metas[hz]["feature_cols"]
        cat_cols_hz = metas[hz]["cat_cols"]
        X_hz = pred_feat.copy()
        for j in range(1, i):
            X_hz[f"sku_t{j}_pred"] = pred_map[f"t{j}"]
        X_hz = _sku_prep_cat_cols(X_hz, cat_cols_hz)[feature_cols_hz]
        preds_hz = np.maximum(models[hz].predict(X_hz), 0)
        pred_map[hz] = preds_hz
        result_hz = base_info.copy()
        result_hz["预测销售量"] = np.round(preds_hz).astype(int)
        predict_ts = start_date + pd.Timedelta(days=i - 1)
        result_hz["预测日期"] = predict_ts.strftime("%Y-%m-%d")
        result_hz = _attach_horizon_stats(result_hz, predict_ts)
        result_hz = _dedupe_sku_prediction_rows(result_hz)
        result_hz = _filter_predict_enabled(result_hz)
        result_hz["sku_key"] = result_hz["门店编码"].astype(str) + "::" + result_hz["商品类别"].astype(str) + "::" + result_hz["商品代码"].astype(str)
        results.append(result_hz)
        _append_predictions_to_history(result_hz, predict_ts)

    return pd.concat(results, ignore_index=True)
    if not results:
        return pd.DataFrame()
    return pd.concat(results, ignore_index=True)
