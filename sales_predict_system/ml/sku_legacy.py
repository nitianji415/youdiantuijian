import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .category import fetch_product_sales_range, fetch_store_sales_range, load_product_sales_data
from .common import (
    MODEL_DIR,
    RANDOM_SEED,
    SKU_CACHE_PATH,
    SKU_META_PATH,
    SKU_MODEL_CONFIG,
    SKU_MODEL_PATH,
    _get_db_engine,
    _normalize_p_no,
    _normalize_store_no,
    fetch_weather,
    get_weather_row_for_date,
    get_store_no_from_name,
    load_holiday,
    load_sales_data,
    merge_store_weather,
)
from .store import build_tomorrow_features, compute_sales_features, load_model_and_cache


def _normalize_product_sales(df):
    df = df.copy()
    if "日期" in df.columns:
        df["日期"] = pd.to_datetime(df["日期"].astype(str), format="%Y%m%d", errors="coerce")
    for col in ["门店编号", "产品编号"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    if "当日销售量" not in df.columns:
        for alt in ["销量", "当日销量", "销售量"]:
            if alt in df.columns:
                df["当日销售量"] = df[alt]
                break
    return df


def build_sku_dataset(sales_df, product_df, weather_df, holiday_df):
    store_df = compute_sales_features(sales_df, weather_df, holiday_df).copy()
    store_df["当日总销售额"] = store_df["补足后销售额"]
    product_df = _normalize_product_sales(product_df)
    if "门店编号" in product_df.columns and "门店编号" in store_df.columns:
        join_cols = ["日期", "门店编号"]
    elif "门店" in product_df.columns and "门店" in store_df.columns:
        join_cols = ["日期", "门店"]
    else:
        raise ValueError("无法匹配门店字段，请确认 product_sales_data 表结构")
    for col in join_cols:
        if col == "日期":
            store_df[col] = pd.to_datetime(store_df[col], errors="coerce")
            product_df[col] = pd.to_datetime(product_df[col], errors="coerce")
        else:
            store_df[col] = store_df[col].astype(str)
            product_df[col] = product_df[col].astype(str)
    df = store_df.merge(product_df, how="right", on=join_cols)
    if "门店编号_x" in df.columns:
        df = df.rename(columns={"门店编号_x": "门店编号"})
    if "门店_x" in df.columns:
        df = df.rename(columns={"门店_x": "门店"})
    drop_cols = ["补足后销售额", "补足增量", "D_NO", "当日销售额_y", "门店编号_y", "平均断货时间", "断货时刻"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")
    if "当日销售额_x" in df.columns:
        df = df.rename(columns={"当日销售额_x": "当日总销售额"})
    if "当日总销售额" not in df.columns and "当日销售额_y" in df.columns:
        df = df.rename(columns={"当日销售额_y": "当日总销售额"})
    return df.loc[:, ~df.columns.duplicated()].copy()


def create_sku_features(df):
    df = df.copy()
    required = ["日期", "门店编号", "产品编号", "当日销售量", "当日总销售额"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"缺少字段：{col}")
    df["日期"] = pd.to_datetime(df["日期"]).dt.tz_localize(None)
    if "节假日因素" not in df.columns:
        df["节假日因素"] = "普通日"
    df["节假日因素"] = df["节假日因素"].fillna("普通日").astype(str)
    for c in ["最大温度", "最小温度", "降水量"]:
        if c not in df.columns:
            df[c] = np.nan
    df["温差"] = df["最大温度"].astype(float) - df["最小温度"].astype(float)
    df["周几"] = df["日期"].dt.weekday + 1
    df["月份"] = df["日期"].dt.month
    df["季度"] = df["日期"].dt.quarter
    df["年"] = df["日期"].dt.year
    df["周序号"] = df["日期"].dt.isocalendar().week.astype(int)
    df["是否下雨"] = (df["降水量"].fillna(0) > 0).astype(int)
    df["是否周末"] = df["周几"].isin([6, 7]).astype(int)
    df["雨天_周末"] = df["降水量"].fillna(0) * df["是否周末"]
    df["是否节假日"] = (df["节假日因素"] != "普通日").astype(int)
    df["节假日_下雨"] = ((df["是否节假日"] == 1) & (df["是否下雨"] == 1)).astype(int)
    df["节假日_周末"] = ((df["是否节假日"] == 1) & (df["是否周末"] == 1)).astype(int)
    df["节假日_下雨_周末"] = ((df["是否节假日"] == 1) & (df["是否下雨"] == 1) & (df["是否周末"] == 1)).astype(int)
    df["节假日_下雨_周末_cat"] = df["节假日因素"].astype(str) + "_" + df["是否下雨"].astype(str) + "_" + df["是否周末"].astype(str)
    for c in ["门店编号", "门店", "产品编号", "产品名", "节假日因素", "节假日_下雨_周末_cat"]:
        if c in df.columns:
            df[c] = df[c].fillna("未知").astype(str)
    df = df.sort_values(["门店编号", "产品编号", "日期"]).reset_index(drop=True)
    g_store_amt = df.groupby("门店编号")["当日总销售额"]
    df["门店_昨日总额"] = g_store_amt.shift(1)
    df["门店_近3天总额"] = g_store_amt.shift(1).transform(lambda s: s.rolling(3, min_periods=1).sum())
    df["门店_近7天总额"] = g_store_amt.shift(1).transform(lambda s: s.rolling(7, min_periods=1).sum())
    df["门店_近14天总额"] = g_store_amt.shift(1).transform(lambda s: s.rolling(14, min_periods=1).sum())
    df["门店_近28天总额"] = g_store_amt.shift(1).transform(lambda s: s.rolling(28, min_periods=1).sum())
    df["门店_近7天均总额"] = df["门店_近7天总额"] / 7.0
    df["门店_近14天均总额"] = df["门店_近14天总额"] / 14.0
    df["门店_近28天均总额"] = df["门店_近28天总额"] / 28.0
    df["门店_总额环比_昨日除7均"] = df["门店_昨日总额"] / (df["门店_近7天均总额"] + 1e-6)
    df["门店_昨日偏离7均_总额"] = df["门店_昨日总额"] - df["门店_近7天均总额"]
    df["门店_近7日波动_总额"] = g_store_amt.shift(1).transform(lambda s: s.rolling(7, min_periods=2).std())
    df["门店_相对波动率_总额"] = df["门店_近7日波动_总额"] / (df["门店_近7天均总额"] + 1e-6)
    df["门店_长期均总额_截至昨天"] = df.groupby("门店编号")["当日总销售额"].transform(lambda s: s.shift(1).expanding(min_periods=10).mean()).fillna(0.0)
    df["门店_周几长期均总额"] = df.groupby(["门店编号", "周几"])["当日总销售额"].transform(lambda s: s.shift(1).expanding(min_periods=5).mean()).fillna(0.0)
    df["门店_周几偏好强度_总额"] = df["门店_周几长期均总额"] / (df["门店_长期均总额_截至昨天"] + 1e-6)
    df["门店_降温比_7_vs_28"] = df["门店_近7天均总额"] / (df["门店_近28天均总额"] + 1e-6)
    df["门店_是否降温"] = (df["门店_降温比_7_vs_28"] < 0.9).astype(int)
    g_sku = df.groupby(["门店编号", "产品编号"])["当日销售量"]
    df["sku_昨日销量"] = g_sku.shift(1)
    df["sku_近3天销量"] = g_sku.shift(1).transform(lambda s: s.rolling(3, min_periods=1).sum())
    df["sku_近7天销量"] = g_sku.shift(1).transform(lambda s: s.rolling(7, min_periods=1).sum())
    df["sku_近14天销量"] = g_sku.shift(1).transform(lambda s: s.rolling(14, min_periods=1).sum())
    df["sku_近28天销量"] = g_sku.shift(1).transform(lambda s: s.rolling(28, min_periods=1).sum())
    df["sku_近30天销量"] = g_sku.shift(1).transform(lambda s: s.rolling(30, min_periods=1).sum())
    df["sku_近60天销量"] = g_sku.shift(1).transform(lambda s: s.rolling(60, min_periods=1).sum())
    df["sku_近90天销量"] = g_sku.shift(1).transform(lambda s: s.rolling(90, min_periods=1).sum())
    df["sku_近7天均销"] = df["sku_近7天销量"] / 7.0
    df["sku_近14天均销"] = df["sku_近14天销量"] / 14.0
    df["sku_近28天均销"] = df["sku_近28天销量"] / 28.0
    df["sku_近30天均销"] = df["sku_近30天销量"] / 30.0
    df["sku_近60天均销"] = df["sku_近60天销量"] / 60.0
    df["sku_近90天均销"] = df["sku_近90天销量"] / 90.0
    df["sku_环比_昨日除7均"] = df["sku_昨日销量"] / (df["sku_近7天均销"] + 1e-6)
    df["sku_昨日偏离7均"] = df["sku_昨日销量"] - df["sku_近7天均销"]
    df["sku_近7日波动"] = g_sku.shift(1).transform(lambda s: s.rolling(7, min_periods=2).std())
    df["sku_相对波动率"] = df["sku_近7日波动"] / (df["sku_近7天均销"] + 1e-6)
    df["sku_趋势_7_vs_30"] = df["sku_近7天均销"] / (df["sku_近30天均销"] + 1e-6)
    df["sku_趋势_7_vs_90"] = df["sku_近7天均销"] / (df["sku_近90天均销"] + 1e-6)
    df["sku_趋势_30_vs_90"] = df["sku_近30天均销"] / (df["sku_近90天均销"] + 1e-6)
    df["sku_斜率_14天"] = df.groupby(["门店编号", "产品编号"])["sku_近14天均销"].transform(lambda s: s - s.shift(7))
    df["sku_ema_7"] = df.groupby(["门店编号", "产品编号"])["当日销售量"].transform(lambda s: s.shift(1).ewm(span=7, adjust=False, min_periods=3).mean())
    df["sku_ema_28"] = df.groupby(["门店编号", "产品编号"])["当日销售量"].transform(lambda s: s.shift(1).ewm(span=28, adjust=False, min_periods=10).mean())
    df["sku_趋势_ema7_vs_ema28"] = df["sku_ema_7"] / (df["sku_ema_28"] + 1e-6)
    df["sku_上周同周几销量"] = g_sku.shift(7)
    df["sku_上上周同周几销量"] = g_sku.shift(14)
    df["sku_上上上周同周几销量"] = g_sku.shift(21)
    df["sku_近4周同周几均值"] = df[["sku_上周同周几销量", "sku_上上周同周几销量", "sku_上上上周同周几销量"]].mean(axis=1)
    df["sku_同周几趋势_上周减上上周"] = df["sku_上周同周几销量"] - df["sku_上上周同周几销量"]
    df["sku_长期均值_截至昨天"] = df.groupby(["门店编号", "产品编号"])["当日销售量"].transform(lambda s: s.shift(1).expanding(min_periods=10).mean()).fillna(0.0)
    df["sku_周几长期均值"] = df.groupby(["门店编号", "产品编号", "周几"])["当日销售量"].transform(lambda s: s.shift(1).expanding(min_periods=5).mean()).fillna(0.0)
    df["sku_周几偏好强度"] = df["sku_周几长期均值"] / (df["sku_长期均值_截至昨天"] + 1e-6)
    df["sku_雨天均值_截至昨天"] = df.groupby(["门店编号", "产品编号", "是否下雨"])["当日销售量"].transform(lambda s: s.shift(1).expanding(min_periods=5).mean()).fillna(0.0)
    df["sku_雨天敏感度"] = df["sku_雨天均值_截至昨天"] / (df["sku_长期均值_截至昨天"] + 1e-6)
    df["sku_降温比"] = df["sku_近7天均销"] / (df["sku_长期均值_截至昨天"] + 1e-6)
    df["sku_是否降温"] = (df["sku_降温比"] < 0.75).astype(int)
    df["sku_强度_相对门店总额"] = df["sku_近7天均销"] / (df["门店_近7天均总额"] + 1e-6)
    df["sku_强度_相对门店长期"] = df["sku_长期均值_截至昨天"] / (df["门店_长期均总额_截至昨天"] + 1e-6)
    grp_h = df.groupby(["门店编号", "产品编号", "节假日因素"])["当日销售量"]
    df["sku_节假日因素均值"] = grp_h.transform(lambda s: s.shift(1).expanding(min_periods=3).mean()).fillna(0.0)
    df["sku_节假日偏好强度"] = df["sku_节假日因素均值"] / (df["sku_长期均值_截至昨天"] + 1e-6)
    df["sku_前4个同周几均值_语义"] = df.groupby(["门店编号", "产品编号", "周几"])["当日销售量"].transform(lambda s: s.shift(1).rolling(4, min_periods=1).mean())
    df["sku_昨日_前4同周几均值"] = df.groupby(["门店编号", "产品编号"])["sku_前4个同周几均值_语义"].shift(1)
    df["sku_昨日偏离同周几常态"] = df["sku_昨日销量"] - df["sku_昨日_前4同周几均值"]
    df["sku_同周几历史波动"] = df.groupby(["门店编号", "产品编号", "周几"])["当日销售量"].transform(lambda s: s.shift(1).rolling(4, min_periods=2).std())
    df["sku_昨日是否异常"] = ((df["sku_昨日偏离同周几常态"].abs() > 1.5 * df["sku_同周几历史波动"]).astype(float)).fillna(0).astype(int)
    df["sku_是否稀有组合"] = ((df["是否节假日"] == 1) & (df["是否下雨"] == 1)).astype(int)
    df["sku_是否极端稀有组合"] = ((df["是否节假日"] == 1) & (df["是否下雨"] == 1) & (df["是否周末"] == 1)).astype(int)
    return df.drop(columns=["sku_雨天同周几偏离_raw"], errors="ignore")


def prepare_sku_model_data(df, test_days=100):
    target = "当日销售量"
    df = df.copy()
    df["日期"] = pd.to_datetime(df["日期"]).dt.tz_localize(None)
    cutoff = df["日期"].max() - pd.Timedelta(days=test_days)
    train_df = df[df["日期"] <= cutoff].copy()
    test_df = df[df["日期"] > cutoff].copy()
    feature_cols = [c for c in df.columns if c not in {target, "日期"} and not df[c].isna().all()]
    cat_candidates = ["门店编号", "门店", "产品编号", "产品名", "节假日因素", "节假日_下雨_周末_cat"]
    cat_cols = [c for c in cat_candidates if c in feature_cols]
    obj_cols = [c for c in feature_cols if df[c].dtype == object and c not in cat_cols]
    cat_cols = list(dict.fromkeys(cat_cols + obj_cols))
    if "sku_昨日销量" in train_df.columns:
        train_df = train_df[train_df["sku_昨日销量"].notna()].copy()
    if "sku_昨日销量" in test_df.columns:
        test_df = test_df[test_df["sku_昨日销量"].notna()].copy()
    return train_df, test_df, feature_cols, cat_cols, target


def train_sku_model(train_df, test_df, feature_cols, cat_cols, target):
    X_train = train_df[feature_cols]
    y_train = train_df[target].astype(float)
    X_test = test_df[feature_cols]
    y_test = test_df[target].astype(float)
    for c in cat_cols:
        X_train.loc[:, c] = X_train[c].fillna("未知").astype(str)
        X_test.loc[:, c] = X_test[c].fillna("未知").astype(str)
    model = CatBoostRegressor(
        loss_function=SKU_MODEL_CONFIG["loss_function"],
        eval_metric=SKU_MODEL_CONFIG["eval_metric"],
        iterations=SKU_MODEL_CONFIG["iterations"],
        learning_rate=SKU_MODEL_CONFIG["learning_rate"],
        depth=SKU_MODEL_CONFIG["depth"],
        l2_leaf_reg=SKU_MODEL_CONFIG["l2_leaf_reg"],
        random_seed=RANDOM_SEED,
        verbose=False,
    )
    model.fit(X_train, y_train, eval_set=(X_test, y_test), cat_features=cat_cols, plot=False)
    return model, X_test, y_test, model.get_evals_result()


def evaluate_sku_model(model, X_test, y_test):
    pred = model.predict(X_test)
    return {
        "mae": float(mean_absolute_error(y_test, pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
        "r2": float(r2_score(y_test, pred)),
    }


def save_sku_artifacts(model, df, weather_df, holiday_df, metrics, feature_cols, cat_cols):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_model(SKU_MODEL_PATH)
    meta = {"trained_at": pd.Timestamp.now().isoformat(), "feature_cols": feature_cols, "cat_cols": cat_cols, "metrics": metrics}
    SKU_META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.to_pickle({"df": df, "weather_df": weather_df, "holiday_df": holiday_df}, SKU_CACHE_PATH)
    return meta


def train_sku_and_cache(future_days=14):
    weather_df = fetch_weather(future_days=future_days)
    holiday_df = load_holiday()
    sales_df = load_sales_data()
    product_df = load_product_sales_data()
    sku_base = build_sku_dataset(sales_df, product_df, weather_df, holiday_df)
    sku_df = create_sku_features(sku_base)
    train_df, test_df, feature_cols, cat_cols, target = prepare_sku_model_data(sku_df)
    model, X_test, y_test, evals = train_sku_model(train_df, test_df, feature_cols, cat_cols, target)
    metrics = evaluate_sku_model(model, X_test, y_test)
    meta = save_sku_artifacts(model, sku_df, weather_df, holiday_df, metrics, feature_cols, cat_cols)
    return model, meta, sku_df, evals


def load_sku_model_and_cache():
    if not SKU_MODEL_PATH.exists() or not SKU_CACHE_PATH.exists():
        return None, None, None
    model = CatBoostRegressor()
    model.load_model(SKU_MODEL_PATH)
    meta = json.loads(SKU_META_PATH.read_text(encoding="utf-8")) if SKU_META_PATH.exists() else {}
    cache = pd.read_pickle(SKU_CACHE_PATH)
    cache["weather_df"] = fetch_weather()
    cache["holiday_df"] = load_holiday()
    return model, meta, cache


def prepare_sku_tomorrow_features(df_hist, store_id, predicted_store_sales, tomorrow_date=None, weather_df=None, holiday_df=None, feature_cols=None):
    def safe_int_convert(x):
        try:
            return int(float(x))
        except Exception:
            return str(x)

    target_store_id = safe_int_convert(store_id)
    df_hist = df_hist.copy()
    df_hist["门店编号_匹配"] = df_hist["门店编号"].apply(safe_int_convert)
    store_hist = df_hist[df_hist["门店编号_匹配"] == target_store_id].copy()
    if store_hist.empty:
        raise ValueError(f"未找到门店 {target_store_id} 的历史数据")
    tomorrow_dt = pd.to_datetime(tomorrow_date or (date.today() + timedelta(days=1)))
    rows = []
    for prod_id in store_hist["产品编号"].unique():
        prod_hist = store_hist[store_hist["产品编号"] == prod_id].sort_values("日期")
        if prod_hist.empty:
            continue
        latest = prod_hist.iloc[-1].copy()
        row = {"日期": tomorrow_dt, "门店编号": latest["门店编号"], "门店": latest.get("门店", str(store_id)), "产品编号": prod_id, "产品名": latest.get("产品名", str(prod_id)), "当日总销售额": predicted_store_sales}
        if weather_df is not None:
            weather_row = get_weather_row_for_date(weather_df, tomorrow_dt, store_id=target_store_id)
            row["最大温度"] = weather_row["最大温度"]
            row["最小温度"] = weather_row["最小温度"]
            row["降水量"] = weather_row["降水量"]
            row["温差"] = row["最大温度"] - row["最小温度"]
        else:
            row["最大温度"] = latest.get("最大温度", np.nan)
            row["最小温度"] = latest.get("最小温度", np.nan)
            row["降水量"] = latest.get("降水量", 0)
            row["温差"] = latest.get("温差", np.nan)
        if holiday_df is not None:
            holiday_tomorrow = holiday_df[holiday_df["日期"] == tomorrow_dt]
            row["节假日因素"] = holiday_tomorrow.iloc[0]["节假日因素"] if not holiday_tomorrow.empty else "普通日"
        else:
            row["节假日因素"] = latest.get("节假日因素", "普通日")
        row["周几"] = tomorrow_dt.weekday() + 1
        row["月份"] = tomorrow_dt.month
        row["季度"] = tomorrow_dt.quarter
        row["年"] = tomorrow_dt.year
        row["周序号"] = int(tomorrow_dt.isocalendar().week)
        row["是否下雨"] = 1 if row["降水量"] > 0 else 0
        row["是否周末"] = 1 if row["周几"] in [6, 7] else 0
        row["雨天_周末"] = row["降水量"] * row["是否周末"]
        row["是否节假日"] = 0 if row["节假日因素"] == "普通日" else 1
        row["节假日_下雨"] = row["是否节假日"] * row["是否下雨"]
        row["节假日_周末"] = row["是否节假日"] * row["是否周末"]
        row["节假日_下雨_周末"] = row["节假日_下雨"] * row["是否周末"]
        row["节假日_下雨_周末_cat"] = f"{row['节假日因素']}_{row['是否下雨']}_{row['是否周末']}"
        store_sales_hist = store_hist["当日总销售额"]
        row["门店_昨日总额"] = store_sales_hist.iloc[-1] if len(store_sales_hist) > 0 else 0
        row["门店_近3天总额"] = store_sales_hist.tail(3).sum()
        row["门店_近7天总额"] = store_sales_hist.tail(7).sum()
        row["门店_近14天总额"] = store_sales_hist.tail(14).sum()
        row["门店_近28天总额"] = store_sales_hist.tail(28).sum()
        row["门店_近7天均总额"] = row["门店_近7天总额"] / 7.0
        row["门店_近14天均总额"] = row["门店_近14天总额"] / 14.0
        row["门店_近28天均总额"] = row["门店_近28天总额"] / 28.0
        row["门店_总额环比_昨日除7均"] = row["门店_昨日总额"] / (row["门店_近7天均总额"] + 1e-6)
        row["门店_昨日偏离7均_总额"] = row["门店_昨日总额"] - row["门店_近7天均总额"]
        row["门店_近7日波动_总额"] = store_sales_hist.tail(7).std()
        row["门店_相对波动率_总额"] = row["门店_近7日波动_总额"] / (row["门店_近7天均总额"] + 1e-6)
        row["门店_长期均总额_截至昨天"] = store_sales_hist.mean()
        store_dow_hist = store_hist[store_hist["周几"] == row["周几"]]["当日总销售额"]
        row["门店_周几长期均总额"] = store_dow_hist.mean() if len(store_dow_hist) > 0 else 0
        row["门店_周几偏好强度_总额"] = row["门店_周几长期均总额"] / (row["门店_长期均总额_截至昨天"] + 1e-6)
        row["门店_降温比_7_vs_28"] = row["门店_近7天均总额"] / (row["门店_近28天均总额"] + 1e-6)
        row["门店_是否降温"] = 1 if row["门店_降温比_7_vs_28"] < 0.9 else 0
        sales_hist = prod_hist["当日销售量"]
        row["sku_昨日销量"] = sales_hist.iloc[-1] if len(sales_hist) > 0 else 0
        row["sku_近3天销量"] = sales_hist.tail(3).sum()
        row["sku_近7天销量"] = sales_hist.tail(7).sum()
        row["sku_近14天销量"] = sales_hist.tail(14).sum()
        row["sku_近28天销量"] = sales_hist.tail(28).sum()
        row["sku_近30天销量"] = sales_hist.tail(30).sum()
        row["sku_近60天销量"] = sales_hist.tail(60).sum()
        row["sku_近90天销量"] = sales_hist.tail(90).sum()
        row["sku_近7天均销"] = row["sku_近7天销量"] / 7.0
        row["sku_近14天均销"] = row["sku_近14天销量"] / 14.0
        row["sku_近28天均销"] = row["sku_近28天销量"] / 28.0
        row["sku_近30天均销"] = row["sku_近30天销量"] / 30.0
        row["sku_近60天均销"] = row["sku_近60天销量"] / 60.0
        row["sku_近90天均销"] = row["sku_近90天销量"] / 90.0
        row["sku_环比_昨日除7均"] = row["sku_昨日销量"] / (row["sku_近7天均销"] + 1e-6)
        row["sku_昨日偏离7均"] = row["sku_昨日销量"] - row["sku_近7天均销"]
        row["sku_近7日波动"] = sales_hist.tail(7).std()
        row["sku_相对波动率"] = row["sku_近7日波动"] / (row["sku_近7天均销"] + 1e-6)
        row["sku_趋势_7_vs_30"] = row["sku_近7天均销"] / (row["sku_近30天均销"] + 1e-6)
        row["sku_趋势_7_vs_90"] = row["sku_近7天均销"] / (row["sku_近90天均销"] + 1e-6)
        row["sku_趋势_30_vs_90"] = row["sku_近30天均销"] / (row["sku_近90天均销"] + 1e-6)
        row["sku_斜率_14天"] = sales_hist.tail(14).mean() - sales_hist.iloc[-21:-7].mean() if len(sales_hist) >= 21 else 0
        row["sku_ema_7"] = sales_hist.ewm(span=7, adjust=False, min_periods=3).mean().iloc[-1]
        row["sku_ema_28"] = sales_hist.ewm(span=28, adjust=False, min_periods=10).mean().iloc[-1]
        row["sku_趋势_ema7_vs_ema28"] = row["sku_ema_7"] / (row["sku_ema_28"] + 1e-6)
        row["sku_上周同周几销量"] = sales_hist.iloc[-7] if len(sales_hist) >= 7 else 0
        row["sku_上上周同周几销量"] = sales_hist.iloc[-14] if len(sales_hist) >= 14 else 0
        row["sku_上上上周同周几销量"] = sales_hist.iloc[-21] if len(sales_hist) >= 21 else 0
        row["sku_近4周同周几均值"] = np.mean([row["sku_上周同周几销量"], row["sku_上上周同周几销量"], row["sku_上上上周同周几销量"]])
        row["sku_同周几趋势_上周减上上周"] = row["sku_上周同周几销量"] - row["sku_上上周同周几销量"]
        row["sku_长期均值_截至昨天"] = sales_hist.mean()
        dow_sales = prod_hist[prod_hist["周几"] == row["周几"]]["当日销售量"]
        row["sku_周几长期均值"] = dow_sales.mean() if len(dow_sales) > 0 else 0
        row["sku_周几偏好强度"] = row["sku_周几长期均值"] / (row["sku_长期均值_截至昨天"] + 1e-6)
        rain_sales = prod_hist[prod_hist["是否下雨"] == row["是否下雨"]]["当日销售量"]
        row["sku_雨天均值_截至昨天"] = rain_sales.mean() if len(rain_sales) > 0 else 0
        row["sku_雨天敏感度"] = row["sku_雨天均值_截至昨天"] / (row["sku_长期均值_截至昨天"] + 1e-6)
        row["sku_降温比"] = row["sku_近7天均销"] / (row["sku_长期均值_截至昨天"] + 1e-6)
        row["sku_是否降温"] = 1 if row["sku_降温比"] < 0.75 else 0
        row["sku_强度_相对门店总额"] = row["sku_近7天均销"] / (row["门店_近7天均总额"] + 1e-6)
        row["sku_强度_相对门店长期"] = row["sku_长期均值_截至昨天"] / (row["门店_长期均总额_截至昨天"] + 1e-6)
        holiday_sales = prod_hist[prod_hist["节假日因素"] == row["节假日因素"]]["当日销售量"]
        row["sku_节假日因素均值"] = holiday_sales.mean() if len(holiday_sales) > 0 else 0
        row["sku_节假日偏好强度"] = row["sku_节假日因素均值"] / (row["sku_长期均值_截至昨天"] + 1e-6)
        dow_hist_sales = prod_hist[prod_hist["周几"] == row["周几"]]["当日销售量"]
        row["sku_昨日_前4同周几均值"] = dow_hist_sales.tail(4).mean() if len(dow_hist_sales) >= 4 else 0
        row["sku_昨日偏离同周几常态"] = row["sku_昨日销量"] - row["sku_昨日_前4同周几均值"]
        row["sku_同周几历史波动"] = dow_hist_sales.tail(4).std() if len(dow_hist_sales) >= 4 else 0
        row["sku_昨日是否异常"] = 1 if abs(row["sku_昨日偏离同周几常态"]) > 1.5 * row["sku_同周几历史波动"] else 0
        row["sku_是否稀有组合"] = row["是否节假日"] * row["是否下雨"]
        row["sku_是否极端稀有组合"] = row["是否节假日"] * row["是否下雨"] * row["是否周末"]
        rows.append(row)
    tomorrow_df = pd.DataFrame(rows)
    if feature_cols:
        for col in feature_cols:
            if col not in tomorrow_df.columns:
                tomorrow_df[col] = 0
        tomorrow_df = tomorrow_df[feature_cols]
    return tomorrow_df


def predict_sku_tomorrow(model, df_hist, feature_cols, store_id, predicted_store_sales, weather_df, holiday_df):
    tomorrow_features = prepare_sku_tomorrow_features(df_hist, store_id, predicted_store_sales, weather_df=weather_df, holiday_df=holiday_df, feature_cols=feature_cols)
    result = tomorrow_features[["门店编号", "门店", "产品编号", "产品名"]].copy()
    result["预测销量"] = np.asarray(model.predict(tomorrow_features), dtype=float)
    result["预测销量"] = result["预测销量"].clip(lower=0).round(2)
    result = result.sort_values("预测销量", ascending=False).reset_index(drop=True)
    result["销量排名"] = range(1, len(result) + 1)
    return result


def make_sku_trend_payload(df_hist, weather_df, model, feature_cols, store_id, product_id, days_back=30, tomorrow_pred=None, actual_override=None, pred_override=None, product_name_override=None):
    def safe_int_convert(x):
        try:
            return int(float(x))
        except Exception:
            return str(x)
    target_store_id = safe_int_convert(store_id)
    target_product_id = _normalize_p_no(product_id)
    df_temp = df_hist.copy()
    df_temp["门店编号_匹配"] = df_temp["门店编号"].apply(safe_int_convert)
    df_temp["产品编号_匹配"] = df_temp["产品编号"].apply(_normalize_p_no)
    subset = df_temp[(df_temp["门店编号_匹配"] == target_store_id) & (df_temp["产品编号_匹配"] == target_product_id)].copy()
    if subset.empty:
        raise ValueError("未找到对应单品历史数据")
    subset = subset.sort_values("日期").copy()
    end_date = pd.Timestamp(date.today()) - pd.Timedelta(days=1)
    start_date = end_date - pd.Timedelta(days=days_back - 1)
    full_dates = pd.date_range(start=start_date, end=end_date, freq="D").normalize()
    subset["日期"] = pd.to_datetime(subset["日期"]).dt.tz_localize(None).dt.normalize()
    subset = subset[subset["日期"] <= end_date].tail(days_back)
    actual_map = {pd.Timestamp(k).normalize(): float(v) for k, v in actual_override.items()} if actual_override is not None else subset.groupby("日期")["当日销售量"].sum().astype(float).to_dict()
    if pred_override is not None:
        pred_map = {pd.Timestamp(k).normalize(): float(v) for k, v in pred_override.items()}
    else:
        pred_map = dict(zip(subset["日期"].tolist(), model.predict(subset[feature_cols])))
    dates_recent = full_dates
    y_recent = [float(actual_map.get(d)) if d in actual_map else None for d in full_dates]
    y_pred_recent = [float(pred_map.get(d)) if d in pred_map else None for d in full_dates]
    today_ts = pd.Timestamp(date.today()).normalize()
    tomorrow_ts = today_ts + pd.Timedelta(days=1)
    tomorrow_wd = tomorrow_ts.weekday()
    same_wd_mask = [(d.weekday() == tomorrow_wd and d < tomorrow_ts) for d in dates_recent]
    same_wd_dates = [d for d, ok in zip(dates_recent, same_wd_mask) if ok]
    same_wd_sales = [v for v, ok in zip(y_recent, same_wd_mask) if ok]
    w = weather_df.copy()
    if "门店编号" in w.columns:
        w = w[w["门店编号"].astype(str).apply(_normalize_store_no) == _normalize_store_no(store_id)].copy()
    w["日期"] = pd.to_datetime(w["日期"]).dt.tz_localize(None).dt.normalize()
    w = w[["日期", "降水量"]].drop_duplicates("日期")
    precip_recent = pd.DataFrame({"日期": dates_recent}).merge(w, on="日期", how="left")["降水量"].fillna(0.0).astype(float).values
    all_dates = list(dates_recent)
    all_precip = list(precip_recent)
    if today_ts not in all_dates:
        all_dates.append(today_ts)
        all_precip.append(float(w.loc[w["日期"] == today_ts, "降水量"].values[0]) if (w["日期"] == today_ts).any() else 0.0)
    if tomorrow_pred is not None and tomorrow_ts not in all_dates:
        all_dates.append(tomorrow_ts)
        all_precip.append(float(w.loc[w["日期"] == tomorrow_ts, "降水量"].values[0]) if (w["日期"] == tomorrow_ts).any() else 0.0)
    return {
        "dates_recent": [d.strftime("%Y-%m-%d") for d in dates_recent],
        "y_recent": [float(v) if v is not None else None for v in y_recent],
        "y_pred_recent": [float(v) if v is not None else None for v in y_pred_recent],
        "same_wd_dates": [d.strftime("%Y-%m-%d") for d in same_wd_dates],
        "same_wd_sales": [float(v) for v in same_wd_sales],
        "today_date": today_ts.strftime("%Y-%m-%d"),
        "tomorrow_date": tomorrow_ts.strftime("%Y-%m-%d"),
        "tomorrow_pred": float(tomorrow_pred) if tomorrow_pred is not None else None,
        "precip_dates": [d.strftime("%Y-%m-%d") for d in all_dates],
        "precip_values": [float(v) for v in all_precip],
        "store_id": str(store_id),
        "product_id": str(product_id),
        "product_name": str(product_name_override) if product_name_override else (str(subset["产品名"].iloc[-1]) if "产品名" in subset.columns else str(product_id)),
    }


def build_sku_backtest_maps(model, store_id, product_id, start_date, end_date, weather_df, holiday_df, feature_cols, cat_cols):
    lookback_start = pd.Timestamp(start_date) - pd.Timedelta(days=120)
    product_df = _normalize_product_sales(fetch_product_sales_range(store_id, product_id, lookback_start, end_date))
    if product_df.empty:
        return {}, {}, None
    store_df = fetch_store_sales_range(store_id, lookback_start, end_date)
    if store_df.empty:
        return {}, {}, None
    product_df["日期"] = pd.to_datetime(product_df["日期"]).dt.tz_localize(None)
    store_df["日期"] = pd.to_datetime(store_df["日期"]).dt.tz_localize(None)
    store_df["门店编号"] = store_df["门店编号"].astype(str).str.strip()
    product_df["门店编号"] = product_df.get("门店编号", str(store_id)).astype(str)
    merged = pd.merge(store_df, product_df, on=["日期", "门店编号"], how="right", suffixes=("", "_p"))
    if "门店" not in merged.columns and "门店_p" in merged.columns:
        merged = merged.rename(columns={"门店_p": "门店"})
    if "门店" not in merged.columns:
        merged["门店"] = str(store_id)
    w = weather_df.copy()
    merged = merge_store_weather(merged, w, store_col="门店编号", date_col="日期")
    h = holiday_df.copy()
    h["日期"] = pd.to_datetime(h["日期"]).dt.tz_localize(None)
    merged = merged.merge(h[["日期", "节假日因素"]], on="日期", how="left")
    merged["节假日因素"] = merged["节假日因素"].fillna("普通日").astype(str)
    merged["当日销售量"] = pd.to_numeric(merged["当日销售量"], errors="coerce")
    merged["当日总销售额"] = pd.to_numeric(merged["当日总销售额"], errors="coerce")
    merged = merged.dropna(subset=["当日销售量"])
    merged = create_sku_features(merged)
    target_df = merged[(merged["日期"] >= pd.Timestamp(start_date)) & (merged["日期"] <= pd.Timestamp(end_date))].copy()
    if target_df.empty:
        return {}, {}, None
    for col in feature_cols:
        if col not in target_df.columns:
            target_df[col] = 0
    X = target_df[feature_cols]
    if not cat_cols:
        cat_cols = [c for c in X.columns if X[c].dtype == object]
    for c in cat_cols:
        if c in X.columns:
            X.loc[:, c] = X[c].fillna("未知").astype(str)
    actual_map = target_df.groupby("日期")["当日销售量"].sum().astype(float).to_dict()
    pred_values = model.predict(X)
    product_name = target_df["产品名"].dropna().astype(str).iloc[-1] if "产品名" in target_df.columns else None
    return actual_map, dict(zip(target_df["日期"].tolist(), pred_values)), product_name
