from __future__ import annotations

from datetime import datetime, timedelta
from functools import lru_cache

import numpy as np
import pandas as pd
from sqlalchemy import text

import db

_POST_HOLIDAY_DAYS_DEFAULT = 3
_PRE_HOLIDAY_DAYS_DEFAULT = 0  # 默认 0=不追踪节前；用户在配置页设>0 才启用节前
_BASELINE_LOOKBACK_DAYS = 84
_MIN_EFFECT_PCT = 0.02
_MIN_EXACT_SAMPLE_SIZE = 3
_MIN_FAMILY_SAMPLE_SIZE = 4
_SETTING_POST_HOLIDAY_DAYS = "holiday_post_holiday_days"
_SETTING_PRE_HOLIDAY_DAYS = "holiday_pre_holiday_days"


def _get_post_holiday_days():
    try:
        from services.settings_service import get_app_setting
        raw = get_app_setting(_SETTING_POST_HOLIDAY_DAYS, "")
        return int(raw) if raw else _POST_HOLIDAY_DAYS_DEFAULT
    except Exception:
        return _POST_HOLIDAY_DAYS_DEFAULT


def _get_pre_holiday_days():
    try:
        from services.settings_service import get_app_setting
        raw = get_app_setting(_SETTING_PRE_HOLIDAY_DAYS, "")
        return int(raw) if raw else _PRE_HOLIDAY_DAYS_DEFAULT
    except Exception:
        return _PRE_HOLIDAY_DAYS_DEFAULT

# 允许用户在下拉框中选择的节假日因素标签（固定列表）
HOLIDAY_FACTOR_LABELS = [
    '短假第一天',
    '短假第二天',
    '短假第三天',
    '长假前段',
    '长假中段',
    '长假后段',
    '调休日',
    '单天节日',
    '周年庆',
    '开学',
]


def _normalize_factor_label(value):
    return str(value or "").strip()


def _holiday_family(label):
    text_value = _normalize_factor_label(label)
    if not text_value:
        return ""
    for family in ("短假", "长假", "周年庆", "开学", "调休日", "单天节日"):
        if family in text_value:
            return family
    return text_value


@lru_cache(maxsize=1)
def _load_holiday_factor_calendar_cached():
    df = pd.read_sql(
        """
        SELECT 日期, 节假日因素
        FROM holiday_factor
        WHERE 日期 IS NOT NULL
          AND 节假日因素 IS NOT NULL
          AND TRIM(节假日因素) <> ''
        ORDER BY 日期
        """,
        db.get_engine(),
    )
    if df.empty:
        return pd.DataFrame(columns=["日期", "节假日因素", "holiday_family", "context_label", "context_type", "source_label"])
    df["日期"] = pd.to_datetime(df["日期"], errors="coerce").dt.tz_localize(None).dt.normalize()
    df["节假日因素"] = df["节假日因素"].map(_normalize_factor_label)
    df = df.dropna(subset=["日期"])
    df = df[df["节假日因素"] != ""].copy()
    if df.empty:
        return pd.DataFrame(columns=["日期", "节假日因素", "holiday_family", "context_label", "context_type", "source_label"])
    df["holiday_family"] = df["节假日因素"].map(_holiday_family)
    df = df.sort_values(["日期", "节假日因素"]).drop_duplicates(["日期"], keep="last").reset_index(drop=True)

    rows = []
    run_dates = []
    run_family = ""
    previous_date = None

    def _flush_run():
        if not run_dates or not run_family:
            return
        start_date = run_dates[0]
        end_date = run_dates[-1]
        # 节前：假期开始前 N 天（镜像节后；天数由"节前追踪天数"设置控制，默认0=关闭）
        for offset in range(1, _get_pre_holiday_days() + 1):
            pre_date = start_date - pd.Timedelta(days=offset)
            if pre_date in direct_dates:
                continue
            rows.append(
                {
                    "日期": pre_date,
                    "节假日因素": f"{run_family}前第{offset}天",
                    "holiday_family": run_family,
                    "context_label": f"{run_family}前第{offset}天",
                    "context_type": "pre_holiday",
                    "source_label": run_family,
                }
            )
        for offset in range(1, _get_post_holiday_days() + 1):
            post_date = end_date + pd.Timedelta(days=offset)
            if post_date in direct_dates:
                continue
            rows.append(
                {
                    "日期": post_date,
                    "节假日因素": f"{run_family}后第{offset}天",
                    "holiday_family": run_family,
                    "context_label": f"{run_family}后第{offset}天",
                    "context_type": "post_holiday",
                    "source_label": run_family,
                }
            )

    direct_dates = set(df["日期"].tolist())
    for row in df.itertuples(index=False):
        current_date = pd.Timestamp(row.日期).normalize()
        current_family = _normalize_factor_label(row.holiday_family)
        rows.append(
            {
                "日期": current_date,
                "节假日因素": str(row.节假日因素),
                "holiday_family": current_family,
                "context_label": str(row.节假日因素),
                "context_type": "holiday_factor",
                "source_label": str(row.节假日因素),
            }
        )
        if (
            previous_date is None
            or (current_date - previous_date).days != 1
            or current_family != run_family
        ):
            _flush_run()
            run_dates = [current_date]
            run_family = current_family
        else:
            run_dates.append(current_date)
        previous_date = current_date
    _flush_run()

    result = pd.DataFrame(rows)
    result["日期"] = pd.to_datetime(result["日期"]).dt.tz_localize(None).dt.normalize()
    # 同日冲突优先级：用户直配 > 节前(临近假期预热) > 节后(假期回落)
    _prio = {"holiday_factor": 0, "pre_holiday": 1, "post_holiday": 2}
    result["_prio"] = result["context_type"].map(_prio).fillna(3)
    result = result.sort_values(["日期", "_prio"]).drop_duplicates(["日期"], keep="first").drop(columns=["_prio"]).reset_index(drop=True)
    return result


def load_holiday_factor_calendar():
    return _load_holiday_factor_calendar_cached().copy()


@lru_cache(maxsize=1)
def _load_holiday_calendar_cached():
    df = pd.read_sql(
        """
        SELECT
            DATE(date_name) AS 日期,
            TRIM(COALESCE(if_holiday, '')) AS if_holiday,
            TRIM(COALESCE(holiday_flag, '')) AS holiday_flag,
            TRIM(COALESCE(holiday_name, '')) AS holiday_name
        FROM holiday
        WHERE date_name IS NOT NULL
        ORDER BY DATE(date_name)
        """,
        db.get_engine(),
    )
    if df.empty:
        return pd.DataFrame(columns=["日期", "if_holiday", "holiday_flag", "holiday_name"])
    df["日期"] = pd.to_datetime(df["日期"], errors="coerce").dt.tz_localize(None).dt.normalize()
    df = df.dropna(subset=["日期"]).copy()
    return df.sort_values("日期").reset_index(drop=True)


def load_holiday_calendar():
    return _load_holiday_calendar_cached().copy()


@lru_cache(maxsize=1)
def _load_store_daily_sales_cached():
    df = pd.read_sql(
        """
        SELECT
            TRIM(COALESCE(门店编码, '')) AS 门店编码,
            DATE(日期) AS 日期,
            SUM(COALESCE(实际销售金额, 0)) AS 当日销售额
        FROM 订单明细
        WHERE 日期 IS NOT NULL
          AND 商品名称 NOT LIKE '%%赠%%'
        GROUP BY TRIM(COALESCE(门店编码, '')), DATE(日期)
        ORDER BY TRIM(COALESCE(门店编码, '')), DATE(日期)
        """,
        db.get_engine(),
    )
    if df.empty:
        return pd.DataFrame(columns=["门店编码", "日期", "当日销售额", "weekday", "context_label", "context_type"])
    df["门店编码"] = df["门店编码"].astype(str).str.strip()
    df["日期"] = pd.to_datetime(df["日期"], errors="coerce").dt.tz_localize(None).dt.normalize()
    df["当日销售额"] = pd.to_numeric(df["当日销售额"], errors="coerce")
    df = df.dropna(subset=["日期", "当日销售额"]).copy()
    cal = load_holiday_factor_calendar()
    if not cal.empty:
        df = df.merge(
            cal[["日期", "context_label", "context_type", "holiday_family"]],
            on="日期",
            how="left",
        )
    else:
        df["context_label"] = None
        df["context_type"] = None
        df["holiday_family"] = None
    df["weekday"] = df["日期"].dt.weekday
    return df.sort_values(["门店编码", "日期"]).reset_index(drop=True)


def load_store_daily_sales():
    return _load_store_daily_sales_cached().copy()


def _winsorized_median(values):
    arr = np.asarray([float(v) for v in values if v is not None and np.isfinite(v) and v > 0], dtype=float)
    if arr.size == 0:
        return None, 0
    if arr.size >= 4:
        q1, q3 = np.quantile(arr, [0.25, 0.75])
        iqr = q3 - q1
        if iqr > 0:
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            arr = arr[(arr >= lower) & (arr <= upper)]
    if arr.size == 0:
        return None, 0
    return float(np.median(arr)), int(arr.size)


def _compute_baseline(frame, target_date, weekday):
    history = frame[
        frame["日期"].between(target_date - pd.Timedelta(days=_BASELINE_LOOKBACK_DAYS), target_date - pd.Timedelta(days=1))
        & (frame["weekday"] == weekday)
        & (frame["context_label"].isna())
    ].copy()
    if history.empty:
        history = frame[(frame["weekday"] == weekday) & (frame["context_label"].isna())].copy()
    if history.empty:
        return None
    baseline, _ = _winsorized_median(history["当日销售额"].tolist())
    return baseline


def _infer_short_holiday_label(position, total_days):
    if total_days <= 1:
        return "短假第一天"
    if total_days == 2:
        return "短假第一天" if position == 1 else "短假第二天"
    if total_days == 3:
        return ["短假第一天", "短假第二天", "短假第三天"][position - 1]
    if position == 1:
        return "短假第一天"
    if position >= total_days - 1:
        return "短假第三天"
    return "短假第二天"


def _resolve_target_context(target_date):
    target_ts = pd.Timestamp(target_date).normalize()
    calendar_df = load_holiday_factor_calendar()
    if not calendar_df.empty:
        hit = calendar_df[calendar_df["日期"] == target_ts]
        if not hit.empty:
            row = hit.iloc[0]
            return {
                "context_label": _normalize_factor_label(row.get("context_label")),
                "context_type": _normalize_factor_label(row.get("context_type")),
                "holiday_family": _normalize_factor_label(row.get("holiday_family")),
                "source_label": _normalize_factor_label(row.get("source_label")),
                "resolution": "exact_calendar",
            }

    holiday_df = load_holiday_calendar()
    if holiday_df.empty:
        return None
    hit = holiday_df[holiday_df["日期"] == target_ts]
    if hit.empty:
        return None
    row = hit.iloc[0]
    if_holiday = _normalize_factor_label(row.get("if_holiday"))
    holiday_flag = _normalize_factor_label(row.get("holiday_flag"))
    holiday_name = _normalize_factor_label(row.get("holiday_name"))

    if "补" in holiday_flag or "补班" in holiday_name:
        return {
            "context_label": "调休日",
            "context_type": "holiday_factor",
            "holiday_family": "调休日",
            "source_label": holiday_name or holiday_flag or "调休日",
            "resolution": "holiday_fallback",
        }

    is_holiday = if_holiday not in ("", "0", "common")
    if is_holiday:
        holiday_rows = holiday_df.copy()
        holiday_rows["is_holiday"] = ~holiday_rows["if_holiday"].isin(["", "0", "common"])
        holiday_rows = holiday_rows[holiday_rows["is_holiday"]].copy()
        if not holiday_rows.empty:
            holiday_rows["group_break"] = (
                (holiday_rows["日期"].diff().dt.days.fillna(1) != 1)
                | (holiday_rows["holiday_name"] != holiday_rows["holiday_name"].shift(1))
            ).astype(int)
            holiday_rows["group_id"] = holiday_rows["group_break"].cumsum()
            run = holiday_rows[holiday_rows["日期"] == target_ts]
            if not run.empty:
                group_id = run["group_id"].iloc[0]
                group_rows = holiday_rows[holiday_rows["group_id"] == group_id].copy()
                total_days = int(len(group_rows))
                position = int(group_rows.index.get_loc(run.index[0])) + 1
                family = "长假" if total_days >= 7 else "短假"
                if family == "长假":
                    if position <= 2:
                        context_label = "长假前段"
                    elif position > total_days - 2:
                        context_label = "长假后段"
                    else:
                        context_label = "长假中段"
                else:
                    context_label = _infer_short_holiday_label(position, total_days)
                return {
                    "context_label": context_label,
                    "context_type": "holiday_factor",
                    "holiday_family": family,
                    "source_label": holiday_name or holiday_flag or context_label,
                    "resolution": "holiday_fallback",
                }

    # 节前兜底：目标日落在某法定假期【开始前】N 天内 → "{家族}前第N天"(镜像节后)。
    # 取最近的临近假期(最小 offset)。pre_days 默认 0=关闭，用户在配置页设>0 才生效。
    for offset in range(1, _get_pre_holiday_days() + 1):
        next_date = target_ts + pd.Timedelta(days=offset)
        next_hit = holiday_df[holiday_df["日期"] == next_date]
        if next_hit.empty:
            continue
        next_if_holiday = _normalize_factor_label(next_hit.iloc[0].get("if_holiday"))
        next_holiday_flag = _normalize_factor_label(next_hit.iloc[0].get("holiday_flag"))
        if next_if_holiday in ("", "0", "common") and "补" not in next_holiday_flag:
            continue
        next_context = _resolve_target_context(next_date)
        if not next_context:
            continue
        family = _normalize_factor_label(next_context.get("holiday_family"))
        if family in ("短假", "长假"):
            return {
                "context_label": f"{family}前第{offset}天",
                "context_type": "pre_holiday",
                "holiday_family": family,
                "source_label": next_context.get("context_label") or family,
                "resolution": "holiday_pre_fallback",
            }

    for offset in range(1, _get_post_holiday_days() + 1):
        prev_date = target_ts - pd.Timedelta(days=offset)
        prev_hit = holiday_df[holiday_df["日期"] == prev_date]
        if prev_hit.empty:
            continue
        prev_if_holiday = _normalize_factor_label(prev_hit.iloc[0].get("if_holiday"))
        prev_holiday_flag = _normalize_factor_label(prev_hit.iloc[0].get("holiday_flag"))
        if prev_if_holiday in ("", "0", "common") and "补" not in prev_holiday_flag:
            continue
        prev_context = _resolve_target_context(prev_date)
        if not prev_context:
            continue
        family = _normalize_factor_label(prev_context.get("holiday_family"))
        if family in ("短假", "长假"):
            return {
                "context_label": f"{family}后第{offset}天",
                "context_type": "post_holiday",
                "holiday_family": family,
                "source_label": prev_context.get("context_label") or family,
                "resolution": "holiday_post_fallback",
            }
    return None


def _collect_context_ratios(sales_df, sample_rows):
    ratios = []
    used_dates = set()
    for item in sample_rows.itertuples(index=False):
        baseline = _compute_baseline(
            sales_df[sales_df["门店编码"] == str(item.门店编码)].copy(),
            pd.Timestamp(item.日期).normalize(),
            int(item.weekday),
        )
        if baseline is None or baseline <= 0:
            continue
        ratio = float(item.当日销售额) / baseline
        if np.isfinite(ratio) and ratio > 0:
            ratios.append(ratio)
            used_dates.add(pd.Timestamp(item.日期).strftime("%Y-%m-%d"))
    return ratios, used_dates


def _build_adjustment_result(target_ts, context, median_ratio, sample_size, used_dates, fallback_level, matched_label):
    adjusted_factor = float(median_ratio)
    # 应用可配置的上下限
    try:
        cfg = get_holiday_adjustment_config()
        max_rise = cfg.get("max_rise")
        max_fall = cfg.get("max_fall")
        if max_rise is not None and adjusted_factor > max_rise:
            adjusted_factor = float(max_rise)
        if max_fall is not None and adjusted_factor < max_fall:
            adjusted_factor = float(max_fall)
    except Exception:
        pass
    delta_pct = (adjusted_factor - 1.0) * 100.0
    if abs(delta_pct) < _MIN_EFFECT_PCT * 100:
        return None
    direction_text = ('上浮' if adjusted_factor >= 1.0 else '回落')
    target_label = _normalize_factor_label(context.get('context_label'))
    reason_text = ('依据 holiday_factor 中' + repr(matched_label) + '历史样本，相对普通日中位数' + direction_text + ' ' + f'{abs(delta_pct):.1f}%')
    if fallback_level != 'exact':
        reason_text = ('目标日按' + repr(target_label) + '识别；同标签样本不足，回退采用' + repr(matched_label) + '历史样本，预测相对普通日' + direction_text + ' ' + f'{abs(delta_pct):.1f}%')
    return {
        "target_date": target_ts.strftime("%Y-%m-%d"),
        "context_label": target_label,
        "context_type": str(context.get("context_type") or ""),
        "holiday_family": _normalize_factor_label(context.get("holiday_family")),
        "source_label": _normalize_factor_label(context.get("source_label")),
        "factor": round(adjusted_factor, 4),
        "delta_pct": round(delta_pct, 2),
        "median_ratio": round(float(median_ratio), 4),
        "sample_size": int(sample_size),
        "sample_dates": sorted(used_dates)[-8:],
        "baseline_method": "同门店同周几普通日销售额中位数",
        "fallback_level": fallback_level,
        "matched_context_label": matched_label,
        "annotation_text": f"{target_label} {direction_text} x{adjusted_factor:.2f}",
        "reason_text": reason_text,
    }


@lru_cache(maxsize=1)
def _reference_holiday_uplift_cached():
    """从【参考同业茶饮品牌】(gmv_for_sales_prediction，158店/约3年) 计算各节假日相对平日的
    放大系数。这是【行业先验】：节假日的相对放大模式由消费者行为驱动，在同业(茶饮/鲜食)品牌间
    可迁移；新品牌缺自己的节假日历史时借用其相对系数(不迁移绝对销量)。返回 {holiday_name: ratio}。"""
    try:
        eng = db.get_engine()
        g = pd.read_sql(
            "SELECT 门店名称 s, 日期 d, `应收金额（商品总价）` gmv FROM gmv_for_sales_prediction "
            "WHERE `应收金额（商品总价）` > 0",
            eng,
        )
        h = pd.read_sql("SELECT date_name, holiday_name, if_holiday FROM holiday", eng)
    except Exception:
        return {}
    if g.empty or h.empty:
        return {}
    g["d"] = pd.to_datetime(g["d"], errors="coerce")
    h["d"] = pd.to_datetime(h["date_name"], errors="coerce")
    g = g.merge(h[["d", "holiday_name", "if_holiday"]], on="d", how="left")
    g["holiday_name"] = g["holiday_name"].fillna("无")
    base = g[g["holiday_name"] == "无"].groupby("s")["gmv"].median().rename("base")
    g = g.merge(base, on="s", how="left")
    g = g[g["base"] > 0]
    g["uplift"] = g["gmv"] / g["base"]
    hol = g[(g["holiday_name"] != "无") & (g["if_holiday"].astype(str) == "1")]
    agg = hol.groupby("holiday_name")["uplift"].agg(["median", "count"])
    return {str(k): float(r["median"]) for k, r in agg.iterrows() if int(r["count"]) >= 30}


@lru_cache(maxsize=1)
def _legal_holiday_name_by_date_cached():
    try:
        h = pd.read_sql("SELECT date_name, holiday_name FROM holiday WHERE if_holiday = '1'", db.get_engine())
    except Exception:
        return {}
    if h.empty:
        return {}
    h["d"] = pd.to_datetime(h["date_name"], errors="coerce").dt.strftime("%Y-%m-%d")
    return {str(k): str(v) for k, v in zip(h["d"], h["holiday_name"]) if k}


def get_reference_holiday_factor(target_date):
    """目标日若为法定节假日，返回参考品牌的行业先验放大系数 {holiday_name, ratio}。"""
    ts = pd.Timestamp(target_date).normalize().strftime("%Y-%m-%d")
    name = _legal_holiday_name_by_date_cached().get(ts)
    if not name:
        return None
    ratio = _reference_holiday_uplift_cached().get(name)
    if ratio is None or abs(ratio - 1.0) < _MIN_EFFECT_PCT:
        return None
    return {"holiday_name": name, "ratio": float(ratio)}


def _reference_adjustment_result(target_ts, context=None):
    """新品牌兜底：用参考同业茶饮品牌的行业先验放大系数构建节假日调整结果。"""
    ref = get_reference_holiday_factor(target_ts)
    if not ref:
        return None
    ctx = context or {"context_label": ref["holiday_name"], "context_type": "", "holiday_family": "", "source_label": ""}
    res = _build_adjustment_result(target_ts, ctx, ref["ratio"], 0, [], "reference_prior", ref["holiday_name"])
    if res:
        d = (ref["ratio"] - 1.0) * 100.0
        res["reason_text"] = (
            f"本店缺少『{ref['holiday_name']}』足量历史；采用参考同业茶饮品牌的行业先验，"
            f"该节假日相对普通日{'上浮' if ref['ratio'] >= 1 else '回落'} {abs(d):.0f}%"
            f"（x{ref['ratio']:.2f}；可在节假日调整设置中用上下限校准）"
        )
    return res


def get_holiday_adjustment(target_date):
    target_ts = pd.Timestamp(target_date).normalize()
    context = _resolve_target_context(target_ts)
    if not context:
        # 用户未在节假日配置里标注该日 → 不做任何调整。
        # (已彻底移除跨品牌参考：只用用户手配的 holiday_factor + 本店自身历史，单一日历)
        return None
    context_label = _normalize_factor_label(context.get("context_label"))
    context_type = _normalize_factor_label(context.get("context_type"))
    holiday_family = _normalize_factor_label(context.get("holiday_family"))

    sales_df = load_store_daily_sales()
    if sales_df.empty:
        return None
    sample_rows = sales_df[sales_df["context_label"] == context_label].copy()
    ratios, used_dates = _collect_context_ratios(sales_df, sample_rows)
    median_ratio, sample_size = _winsorized_median(ratios)
    if median_ratio is not None and sample_size >= _MIN_EXACT_SAMPLE_SIZE:
        exact_result = _build_adjustment_result(
            target_ts, context, median_ratio, sample_size, used_dates, "exact", context_label
        )
        if exact_result:
            return exact_result

    if holiday_family:
        family_rows = sales_df[
            (sales_df["holiday_family"].astype(str) == holiday_family)
            & (sales_df["context_type"].astype(str) == context_type)
        ].copy()
        family_ratios, family_used_dates = _collect_context_ratios(sales_df, family_rows)
        family_median, family_sample_size = _winsorized_median(family_ratios)
        if family_median is not None and family_sample_size >= _MIN_FAMILY_SAMPLE_SIZE:
            family_result = _build_adjustment_result(
                target_ts, context, family_median, family_sample_size, family_used_dates, "family", holiday_family
            )
            if family_result:
                return family_result

    # 本店 exact/family 样本都不足：直接用本店弱样本（不再回退任何跨品牌参考）。
    if median_ratio is not None and sample_size > 0:
        return _build_adjustment_result(
            target_ts, context, median_ratio, sample_size, used_dates, "weak_exact", context_label
        )
    return None


def apply_adjustment(value, adjustment):
    base_value = float(value or 0.0)
    if not adjustment:
        return base_value
    return round(base_value * float(adjustment.get("factor") or 1.0), 2)


# ---------------------------------------------------------------------------
# 节假日因素表 CRUD
# ---------------------------------------------------------------------------

def list_holiday_factors():
    """返回 holiday_factor 表全量数据，按日期排序。"""
    try:
        df = pd.read_sql(
            "SELECT 日期, 节假日因素 FROM holiday_factor ORDER BY 日期",
            db.get_engine(),
        )
    except Exception:
        return []
    if df.empty:
        return []
    rows = []
    for _, row in df.iterrows():
        rows.append({
            "date": str(row["日期"])[:10],
            "label": str(row["节假日因素"] or "").strip(),
        })
    return rows


def upsert_holiday_factor(date_str, label):
    """新增或更新 holiday_factor 表中某日期的标签，并清除缓存。"""
    date_str = str(date_str or "").strip()
    label = str(label or "").strip()
    if not date_str or not label:
        raise ValueError("日期和节假日因素均不能为空")
    if label not in HOLIDAY_FACTOR_LABELS:
        raise ValueError(f"不支持的节假日因素标签：{label}")
    db.exec(
        "INSERT INTO holiday_factor (日期, 节假日因素) VALUES (:d, :l) "
        "ON DUPLICATE KEY UPDATE 节假日因素 = VALUES(节假日因素)",
        {"d": date_str, "l": label},
    )
    _load_holiday_factor_calendar_cached.cache_clear()
    _load_store_daily_sales_cached.cache_clear()


def delete_holiday_factor(date_str):
    """删除 holiday_factor 表中某日期行，并清除缓存。"""
    date_str = str(date_str or "").strip()
    if not date_str:
        raise ValueError("日期不能为空")
    db.exec("DELETE FROM holiday_factor WHERE 日期 = :d", {"d": date_str})
    _load_holiday_factor_calendar_cached.cache_clear()
    _load_store_daily_sales_cached.cache_clear()


# ---------------------------------------------------------------------------
# 节假日调整系数上下限配置（存入 app_settings）
# ---------------------------------------------------------------------------

_SETTING_MAX_RISE = "holiday_adjustment_max_rise"
_SETTING_MAX_FALL = "holiday_adjustment_max_fall"


def get_holiday_adjustment_config():
    """返回 {'max_rise': float|None, 'max_fall': float|None, 'post_holiday_days': int}。"""
    from services.settings_service import get_app_setting
    max_rise_raw = get_app_setting(_SETTING_MAX_RISE, "")
    max_fall_raw = get_app_setting(_SETTING_MAX_FALL, "")
    post_days_raw = get_app_setting(_SETTING_POST_HOLIDAY_DAYS, "")
    pre_days_raw = get_app_setting(_SETTING_PRE_HOLIDAY_DAYS, "")
    try:
        max_rise = float(max_rise_raw) if max_rise_raw else None
    except ValueError:
        max_rise = None
    try:
        max_fall = float(max_fall_raw) if max_fall_raw else None
    except ValueError:
        max_fall = None
    try:
        post_holiday_days = int(post_days_raw) if post_days_raw else _POST_HOLIDAY_DAYS_DEFAULT
    except ValueError:
        post_holiday_days = _POST_HOLIDAY_DAYS_DEFAULT
    try:
        pre_holiday_days = int(pre_days_raw) if pre_days_raw else _PRE_HOLIDAY_DAYS_DEFAULT
    except ValueError:
        pre_holiday_days = _PRE_HOLIDAY_DAYS_DEFAULT
    return {"max_rise": max_rise, "max_fall": max_fall,
            "post_holiday_days": post_holiday_days, "pre_holiday_days": pre_holiday_days}


def set_holiday_adjustment_config(max_rise, max_fall, post_holiday_days=None, pre_holiday_days=None):
    """保存上涨/回落系数上限及节前/节后追踪天数。"""
    from services.settings_service import set_app_setting
    def _clean_factor(val):
        if val is None or str(val).strip() == "":
            return ""
        try:
            f = float(val)
            if f <= 0:
                raise ValueError("系数必须大于 0")
            return str(round(f, 4))
        except ValueError as exc:
            raise ValueError(f"无效的系数值：{val}") from exc
    def _clean_days(val):
        # 允许 0~14：0 表示关闭该方向追踪
        if val is None or str(val).strip() == "":
            return ""
        try:
            n = int(val)
            if n < 0 or n > 14:
                raise ValueError("追踪天数须在 0 ~ 14 之间")
            return str(n)
        except ValueError as exc:
            raise ValueError(f"无效的天数：{val}") from exc
    set_app_setting(_SETTING_MAX_RISE, _clean_factor(max_rise))
    set_app_setting(_SETTING_MAX_FALL, _clean_factor(max_fall))
    set_app_setting(_SETTING_POST_HOLIDAY_DAYS, _clean_days(post_holiday_days))
    if pre_holiday_days is not None:
        set_app_setting(_SETTING_PRE_HOLIDAY_DAYS, _clean_days(pre_holiday_days))
    # 节前/节后天数变化影响日历缓存，需要清除
    _load_holiday_factor_calendar_cached.cache_clear()
    _load_store_daily_sales_cached.cache_clear()
