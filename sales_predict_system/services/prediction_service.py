import json
import logging
import math
import re
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import requests
from sqlalchemy import text

import db
import pipeline
from ml.common import _normalize_store_no, load_sales_data_from_sqlite
from ml.sku import apply_sku_weekday_baseline_blend, attach_sku_gmv_estimates, supplement_sku_feature_history
from services.asset_service import load_category_assets, load_sku_assets
from services.category_service import get_predict_enabled_categories
from services.delivery_template_service import get_delivery_template
from services.holiday_adjustment_service import get_holiday_adjustment
from services.product_service import list_product_master
from services.sku_level_service import get_sku_level_profile_map
from .settings_service import DEFAULT_LLM_PROMPT_TEMPLATE, get_deepseek_api_key, get_llm_prompt_template

try:
    import chinese_calendar as _chinese_calendar
except Exception:
    _chinese_calendar = None

logger = logging.getLogger(__name__)
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-chat"
_SKU_LEVEL_ORDER = {"A": 0, "B": 1, "C": 2, "D": 3}
_SKU_MIN_FACTOR = {"A": 0.90, "B": 0.75, "C": 0.50, "D": 0.00}
_SKU_MAX_FACTOR = {"A": 1.40, "B": 1.25, "C": 1.15, "D": 1.05}
_SKU_ALIGN_TOLERANCE_PCT = 0.01
_CATEGORY_AUDIT_PROMPT = """\
你是一位零售销售预测审核员。请审核每个品类的明日 GMV 预测是否合理。

输入是同一家门店的分品类预测数据，每个品类包含：
- current_gmv: 当前用于执行的预测 GMV
- forecast_share_pct: 该品类占整店预测的占比
- yesterday_gmv: 昨日 GMV
- recent_avg_gmv: 近14天均值
- same_weekday_avg_gmv: 上周同周几/近几次同周几均值
- today_gmv: 最新历史日 GMV
- last_7d_avg_gmv: 最近7天均值
- recent_trend_pct: 最近7天相对前7天趋势百分比
- same_weekday_series: 最近几个同周几的逐日真实值序列
- recent_30d_series: 最近30天逐日真实 GMV 序列
- seasonal_month_avg_gmv: 历史同月份均值
- seasonal_month_sample_days: 历史同月份样本天数
- seasonal_quarter_avg_gmv: 历史同季度均值
- seasonal_quarter_sample_days: 历史同季度样本天数
- target_month: 目标月份
- target_quarter: 目标季度
- target_holiday_factor: 目标日节假日/调休日标签

请逐个品类判断当前预测值是：
- 合理
- 偏高
- 偏低

要求：
1. 只依据给定数据判断，不要虚构额外原因。
2. 对品类预测，请把“误差在正负10%内”视为合理区间。也就是说，如果 current_gmv 相对主要参考基准（如 same_weekday_avg_gmv、recent_avg_gmv、last_7d_avg_gmv）偏差在 ±10% 内，优先判为“合理”，不要轻易判为偏高或偏低。
3. 不要只看均值；请结合 recent_30d_series 和 same_weekday_series 判断走势、波动、节前节后变化。
4. 如果 current_gmv 明显高于 recent_avg_gmv、same_weekday_avg_gmv，且 recent_30d_series / same_weekday_series 不支持，并且偏离已超过合理区间，再判为偏高。
5. 如果 current_gmv 明显低于 recent_avg_gmv、same_weekday_avg_gmv，且 recent_30d_series / same_weekday_series 不支持，并且偏离已超过合理区间，再判为偏低。
6. 如果虽然偏离均值，但 recent_30d_series、same_weekday_series、季节性或节假日因素支持，则可以判为合理。
7. 如果 seasonal_month_sample_days 或 seasonal_quarter_sample_days 足够，请明确说明是否参考了季节性/月度样本。
8. 如果 target_holiday_factor 不是普通日，请说明是否参考了节假日/调休日因素。
9. detail 用中文说明，尽量包含：
   - 主要参考了哪些基准
   - 最近30天走势是否支持
   - 同周几近几次点位是否支持
   - 是否参考了季节性
   - 是否参考了节假日因素
   - 是否处于正负10%的合理区间
   - 最终为什么判为偏高/偏低/合理
10. detail 可以比之前更完整，控制在 160 字内。

只返回 JSON，不要返回 markdown，不要返回解释文字。格式必须是：
{{
  "items": [
    {{
      "category": "品类名",
      "verdict": "合理",
      "detail": "简短原因"
    }}
  ]
}}

待审核数据：
{payload_json}
"""


def init_order_plan_db():
    db.exec(
        """
        CREATE TABLE IF NOT EXISTS order_plan_header (
            id INT AUTO_INCREMENT PRIMARY KEY,
            store_id VARCHAR(64) NOT NULL,
            target_date VARCHAR(20) NOT NULL,
            today_sales DOUBLE,
            tomorrow_holiday VARCHAR(100),
            base_store_pred DOUBLE NOT NULL,
            adjusted_store_gmv DOUBLE NOT NULL,
            store_same_weekday_last_gmv DOUBLE,
            status VARCHAR(20) NOT NULL DEFAULT 'draft',
            category_trend_map_json LONGTEXT,
            sku_trend_map_json LONGTEXT,
            sku_future_rows_json LONGTEXT,
            category_audit_map_json LONGTEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    try:
        db.exec("CREATE INDEX idx_order_plan_header_store_date ON order_plan_header (store_id, target_date, status)")
    except Exception:
        pass
    try:
        db.exec("ALTER TABLE order_plan_header ADD COLUMN category_audit_map_json LONGTEXT NULL")
    except Exception:
        pass
    db.exec(
        """
        CREATE TABLE IF NOT EXISTS order_plan_category_lines (
            id INT AUTO_INCREMENT PRIMARY KEY,
            plan_id INT NOT NULL,
            category_name VARCHAR(255) NOT NULL,
            base_pred_gmv DOUBLE NOT NULL,
            adjusted_gmv DOUBLE NOT NULL,
            forecast_share DOUBLE,
            yesterday_gmv DOUBLE,
            recent_avg_gmv DOUBLE,
            same_weekday_avg_gmv DOUBLE,
            sort_order INT NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE KEY uq_plan_category (plan_id, category_name)
        )
        """
    )
    db.exec(
        """
        CREATE TABLE IF NOT EXISTS order_plan_sku_lines (
            id INT AUTO_INCREMENT PRIMARY KEY,
            plan_id INT NOT NULL,
            category_name VARCHAR(255) NOT NULL,
            store_id VARCHAR(64) NOT NULL,
            sku_key VARCHAR(255) NOT NULL,
            product_code VARCHAR(255),
            product_name VARCHAR(255),
            unit_price DOUBLE,
            base_pred_qty DOUBLE NOT NULL,
            adjusted_qty DOUBLE NOT NULL,
            base_pred_gmv DOUBLE NOT NULL,
            adjusted_gmv DOUBLE NOT NULL,
            recent_avg_qty DOUBLE,
            last_week_qty DOUBLE,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE KEY uq_plan_sku (plan_id, sku_key)
        )
        """
    )
    for ddl in [
        "ALTER TABLE order_plan_header ADD COLUMN store_same_weekday_last_gmv DOUBLE NULL",
        "ALTER TABLE order_plan_sku_lines ADD COLUMN sku_level VARCHAR(8) NULL",
        "ALTER TABLE order_plan_sku_lines ADD COLUMN category_share DOUBLE NULL",
        "ALTER TABLE order_plan_sku_lines ADD COLUMN decay_factor DOUBLE NULL",
        "ALTER TABLE order_plan_sku_lines ADD COLUMN auto_adjust_factor DOUBLE NULL",
        "ALTER TABLE order_plan_sku_lines ADD COLUMN auto_adjust_type VARCHAR(16) NULL",
        "ALTER TABLE order_plan_sku_lines ADD COLUMN auto_adjust_note TEXT NULL",
        "ALTER TABLE order_plan_sku_lines ADD COLUMN auto_adjust_delta_qty DOUBLE NULL",
        "ALTER TABLE order_plan_sku_lines ADD COLUMN auto_adjust_delta_gmv DOUBLE NULL",
    ]:
        try:
            db.exec(ddl)
        except Exception:
            pass
    db.exec(
        """
        CREATE TABLE IF NOT EXISTS order_plan_sku_future_lines (
            id INT AUTO_INCREMENT PRIMARY KEY,
            plan_id INT NOT NULL,
            category_name VARCHAR(255) NOT NULL,
            store_id VARCHAR(64) NOT NULL,
            sku_key VARCHAR(255) NOT NULL,
            product_code VARCHAR(255),
            product_name VARCHAR(255),
            predict_date VARCHAR(20) NOT NULL,
            forecast_qty DOUBLE NOT NULL,
            forecast_gmv DOUBLE,
            base_forecast_gmv DOUBLE,
            unit_price DOUBLE,
            recent_avg_qty DOUBLE,
            last_week_qty DOUBLE,
            day_offset INT NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE KEY uq_plan_sku_future (plan_id, sku_key, predict_date)
        )
        """
    )
    for ddl in [
        "ALTER TABLE order_plan_sku_future_lines ADD COLUMN base_forecast_gmv DOUBLE NULL",
        "ALTER TABLE order_plan_sku_future_lines ADD COLUMN unit_price DOUBLE NULL",
        "ALTER TABLE order_plan_sku_future_lines ADD COLUMN recent_avg_qty DOUBLE NULL",
        "ALTER TABLE order_plan_sku_future_lines ADD COLUMN last_week_qty DOUBLE NULL",
    ]:
        try:
            db.exec(ddl)
        except Exception:
            pass


def _parse_plan_header_row(row):
    return {
        "id": int(row[0]),
        "store_id": str(row[1] or ""),
        "target_date": str(row[2] or ""),
        "today_sales": float(row[3]) if row[3] is not None else None,
        "tomorrow_holiday": str(row[4] or ""),
        "base_store_pred": float(row[5] or 0.0),
        "adjusted_store_gmv": float(row[6] or 0.0),
        "store_same_weekday_last_gmv": float(row[7] or 0.0),
        "status": str(row[8] or "draft"),
        "category_trend_map": _json_loads(row[9], {}),
        "sku_trend_map": _json_loads(row[10], {}),
        "sku_future_rows": _json_loads(row[11], []),
        "category_audit_map": _json_loads(row[12], {}),
        "created_at": str(row[13] or ""),
        "updated_at": str(row[14] or ""),
    }


def _fetch_order_plan_header(plan_id):
    init_order_plan_db()
    row = db.fetchone(
        """
        SELECT
            id, store_id, target_date, today_sales, tomorrow_holiday,
            base_store_pred, adjusted_store_gmv, store_same_weekday_last_gmv, status,
            category_trend_map_json, sku_trend_map_json, sku_future_rows_json, category_audit_map_json,
            created_at, updated_at
        FROM order_plan_header
        WHERE id = :id
        LIMIT 1
        """,
        {"id": int(plan_id)},
    )
    if not row:
        return None
    return _parse_plan_header_row(row)


def _fetch_order_plan_categories(plan_id):
    rows = db.fetchall(
        """
        SELECT
            category_name, base_pred_gmv, adjusted_gmv, forecast_share,
            yesterday_gmv, recent_avg_gmv, same_weekday_avg_gmv, sort_order
        FROM order_plan_category_lines
        WHERE plan_id = :plan_id
        ORDER BY sort_order ASC, category_name ASC
        """,
        {"plan_id": int(plan_id)},
    )
    return [
        {
            "category": str(r[0] or ""),
            "forecast_gmv": float(r[1] or 0.0),
            "adjusted_gmv": float(r[2] or 0.0),
            "forecast_share": float(r[3] or 0.0),
            "yesterday_gmv": float(r[4] or 0.0),
            "recent_avg_gmv": float(r[5] or 0.0),
            "same_weekday_avg_gmv": float(r[6] or 0.0),
            "sort_order": int(r[7] or 0),
        }
        for r in rows
    ]


def _fetch_order_plan_skus(plan_id, category_name=None):
    sql = """
        SELECT
            category_name, store_id, sku_key, product_code, product_name, unit_price,
            base_pred_qty, adjusted_qty, base_pred_gmv, adjusted_gmv, recent_avg_qty, last_week_qty,
            sku_level, category_share, decay_factor, auto_adjust_factor, auto_adjust_type,
            auto_adjust_note, auto_adjust_delta_qty, auto_adjust_delta_gmv
        FROM order_plan_sku_lines
        WHERE plan_id = :plan_id
    """
    params = {"plan_id": int(plan_id)}
    if category_name:
        sql += " AND category_name = :category_name"
        params["category_name"] = str(category_name).strip()
    sql += " ORDER BY category_name ASC, adjusted_gmv DESC, product_name ASC"
    rows = db.fetchall(sql, params)
    items = []
    for r in rows:
        base_pred_qty = float(r[6] or 0.0)
        adjusted_qty = float(r[7] or 0.0)
        base_pred_gmv = float(r[8] or 0.0)
        adjusted_gmv = float(r[9] or 0.0)
        auto_adjust_delta_qty = float(r[18]) if r[18] is not None else None
        auto_adjust_delta_gmv = float(r[19]) if r[19] is not None else None
        # Backward compatibility: older drafts stored adjusted fields with base values
        # while writing non-zero auto-adjust deltas.
        if auto_adjust_delta_qty is not None and abs(auto_adjust_delta_qty) > 1e-6 and abs(adjusted_qty - base_pred_qty) <= 1e-6:
            adjusted_qty = base_pred_qty + auto_adjust_delta_qty
        if auto_adjust_delta_gmv is not None and abs(auto_adjust_delta_gmv) > 1e-6 and abs(adjusted_gmv - base_pred_gmv) <= 1e-6:
            adjusted_gmv = base_pred_gmv + auto_adjust_delta_gmv
        items.append(
            {
                "商品类别": str(r[0] or ""),
                "门店编码": str(r[1] or ""),
                "sku_key": str(r[2] or ""),
                "商品代码": str(r[3] or ""),
                "商品名称": str(r[4] or ""),
                "估算均价": float(r[5] or 0.0),
                "预测销售量": base_pred_qty,
                "调整后销售量": adjusted_qty,
                "原始预测GMV": base_pred_gmv,
                "预测GMV": base_pred_gmv,
                "调整后GMV": adjusted_gmv,
                "近7天均销": float(r[10]) if r[10] is not None else None,
                "上周同周几": float(r[11]) if r[11] is not None else None,
                "SKU等级": str(r[12] or ""),
                "品类占比": float(r[13]) if r[13] is not None else None,
                "衰减系数": float(r[14]) if r[14] is not None else None,
                "自动调整系数": float(r[15]) if r[15] is not None else None,
                "自动调整类型": str(r[16] or ""),
                "自动调整说明": str(r[17] or ""),
                "自动调整量": auto_adjust_delta_qty,
                "自动调整GMV": auto_adjust_delta_gmv,
            }
        )
    if not items:
        return items

    profile_maps = {}
    for item in items:
        if str(item.get("SKU等级") or "").strip():
            continue
        store_id = str(item.get("门店编码") or "").strip()
        cat_name = str(item.get("商品类别") or "").strip()
        if not store_id or not cat_name:
            continue
        key = (store_id, cat_name)
        if key not in profile_maps:
            profile_maps[key] = get_sku_level_profile_map(store_id, cat_name)
        profile = profile_maps[key].get(str(item.get("商品代码") or "").strip(), {})
        if profile:
            item["SKU等级"] = str(profile.get("SKU等级") or "")
            item["品类占比"] = profile.get("品类占比")
            item["衰减系数"] = profile.get("衰减系数")
    return items


def _fetch_order_plan_sku_future_lines(plan_id):
    rows = db.fetchall(
        """
        SELECT
            category_name, store_id, sku_key, product_code, product_name,
            predict_date, forecast_qty, forecast_gmv, base_forecast_gmv,
            unit_price, recent_avg_qty, last_week_qty, day_offset
        FROM order_plan_sku_future_lines
        WHERE plan_id = :plan_id
        ORDER BY predict_date ASC, category_name ASC, product_name ASC
        """,
        {"plan_id": int(plan_id)},
    )
    return [
        {
            "商品类别": str(r[0] or ""),
            "门店编码": str(r[1] or ""),
            "sku_key": str(r[2] or ""),
            "商品代码": str(r[3] or ""),
            "商品名称": str(r[4] or ""),
            "预测日期": str(r[5] or ""),
            "预测销售量": float(r[6] or 0.0),
            "预测GMV": float(r[7]) if r[7] is not None else None,
            "原始预测GMV": float(r[8]) if r[8] is not None else None,
            "估算均价": float(r[9]) if r[9] is not None else None,
            "近7天均销": float(r[10]) if r[10] is not None else None,
            "上周同周几": float(r[11]) if r[11] is not None else None,
            "day_offset": int(r[12] or 0),
        }
        for r in rows
    ]


def get_latest_order_plan(store_id, target_date, status="draft"):
    init_order_plan_db()
    row = db.fetchone(
        """
        SELECT
            id, store_id, target_date, today_sales, tomorrow_holiday,
            base_store_pred, adjusted_store_gmv, store_same_weekday_last_gmv, status,
            category_trend_map_json, sku_trend_map_json, sku_future_rows_json, category_audit_map_json,
            created_at, updated_at
        FROM order_plan_header
        WHERE store_id = :store_id AND target_date = :target_date AND status = :status
        ORDER BY updated_at DESC, id DESC
        LIMIT 1
        """,
        {
            "store_id": str(store_id),
            "target_date": str(target_date),
            "status": str(status),
        },
    )
    if not row:
        return None
    parsed = _parse_plan_header_row(row)
    return get_order_plan(parsed["id"])


def get_order_plan(plan_id):
    header = _fetch_order_plan_header(plan_id)
    if not header:
        return None
    categories = _fetch_order_plan_categories(plan_id)
    skus = _fetch_order_plan_skus(plan_id)
    sku_future_rows = _fetch_order_plan_sku_future_lines(plan_id)
    if sku_future_rows:
        header["sku_future_rows"] = sku_future_rows
    category_payload = {
        "store_id": header["store_id"],
        "target_date": header["target_date"],
        "predicted_store_sales": float(header["adjusted_store_gmv"]),
        "store_same_weekday_last_gmv": float(header.get("store_same_weekday_last_gmv") or 0.0),
        "total_forecast_gmv": float(sum(item["adjusted_gmv"] for item in categories)),
        "rows": categories,
        "top_rows": categories[:10],
        "trend_map": header["category_trend_map"] or {},
    }
    return {
        **header,
        "category_payload": category_payload,
        "sku_rows": skus,
    }


def save_order_plan_category_audit_map(plan_id, category_audit_map):
    init_order_plan_db()
    now = datetime.now().isoformat()
    db.exec(
        "UPDATE order_plan_header SET category_audit_map_json = :category_audit_map_json, updated_at = :updated_at WHERE id = :id",
        {
            "id": int(plan_id),
            "category_audit_map_json": _json_dumps(category_audit_map or {}),
            "updated_at": now,
        },
    )
    return get_order_plan(plan_id)


def create_or_replace_order_plan_from_workspace(workspace, status="draft"):
    init_order_plan_db()
    if not workspace:
        raise ValueError("缺少预测工作区数据")
    store_id = str(workspace.get("store_id") or "")
    target_date = str(workspace.get("target_date") or "")
    latest = get_latest_order_plan(store_id, target_date, status=status)
    now = datetime.now().isoformat()

    rows = (workspace.get("category_payload") or {}).get("rows") or []
    sku_rows = workspace.get("sku_rows") or []
    sku_future_rows = workspace.get("sku_future_rows") or []
    category_trend_map = (workspace.get("category_payload") or {}).get("trend_map") or {}
    sku_trend_map = workspace.get("sku_trend_map") or {}

    with db.get_engine().begin() as conn:
        if latest:
            plan_id = int(latest["id"])
            conn.execute(
                text(
                    """
                    UPDATE order_plan_header
                    SET today_sales = :today_sales,
                        tomorrow_holiday = :tomorrow_holiday,
                        base_store_pred = :base_store_pred,
                        adjusted_store_gmv = :adjusted_store_gmv,
                        store_same_weekday_last_gmv = :store_same_weekday_last_gmv,
                        category_trend_map_json = :category_trend_map_json,
                        sku_trend_map_json = :sku_trend_map_json,
                        sku_future_rows_json = :sku_future_rows_json,
                        category_audit_map_json = :category_audit_map_json,
                        updated_at = :updated_at
                    WHERE id = :id
                    """
                ),
                {
                    "id": plan_id,
                    "today_sales": workspace.get("today_sales"),
                    "tomorrow_holiday": workspace.get("tomorrow_holiday"),
                    "base_store_pred": workspace.get("confirmed_total"),
                    "adjusted_store_gmv": workspace.get("confirmed_total"),
                    "store_same_weekday_last_gmv": float((workspace.get("category_payload") or {}).get("store_same_weekday_last_gmv") or 0.0),
                    "category_trend_map_json": _json_dumps(category_trend_map),
                    "sku_trend_map_json": _json_dumps(sku_trend_map),
                    "sku_future_rows_json": _json_dumps(sku_future_rows),
                    "category_audit_map_json": _json_dumps({}),
                    "updated_at": now,
                },
            )
            conn.execute(text("DELETE FROM order_plan_category_lines WHERE plan_id = :plan_id"), {"plan_id": plan_id})
            conn.execute(text("DELETE FROM order_plan_sku_lines WHERE plan_id = :plan_id"), {"plan_id": plan_id})
            conn.execute(text("DELETE FROM order_plan_sku_future_lines WHERE plan_id = :plan_id"), {"plan_id": plan_id})
        else:
            result = conn.execute(
                text(
                    """
                    INSERT INTO order_plan_header (
                        store_id, target_date, today_sales, tomorrow_holiday,
                        base_store_pred, adjusted_store_gmv, store_same_weekday_last_gmv, status,
                        category_trend_map_json, sku_trend_map_json, sku_future_rows_json, category_audit_map_json,
                        created_at, updated_at
                    ) VALUES (
                        :store_id, :target_date, :today_sales, :tomorrow_holiday,
                        :base_store_pred, :adjusted_store_gmv, :store_same_weekday_last_gmv, :status,
                        :category_trend_map_json, :sku_trend_map_json, :sku_future_rows_json, :category_audit_map_json,
                        :created_at, :updated_at
                    )
                    """
                ),
                {
                    "store_id": store_id,
                    "target_date": target_date,
                    "today_sales": workspace.get("today_sales"),
                    "tomorrow_holiday": workspace.get("tomorrow_holiday"),
                    "base_store_pred": workspace.get("confirmed_total"),
                    "adjusted_store_gmv": workspace.get("confirmed_total"),
                    "store_same_weekday_last_gmv": float((workspace.get("category_payload") or {}).get("store_same_weekday_last_gmv") or 0.0),
                    "status": status,
                    "category_trend_map_json": _json_dumps(category_trend_map),
                    "sku_trend_map_json": _json_dumps(sku_trend_map),
                    "sku_future_rows_json": _json_dumps(sku_future_rows),
                    "category_audit_map_json": _json_dumps({}),
                    "created_at": now,
                    "updated_at": now,
                },
            )
            plan_id = int(result.lastrowid)

        if rows:
            conn.execute(
                text(
                    """
                    INSERT INTO order_plan_category_lines (
                        plan_id, category_name, base_pred_gmv, adjusted_gmv, forecast_share,
                        yesterday_gmv, recent_avg_gmv, same_weekday_avg_gmv, sort_order,
                        created_at, updated_at
                    ) VALUES (
                        :plan_id, :category_name, :base_pred_gmv, :adjusted_gmv, :forecast_share,
                        :yesterday_gmv, :recent_avg_gmv, :same_weekday_avg_gmv, :sort_order,
                        :created_at, :updated_at
                    )
                    """
                ),
                [
                    {
                        "plan_id": plan_id,
                        "category_name": str(item.get("category") or ""),
                        "base_pred_gmv": float(item.get("forecast_gmv") or 0.0),
                        "adjusted_gmv": float(item.get("forecast_gmv") or 0.0),
                        "forecast_share": float(item.get("forecast_share") or 0.0),
                        "yesterday_gmv": float(item.get("yesterday_gmv") or 0.0),
                        "recent_avg_gmv": float(item.get("recent_avg_gmv") or 0.0),
                        "same_weekday_avg_gmv": float(item.get("same_weekday_avg_gmv") or 0.0),
                        "sort_order": idx,
                        "created_at": now,
                        "updated_at": now,
                    }
                    for idx, item in enumerate(rows)
                    if str(item.get("category") or "").strip()
                ],
            )
        if sku_rows:
            conn.execute(
                text(
                    """
                    INSERT INTO order_plan_sku_lines (
                        plan_id, category_name, store_id, sku_key, product_code, product_name, unit_price,
                        base_pred_qty, adjusted_qty, base_pred_gmv, adjusted_gmv,
                        recent_avg_qty, last_week_qty, sku_level, category_share, decay_factor,
                        auto_adjust_factor, auto_adjust_type, auto_adjust_note, auto_adjust_delta_qty, auto_adjust_delta_gmv,
                        created_at, updated_at
                    ) VALUES (
                        :plan_id, :category_name, :store_id, :sku_key, :product_code, :product_name, :unit_price,
                        :base_pred_qty, :adjusted_qty, :base_pred_gmv, :adjusted_gmv,
                        :recent_avg_qty, :last_week_qty, :sku_level, :category_share, :decay_factor,
                        :auto_adjust_factor, :auto_adjust_type, :auto_adjust_note, :auto_adjust_delta_qty, :auto_adjust_delta_gmv,
                        :created_at, :updated_at
                    )
                    """
                ),
                [
                    {
                        "plan_id": plan_id,
                        "category_name": str(item.get("商品类别") or ""),
                        "store_id": str(item.get("门店编码") or store_id),
                        "sku_key": str(item.get("sku_key") or ""),
                        "product_code": str(item.get("商品代码") or ""),
                        "product_name": str(item.get("商品名称") or ""),
                        "unit_price": float(item.get("估算均价") or 0.0),
                        "base_pred_qty": float(item.get("预测销售量") or 0.0),
                        "adjusted_qty": float(item.get("调整后销售量") or item.get("预测销售量") or 0.0),
                        "base_pred_gmv": float(item.get("原始预测GMV") or item.get("预测GMV") or 0.0),
                        "adjusted_gmv": float(item.get("调整后GMV") or item.get("预测GMV") or 0.0),
                        "recent_avg_qty": float(item.get("近7天均销")) if item.get("近7天均销") is not None else None,
                        "last_week_qty": float(item.get("上周同周几")) if item.get("上周同周几") is not None else None,
                        "sku_level": str(item.get("SKU等级") or ""),
                        "category_share": _safe_float_or_none(item.get("品类占比")),
                        "decay_factor": _safe_float_or_none(item.get("衰减系数")),
                        "auto_adjust_factor": _safe_float_or_none(item.get("自动调整系数")) or 1.0,
                        "auto_adjust_type": str(item.get("自动调整类型") or ""),
                        "auto_adjust_note": str(item.get("自动调整说明") or ""),
                        "auto_adjust_delta_qty": _safe_float_or_none(item.get("自动调整量")) or 0.0,
                        "auto_adjust_delta_gmv": _safe_float_or_none(item.get("自动调整GMV")) or 0.0,
                        "created_at": now,
                        "updated_at": now,
                    }
                    for item in sku_rows
                    if str(item.get("sku_key") or "").strip()
                ],
            )
        if sku_future_rows:
            conn.execute(
                text(
                    """
                    INSERT INTO order_plan_sku_future_lines (
                        plan_id, category_name, store_id, sku_key, product_code, product_name,
                        predict_date, forecast_qty, forecast_gmv, base_forecast_gmv,
                        unit_price, recent_avg_qty, last_week_qty, day_offset, created_at, updated_at
                    ) VALUES (
                        :plan_id, :category_name, :store_id, :sku_key, :product_code, :product_name,
                        :predict_date, :forecast_qty, :forecast_gmv, :base_forecast_gmv,
                        :unit_price, :recent_avg_qty, :last_week_qty, :day_offset, :created_at, :updated_at
                    )
                    """
                ),
                [
                    {
                        "plan_id": plan_id,
                        "category_name": str(item.get("商品类别") or ""),
                        "store_id": str(item.get("门店编码") or store_id),
                        "sku_key": str(item.get("sku_key") or ""),
                        "product_code": str(item.get("商品代码") or ""),
                        "product_name": str(item.get("商品名称") or ""),
                        "predict_date": str(item.get("预测日期") or ""),
                        "forecast_qty": float(item.get("预测销售量") or 0.0),
                        "forecast_gmv": float(item.get("预测GMV")) if item.get("预测GMV") is not None else None,
                        "base_forecast_gmv": float(item.get("原始预测GMV")) if item.get("原始预测GMV") is not None else None,
                        "unit_price": float(item.get("估算均价")) if item.get("估算均价") is not None else None,
                        "recent_avg_qty": float(item.get("近7天均销")) if item.get("近7天均销") is not None else None,
                        "last_week_qty": float(item.get("上周同周几")) if item.get("上周同周几") is not None else None,
                        "day_offset": int(item.get("day_offset") or 0),
                        "created_at": now,
                        "updated_at": now,
                    }
                    for item in sku_future_rows
                    if str(item.get("sku_key") or "").strip() and str(item.get("预测日期") or "").strip()
                ],
            )
    return get_order_plan(plan_id)


def _refresh_order_plan_totals(plan_id):
    category_rows = _fetch_order_plan_categories(plan_id)
    total = float(sum(item["adjusted_gmv"] for item in category_rows))
    now = datetime.now().isoformat()
    db.exec(
        "UPDATE order_plan_header SET adjusted_store_gmv = :total, updated_at = :updated_at WHERE id = :id",
        {"id": int(plan_id), "total": total, "updated_at": now},
    )
    return total


def _replace_category_records(rows, category_name, new_rows):
    category = str(category_name or "").strip()
    kept = [item for item in (rows or []) if str(item.get("商品类别") or "").strip() != category]
    kept.extend(new_rows or [])
    return kept


def _safe_float_or_none(value):
    try:
        if value is None or pd.isna(value):
            return None
        return float(value)
    except Exception:
        return None


def _clip_round_qty(value):
    return max(0.0, round(float(value or 0.0), 0))


def _build_sku_level_profiles(hist_df, target_rows, category_name, target_date):
    category = str(category_name or "").strip()
    target_ts = pd.Timestamp(target_date).normalize()
    rows = target_rows.copy()
    store_id = str(rows["门店编码"].iloc[0] or "") if "门店编码" in rows.columns and not rows.empty else ""
    stored_profiles = get_sku_level_profile_map(store_id, category) if store_id and category else {}
    if stored_profiles:
        return {
            str(item.get("sku_key") or ""): stored_profiles.get(str(item.get("商品代码") or "").strip(), {})
            for item in rows.to_dict(orient="records")
        }
    rows["商品代码"] = rows["商品代码"].astype(str).str.strip()
    hist = hist_df.copy()
    hist["日期"] = pd.to_datetime(hist["日期"], errors="coerce").dt.tz_localize(None).dt.normalize()
    hist = hist[(hist["商品类别"].astype(str).str.strip() == category) & (hist["日期"] < target_ts)].copy()
    hist["商品代码"] = hist["商品代码"].astype(str).str.strip()
    hist["当日销售量"] = pd.to_numeric(hist["当日销售量"], errors="coerce").fillna(0.0)

    end_recent = target_ts - pd.Timedelta(days=1)
    recent28_start = end_recent - pd.Timedelta(days=27)
    prev28_end = recent28_start - pd.Timedelta(days=1)
    prev28_start = prev28_end - pd.Timedelta(days=27)
    recent7_start = end_recent - pd.Timedelta(days=6)

    hist_recent28 = hist[(hist["日期"] >= recent28_start) & (hist["日期"] <= end_recent)].copy()
    hist_prev28 = hist[(hist["日期"] >= prev28_start) & (hist["日期"] <= prev28_end)].copy()
    hist_recent7 = hist[(hist["日期"] >= recent7_start) & (hist["日期"] <= end_recent)].copy()

    cat_recent28_total = float(hist_recent28["当日销售量"].sum())
    cat_prev28_total = float(hist_prev28["当日销售量"].sum())

    profiles = []
    for item in rows.to_dict(orient="records"):
        code = str(item.get("商品代码") or "").strip()
        sku_recent28 = hist_recent28[hist_recent28["商品代码"] == code]["当日销售量"].astype(float)
        sku_prev28 = hist_prev28[hist_prev28["商品代码"] == code]["当日销售量"].astype(float)
        sku_recent7 = hist_recent7[hist_recent7["商品代码"] == code]["当日销售量"].astype(float)
        recent28_sum = float(sku_recent28.sum())
        prev28_sum = float(sku_prev28.sum())
        recent7_avg = float(sku_recent7.mean()) if len(sku_recent7) else 0.0
        prev28_avg = float(prev28_sum / 28.0) if prev28_sum > 0 else max(float(recent28_sum / 28.0), 1e-6)
        decay_factor = float(recent7_avg / max(prev28_avg, 1e-6)) if (recent7_avg > 0 or prev28_avg > 0) else 1.0
        share_recent = float(recent28_sum / max(cat_recent28_total, 1e-6)) if cat_recent28_total > 0 else 0.0
        share_prev = float(prev28_sum / max(cat_prev28_total, 1e-6)) if cat_prev28_total > 0 else 0.0
        share_trend = share_recent - share_prev
        profiles.append(
            {
                "sku_key": str(item.get("sku_key") or ""),
                "商品代码": code,
                "category_share": share_recent,
                "decay_factor": decay_factor,
                "share_trend": share_trend,
            }
        )
    prof_df = pd.DataFrame(profiles)
    if prof_df.empty:
        return {}
    prof_df = prof_df.sort_values(["category_share", "decay_factor", "share_trend"], ascending=[False, False, False]).reset_index(drop=True)
    n = len(prof_df)
    cut_a = max(1, math.ceil(n * 0.25))
    cut_b = max(cut_a, math.ceil(n * 0.50))
    cut_c = max(cut_b, math.ceil(n * 0.75))
    levels = []
    for idx, row in prof_df.iterrows():
        rank_pos = idx + 1
        if rank_pos <= cut_a:
            level = "A"
        elif rank_pos <= cut_b:
            level = "B"
        elif rank_pos <= cut_c:
            level = "C"
        else:
            level = "D"
        decay_factor = float(row["decay_factor"] or 0.0)
        if decay_factor < 0.60 and level in ("A", "B"):
            level = chr(ord(level) + 1)
        elif decay_factor < 0.75 and level == "A":
            level = "B"
        elif decay_factor > 1.15 and level in ("C", "D"):
            level = chr(ord(level) - 1)
        if float(row["category_share"] or 0.0) < 0.05 and decay_factor < 0.70:
            level = "D"
        levels.append(level)
    prof_df["sku_level"] = levels
    return {
        str(row["sku_key"]): {
            "SKU等级": str(row["sku_level"]),
            "品类占比": round(float(row["category_share"] or 0.0), 4),
            "衰减系数": round(float(row["decay_factor"] or 0.0), 4),
            "占比趋势": round(float(row["share_trend"] or 0.0), 4),
        }
        for _, row in prof_df.iterrows()
    }


def _apply_factor_to_future_rows(category_future, factor_map, target_date):
    rows = category_future.copy()
    if rows.empty:
        return rows
    rows["预测销售量"] = pd.to_numeric(rows["预测销售量"], errors="coerce").fillna(0.0)
    rows["预测GMV"] = pd.to_numeric(rows.get("预测GMV"), errors="coerce").fillna(0.0)
    rows["商品代码"] = rows["商品代码"].astype(str).str.strip()
    rows["sku_key"] = rows["sku_key"].astype(str)
    rows["调整系数"] = rows["sku_key"].map(lambda k: float(factor_map.get(str(k), 1.0)))
    rows["预测销售量"] = rows["预测销售量"] * rows["调整系数"]
    rows["预测GMV"] = rows["预测GMV"] * rows["调整系数"]
    rows["预测销售量"] = rows["预测销售量"].apply(_clip_round_qty)
    rows["预测GMV"] = rows["预测GMV"].round(2)
    rows["预测日期"] = rows["预测日期"].astype(str)
    rows["day_offset"] = (
        pd.to_datetime(rows["预测日期"], errors="coerce").dt.normalize() - pd.Timestamp(target_date).normalize()
    ).dt.days.add(1).fillna(0).astype(int)
    return rows


def _auto_adjust_category_skus(target_rows, category_future, category_target_gmv, hist_df, target_date):
    rows = target_rows.copy()
    if rows.empty:
        return rows, category_future, []
    category = str(rows["商品类别"].iloc[0] or "").strip()
    profiles = _build_sku_level_profiles(hist_df, rows, category, target_date)
    rows["SKU等级"] = rows["sku_key"].map(lambda k: (profiles.get(str(k)) or {}).get("SKU等级", "D"))
    rows["品类占比"] = rows["sku_key"].map(lambda k: (profiles.get(str(k)) or {}).get("品类占比"))
    rows["衰减系数"] = rows["sku_key"].map(lambda k: (profiles.get(str(k)) or {}).get("衰减系数"))

    rows["预测销售量"] = pd.to_numeric(rows["预测销售量"], errors="coerce").fillna(0.0)
    rows["预测GMV"] = pd.to_numeric(rows["预测GMV"], errors="coerce").fillna(0.0)
    rows["估算均价"] = pd.to_numeric(rows["估算均价"], errors="coerce").fillna(0.0)
    rows["调整后销售量"] = rows["预测销售量"].apply(_clip_round_qty)
    rows["调整后GMV"] = rows["预测GMV"].round(2)
    rows["自动调整系数"] = 1.0
    rows["自动调整类型"] = ""
    rows["自动调整说明"] = ""
    rows["自动调整量"] = 0.0
    rows["自动调整GMV"] = 0.0

    target_total = float(category_target_gmv or 0.0)
    current_total = float(rows["调整后GMV"].sum())
    tolerance = max(target_total, current_total, 1.0) * _SKU_ALIGN_TOLERANCE_PCT
    gap = target_total - current_total
    if abs(gap) <= tolerance:
        future_rows = _apply_factor_to_future_rows(category_future, {}, target_date)
        return rows, future_rows, []

    factor_map = {str(item.get("sku_key") or ""): 1.0 for item in rows.to_dict(orient="records")}
    logs = []

    if gap < 0:
        work = rows.sort_values(
            by=["SKU等级", "品类占比", "衰减系数", "预测GMV"],
            ascending=[False, True, True, True],
        ).copy()
        remaining = abs(gap)
        adjust_type = "decrease"
        for _, item in work.iterrows():
            if remaining <= 0.01:
                break
            sku_key = str(item["sku_key"])
            base_qty = float(item["预测销售量"] or 0.0)
            unit_price = float(item["估算均价"] or 0.0)
            if base_qty <= 0 or unit_price <= 0:
                continue
            level = str(item["SKU等级"] or "D")
            min_qty = _clip_round_qty(base_qty * _SKU_MIN_FACTOR.get(level, 0.0))
            removable_qty = max(0.0, base_qty - min_qty)
            if removable_qty <= 0:
                continue
            reduce_qty = min(removable_qty, math.ceil(remaining / unit_price))
            new_qty = max(min_qty, base_qty - reduce_qty)
            factor = new_qty / base_qty if base_qty > 0 else 1.0
            factor_map[sku_key] = factor
            remaining -= max(0.0, (base_qty - new_qty) * unit_price)
    else:
        work = rows.sort_values(
            by=["SKU等级", "品类占比", "衰减系数", "预测GMV"],
            ascending=[True, False, False, False],
        ).copy()
        remaining = gap
        adjust_type = "increase"
        increase_candidates = []
        pool_size = max(2, min(len(work), math.ceil(len(work) * 0.4)))
        for _, item in work.head(pool_size).iterrows():
            sku_key = str(item["sku_key"])
            base_qty = float(item["预测销售量"] or 0.0)
            unit_price = float(item["估算均价"] or 0.0)
            if base_qty <= 0 or unit_price <= 0:
                continue
            level = str(item["SKU等级"] or "D")
            max_qty = _clip_round_qty(max(base_qty + 1.0, base_qty * _SKU_MAX_FACTOR.get(level, 1.0)))
            addable_qty = max(0.0, max_qty - base_qty)
            if addable_qty <= 0:
                continue
            weight = (
                max(float(item.get("品类占比") or 0.0), 0.01) * 0.6
                + max(float(item.get("衰减系数") or 0.0), 0.01) * 0.4
            )
            increase_candidates.append(
                {
                    "sku_key": sku_key,
                    "base_qty": base_qty,
                    "unit_price": unit_price,
                    "level": level,
                    "max_qty": max_qty,
                    "addable_qty": addable_qty,
                    "weight": weight,
                    "allocated_qty": 0.0,
                }
            )

        total_weight = sum(item["weight"] for item in increase_candidates)
        if total_weight > 0 and remaining > 0.01:
            for item in increase_candidates:
                target_gmv = remaining * (item["weight"] / total_weight)
                target_qty = min(item["addable_qty"], math.floor(target_gmv / max(item["unit_price"], 1e-6)))
                item["allocated_qty"] += max(0.0, target_qty)

        remaining_qty_candidates = [
            item for item in increase_candidates if item["addable_qty"] - item["allocated_qty"] > 0
        ]
        remaining_after_alloc = remaining - sum(item["allocated_qty"] * item["unit_price"] for item in increase_candidates)
        rr_idx = 0
        while remaining_after_alloc > 0.01 and remaining_qty_candidates:
            item = remaining_qty_candidates[rr_idx % len(remaining_qty_candidates)]
            if item["allocated_qty"] + 1 <= item["addable_qty"]:
                item["allocated_qty"] += 1
                remaining_after_alloc -= item["unit_price"]
            remaining_qty_candidates = [
                c for c in increase_candidates if c["addable_qty"] - c["allocated_qty"] > 0
            ]
            rr_idx += 1

        for item in increase_candidates:
            if item["allocated_qty"] <= 0:
                continue
            new_qty = item["base_qty"] + item["allocated_qty"]
            factor_map[item["sku_key"]] = new_qty / item["base_qty"] if item["base_qty"] > 0 else 1.0

    for idx, item in rows.iterrows():
        sku_key = str(item["sku_key"])
        factor = float(factor_map.get(sku_key, 1.0))
        base_qty = float(item["预测销售量"] or 0.0)
        base_gmv = float(item["预测GMV"] or 0.0)
        new_qty = _clip_round_qty(base_qty * factor)
        new_gmv = round(base_gmv * factor, 2)
        delta_qty = round(new_qty - base_qty, 0)
        delta_gmv = round(new_gmv - base_gmv, 2)
        rows.at[idx, "调整后销售量"] = new_qty
        rows.at[idx, "调整后GMV"] = new_gmv
        rows.at[idx, "自动调整系数"] = round(factor, 4)
        rows.at[idx, "自动调整类型"] = adjust_type if abs(factor - 1.0) > 1e-6 else ""
        rows.at[idx, "自动调整量"] = float(delta_qty)
        rows.at[idx, "自动调整GMV"] = float(delta_gmv)
        if abs(factor - 1.0) > 1e-6:
            note = f"{'补量' if adjust_type == 'increase' else '减量'} {abs(int(delta_qty))} 件，{('增加' if delta_gmv >= 0 else '减少')}{abs(delta_gmv):.2f} 元"
            rows.at[idx, "自动调整说明"] = note
            logs.append(
                {
                    "sku_key": sku_key,
                    "商品名称": str(item.get("商品名称") or ""),
                    "商品代码": str(item.get("商品代码") or ""),
                    "商品类别": category,
                    "SKU等级": str(item.get("SKU等级") or ""),
                    "调整类型": adjust_type,
                    "调整前销量": base_qty,
                    "调整后销量": new_qty,
                    "调整量": float(delta_qty),
                    "调整前GMV": base_gmv,
                    "调整后GMV": new_gmv,
                    "调整GMV": float(delta_gmv),
                    "自动调整说明": note,
                }
            )

    final_total = float(rows["调整后GMV"].sum())
    final_gap = round(target_total - final_total, 2)
    if abs(final_gap) >= 0.01 and not rows.empty:
        if final_gap > 0:
            candidate_order = rows.sort_values(
                by=["SKU等级", "自动调整系数", "品类占比", "衰减系数", "估算均价"],
                ascending=[True, True, False, False, True],
            )
        else:
            candidate_order = rows.sort_values(
                by=["SKU等级", "品类占比", "衰减系数", "估算均价"],
                ascending=[False, True, True, True],
            )
        adjusted = False
        for idx in candidate_order.index.tolist():
            unit_price = float(rows.at[idx, "估算均价"] or 0.0)
            if unit_price <= 0:
                continue
            current_qty = float(rows.at[idx, "调整后销售量"] or 0.0)
            level = str(rows.at[idx, "SKU等级"] or "D")
            if final_gap > 0:
                base_qty = float(rows.at[idx, "预测销售量"] or 0.0)
                max_qty = _clip_round_qty(max(base_qty + 1.0, base_qty * _SKU_MAX_FACTOR.get(level, 1.0)))
                if current_qty + 1 > max_qty:
                    continue
                rows.at[idx, "调整后销售量"] = current_qty + 1
                rows.at[idx, "调整后GMV"] = round(float(rows.at[idx, "调整后GMV"] or 0.0) + unit_price, 2)
                rows.at[idx, "自动调整类型"] = rows.at[idx, "自动调整类型"] or "increase"
                rows.at[idx, "自动调整量"] = float(rows.at[idx, "调整后销售量"] - float(rows.at[idx, "预测销售量"] or 0.0))
                rows.at[idx, "自动调整GMV"] = round(float(rows.at[idx, "调整后GMV"] or 0.0) - float(rows.at[idx, "预测GMV"] or 0.0), 2)
                rows.at[idx, "自动调整说明"] = f"{rows.at[idx, '自动调整说明'] or '补量对齐'}；尾差补 1 件"
                adjusted = True
                break
            min_qty = _clip_round_qty(float(rows.at[idx, "预测销售量"] or 0.0) * _SKU_MIN_FACTOR.get(level, 0.0))
            if current_qty - 1 < min_qty:
                continue
            rows.at[idx, "调整后销售量"] = max(0.0, current_qty - 1)
            rows.at[idx, "调整后GMV"] = round(max(0.0, float(rows.at[idx, "调整后GMV"] or 0.0) - unit_price), 2)
            rows.at[idx, "自动调整类型"] = rows.at[idx, "自动调整类型"] or "decrease"
            rows.at[idx, "自动调整量"] = float(rows.at[idx, "调整后销售量"] - float(rows.at[idx, "预测销售量"] or 0.0))
            rows.at[idx, "自动调整GMV"] = round(float(rows.at[idx, "调整后GMV"] or 0.0) - float(rows.at[idx, "预测GMV"] or 0.0), 2)
            rows.at[idx, "自动调整说明"] = f"{rows.at[idx, '自动调整说明'] or '减量对齐'}；尾差减 1 件"
            adjusted = True
            break
        if adjusted:
            final_total = float(rows["调整后GMV"].sum())
            final_gap = round(target_total - final_total, 2)

    for idx, item in rows.iterrows():
        factor = float((float(item.get("调整后销售量") or 0.0) / max(float(item.get("预测销售量") or 0.0), 1e-6)) if float(item.get("预测销售量") or 0.0) > 0 else 1.0)
        rows.at[idx, "自动调整系数"] = round(factor, 4)

    future_factor_map = {
        str(item.get("sku_key") or ""): float(item.get("自动调整系数") or 1.0)
        for item in rows.to_dict(orient="records")
    }
    future_rows = _apply_factor_to_future_rows(category_future, future_factor_map, target_date)
    future_rows["SKU等级"] = future_rows["sku_key"].map(lambda k: (profiles.get(str(k)) or {}).get("SKU等级", "D"))
    return rows, future_rows, logs


def _replace_category_trend_map(trend_map, category_name, new_trend_map):
    category = str(category_name or "").strip()
    next_map = {
        key: value
        for key, value in (trend_map or {}).items()
        if str((value or {}).get("category") or "") != category
    }
    next_map.update(new_trend_map or {})
    return next_map


def _rebuild_order_plan_category_sku(plan_id, category_name):
    plan = get_order_plan(plan_id)
    if not plan:
        raise ValueError("订货单不存在")
    category = str(category_name or "").strip()
    if not category:
        raise ValueError("品类不能为空")
    sku_models, sku_metas, sku_cache = load_sku_assets()
    if not sku_models or not sku_cache:
        raise ValueError("SKU 模型尚未训练，请先在训练页面完成训练")

    target_date = str(plan.get("target_date") or "").strip()
    normalized_store_id = _normalize_store_no(plan.get("store_id"))
    feat_df = supplement_sku_feature_history(
        sku_cache["df"],
        sku_cache["weather_df"],
        sku_cache["holiday_df"],
        target_date=target_date,
    )
    available_horizon = max(int(str(k).replace("t", "")) for k in sku_metas.keys() if str(k).startswith("t"))
    future_result = pipeline.predict_sku_multi_day_v3(
        sku_models,
        sku_metas,
        feat_df,
        sku_cache["weather_df"],
        sku_cache["holiday_df"],
        target_date,
        min(7, available_horizon),
    )
    if future_result is None or future_result.empty:
        raise ValueError("SKU 预测失败")

    future_result = future_result[
        future_result["门店编码"].astype(str).apply(_normalize_store_no) == normalized_store_id
    ].copy()
    # 同周几形态校正：与 SKU 预测页保持一致，修正高阶模型导致的周内倒挂(如周日被抬过周六)
    future_result = apply_sku_weekday_baseline_blend(
        future_result,
        feat_df[feat_df["门店编码"].astype(str).apply(_normalize_store_no) == normalized_store_id],
    )
    future_result = attach_sku_gmv_estimates(future_result, target_date)
    future_result["预测日期"] = future_result["预测日期"].astype(str)
    future_result["商品类别"] = future_result["商品类别"].astype(str).str.strip()

    category_future = future_result[future_result["商品类别"] == category].copy()
    if category_future.empty:
        raise ValueError("该品类没有可用的 SKU 预测结果")

    target_rows = category_future[category_future["预测日期"] == target_date].copy()
    target_rows, category_future, _ = _auto_adjust_category_skus(
        target_rows=target_rows,
        category_future=category_future,
        category_target_gmv=float(next((item["adjusted_gmv"] for item in plan["category_payload"]["rows"] if item["category"] == category), 0.0)),
        hist_df=feat_df[feat_df["门店编码"].astype(str).apply(_normalize_store_no) == normalized_store_id].copy(),
        target_date=target_date,
    )

    category_future = category_future[category_future["预测日期"] != target_date].copy()
    category_future = pd.concat([category_future, target_rows], ignore_index=True, sort=False)
    category_future["预测日期"] = category_future["预测日期"].astype(str)
    category_future["day_offset"] = (
        pd.to_datetime(category_future["预测日期"], errors="coerce").dt.normalize() - pd.Timestamp(target_date).normalize()
    ).dt.days.add(1).fillna(0).astype(int)
    category_future = category_future.sort_values(["预测日期", "预测GMV", "商品名称"], ascending=[True, False, True]).reset_index(drop=True)

    feature_cols_t1 = sku_metas["t1"]["feature_cols"]
    cat_cols = sku_metas["t1"]["cat_cols"]
    trend_map = pipeline.build_sku_trend_map_v2(
        sku_models["t1"],
        feat_df[feat_df["门店编码"].astype(str).apply(_normalize_store_no) == normalized_store_id].copy(),
        target_rows,
        feature_cols_t1,
        cat_cols,
        target_date,
    )

    header = _fetch_order_plan_header(plan_id) or {}
    next_future_rows = _replace_category_records(header.get("sku_future_rows") or [], category, category_future.fillna(0).to_dict(orient="records"))
    next_trend_map = _replace_category_trend_map(header.get("sku_trend_map") or {}, category, trend_map)
    now = datetime.now().isoformat()

    with db.get_engine().begin() as conn:
        conn.execute(
            text("DELETE FROM order_plan_sku_lines WHERE plan_id = :plan_id AND category_name = :category_name"),
            {"plan_id": int(plan_id), "category_name": category},
        )
        conn.execute(
            text("DELETE FROM order_plan_sku_future_lines WHERE plan_id = :plan_id AND category_name = :category_name"),
            {"plan_id": int(plan_id), "category_name": category},
        )
        if not target_rows.empty:
            conn.execute(
                text(
                    """
                    INSERT INTO order_plan_sku_lines (
                        plan_id, category_name, store_id, sku_key, product_code, product_name, unit_price,
                        base_pred_qty, adjusted_qty, base_pred_gmv, adjusted_gmv,
                        recent_avg_qty, last_week_qty, sku_level, category_share, decay_factor,
                        auto_adjust_factor, auto_adjust_type, auto_adjust_note, auto_adjust_delta_qty, auto_adjust_delta_gmv,
                        created_at, updated_at
                    ) VALUES (
                        :plan_id, :category_name, :store_id, :sku_key, :product_code, :product_name, :unit_price,
                        :base_pred_qty, :adjusted_qty, :base_pred_gmv, :adjusted_gmv,
                        :recent_avg_qty, :last_week_qty, :sku_level, :category_share, :decay_factor,
                        :auto_adjust_factor, :auto_adjust_type, :auto_adjust_note, :auto_adjust_delta_qty, :auto_adjust_delta_gmv,
                        :created_at, :updated_at
                    )
                    """
                ),
                [
                    {
                        "plan_id": int(plan_id),
                        "category_name": category,
                        "store_id": str(item.get("门店编码") or normalized_store_id),
                        "sku_key": str(item.get("sku_key") or ""),
                        "product_code": str(item.get("商品代码") or ""),
                        "product_name": str(item.get("商品名称") or ""),
                        "unit_price": float(item.get("估算均价") or 0.0),
                        "base_pred_qty": float(item.get("预测销售量") or 0.0),
                        "adjusted_qty": float(item.get("调整后销售量") or item.get("预测销售量") or 0.0),
                        "base_pred_gmv": float(item.get("原始预测GMV") or item.get("预测GMV") or 0.0),
                        "adjusted_gmv": float(item.get("调整后GMV") or item.get("预测GMV") or 0.0),
                        "recent_avg_qty": _safe_float_or_none(item.get("近7天均销")),
                        "last_week_qty": _safe_float_or_none(item.get("上周同周几")),
                        "sku_level": str(item.get("SKU等级") or ""),
                        "category_share": _safe_float_or_none(item.get("品类占比")),
                        "decay_factor": _safe_float_or_none(item.get("衰减系数")),
                        "auto_adjust_factor": _safe_float_or_none(item.get("自动调整系数")) or 1.0,
                        "auto_adjust_type": str(item.get("自动调整类型") or ""),
                        "auto_adjust_note": str(item.get("自动调整说明") or ""),
                        "auto_adjust_delta_qty": _safe_float_or_none(item.get("自动调整量")) or 0.0,
                        "auto_adjust_delta_gmv": _safe_float_or_none(item.get("自动调整GMV")) or 0.0,
                        "created_at": now,
                        "updated_at": now,
                    }
                    for item in target_rows.to_dict(orient="records")
                    if str(item.get("sku_key") or "").strip()
                ],
            )
        if not category_future.empty:
            conn.execute(
                text(
                    """
                    INSERT INTO order_plan_sku_future_lines (
                        plan_id, category_name, store_id, sku_key, product_code, product_name,
                        predict_date, forecast_qty, forecast_gmv, base_forecast_gmv,
                        unit_price, recent_avg_qty, last_week_qty, day_offset, created_at, updated_at
                    ) VALUES (
                        :plan_id, :category_name, :store_id, :sku_key, :product_code, :product_name,
                        :predict_date, :forecast_qty, :forecast_gmv, :base_forecast_gmv,
                        :unit_price, :recent_avg_qty, :last_week_qty, :day_offset, :created_at, :updated_at
                    )
                    """
                ),
                [
                    {
                        "plan_id": int(plan_id),
                        "category_name": category,
                        "store_id": str(item.get("门店编码") or normalized_store_id),
                        "sku_key": str(item.get("sku_key") or ""),
                        "product_code": str(item.get("商品代码") or ""),
                        "product_name": str(item.get("商品名称") or ""),
                        "predict_date": str(item.get("预测日期") or ""),
                        "forecast_qty": float(item.get("预测销售量") or 0.0),
                        "forecast_gmv": float(item.get("预测GMV")) if item.get("预测GMV") is not None else None,
                        "base_forecast_gmv": float(item.get("原始预测GMV")) if item.get("原始预测GMV") is not None else None,
                        "unit_price": float(item.get("估算均价")) if item.get("估算均价") is not None else None,
                        "recent_avg_qty": _safe_float_or_none(item.get("近7天均销")),
                        "last_week_qty": _safe_float_or_none(item.get("上周同周几")),
                        "day_offset": int(item.get("day_offset") or 0),
                        "created_at": now,
                        "updated_at": now,
                    }
                    for item in category_future.to_dict(orient="records")
                    if str(item.get("sku_key") or "").strip() and str(item.get("预测日期") or "").strip()
                ],
            )
        conn.execute(
            text(
                """
                UPDATE order_plan_header
                SET sku_future_rows_json = :sku_future_rows_json,
                    sku_trend_map_json = :sku_trend_map_json,
                    updated_at = :updated_at
                WHERE id = :id
                """
            ),
            {
                "id": int(plan_id),
                "sku_future_rows_json": _json_dumps(next_future_rows),
                "sku_trend_map_json": _json_dumps(next_trend_map),
                "updated_at": now,
            },
        )

    _refresh_order_plan_totals(plan_id)
    return get_order_plan(plan_id)


def adjust_order_plan_category(plan_id, category_name, scale_pct):
    plan = get_order_plan(plan_id)
    if not plan:
        raise ValueError("订货单不存在")
    category = str(category_name or "").strip()
    if not category:
        raise ValueError("品类不能为空")
    current = next((item for item in plan["category_payload"]["rows"] if item["category"] == category), None)
    if not current:
        raise ValueError("品类不存在")
    factor = 1.0 + float(scale_pct) / 100.0
    new_value = max(0.0, round(float(current["adjusted_gmv"]) * factor, 2))
    now = datetime.now().isoformat()
    db.exec(
        """
        UPDATE order_plan_category_lines
        SET adjusted_gmv = :adjusted_gmv, updated_at = :updated_at
        WHERE plan_id = :plan_id AND category_name = :category_name
        """,
        {
            "plan_id": int(plan_id),
            "category_name": category,
            "adjusted_gmv": new_value,
            "updated_at": now,
        },
    )
    _refresh_order_plan_totals(plan_id)
    return _rebuild_order_plan_category_sku(plan_id, category)


def apply_order_plan_category_adjustments(plan_id, adjustments):
    plan = get_order_plan(plan_id)
    if not plan:
        raise ValueError("订货单不存在")
    rows = plan["category_payload"]["rows"] or []
    if not rows:
        raise ValueError("品类数据不存在")

    normalized = {}
    for item in adjustments or []:
        category = str((item or {}).get("category_name") or "").strip()
        if not category:
            continue
        if (item or {}).get("adjusted_gmv") is None:
            continue
        normalized[category] = max(0.0, round(float(item["adjusted_gmv"]), 2))
    if not normalized:
        return plan

    existing_categories = {str(item.get("category") or "").strip() for item in rows}
    invalid_categories = [category for category in normalized if category not in existing_categories]
    if invalid_categories:
        raise ValueError(f"品类不存在：{invalid_categories[0]}")

    now = datetime.now().isoformat()
    with db.get_engine().begin() as conn:
        conn.execute(
            text(
                """
                UPDATE order_plan_category_lines
                SET adjusted_gmv = :adjusted_gmv, updated_at = :updated_at
                WHERE plan_id = :plan_id AND category_name = :category_name
                """
            ),
            [
                {
                    "plan_id": int(plan_id),
                    "category_name": category,
                    "adjusted_gmv": adjusted_gmv,
                    "updated_at": now,
                }
                for category, adjusted_gmv in normalized.items()
            ],
        )

    _refresh_order_plan_totals(plan_id)
    for category in normalized:
        _rebuild_order_plan_category_sku(plan_id, category)
    return get_order_plan(plan_id)


def adjust_order_plan_sku(plan_id, sku_key, scale_pct):
    plan = get_order_plan(plan_id)
    if not plan:
        raise ValueError("订货单不存在")
    target = next((item for item in plan["sku_rows"] if item["sku_key"] == str(sku_key or "")), None)
    if not target:
        raise ValueError("SKU 不存在")
    factor = 1.0 + float(scale_pct) / 100.0
    unit_price = float(target["估算均价"] or 0.0)
    base_adjusted_qty = float(target["调整后销售量"] or 0.0)
    new_qty = max(0.0, round(base_adjusted_qty * factor, 0))
    new_gmv = round(new_qty * unit_price, 2) if unit_price > 0 else max(0.0, round(float(target["调整后GMV"]) * factor, 2))
    now = datetime.now().isoformat()
    db.exec(
        """
        UPDATE order_plan_sku_lines
        SET adjusted_qty = :adjusted_qty,
            adjusted_gmv = :adjusted_gmv,
            auto_adjust_factor = :auto_adjust_factor,
            auto_adjust_type = :auto_adjust_type,
            auto_adjust_note = :auto_adjust_note,
            auto_adjust_delta_qty = :auto_adjust_delta_qty,
            auto_adjust_delta_gmv = :auto_adjust_delta_gmv,
            updated_at = :updated_at
        WHERE plan_id = :plan_id AND sku_key = :sku_key
        """,
        {
            "plan_id": int(plan_id),
            "sku_key": str(sku_key),
            "adjusted_qty": new_qty,
            "adjusted_gmv": new_gmv,
            "auto_adjust_factor": round((new_qty / max(float(target["预测销售量"] or 0.0), 1e-6)) if float(target["预测销售量"] or 0.0) > 0 else 1.0, 4),
            "auto_adjust_type": "manual",
            "auto_adjust_note": f"手动调整 {scale_pct:+.0f}%",
            "auto_adjust_delta_qty": float(new_qty - float(target["预测销售量"] or 0.0)),
            "auto_adjust_delta_gmv": float(new_gmv - float(target["原始预测GMV"] or target["预测GMV"] or 0.0)),
            "updated_at": now,
        },
    )
    future_factor = (new_qty / max(base_adjusted_qty, 1e-6)) if base_adjusted_qty > 0 else 1.0
    future_rows = _fetch_order_plan_sku_future_lines(plan_id)
    updated_future_rows = []
    for item in future_rows:
        if str(item.get("sku_key") or "") != str(sku_key):
            updated_future_rows.append(item)
            continue
        next_item = dict(item)
        next_item["预测销售量"] = _clip_round_qty(float(item.get("预测销售量") or 0.0) * future_factor)
        if item.get("预测GMV") is not None:
            next_item["预测GMV"] = round(float(item.get("预测GMV") or 0.0) * future_factor, 2)
        updated_future_rows.append(next_item)
    with db.get_engine().begin() as conn:
        conn.execute(
            text(
                """
                UPDATE order_plan_sku_future_lines
                SET forecast_qty = :forecast_qty,
                    forecast_gmv = :forecast_gmv,
                    updated_at = :updated_at
                WHERE plan_id = :plan_id AND sku_key = :sku_key AND predict_date = :predict_date
                """
            ),
            [
                {
                    "plan_id": int(plan_id),
                    "sku_key": str(item.get("sku_key") or ""),
                    "predict_date": str(item.get("预测日期") or ""),
                    "forecast_qty": float(item.get("预测销售量") or 0.0),
                    "forecast_gmv": float(item.get("预测GMV")) if item.get("预测GMV") is not None else None,
                    "updated_at": now,
                }
                for item in updated_future_rows
                if str(item.get("sku_key") or "") == str(sku_key)
            ],
        )
        conn.execute(
            text(
                """
                UPDATE order_plan_header
                SET sku_future_rows_json = :sku_future_rows_json, updated_at = :updated_at
                WHERE id = :id
                """
            ),
            {
                "id": int(plan_id),
                "sku_future_rows_json": _json_dumps(updated_future_rows),
                "updated_at": now,
            },
        )
    return get_order_plan(plan_id)


def remove_product_from_order_plan(plan_id, product_code):
    plan = get_order_plan(plan_id)
    if not plan:
        raise ValueError("订货单不存在")
    code = str(product_code or "").strip()
    if not code:
        raise ValueError("商品代码不能为空")

    matched_rows = [item for item in plan["sku_rows"] if str(item.get("商品代码") or "").strip() == code]
    if not matched_rows:
        return plan

    header = _fetch_order_plan_header(plan_id) or {}
    next_future_rows = [
        item
        for item in (header.get("sku_future_rows") or [])
        if str(item.get("商品代码") or "").strip() != code
    ]
    next_trend_map = {
        key: value
        for key, value in (header.get("sku_trend_map") or {}).items()
        if str((value or {}).get("sku_code") or "").strip() != code
    }
    now = datetime.now().isoformat()

    with db.get_engine().begin() as conn:
        conn.execute(
            text("DELETE FROM order_plan_sku_lines WHERE plan_id = :plan_id AND product_code = :product_code"),
            {"plan_id": int(plan_id), "product_code": code},
        )
        conn.execute(
            text("DELETE FROM order_plan_sku_future_lines WHERE plan_id = :plan_id AND product_code = :product_code"),
            {"plan_id": int(plan_id), "product_code": code},
        )
        conn.execute(
            text(
                """
                UPDATE order_plan_header
                SET sku_future_rows_json = :sku_future_rows_json,
                    sku_trend_map_json = :sku_trend_map_json,
                    updated_at = :updated_at
                WHERE id = :id
                """
            ),
            {
                "id": int(plan_id),
                "sku_future_rows_json": _json_dumps(next_future_rows),
                "sku_trend_map_json": _json_dumps(next_trend_map),
                "updated_at": now,
            },
        )

    return get_order_plan(plan_id)


def build_order_recommendation(plan_id):
    plan = get_order_plan(plan_id)
    if not plan:
        raise ValueError("订货单不存在")

    product_map = {
        str(item.get("product_code") or "").strip(): item
        for item in list_product_master(sync_with_sources=False)
        if str(item.get("product_code") or "").strip()
    }
    future_rows = plan.get("sku_future_rows") or []
    future_map = {}
    for item in future_rows:
        code = str(item.get("商品代码") or "").strip()
        predict_date = str(item.get("预测日期") or "").strip()
        if not code or not predict_date:
            continue
        future_map.setdefault(code, []).append(item)
    for code in future_map:
        future_map[code].sort(key=lambda item: str(item.get("预测日期") or ""))
    adjusted_target_qty_map = {
        str(item.get("商品代码") or "").strip(): float(item.get("调整后销售量") or item.get("预测销售量") or 0.0)
        for item in (plan.get("sku_rows") or [])
        if str(item.get("商品代码") or "").strip()
    }

    target_date_raw = str(plan.get("target_date") or "").strip()
    try:
        base_order_dt = datetime.fromisoformat(str(plan.get("created_at") or "").strip())
    except Exception:
        base_order_dt = datetime.now()
    base_order_dt = base_order_dt.replace(hour=0, minute=0, second=0, microsecond=0)

    rows = []
    for item in plan.get("sku_rows") or []:
        code = str(item.get("商品代码") or "").strip()
        config = product_map.get(code, {})
        delivery_cycle_days = max(1, int(config.get("delivery_cycle_days") or 1))
        safety_stock = max(0.0, float(config.get("safety_stock") or 0.0))
        current_stock = max(0.0, float(config.get("current_stock") or 0.0))
        must_order_by_case = bool(config.get("must_order_by_case"))
        case_pack_size = max(1.0, float(config.get("case_pack_size") or 1.0))
        horizon_rows = future_map.get(code) or []
        order_dt = base_order_dt
        desired_target_dt = order_dt + pd.Timedelta(days=delivery_cycle_days)
        desired_target_date = desired_target_dt.strftime("%Y-%m-%d")
        target_row = next((row for row in horizon_rows if str(row.get("预测日期") or "") == desired_target_date), None)
        order_weekday = int(order_dt.isoweekday())
        delivery_template_id = config.get("delivery_template_id")
        delivery_template = get_delivery_template(delivery_template_id) if delivery_template_id else None
        template_cover_days = []
        if delivery_template:
            template_cover_days = list((delivery_template.get("rules") or {}).get(str(order_weekday), []) or [])
        coverage_rows = []
        is_non_order_day = bool(delivery_template) and not template_cover_days
        if template_cover_days:
            expected = template_cover_days[:]
            for row in horizon_rows:
                try:
                    predict_weekday = datetime.strptime(str(row.get("预测日期") or ""), "%Y-%m-%d").isoweekday()
                except Exception:
                    continue
                if expected and predict_weekday == expected[0]:
                    coverage_rows.append(row)
                    expected.pop(0)
                if not expected:
                    break
        elif not delivery_template and target_row:
            coverage_rows = [target_row]
        if not coverage_rows and not is_non_order_day:
            coverage_rows = [{"预测日期": desired_target_date, "预测销售量": item.get("调整后销售量") or item.get("预测销售量") or 0}]
        normalized_rows = []
        for row in coverage_rows:
            next_row = dict(row)
            if str(next_row.get("预测日期") or "") == target_date_raw and code in adjusted_target_qty_map:
                next_row["预测销售量"] = adjusted_target_qty_map[code]
            normalized_rows.append(next_row)
        coverage_rows = normalized_rows
        coverage_qty = round(sum(float(row.get("预测销售量") or 0.0) for row in coverage_rows), 2)
        if is_non_order_day:
            raw_order_qty = 0.0
            recommended_qty = 0.0
        else:
            raw_order_qty = max(0.0, round(coverage_qty + safety_stock - current_stock, 2))
            recommended_qty = raw_order_qty
            if must_order_by_case:
                recommended_qty = 0.0 if raw_order_qty <= 0 else float(math.ceil(raw_order_qty / case_pack_size) * case_pack_size)
            recommended_qty = round(recommended_qty, 2)
        if is_non_order_day:
            base_expr = f"当前为{delivery_template.get('template_name') or '模板'}的非订货日，建议订货 0"
        elif template_cover_days:
            cover_label = "、".join(f"周{'一二三四五六日'[day - 1]}" for day in template_cover_days)
            base_expr = f"提前{delivery_cycle_days}天下单，模板覆盖日({cover_label})预测 {coverage_qty:g} + 安全库存 {safety_stock:g} - 当前库存 {current_stock:g} = {raw_order_qty:g}"
        else:
            base_expr = f"提前{delivery_cycle_days}天下单，按目标销售日 {desired_target_date} 预测 {coverage_qty:g} + 安全库存 {safety_stock:g} - 当前库存 {current_stock:g} = {raw_order_qty:g}"
        explain = base_expr if is_non_order_day else (
            f"{base_expr}，按箱规 {case_pack_size:g} 向上取整，建议订货 {recommended_qty:g}"
            if must_order_by_case else
            f"{base_expr}，无需按箱规取整，建议订货 {recommended_qty:g}"
        )
        rows.append(
            {
                "sku_key": item.get("sku_key"),
                "product_code": code,
                "product_name": str(item.get("商品名称") or code),
                "category_name": str(item.get("商品类别") or ""),
                "delivery_cycle_days": delivery_cycle_days,
                "order_date": order_dt.date().isoformat() if order_dt else "",
                "target_forecast_date": desired_target_date,
                "delivery_template_id": int(delivery_template["id"]) if delivery_template else None,
                "delivery_template_name": str(delivery_template.get("template_name") or "") if delivery_template else "",
                "must_order_by_case": must_order_by_case,
                "case_pack_size": case_pack_size,
                "safety_stock": safety_stock,
                "current_stock": current_stock,
                "coverage_qty": coverage_qty,
                "raw_order_qty": raw_order_qty,
                "recommended_qty": recommended_qty,
                "coverage_rows": [
                    {
                        "predict_date": str(row.get("预测日期") or ""),
                        "forecast_qty": round(float(row.get("预测销售量") or 0.0), 2),
                    }
                    for row in coverage_rows
                ],
                "explain_text": explain,
            }
        )

    rows.sort(key=lambda item: (item["category_name"], -float(item["recommended_qty"]), item["product_name"]))
    return {
        "plan_id": plan["id"],
        "store_id": plan["store_id"],
        "target_date": plan["target_date"],
        "status": plan["status"],
        "rows": rows,
        "summary": {
            "sku_count": len(rows),
            "total_recommended_qty": round(sum(float(item["recommended_qty"]) for item in rows), 2),
            "case_rule_count": sum(1 for item in rows if item["must_order_by_case"]),
        },
    }


def confirm_order_plan(plan_id):
    plan = get_order_plan(plan_id)
    if not plan:
        raise ValueError("订货单不存在")
    now = datetime.now().isoformat()
    db.exec(
        "UPDATE order_plan_header SET status = 'confirmed', updated_at = :updated_at WHERE id = :id",
        {"id": int(plan_id), "updated_at": now},
    )
    return get_order_plan(plan_id)


def init_prediction_db():
    db.exec(
        """
        CREATE TABLE IF NOT EXISTS store_predictions (
            id INT AUTO_INCREMENT PRIMARY KEY,
            store_id TEXT NOT NULL,
            predicted_for_date TEXT NOT NULL,
            base_pred DOUBLE NOT NULL,
            created_at TEXT NOT NULL,
            model_trained_at TEXT
        )
        """
    )
    try:
        db.exec(
            "CREATE INDEX idx_store_predictions_store_date ON store_predictions (store_id, predicted_for_date, created_at)"
        )
    except Exception:
        pass


def save_prediction_snapshot(store_id, predicted_for_date, base_pred, model_trained_at=None):
    if store_id is None or predicted_for_date is None or base_pred is None:
        return
    init_prediction_db()
    db.exec(
        "INSERT INTO store_predictions (store_id, predicted_for_date, base_pred, created_at, model_trained_at) "
        "VALUES (:sid, :pfd, :bp, :ca, :mta)",
        {
            "sid": str(store_id),
            "pfd": str(predicted_for_date),
            "bp": float(base_pred),
            "ca": datetime.now().isoformat(),
            "mta": model_trained_at,
        },
    )


def init_prediction_workspace_db():
    db.exec(
        """
        CREATE TABLE IF NOT EXISTS prediction_workspaces (
            id INT AUTO_INCREMENT PRIMARY KEY,
            store_id TEXT NOT NULL,
            target_date TEXT NOT NULL,
            confirmed_total DOUBLE NOT NULL,
            today_sales DOUBLE,
            tomorrow_holiday TEXT,
            category_payload_json LONGTEXT NOT NULL,
            sku_rows_json LONGTEXT NOT NULL,
            sku_future_rows_json LONGTEXT NOT NULL,
            sku_trend_map_json LONGTEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    try:
        db.exec(
            "CREATE INDEX idx_prediction_workspaces_store_date ON prediction_workspaces (store_id(50), target_date(20), created_at)"
        )
    except Exception:
        pass


def _json_dumps(data):
    return json.dumps(data, ensure_ascii=False)


def _json_loads(raw, default):
    if raw in (None, ""):
        return default
    try:
        return json.loads(raw)
    except Exception:
        return default


def save_prediction_workspace(
    store_id,
    target_date,
    confirmed_total,
    today_sales,
    tomorrow_holiday,
    category_payload,
    sku_rows,
    sku_future_rows,
    sku_trend_map,
):
    init_prediction_workspace_db()
    payload = {
        "sid": str(store_id),
        "td": str(target_date),
        "ct": float(confirmed_total),
        "ts": float(today_sales) if today_sales is not None else None,
        "th": str(tomorrow_holiday or ""),
        "category_json": _json_dumps(category_payload or {}),
        "sku_rows_json": _json_dumps(sku_rows or []),
        "sku_future_rows_json": _json_dumps(sku_future_rows or []),
        "sku_trend_map_json": _json_dumps(sku_trend_map or {}),
        "ca": datetime.now().isoformat(),
    }
    with db.get_engine().begin() as conn:
        result = conn.execute(
            text(
                """
                INSERT INTO prediction_workspaces (
                    store_id, target_date, confirmed_total, today_sales, tomorrow_holiday,
                    category_payload_json, sku_rows_json, sku_future_rows_json, sku_trend_map_json, created_at
                ) VALUES (
                    :sid, :td, :ct, :ts, :th,
                    :category_json, :sku_rows_json, :sku_future_rows_json, :sku_trend_map_json, :ca
                )
                """
            ),
            payload,
        )
        workspace_id = int(result.lastrowid)
    return workspace_id


def get_prediction_workspace(workspace_id):
    init_prediction_workspace_db()
    row = db.fetchone(
        """
        SELECT
            id, store_id, target_date, confirmed_total, today_sales, tomorrow_holiday,
            category_payload_json, sku_rows_json, sku_future_rows_json, sku_trend_map_json, created_at
        FROM prediction_workspaces
        WHERE id = :id
        LIMIT 1
        """,
        {"id": int(workspace_id)},
    )
    if not row:
        return None
    return {
        "id": int(row[0]),
        "store_id": str(row[1] or ""),
        "target_date": str(row[2] or ""),
        "confirmed_total": float(row[3] or 0.0),
        "today_sales": float(row[4]) if row[4] is not None else None,
        "tomorrow_holiday": str(row[5] or ""),
        "category_payload": _json_loads(row[6], {}),
        "sku_rows": _json_loads(row[7], []),
        "sku_future_rows": _json_loads(row[8], []),
        "sku_trend_map": _json_loads(row[9], {}),
        "created_at": str(row[10] or ""),
    }


def build_prediction_workspace(store_id, confirmed_total, target_date, today_sales=None, tomorrow_holiday=None):
    normalized_store_id = _normalize_store_no(store_id)
    holiday_adjustment = get_holiday_adjustment(target_date)
    category_model, category_meta, category_cache = load_category_assets()
    if not category_model or not category_cache:
        raise ValueError("品类模型尚未训练，请先在训练页面完成训练")
    sku_models, sku_metas, sku_cache = load_sku_assets()
    if not sku_models or not sku_cache:
        raise ValueError("SKU 模型尚未训练，请先在训练页面完成训练")

    category_payload = pipeline.make_category_forecast_payload(
        model=category_model,
        meta=category_meta,
        cache=category_cache,
        store_id=normalized_store_id,
        predicted_store_sales=float(confirmed_total),
        target_date=target_date,
    )
    if not category_payload:
        raise ValueError("品类预测失败")
    category_payload["holiday_adjustment"] = holiday_adjustment

    feat_df = supplement_sku_feature_history(
        sku_cache["df"],
        sku_cache["weather_df"],
        sku_cache["holiday_df"],
        target_date=target_date,
    )
    available_horizon = max(int(str(k).replace("t", "")) for k in sku_metas.keys() if str(k).startswith("t"))
    future_result = pipeline.predict_sku_multi_day_v3(
        sku_models,
        sku_metas,
        feat_df,
        sku_cache["weather_df"],
        sku_cache["holiday_df"],
        target_date,
        min(7, available_horizon),
    )
    if future_result is None or future_result.empty:
        raise ValueError("SKU 预测失败")

    future_result = future_result[
        future_result["门店编码"].astype(str).apply(_normalize_store_no) == normalized_store_id
    ].copy()
    # 同周几形态校正：与 SKU 预测页保持一致，修正高阶模型导致的周内倒挂(如周日被抬过周六)
    future_result = apply_sku_weekday_baseline_blend(
        future_result,
        feat_df[feat_df["门店编码"].astype(str).apply(_normalize_store_no) == normalized_store_id],
    )
    future_result = attach_sku_gmv_estimates(future_result, target_date)

    target_rows = future_result[future_result["预测日期"].astype(str) == str(target_date)].copy()
    allowed_categories = get_predict_enabled_categories()
    if allowed_categories:
        target_rows = target_rows[target_rows["商品类别"].astype(str).isin(allowed_categories)].copy()
        future_result = future_result[future_result["商品类别"].astype(str).isin(allowed_categories)].copy()

    store_hist_df = feat_df[feat_df["门店编码"].astype(str).apply(_normalize_store_no) == normalized_store_id].copy()
    target_rows_parts = []
    future_parts = []
    for item in (category_payload.get("rows") or []):
        category_name = str(item.get("category") or "").strip()
        if not category_name:
            continue
        cat_target_rows = target_rows[target_rows["商品类别"].astype(str).str.strip() == category_name].copy()
        cat_future_rows = future_result[future_result["商品类别"].astype(str).str.strip() == category_name].copy()
        if cat_target_rows.empty:
            continue
        adjusted_target_rows, adjusted_future_rows, _ = _auto_adjust_category_skus(
            target_rows=cat_target_rows,
            category_future=cat_future_rows,
            category_target_gmv=float(item.get("forecast_gmv") or 0.0),
            hist_df=store_hist_df,
            target_date=target_date,
        )
        target_rows_parts.append(adjusted_target_rows)
        future_parts.append(adjusted_future_rows)
    if target_rows_parts:
        target_rows = pd.concat(target_rows_parts, ignore_index=True, sort=False)
    if future_parts:
        future_result = pd.concat(future_parts, ignore_index=True, sort=False)

    feature_cols_t1 = sku_metas["t1"]["feature_cols"]
    cat_cols = sku_metas["t1"]["cat_cols"]
    trend_map = pipeline.build_sku_trend_map_v2(
        sku_models["t1"],
        store_hist_df,
        target_rows,
        feature_cols_t1,
        cat_cols,
        target_date,
    )
    for item in (category_payload.get("trend_map") or {}).values():
        item["holiday_adjustment"] = holiday_adjustment
    for item in (trend_map or {}).values():
        item["holiday_adjustment"] = holiday_adjustment

    workspace_id = save_prediction_workspace(
        store_id=normalized_store_id,
        target_date=target_date,
        confirmed_total=confirmed_total,
        today_sales=today_sales,
        tomorrow_holiday=tomorrow_holiday,
        category_payload=category_payload,
        sku_rows=target_rows.fillna(0).to_dict(orient="records"),
        sku_future_rows=future_result.fillna(0).to_dict(orient="records"),
        sku_trend_map=trend_map,
    )
    return get_prediction_workspace(workspace_id)


def init_annotation_db():
    db.exec(
        """
        CREATE TABLE IF NOT EXISTS sales_annotations (
            id INT AUTO_INCREMENT PRIMARY KEY,
            store_id TEXT NOT NULL,
            sale_date TEXT NOT NULL,
            actual DOUBLE,
            pred DOUBLE,
            error_pct DOUBLE,
            reason TEXT NOT NULL,
            note TEXT,
            created_at TEXT NOT NULL,
            UNIQUE KEY uq_store_date (store_id(50), sale_date(20))
        )
        """
    )
    try:
        db.exec("CREATE INDEX idx_sales_annotations_store_date ON sales_annotations (store_id(50), sale_date(20))")
    except Exception:
        pass


def fetch_existing_annotation_dates(store_id, dates):
    if not dates:
        return set()
    init_annotation_db()
    rows = db.fetchall_in(
        "SELECT sale_date FROM sales_annotations WHERE store_id = :sid AND sale_date IN :dates",
        {"sid": str(store_id)},
        "dates",
        list(dates),
    )
    return {r[0] for r in rows}


def compute_pending_anomalies(store_id, payload, lookback_days=7, threshold=0.10):
    actual_sales = payload.get("actual_sales")
    pred_sales = payload.get("y_pred_recent")
    dates = payload.get("dates_recent")
    if not actual_sales or not pred_sales or not dates:
        return []
    recent_dates = dates[-lookback_days:]
    recent_actual = actual_sales[-lookback_days:]
    recent_pred = pred_sales[-lookback_days:]
    existing = fetch_existing_annotation_dates(store_id, recent_dates)

    pending = []
    for d, a, p in zip(recent_dates, recent_actual, recent_pred):
        if d in existing:
            continue
        if a is None or p is None:
            continue
        try:
            a_val = float(a)
            p_val = float(p)
        except Exception:
            continue
        if a_val <= 0:
            continue
        err_pct = abs(a_val - p_val) / a_val
        if err_pct >= threshold:
            pending.append({"date": d, "actual": round(a_val, 2), "pred": round(p_val, 2), "error_pct": round(err_pct * 100, 2)})
    return pending


def get_llm_advice(payload, holiday_df):
    deepseek_api_key = get_deepseek_api_key()
    if not deepseek_api_key:
        return None, "未配置 DeepSeek API Key"
    try:
        recent = []
        for d, a, p in zip(payload["dates_recent"], payload["y_recent"], payload["y_pred_recent"]):
            recent.append({"date": d, "actual": a, "pred": p, "error": a - p})

        holiday_df2 = holiday_df.copy()
        holiday_df2["日期"] = holiday_df2["日期"].dt.tz_localize(None)
        recent_dates = set(payload["dates_recent"])
        holiday_rows = holiday_df2[holiday_df2["日期"].dt.strftime("%Y-%m-%d").isin(recent_dates)]
        recent_holiday_notes = [
            {"date": r["日期"].strftime("%Y-%m-%d"), "factor": r["节假日因素"]}
            for _, r in holiday_rows.iterrows()
            if str(r["节假日因素"]) != "普通日"
        ]
        target_date = str(payload.get("tomorrow_date") or "")
        if not target_date:
            target_date = (pd.Timestamp(payload["dates_recent"][-1]).normalize() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        history_floor = (pd.Timestamp(target_date).normalize() - pd.Timedelta(days=730)).strftime("%Y-%m-%d")
        cal_start = min(min(payload["dates_recent"]) if payload.get("dates_recent") else target_date, history_floor)
        cal_end = (pd.Timestamp(target_date).normalize() + pd.Timedelta(days=14)).strftime("%Y-%m-%d")
        calendar_df = _build_llm_holiday_calendar(holiday_df2, cal_start, cal_end)
        upcoming_holiday_notes = _serialize_upcoming_holidays(calendar_df, target_date, horizon_days=14)
        similar_holiday_windows = _serialize_similar_holiday_windows(
            store_id=payload.get("store_id"),
            target_date=target_date,
            calendar_df=calendar_df,
            max_groups=3,
            window_radius=2,
        )
        holiday_context = {
            "recent_holidays": recent_holiday_notes,
            "upcoming_holidays": upcoming_holiday_notes,
            "similar_holiday_windows": similar_holiday_windows,
        }
        prompt_template = get_llm_prompt_template()
        prompt_vars = {
            "recent_days": len(recent),
            "recent_json": json.dumps(recent, ensure_ascii=False),
            "holiday_json": json.dumps(holiday_context, ensure_ascii=False),
        }
        try:
            prompt_content = prompt_template.format(**prompt_vars)
        except Exception:
            prompt_content = DEFAULT_LLM_PROMPT_TEMPLATE.format(**prompt_vars)
        prompt_content += (
            "\n\n补充要求：\n"
            f"1) 明确关注目标预测日期 {target_date} 以及之后14天内可能到来的节假日、调休日。\n"
            "2) 如果节假日因素中给了 similar_holiday_windows，请把这些相似节假日的前后销售变化当作重点参考。\n"
            "3) 若未来节日临近，请明确提醒门店提前备货或谨慎看待预测值。\n"
            "4) 返回内容请比之前更完整，控制在 6 到 8 句话。\n"
            "5) 请尽量按下面结构输出：\n"
            "   - 总体判断：预测可靠度如何。\n"
            "   - 未来节日提醒：未来14天有什么节假日/调休，会不会影响销量。\n"
            "   - 历史参考：是否找到了相似节假日样本；如果找到了，明确写出参考了哪些日期。\n"
            "   - 经营建议：门店接下来该怎么备货或看待预测。\n"
            "6) 如果没有找到相似节假日样本，也请明确说“历史上暂无足够相似节假日样本”。"
        )

        res = requests.post(
            f"{DEEPSEEK_BASE_URL}/v1/chat/completions",
            headers={"Authorization": f"Bearer {deepseek_api_key}"},
            json={"model": DEEPSEEK_MODEL, "messages": [{"role": "user", "content": prompt_content}], "temperature": 0.2},
            timeout=20,
        )
        res.raise_for_status()
        content = res.json()["choices"][0]["message"]["content"].strip()
        if not content:
            return None, "AI 返回内容为空"
        return content, None
    except Exception as exc:
        return None, f"AI 解读生成失败：{exc}"


def _extract_json_object(text):
    raw = str(text or "").strip()
    if not raw:
        raise ValueError("AI 返回内容为空")
    try:
        return json.loads(raw)
    except Exception:
        pass
    decoder = json.JSONDecoder()
    for start in [m.start() for m in re.finditer(r"\{", raw)]:
        try:
            obj, _ = decoder.raw_decode(raw[start:])
            return obj
        except Exception:
            continue
    match = re.search(r"\{[\s\S]*\}", raw)
    if not match:
        raise ValueError("AI 返回格式不是有效 JSON")
    return json.loads(match.group(0))


def _repair_category_audit_json(raw_content, deepseek_api_key):
    repair_prompt = (
        "请把下面这段内容修复成严格合法的 JSON。"
        "不要补充解释，不要输出 markdown，只返回一个 JSON 对象。"
        "JSON 结构必须是 {\"items\":[{\"category\":\"品类名\",\"verdict\":\"合理\",\"detail\":\"说明\"}]}\n\n"
        f"原始内容：\n{raw_content}"
    )
    res = requests.post(
        f"{DEEPSEEK_BASE_URL}/v1/chat/completions",
        headers={"Authorization": f"Bearer {deepseek_api_key}"},
        json={
            "model": DEEPSEEK_MODEL,
            "messages": [{"role": "user", "content": repair_prompt}],
            "temperature": 0,
            "max_tokens": 2200,
        },
        timeout=(10, 45),
    )
    res.raise_for_status()
    repaired = res.json()["choices"][0]["message"]["content"].strip()
    return _extract_json_object(repaired)


def _safe_chinese_calendar_detail(target_date):
    day = pd.Timestamp(target_date).date()
    if _chinese_calendar is None:
        return {
            "is_holiday": False,
            "is_workday": day.weekday() < 5,
            "holiday_name": "",
        }
    try:
        is_holiday, holiday_name = _chinese_calendar.get_holiday_detail(day)
    except Exception:
        is_holiday = False
        holiday_name = ""
    try:
        is_workday = bool(_chinese_calendar.is_workday(day))
    except Exception:
        is_workday = day.weekday() < 5
    return {
        "is_holiday": bool(is_holiday),
        "is_workday": bool(is_workday),
        "holiday_name": str(holiday_name or "").strip(),
    }


def _build_llm_holiday_calendar(holiday_df, start_date, end_date):
    start_ts = pd.Timestamp(start_date).normalize()
    end_ts = pd.Timestamp(end_date).normalize()
    dates = pd.date_range(start=start_ts, end=end_ts, freq="D").normalize()
    local_map = {}
    if holiday_df is not None and not holiday_df.empty:
        h = holiday_df.copy()
        h["日期"] = pd.to_datetime(h["日期"], errors="coerce").dt.tz_localize(None).dt.normalize()
        h["节假日因素"] = h["节假日因素"].fillna("普通日").astype(str).str.strip()
        local_map = {
            pd.Timestamp(row["日期"]).normalize(): str(row["节假日因素"] or "普通日")
            for _, row in h.dropna(subset=["日期"]).iterrows()
        }

    rows = []
    for d in dates:
        detail = _safe_chinese_calendar_detail(d)
        weekday = int(d.weekday())
        local_factor = str(local_map.get(d, "") or "").strip()
        is_holiday = bool(detail["is_holiday"])
        if (
            is_holiday
            and not str(detail["holiday_name"] or "").strip()
            and (not local_factor or local_factor == "普通日")
            and weekday >= 5
            and not bool(detail["is_workday"])
        ):
            is_holiday = False
        rows.append(
            {
                "日期": d,
                "weekday": weekday,
                "local_factor": local_factor or "普通日",
                "is_holiday": is_holiday,
                "is_workday": bool(detail["is_workday"]),
                "holiday_name": str(detail["holiday_name"] or ""),
            }
        )
    cal = pd.DataFrame(rows)
    if cal.empty:
        return cal
    cal["holiday_group"] = (cal["is_holiday"] & ~cal["is_holiday"].shift(fill_value=False)).cumsum()
    cal.loc[~cal["is_holiday"], "holiday_group"] = 0
    holiday_only = cal[cal["holiday_group"] > 0].copy()
    if holiday_only.empty:
        cal["holiday_run_length"] = 0
        cal["holiday_run_index"] = 0
    else:
        holiday_only["holiday_run_length"] = holiday_only.groupby("holiday_group")["日期"].transform("size")
        holiday_only["holiday_run_index"] = holiday_only.groupby("holiday_group").cumcount() + 1
        cal = cal.merge(
            holiday_only[["日期", "holiday_run_length", "holiday_run_index"]],
            on="日期",
            how="left",
        )
        cal["holiday_run_length"] = cal["holiday_run_length"].fillna(0).astype(int)
        cal["holiday_run_index"] = cal["holiday_run_index"].fillna(0).astype(int)

    def _derive_factor(row):
        local_factor = str(row["local_factor"] or "").strip()
        if local_factor and local_factor != "普通日":
            return local_factor
        if row["is_holiday"]:
            run_len = int(row["holiday_run_length"] or 0)
            run_idx = int(row["holiday_run_index"] or 0)
            if run_len <= 1:
                return str(row["holiday_name"] or "单天节日")
            if run_len <= 3:
                return f"{run_len}天小长假第{run_idx}天"
            return f"{run_len}天长假第{run_idx}天"
        if row["weekday"] >= 5 and row["is_workday"]:
            return "调休日"
        return "普通日"

    def _derive_match_key(row):
        if row["weekday"] >= 5 and row["is_workday"]:
            return "调休日"
        if row["is_holiday"]:
            run_len = int(row["holiday_run_length"] or 0)
            run_idx = int(row["holiday_run_index"] or 0)
            if run_len <= 1:
                return "单天节日"
            if run_len <= 3:
                return f"小长假_{run_len}天_第{run_idx}天"
            return f"长假_{run_len}天_第{run_idx}天"
        return "普通日"

    cal["factor_label"] = cal.apply(_derive_factor, axis=1)
    cal["match_key"] = cal.apply(_derive_match_key, axis=1)
    return cal


def _serialize_upcoming_holidays(calendar_df, start_date, horizon_days=14):
    if calendar_df is None or calendar_df.empty:
        return []
    start_ts = pd.Timestamp(start_date).normalize()
    end_ts = start_ts + pd.Timedelta(days=max(int(horizon_days or 14) - 1, 0))
    window = calendar_df[(calendar_df["日期"] >= start_ts) & (calendar_df["日期"] <= end_ts)].copy()
    window = window[
        (window["match_key"] != "普通日") | (window["factor_label"].astype(str).str.strip() != "普通日")
    ].copy()
    results = []
    for _, row in window.iterrows():
        results.append(
            {
                "date": pd.Timestamp(row["日期"]).strftime("%Y-%m-%d"),
                "factor": str(row["factor_label"] or "普通日"),
                "match_key": str(row["match_key"] or "普通日"),
                "holiday_name": str(row["holiday_name"] or ""),
                "is_holiday": bool(row["is_holiday"]),
                "is_workday": bool(row["is_workday"]),
            }
        )
    return results


def _serialize_similar_holiday_windows(store_id, target_date, calendar_df, max_groups=3, window_radius=2):
    if not store_id or calendar_df is None or calendar_df.empty:
        return []
    target_ts = pd.Timestamp(target_date).normalize()
    target_row = calendar_df.loc[calendar_df["日期"] == target_ts]
    if target_row.empty:
        return []
    target_match_key = str(target_row.iloc[0]["match_key"] or "普通日")
    if target_match_key == "普通日":
        return []
    broad_match_key = target_match_key.split("_第")[0] if "_第" in target_match_key else target_match_key

    try:
        sales_df = load_sales_data_from_sqlite()
    except Exception as exc:
        logger.warning("load_sales_data_from_sqlite failed for llm holiday context: %s", exc)
        return []
    if sales_df.empty:
        return []
    sales_df = sales_df.copy()
    sales_df["门店编号"] = sales_df["门店编号"].astype(str).apply(_normalize_store_no)
    sales_df["日期"] = pd.to_datetime(sales_df["日期"], errors="coerce").dt.tz_localize(None).dt.normalize()
    sales_df["当日销售额"] = pd.to_numeric(sales_df["当日销售额"], errors="coerce")
    sales_df = sales_df[sales_df["门店编号"] == _normalize_store_no(store_id)].dropna(subset=["日期"]).copy()
    if sales_df.empty:
        return []
    sales_map = {
        pd.Timestamp(row["日期"]).normalize(): float(row["当日销售额"] or 0.0)
        for _, row in sales_df.iterrows()
        if pd.notna(row["当日销售额"])
    }

    candidates = calendar_df[
        (
            (calendar_df["match_key"].astype(str) == target_match_key)
            | (calendar_df["match_key"].astype(str).str.startswith(f"{broad_match_key}_"))
            | (calendar_df["match_key"].astype(str) == broad_match_key)
        )
        & (calendar_df["日期"] < target_ts)
    ].copy().sort_values("日期", ascending=False)
    if candidates.empty:
        return []

    results = []
    used_groups = set()
    for _, row in candidates.iterrows():
        if len(results) >= max(int(max_groups or 3), 1):
            break
        anchor = pd.Timestamp(row["日期"]).normalize()
        group_key = f"{row['match_key']}::{anchor.strftime('%Y-%m-%d')}"
        if group_key in used_groups:
            continue
        days = []
        has_sales = False
        for offset in range(-int(window_radius or 2), int(window_radius or 2) + 1):
            day = anchor + pd.Timedelta(days=offset)
            day_row = calendar_df.loc[calendar_df["日期"] == day]
            factor = str(day_row.iloc[0]["factor_label"]) if not day_row.empty else "普通日"
            sale = sales_map.get(day)
            if sale is not None:
                has_sales = True
            days.append(
                {
                    "date": day.strftime("%Y-%m-%d"),
                    "offset": offset,
                    "factor": factor,
                    "sales": round(float(sale), 2) if sale is not None else None,
                }
            )
        if not has_sales:
            continue
        results.append(
            {
                "anchor_date": anchor.strftime("%Y-%m-%d"),
                "factor": str(row["factor_label"] or target_match_key),
                "match_key": str(row["match_key"] or target_match_key),
                "target_match_key": target_match_key,
                "window": days,
            }
        )
        used_groups.add(group_key)
    return results


def audit_category_forecast_with_llm(category_payload):
    deepseek_api_key = get_deepseek_api_key()
    if not deepseek_api_key:
        return {}, "未配置 DeepSeek API Key"
    rows = list((category_payload or {}).get("rows") or [])
    if not rows:
        return {}, "缺少品类预测数据"
    trend_map = dict((category_payload or {}).get("trend_map") or {})
    target_date = pd.Timestamp((category_payload or {}).get("target_date") or (date.today() + timedelta(days=1))).normalize()
    target_month = int(target_date.month)
    target_quarter = int(((target_month - 1) // 3) + 1)
    target_store_id = _normalize_store_no((category_payload or {}).get("store_id") or "")
    seasonal_hist = None
    target_holiday_factor = "普通日"
    try:
        _, _, category_cache = load_category_assets()
        hist_df = (category_cache or {}).get("df")
        holiday_df = (category_cache or {}).get("holiday_df")
        if hist_df is not None and not hist_df.empty:
            seasonal_hist = hist_df.copy()
            seasonal_hist["门店编号"] = seasonal_hist["门店编号"].astype(str).apply(_normalize_store_no)
            seasonal_hist["日期"] = pd.to_datetime(seasonal_hist["日期"], errors="coerce").dt.tz_localize(None).dt.normalize()
            seasonal_hist["商品类别"] = seasonal_hist["商品类别"].astype(str).str.strip()
            seasonal_hist["品类销售额"] = pd.to_numeric(seasonal_hist["品类销售额"], errors="coerce")
            seasonal_hist = seasonal_hist[
                (seasonal_hist["门店编号"] == target_store_id)
                & (seasonal_hist["日期"] < target_date)
            ].copy()
        if holiday_df is not None and not holiday_df.empty:
            h = holiday_df.copy()
            h["日期"] = pd.to_datetime(h["日期"], errors="coerce").dt.tz_localize(None).dt.normalize()
            hit = h.loc[h["日期"] == target_date, "节假日因素"]
            if not hit.empty:
                target_holiday_factor = str(hit.iloc[0] or "普通日").strip() or "普通日"
    except Exception as exc:
        logger.warning("category audit seasonal context unavailable: %s", exc)

    audit_rows = []
    for item in rows:
        category = str(item.get("category") or "").strip()
        if not category:
            continue
        trend = trend_map.get(category) or {}
        seasonal_month_avg = 0.0
        seasonal_month_samples = 0
        seasonal_quarter_avg = 0.0
        seasonal_quarter_samples = 0
        if seasonal_hist is not None and not seasonal_hist.empty:
            cat_hist = seasonal_hist[seasonal_hist["商品类别"] == category].copy()
            if not cat_hist.empty:
                month_hist = cat_hist[cat_hist["日期"].dt.month == target_month]["品类销售额"].dropna().astype(float)
                quarter_hist = cat_hist[cat_hist["日期"].dt.quarter == target_quarter]["品类销售额"].dropna().astype(float)
                seasonal_month_samples = int(month_hist.shape[0])
                seasonal_quarter_samples = int(quarter_hist.shape[0])
                seasonal_month_avg = float(month_hist.mean()) if seasonal_month_samples else 0.0
                seasonal_quarter_avg = float(quarter_hist.mean()) if seasonal_quarter_samples else 0.0
        actual_gmv = [float(v) for v in (trend.get("actual_gmv") or []) if v is not None]
        actual_dates = [str(v) for v in (trend.get("dates_recent") or []) if v]
        same_wd_gmv = [float(v) for v in (trend.get("same_wd_gmv") or []) if v is not None]
        same_wd_dates = [str(v) for v in (trend.get("same_wd_dates") or []) if v]
        recent_7 = actual_gmv[-7:]
        prev_7 = actual_gmv[-14:-7]
        recent_7_avg = float(sum(recent_7) / len(recent_7)) if recent_7 else 0.0
        prev_7_avg = float(sum(prev_7) / len(prev_7)) if prev_7 else 0.0
        recent_trend_pct = ((recent_7_avg - prev_7_avg) / prev_7_avg * 100.0) if prev_7_avg > 0 else 0.0
        current_gmv = float(item.get("adjusted_gmv", item.get("forecast_gmv") or 0.0) or 0.0)
        recent_30d_series = [
            {"date": d, "gmv": round(v, 2)}
            for d, v in list(zip(actual_dates, actual_gmv))[-30:]
        ]
        same_weekday_series = [
            {"date": d, "gmv": round(v, 2)}
            for d, v in list(zip(same_wd_dates, same_wd_gmv))[-6:]
        ]
        audit_rows.append(
            {
                "category": category,
                "current_gmv": round(current_gmv, 2),
                "forecast_share_pct": round(float(item.get("forecast_share") or 0.0) * 100.0, 2),
                "yesterday_gmv": round(float(item.get("yesterday_gmv") or 0.0), 2),
                "recent_avg_gmv": round(float(item.get("recent_avg_gmv") or 0.0), 2),
                "same_weekday_avg_gmv": round(float(item.get("same_weekday_avg_gmv") or 0.0), 2),
                "today_gmv": round(float(trend.get("today_gmv") or item.get("yesterday_gmv") or 0.0), 2),
                "last_7d_avg_gmv": round(recent_7_avg, 2),
                "recent_trend_pct": round(recent_trend_pct, 2),
                "same_weekday_series": same_weekday_series,
                "recent_30d_series": recent_30d_series,
                "seasonal_month_avg_gmv": round(seasonal_month_avg, 2),
                "seasonal_month_sample_days": seasonal_month_samples,
                "seasonal_quarter_avg_gmv": round(seasonal_quarter_avg, 2),
                "seasonal_quarter_sample_days": seasonal_quarter_samples,
                "target_month": target_month,
                "target_quarter": target_quarter,
                "target_holiday_factor": target_holiday_factor,
            }
        )

    if not audit_rows:
        return {}, "缺少可审核的品类数据"

    prompt = _CATEGORY_AUDIT_PROMPT.format(payload_json=json.dumps(audit_rows, ensure_ascii=False))
    try:
        last_exc = None
        res = None
        for attempt in range(2):
            try:
                res = requests.post(
                    f"{DEEPSEEK_BASE_URL}/v1/chat/completions",
                    headers={"Authorization": f"Bearer {deepseek_api_key}"},
                    json={
                        "model": DEEPSEEK_MODEL,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.1,
                        "max_tokens": 2600,
                    },
                    timeout=(10, 60),
                )
                break
            except requests.exceptions.Timeout as exc:
                last_exc = exc
                logger.warning("category audit deepseek timeout on attempt %s", attempt + 1)
        if res is None:
            raise last_exc or TimeoutError("DeepSeek 请求超时")
        res.raise_for_status()
        content = res.json()["choices"][0]["message"]["content"].strip()
        try:
            parsed = _extract_json_object(content)
        except Exception as parse_exc:
            logger.warning("category audit raw json parse failed: %s; raw=%s", parse_exc, content[:1200])
            parsed = _repair_category_audit_json(content, deepseek_api_key)
        items = list((parsed or {}).get("items") or [])
        audit_map = {}
        for item in items:
            category = str((item or {}).get("category") or "").strip()
            verdict = str((item or {}).get("verdict") or "").strip()
            detail = str((item or {}).get("detail") or "").strip()
            if not category or verdict not in {"合理", "偏高", "偏低"}:
                continue
            audit_map[category] = {
                "verdict": verdict,
                "detail": detail or "AI 未提供详细说明",
            }
        if not audit_map:
            logger.warning("category audit produced no valid items; raw=%s", content[:1200])
        return audit_map, None
    except Exception as exc:
        logger.warning("category audit deepseek failed: %s", exc)
        return {}, f"AI 审核生成失败：{exc}"


def save_annotation(store_id, sale_date, reason, note, actual, pred, error_pct):
    init_annotation_db()
    db.exec(
        "INSERT INTO sales_annotations (store_id, sale_date, actual, pred, error_pct, reason, note, created_at) "
        "VALUES (:sid, :sd, :a, :p, :ep, :r, :n, :ca) "
        "ON DUPLICATE KEY UPDATE actual=VALUES(actual), pred=VALUES(pred), error_pct=VALUES(error_pct), "
        "reason=VALUES(reason), note=VALUES(note), created_at=VALUES(created_at)",
        {
            "sid": str(store_id),
            "sd": sale_date,
            "a": actual,
            "p": pred,
            "ep": error_pct,
            "r": reason,
            "n": note,
            "ca": datetime.now().isoformat(),
        },
    )


def seed_annotations(count, store_ids, store_list_loader):
    if count <= 0:
        return 0
    if not store_ids:
        store_map = store_list_loader()
        store_ids = store_map["门店编号"].astype(str).tolist() if not store_map.empty else ["001"]
    init_annotation_db()
    notes = {
        "节日": "商圈活动 + 人流上涨",
        "开学": "学生返校高峰",
        "货定少了": "备货不足",
        "货定多了": "备货过量",
        "不清楚": "原因待核查",
        "自定义": "门店临时装修",
    }
    reasons = list(notes.keys())
    base = date.today() - __import__("datetime").timedelta(days=12)
    rows = []
    days = max(1, (count + len(store_ids) - 1) // len(store_ids))
    for i in range(days):
        d = base + __import__("datetime").timedelta(days=i)
        for s in store_ids:
            actual = 3000 + i * 120 + int(s) * 5
            pred = actual * (1.18 if i % 2 == 0 else 0.82)
            err_pct = abs(actual - pred) / actual * 100
            reason = reasons[(i + int(s)) % len(reasons)]
            rows.append(
                {"sid": s, "sd": d.isoformat(), "a": round(actual, 2), "p": round(pred, 2), "ep": round(err_pct, 2), "r": reason, "n": notes[reason], "ca": datetime.now().isoformat()}
            )
            if len(rows) >= count:
                break
        if len(rows) >= count:
            break
    db.execmany(
        "INSERT INTO sales_annotations (store_id, sale_date, actual, pred, error_pct, reason, note, created_at) "
        "VALUES (:sid, :sd, :a, :p, :ep, :r, :n, :ca) "
        "ON DUPLICATE KEY UPDATE actual=VALUES(actual), pred=VALUES(pred), error_pct=VALUES(error_pct), "
        "reason=VALUES(reason), note=VALUES(note), created_at=VALUES(created_at)",
        rows,
    )
    return len(rows)


def list_annotations(store_id=""):
    init_annotation_db()
    if store_id:
        rows = db.fetchall(
            "SELECT store_id, sale_date, actual, pred, error_pct, reason, note, created_at "
            "FROM sales_annotations WHERE store_id = :sid "
            "ORDER BY sale_date DESC, created_at DESC LIMIT 500",
            {"sid": store_id},
        )
    else:
        rows = db.fetchall(
            "SELECT store_id, sale_date, actual, pred, error_pct, reason, note, created_at "
            "FROM sales_annotations ORDER BY sale_date DESC, created_at DESC LIMIT 500"
        )
    return [
        {"store_id": r[0], "sale_date": r[1], "actual": r[2], "pred": r[3], "error_pct": r[4], "reason": r[5], "note": r[6], "created_at": r[7]}
        for r in rows
    ]
