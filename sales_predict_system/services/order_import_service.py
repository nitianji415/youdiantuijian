from __future__ import annotations

from datetime import date, datetime, time
from io import BytesIO
from typing import Any

import pandas as pd
from sqlalchemy import text
from werkzeug.datastructures import FileStorage

import db
from services.category_service import sync_category_master_from_sources
from services.product_service import sync_product_master_from_sources

ORDER_DETAIL_TABLE = "订单明细"
ORDER_DETAIL_COLUMNS = [
    "门店编码",
    "单据号",
    "商品代码",
    "商品名称",
    "商品条码",
    "类别代码",
    "商品类别",
    "数量",
    "单价",
    "实际销售金额",
    "收款时间",
    "日期",
]
_TEXT_COLUMNS = {"门店编码", "单据号", "商品代码", "商品名称", "商品条码", "类别代码", "商品类别"}
_INT_COLUMNS = set()
_FLOAT_COLUMNS = {"数量", "单价", "实际销售金额"}
_TIME_COLUMNS = {"收款时间"}
_DATE_COLUMNS = {"日期"}


def _quoted_columns():
    return ", ".join(f"`{name}`" for name in ORDER_DETAIL_COLUMNS)


def _null_safe_join_condition(left_alias: str, right_alias: str):
    return " AND ".join(f"{left_alias}.`{name}` <=> {right_alias}.`{name}`" for name in ORDER_DETAIL_COLUMNS)


def get_order_detail_date_bounds():
    try:
        row = db.fetchone(
            """
            SELECT
                MIN(DATE(日期)) AS min_date,
                MAX(DATE(日期)) AS max_date
            FROM 订单明细
            WHERE 日期 IS NOT NULL
            """
        )
    except Exception:
        return {"min_date": None, "max_date": None}
    if not row:
        return {"min_date": None, "max_date": None}
    return {
        "min_date": str(row[0]) if row[0] is not None else None,
        "max_date": str(row[1]) if row[1] is not None else None,
    }


def _normalize_empty(value: Any):
    if value is None:
        return None
    if pd.isna(value):
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    return value


def _parse_time_value(value: Any):
    value = _normalize_empty(value)
    if value is None:
        return None
    if isinstance(value, time):
        return value
    if isinstance(value, datetime):
        return value.time().replace(microsecond=0)
    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime().time().replace(microsecond=0)
    if isinstance(value, str):
        text_value = value.strip()
        for fmt in ("%H:%M:%S", "%H:%M"):
            try:
                return datetime.strptime(text_value, fmt).time()
            except ValueError:
                continue
        parsed = pd.to_datetime(text_value, errors="coerce")
        if pd.isna(parsed):
            raise ValueError(f"无法识别的时间值：{value}")
        return parsed.to_pydatetime().time().replace(microsecond=0)
    if isinstance(value, (int, float)):
        total_seconds = int(round(float(value) * 24 * 60 * 60))
        total_seconds %= 24 * 60 * 60
        return time(total_seconds // 3600, (total_seconds % 3600) // 60, total_seconds % 60)
    raise ValueError(f"无法识别的时间值：{value}")


def _parse_date_value(value: Any):
    value = _normalize_empty(value)
    if value is None:
        return None
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        raise ValueError(f"无法识别的日期值：{value}")
    return parsed.date()


def _is_integer_like(value: Any):
    if value is None or pd.isna(value):
        return True
    try:
        return float(value).is_integer()
    except Exception:
        return False


def _coerce_import_dataframe(df: pd.DataFrame):
    if df is None or df.empty:
        raise ValueError("Excel 中没有可导入的数据")
    normalized_columns = [str(name or "").strip() for name in df.columns]
    if normalized_columns != ORDER_DETAIL_COLUMNS:
        raise ValueError(
            "Excel 表头必须与订单明细表完全一致，当前要求列为："
            + "、".join(ORDER_DETAIL_COLUMNS)
        )
    df = df.copy()
    df.columns = ORDER_DETAIL_COLUMNS
    df = df.dropna(how="all")
    if df.empty:
        raise ValueError("Excel 中没有可导入的数据")

    for column in ORDER_DETAIL_COLUMNS:
        if column in _TEXT_COLUMNS:
            df[column] = df[column].map(_normalize_empty)
        elif column in _INT_COLUMNS:
            raw_series = df[column].map(_normalize_empty)
            df[column] = pd.to_numeric(raw_series, errors="coerce")
            invalid_mask = raw_series.notna() & df[column].isna()
            if invalid_mask.any():
                raise ValueError(f"列“{column}”存在无法识别的数值")
            invalid_mask = df[column].notna() & ~df[column].apply(_is_integer_like)
            if invalid_mask.any():
                raise ValueError(f"列“{column}”存在非整数值")
            df[column] = df[column].astype("Int64")
        elif column in _FLOAT_COLUMNS:
            raw_series = df[column].map(_normalize_empty)
            df[column] = pd.to_numeric(raw_series, errors="coerce")
            invalid_mask = raw_series.notna() & df[column].isna()
            if invalid_mask.any():
                raise ValueError(f"列“{column}”存在无法识别的数值")
        elif column in _TIME_COLUMNS:
            df[column] = df[column].map(_parse_time_value)
        elif column in _DATE_COLUMNS:
            df[column] = df[column].map(_parse_date_value)

    return df.where(pd.notna(df), None)


def _load_excel_dataframe(file_storage: FileStorage):
    if file_storage is None:
        raise ValueError("请选择要导入的 Excel 文件")
    filename = str((file_storage.filename or "")).strip()
    if not filename:
        raise ValueError("请选择要导入的 Excel 文件")
    if not filename.lower().endswith(".xlsx"):
        raise ValueError("当前仅支持导入 .xlsx 文件")
    content = file_storage.read()
    if not content:
        raise ValueError("上传文件为空")
    try:
        df = pd.read_excel(BytesIO(content), dtype=object)
    except ImportError as exc:
        raise ValueError("缺少 Excel 读取依赖，请安装 openpyxl") from exc
    except Exception as exc:
        raise ValueError(f"Excel 读取失败：{exc}") from exc
    return _coerce_import_dataframe(df)


def import_order_detail_excel(file_storage: FileStorage):
    df = _load_excel_dataframe(file_storage)
    before_count = len(df)
    duplicate_in_file_count = 0
    rows = df.to_dict(orient="records")
    if not rows:
        raise ValueError("Excel 中没有可导入的数据")

    temp_table = "tmp_order_detail_import"
    subset_table = "tmp_order_detail_existing"
    insert_sql = text(
        f"""
        INSERT INTO `{temp_table}` ({_quoted_columns()})
        VALUES (
            :门店编码, :单据号, :商品代码, :商品名称, :商品条码, :类别代码,
            :商品类别, :数量, :单价, :实际销售金额, :收款时间, :日期
        )
        """
    )

    # 去重只需跟“导入文件涉及的日期范围”内的现有数据比对。
    # 订单明细已达百万级，旧逻辑用 12 列 <=> 直接 NOT EXISTS 整表，会逐行扫描
    # 全表(每行约 5000+ 行索引探测)导致导入卡死。这里先用 idx_date 把相关日期
    # 的现有行抽到一张带索引的小临时表(subset_table)，再在小表上去重:
    # 全新日期命中 0 行可瞬间完成，重导旧日期也只扫这几天的数据。
    # 正确性不变:任何真正重复的行必然同日期(或同为空日期),一定落在该子集中。
    import_dates = [r.get("日期") for r in rows if r.get("日期") is not None]
    min_date = min(import_dates) if import_dates else None
    max_date = max(import_dates) if import_dates else None
    has_null_date = any(r.get("日期") is None for r in rows)

    subset_conditions = []
    subset_params: dict[str, Any] = {}
    if min_date is not None and max_date is not None:
        subset_conditions.append("`日期` BETWEEN :min_date AND :max_date")
        subset_params["min_date"] = min_date
        subset_params["max_date"] = max_date
    if has_null_date:
        subset_conditions.append("`日期` IS NULL")
    subset_where = " OR ".join(subset_conditions) if subset_conditions else "1=0"
    subset_fill_sql = text(
        f"""
        INSERT INTO `{subset_table}` ({_quoted_columns()})
        SELECT {_quoted_columns()}
        FROM `{ORDER_DETAIL_TABLE}`
        WHERE {subset_where}
        """
    )

    exists_sql = text(
        f"""
        SELECT COUNT(*) AS cnt
        FROM `{temp_table}` t
        WHERE EXISTS (
            SELECT 1
            FROM `{subset_table}` o
            WHERE {_null_safe_join_condition('o', 't')}
        )
        """
    )
    import_sql = text(
        f"""
        INSERT INTO `{ORDER_DETAIL_TABLE}` ({_quoted_columns()})
        SELECT {_quoted_columns()}
        FROM `{temp_table}` t
        WHERE NOT EXISTS (
            SELECT 1
            FROM `{subset_table}` o
            WHERE {_null_safe_join_condition('o', 't')}
        )
        """
    )

    with db.get_engine().begin() as conn:
        conn.execute(text(f"DROP TEMPORARY TABLE IF EXISTS `{temp_table}`"))
        conn.execute(text(f"CREATE TEMPORARY TABLE `{temp_table}` LIKE `{ORDER_DETAIL_TABLE}`"))
        conn.execute(insert_sql, rows)
        # 子集表用 LIKE 复制原表结构与索引(idx_barcode 等),让小表去重也能走索引
        conn.execute(text(f"DROP TEMPORARY TABLE IF EXISTS `{subset_table}`"))
        conn.execute(text(f"CREATE TEMPORARY TABLE `{subset_table}` LIKE `{ORDER_DETAIL_TABLE}`"))
        conn.execute(subset_fill_sql, subset_params)
        existing_count = int(conn.execute(exists_sql).scalar() or 0)
        result = conn.execute(import_sql)
        inserted_count = int(result.rowcount or 0)

    product_sync = sync_product_master_from_sources() or {}
    category_sync = sync_category_master_from_sources() or {}
    try:
        from ml.common import invalidate_sales_data_cache
        from ml.sku import invalidate_sku_sales_cache
        from ml.category import invalidate_category_sales_cache
        invalidate_sales_data_cache()
        invalidate_sku_sales_cache()
        invalidate_category_sales_cache()
    except Exception:
        pass

    return {
        "total_rows": before_count,
        "deduped_rows": len(rows),
        "duplicate_in_file_count": duplicate_in_file_count,
        "existing_count": existing_count,
        "inserted_count": inserted_count,
        "date_bounds": get_order_detail_date_bounds(),
        "added_products": product_sync.get("added_products") or [],
        "updated_products": product_sync.get("updated_products") or [],
        "added_categories": category_sync.get("added_categories") or [],
    }
