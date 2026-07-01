"""支付记录 Excel 导入。镜像 order_import_service 的"临时表 + 整行去重"模式。
支付记录提供 单据号→消费者用户标识 的映射，是计算商品复购率的基础数据。"""
from __future__ import annotations

from io import BytesIO

import pandas as pd
from sqlalchemy import text
from werkzeug.datastructures import FileStorage

import db

PAYMENT_TABLE = "支付记录"
PAYMENT_COLUMNS = [
    "单据号",
    "支付方式",
    "支付结束时间",
    "付款状态",
    "结算日期",
    "消费者用户标识",
]
_TEXT_COLUMNS = {"单据号", "支付方式", "付款状态", "消费者用户标识"}
_DATETIME_COLUMNS = {"支付结束时间", "结算日期"}


def init_payment_table():
    """确保 支付记录 表存在（生产库可能尚未建表）。列与导入 Excel 完全一致。"""
    db.exec(
        """
        CREATE TABLE IF NOT EXISTS `支付记录` (
            `单据号` VARCHAR(255),
            `支付方式` VARCHAR(255),
            `支付结束时间` DATETIME NULL,
            `付款状态` VARCHAR(255),
            `结算日期` DATETIME NULL,
            `消费者用户标识` VARCHAR(255),
            KEY `idx_pay_bill` (`单据号`)
        ) DEFAULT CHARSET=utf8mb4
        """
    )


def _quoted_columns():
    return ", ".join(f"`{name}`" for name in PAYMENT_COLUMNS)


def _null_safe_join_condition(left_alias: str, right_alias: str):
    return " AND ".join(f"{left_alias}.`{name}` <=> {right_alias}.`{name}`" for name in PAYMENT_COLUMNS)


def _normalize_empty(value):
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    s = str(value).strip()
    return s if s else None


def _parse_datetime_value(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    ts = pd.to_datetime(value, errors="coerce")
    if pd.isna(ts):
        return None
    return ts.to_pydatetime()


def _coerce_import_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    normalized_columns = [str(name or "").strip() for name in df.columns]
    if normalized_columns != PAYMENT_COLUMNS:
        raise ValueError(
            "Excel 表头必须与支付记录表完全一致，要求列依次为：" + "、".join(PAYMENT_COLUMNS)
        )
    df = df.copy()
    df.columns = PAYMENT_COLUMNS
    for col in _TEXT_COLUMNS:
        df[col] = df[col].map(_normalize_empty)
    for col in _DATETIME_COLUMNS:
        df[col] = df[col].map(_parse_datetime_value)
    # 必须有单据号才有意义
    df = df[df["单据号"].notna()].reset_index(drop=True)
    # 关键：把 NaT/NaN 统一转成 None，否则会以字符串 'NaT' 写入导致 MySQL datetime 报错
    df = df.astype(object).where(pd.notna(df), None)
    return df


def _load_excel_dataframe(file_storage: FileStorage) -> pd.DataFrame:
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


def get_payment_record_bounds():
    try:
        row = db.fetchone(
            "SELECT COUNT(*), MIN(DATE(结算日期)), MAX(DATE(结算日期)) FROM 支付记录 WHERE 结算日期 IS NOT NULL"
        )
    except Exception:
        return {"count": 0, "min_date": None, "max_date": None}
    if not row:
        return {"count": 0, "min_date": None, "max_date": None}
    return {
        "count": int(row[0] or 0),
        "min_date": str(row[1]) if row[1] is not None else None,
        "max_date": str(row[2]) if row[2] is not None else None,
    }


def import_payment_record_excel(file_storage: FileStorage):
    init_payment_table()
    df = _load_excel_dataframe(file_storage)
    before_count = len(df)
    df = df.drop_duplicates(subset=PAYMENT_COLUMNS).reset_index(drop=True)
    rows = df.to_dict(orient="records")
    if not rows:
        raise ValueError("Excel 中没有可导入的数据")

    temp_table = "tmp_payment_record_import"
    insert_sql = text(
        f"INSERT INTO `{temp_table}` ({_quoted_columns()}) VALUES "
        "(:单据号, :支付方式, :支付结束时间, :付款状态, :结算日期, :消费者用户标识)"
    )
    exists_sql = text(
        f"""
        SELECT COUNT(*) FROM `{temp_table}` t
        WHERE EXISTS (SELECT 1 FROM `{PAYMENT_TABLE}` o WHERE {_null_safe_join_condition('o', 't')})
        """
    )
    import_sql = text(
        f"""
        INSERT INTO `{PAYMENT_TABLE}` ({_quoted_columns()})
        SELECT {_quoted_columns()} FROM `{temp_table}` t
        WHERE NOT EXISTS (SELECT 1 FROM `{PAYMENT_TABLE}` o WHERE {_null_safe_join_condition('o', 't')})
        """
    )

    with db.get_engine().begin() as conn:
        conn.execute(text(f"DROP TEMPORARY TABLE IF EXISTS `{temp_table}`"))
        conn.execute(text(f"CREATE TEMPORARY TABLE `{temp_table}` LIKE `{PAYMENT_TABLE}`"))
        # 分批插入，避免单条 SQL 参数过多
        batch = 2000
        for i in range(0, len(rows), batch):
            conn.execute(insert_sql, rows[i:i + batch])
        existing_count = int(conn.execute(exists_sql).scalar() or 0)
        inserted_count = int(conn.execute(import_sql).rowcount or 0)

    return {
        "total_rows": before_count,
        "deduped_rows": len(rows),
        "existing_count": existing_count,
        "inserted_count": inserted_count,
        "bounds": get_payment_record_bounds(),
    }
