import os
import time
from datetime import datetime

import pandas as pd

import db


_NOT_PROVIDED = object()

# 同 product_service：list_category_master(sync=True) 每次跑 SELECT DISTINCT 商品类别
# (订单明细全表)。预测链路逐 horizon 重复调 get_predict_enabled_categories → 重复全表扫描。
# 短 TTL 缓存，写入后失效。
_CM_CACHE = {"ts": 0.0, "rows": None}
_CM_CACHE_TTL = float(os.getenv("CATEGORY_MASTER_CACHE_TTL", "120"))


def invalidate_category_master_cache():
    _CM_CACHE["rows"] = None
    _CM_CACHE["ts"] = 0.0


def init_category_master_db():
    db.exec(
        """
        CREATE TABLE IF NOT EXISTS category_master (
            category_name VARCHAR(255) PRIMARY KEY,
            is_train_enabled INTEGER NOT NULL DEFAULT 1,
            is_predict_enabled INTEGER NOT NULL DEFAULT 1,
            is_eval_enabled INTEGER NOT NULL DEFAULT 1,
            must_order_by_case INTEGER NOT NULL DEFAULT 0,
            case_pack_size DOUBLE NOT NULL DEFAULT 1,
            safety_stock DOUBLE NOT NULL DEFAULT 0,
            current_stock DOUBLE NOT NULL DEFAULT 0,
            delivery_cycle_days INTEGER NOT NULL DEFAULT 1,
            delivery_template_id INT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    try:
        db.exec("ALTER TABLE category_master ADD COLUMN is_eval_enabled INTEGER NOT NULL DEFAULT 1")
    except Exception:
        pass
    try:
        db.exec("ALTER TABLE category_master ADD COLUMN must_order_by_case INTEGER NOT NULL DEFAULT 0")
    except Exception:
        pass
    try:
        db.exec("ALTER TABLE category_master ADD COLUMN case_pack_size DOUBLE NOT NULL DEFAULT 1")
    except Exception:
        pass
    try:
        db.exec("ALTER TABLE category_master ADD COLUMN safety_stock DOUBLE NOT NULL DEFAULT 0")
    except Exception:
        pass
    try:
        db.exec("ALTER TABLE category_master ADD COLUMN current_stock DOUBLE NOT NULL DEFAULT 0")
    except Exception:
        pass
    try:
        db.exec("ALTER TABLE category_master ADD COLUMN delivery_cycle_days INTEGER NOT NULL DEFAULT 1")
    except Exception:
        pass
    try:
        db.exec("ALTER TABLE category_master ADD COLUMN delivery_template_id INT")
    except Exception:
        pass


def sync_category_master_from_sources():
    init_category_master_db()
    try:
        df = pd.read_sql(
            """
            SELECT DISTINCT 商品类别
            FROM 订单明细
            WHERE 商品类别 IS NOT NULL
              AND TRIM(商品类别) <> ''
            ORDER BY 商品类别
            """,
            db.get_engine(),
        )
    except Exception:
        return {"added_categories": []}
    if df.empty:
        return {"added_categories": []}
    existing = {
        str(row[0] or "").strip()
        for row in db.fetchall("SELECT category_name FROM category_master ORDER BY category_name")
    }
    now = datetime.now().isoformat()
    added_categories = []
    for raw in df["商品类别"].tolist():
        name = str(raw or "").strip()
        if not name or name in existing:
            continue
        db.exec(
            """
            INSERT INTO category_master (
                category_name, is_train_enabled, is_predict_enabled, is_eval_enabled,
                must_order_by_case, case_pack_size, safety_stock, current_stock, delivery_cycle_days, delivery_template_id,
                created_at, updated_at
            ) VALUES (:name, 1, 1, 1, 0, 1, 0, 0, 1, NULL, :created_at, :updated_at)
            """,
            {"name": name, "created_at": now, "updated_at": now},
        )
        added_categories.append(name)
    invalidate_category_master_cache()
    return {"added_categories": added_categories}


def _read_category_master_rows():
    rows = db.fetchall(
        """
        SELECT
            category_name, is_train_enabled, is_predict_enabled, is_eval_enabled,
            must_order_by_case, case_pack_size, safety_stock, current_stock, delivery_cycle_days, delivery_template_id,
            created_at, updated_at
        FROM category_master
        ORDER BY category_name
        """
    )
    return [
        {
            "category_name": str(row[0] or ""),
            "is_train_enabled": bool(int(row[1] or 0)),
            "is_predict_enabled": bool(int(row[2] or 0)),
            "is_eval_enabled": bool(int(row[3] or 0)),
            "must_order_by_case": bool(int(row[4] or 0)),
            "case_pack_size": round(float(row[5] or 1.0), 2),
            "safety_stock": round(float(row[6] or 0.0), 2),
            "current_stock": round(float(row[7] or 0.0), 2),
            "delivery_cycle_days": int(row[8] or 1),
            "delivery_template_id": int(row[9]) if row[9] is not None else None,
            "created_at": str(row[10]),
            "updated_at": str(row[11]),
        }
        for row in rows
    ]


def list_category_master(sync_with_sources=True):
    init_category_master_db()
    if not sync_with_sources:
        return _read_category_master_rows()
    now = time.monotonic()
    if _CM_CACHE["rows"] is not None and (now - _CM_CACHE["ts"]) < _CM_CACHE_TTL:
        return _CM_CACHE["rows"]
    sync_category_master_from_sources()
    rows = _read_category_master_rows()
    _CM_CACHE["rows"] = rows
    _CM_CACHE["ts"] = time.monotonic()
    return rows


def update_category_master(
    category_name,
    is_train_enabled,
    is_predict_enabled,
    is_eval_enabled,
    must_order_by_case=None,
    case_pack_size=None,
    safety_stock=None,
    current_stock=None,
    delivery_cycle_days=None,
    delivery_template_id=_NOT_PROVIDED,
):
    init_category_master_db()
    name = str(category_name or "").strip()
    if not name:
        raise ValueError("品类不能为空")
    existing = db.fetchone(
        """
        SELECT
            category_name, must_order_by_case, case_pack_size, safety_stock, current_stock,
            delivery_cycle_days, delivery_template_id
        FROM category_master
        WHERE category_name = :name
        LIMIT 1
        """,
        {"name": name},
    )
    if not existing:
        raise ValueError("品类不存在，请先同步品类主数据")
    next_must_order_by_case = bool(existing[1]) if must_order_by_case is None else bool(must_order_by_case)
    next_case_pack_size = float(existing[2] or 1.0) if case_pack_size is None else float(case_pack_size or 0.0)
    next_safety_stock = float(existing[3] or 0.0) if safety_stock is None else float(safety_stock or 0.0)
    next_current_stock = float(existing[4] or 0.0) if current_stock is None else float(current_stock or 0.0)
    next_delivery_cycle_days = int(existing[5] or 1) if delivery_cycle_days is None else int(delivery_cycle_days or 1)
    next_delivery_template_id = existing[6] if delivery_template_id is _NOT_PROVIDED else delivery_template_id
    if next_case_pack_size <= 0:
        raise ValueError("箱规必须大于 0")
    if next_safety_stock < 0:
        raise ValueError("安全库存不能小于 0")
    if next_current_stock < 0:
        raise ValueError("当前库存不能小于 0")
    if next_delivery_cycle_days < 1 or next_delivery_cycle_days > 7:
        raise ValueError("提前下单必须在 1 到 7 天之间")
    db.exec(
        """
        UPDATE category_master
        SET is_train_enabled = :is_train_enabled,
            is_predict_enabled = :is_predict_enabled,
            is_eval_enabled = :is_eval_enabled,
            must_order_by_case = :must_order_by_case,
            case_pack_size = :case_pack_size,
            safety_stock = :safety_stock,
            current_stock = :current_stock,
            delivery_cycle_days = :delivery_cycle_days,
            delivery_template_id = :delivery_template_id,
            updated_at = :updated_at
        WHERE category_name = :name
        """,
        {
            "name": name,
            "is_train_enabled": 1 if is_train_enabled else 0,
            "is_predict_enabled": 1 if is_predict_enabled else 0,
            "is_eval_enabled": 1 if is_eval_enabled else 0,
            "must_order_by_case": 1 if next_must_order_by_case else 0,
            "case_pack_size": next_case_pack_size,
            "safety_stock": next_safety_stock,
            "current_stock": next_current_stock,
            "delivery_cycle_days": next_delivery_cycle_days,
            "delivery_template_id": int(next_delivery_template_id) if next_delivery_template_id not in (None, "", "null") else None,
            "updated_at": datetime.now().isoformat(),
        },
    )
    invalidate_category_master_cache()


def update_category_master_batch(items):
    init_category_master_db()
    if not isinstance(items, list):
        raise ValueError("提交数据格式不正确")
    updated = 0
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("提交数据格式不正确")
        update_category_master(
            category_name=item.get("category_name", ""),
            is_train_enabled=bool(item.get("is_train_enabled")),
            is_predict_enabled=bool(item.get("is_predict_enabled")),
            is_eval_enabled=bool(item.get("is_eval_enabled")),
            must_order_by_case=item.get("must_order_by_case"),
            case_pack_size=item.get("case_pack_size"),
            safety_stock=item.get("safety_stock"),
            current_stock=item.get("current_stock"),
            delivery_cycle_days=item.get("delivery_cycle_days"),
            delivery_template_id=item["delivery_template_id"] if "delivery_template_id" in item else _NOT_PROVIDED,
        )
        updated += 1
    return updated


def get_category_defaults_map():
    rows = list_category_master(sync_with_sources=False)
    return {
        str(row.get("category_name") or "").strip(): {
            "must_order_by_case": bool(row.get("must_order_by_case")),
            "case_pack_size": float(row.get("case_pack_size") or 1.0),
            "safety_stock": float(row.get("safety_stock") or 0.0),
            "current_stock": float(row.get("current_stock") or 0.0),
            "delivery_cycle_days": int(row.get("delivery_cycle_days") or 1),
            "delivery_template_id": int(row["delivery_template_id"]) if row.get("delivery_template_id") is not None else None,
        }
        for row in rows
        if str(row.get("category_name") or "").strip()
    }


def get_category_master_df(train_only=False, predict_only=False, eval_only=False):
    rows = list_category_master()
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(
            columns=[
                "category_name", "is_train_enabled", "is_predict_enabled", "is_eval_enabled",
                "must_order_by_case", "case_pack_size", "safety_stock", "current_stock",
                "delivery_cycle_days", "delivery_template_id",
            ]
        )
    if train_only:
        df = df[df["is_train_enabled"] == True].copy()
    if predict_only:
        df = df[df["is_predict_enabled"] == True].copy()
    if eval_only:
        df = df[df["is_eval_enabled"] == True].copy()
    return df.reset_index(drop=True)


def get_train_enabled_categories():
    df = get_category_master_df(train_only=True)
    if df.empty:
        return set()
    return set(df["category_name"].astype(str).str.strip().tolist())


def get_predict_enabled_categories():
    df = get_category_master_df(predict_only=True)
    if df.empty:
        return set()
    return set(df["category_name"].astype(str).str.strip().tolist())


def get_eval_enabled_categories():
    df = get_category_master_df(eval_only=True)
    if df.empty:
        return set()
    return set(df["category_name"].astype(str).str.strip().tolist())
