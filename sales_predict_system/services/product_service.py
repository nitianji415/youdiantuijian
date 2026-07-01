import os
import time
from datetime import datetime

import pandas as pd

import db
from services.category_service import get_category_defaults_map


_NOT_PROVIDED = object()

# 商品主数据缓存：list_product_master(sync_with_sources=True) 每次都会跑昂贵的
# sync_product_master_from_sources()(从订单明细全表发现商品，单次 ~9s)。而预测链路里
# get_predict/train/eval_enabled_* 会在每个 horizon 重复调用它 → 单次预测白白同步 5~10 次(60s+)。
# 这里对"同步+读取"结果做短 TTL 缓存；任何写入(同步/更新/对齐)后失效，保证数据正确。
_PM_CACHE = {"ts": 0.0, "rows": None}
_PM_CACHE_TTL = float(os.getenv("PRODUCT_MASTER_CACHE_TTL", "120"))
# 启用商品代码集合(train/predict/eval)：get_*_enabled_product_codes 每次还会跑 _expand_product_identifiers
# (条码扩展 DB 查询 ~2s)。预测链路逐 horizon 重复调 → 单独缓存这三个集合，写入时随主缓存一起失效。
_ENABLED_CODES_CACHE = {}


def invalidate_product_master_cache():
    _PM_CACHE["rows"] = None
    _PM_CACHE["ts"] = 0.0
    _ENABLED_CODES_CACHE.clear()


def _cached_enabled_codes(key, builder):
    hit = _ENABLED_CODES_CACHE.get(key)
    if hit is not None and (time.monotonic() - hit["ts"]) < _PM_CACHE_TTL:
        return hit["val"]
    val = builder()
    _ENABLED_CODES_CACHE[key] = {"ts": time.monotonic(), "val": val}
    return val


def _normalize_product_code(value):
    return str(value or "").strip()


def init_product_master_db():
    db.exec(
        """
        CREATE TABLE IF NOT EXISTS product_master (
            product_code VARCHAR(64) PRIMARY KEY,
            product_name VARCHAR(255) NOT NULL,
            category_name VARCHAR(255) NOT NULL DEFAULT '',
            unit_price DOUBLE NOT NULL DEFAULT 0,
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
        db.exec("ALTER TABLE product_master ADD COLUMN is_eval_enabled INTEGER NOT NULL DEFAULT 1")
    except Exception:
        pass
    try:
        db.exec("ALTER TABLE product_master ADD COLUMN unit_price DOUBLE NOT NULL DEFAULT 0")
    except Exception:
        pass
    try:
        db.exec("ALTER TABLE product_master ADD COLUMN must_order_by_case INTEGER NOT NULL DEFAULT 0")
    except Exception:
        pass
    try:
        db.exec("ALTER TABLE product_master ADD COLUMN case_pack_size DOUBLE NOT NULL DEFAULT 1")
    except Exception:
        pass
    try:
        db.exec("ALTER TABLE product_master ADD COLUMN safety_stock DOUBLE NOT NULL DEFAULT 0")
    except Exception:
        pass
    try:
        db.exec("ALTER TABLE product_master ADD COLUMN current_stock DOUBLE NOT NULL DEFAULT 0")
    except Exception:
        pass
    try:
        db.exec("ALTER TABLE product_master ADD COLUMN delivery_cycle_days INTEGER NOT NULL DEFAULT 1")
    except Exception:
        pass
    try:
        db.exec("ALTER TABLE product_master ADD COLUMN delivery_template_id INT")
    except Exception:
        pass


def _load_discovered_products():
    try:
        df = pd.read_sql(
            """
            SELECT
                商品条码,
                商品名称,
                商品类别,
                SUM(ABS(COALESCE(数量, 0))) AS qty_sum,
                SUM(COALESCE(实际销售金额, 0)) AS sales_sum,
                MAX(DATE(日期)) AS last_date
            FROM 订单明细
            WHERE 商品条码 IS NOT NULL
              AND TRIM(商品条码) <> ''
              AND 商品名称 IS NOT NULL
              AND TRIM(商品名称) <> ''
              AND 商品名称 NOT LIKE '%%赠%%'
            GROUP BY 商品条码, 商品名称, 商品类别
            """,
            db.get_engine(),
        )
    except Exception:
        return []
    if df.empty:
        return []
    df["商品条码"] = df["商品条码"].astype(str).apply(_normalize_product_code)
    df["商品名称"] = df["商品名称"].astype(str).str.strip()
    df["商品类别"] = df["商品类别"].fillna("").astype(str).str.strip()
    df["qty_sum"] = pd.to_numeric(df["qty_sum"], errors="coerce").fillna(0.0)
    df["sales_sum"] = pd.to_numeric(df["sales_sum"], errors="coerce").fillna(0.0)
    df["last_date"] = pd.to_datetime(df["last_date"], errors="coerce")
    df["unit_price"] = (df["sales_sum"] / df["qty_sum"].replace(0, pd.NA)).fillna(0.0)
    df["name_len"] = df["商品名称"].str.len()
    df = df.sort_values(
        ["商品条码", "qty_sum", "last_date", "name_len", "商品名称"],
        ascending=[True, False, False, True, True],
    )
    df = df.drop_duplicates(subset=["商品条码"], keep="first").copy()
    return [
        {
            "product_code": row.商品条码,
            "product_name": row.商品名称,
            "category_name": row.商品类别,
            "unit_price": round(float(row.unit_price or 0.0), 2),
        }
        for row in df.itertuples(index=False)
        if str(row.商品条码).strip()
    ]


def sync_product_master_from_sources():
    init_product_master_db()
    discovered = _load_discovered_products()
    if not discovered:
        return {"added_products": [], "updated_products": []}
    category_defaults_map = get_category_defaults_map()
    existing_rows = db.fetchall(
        """
        SELECT
            product_code, product_name, category_name, unit_price,
            must_order_by_case, case_pack_size, safety_stock, current_stock, delivery_cycle_days, delivery_template_id
        FROM product_master
        ORDER BY product_code
        """
    )
    existing = {
        _normalize_product_code(row[0]): {
            "product_name": str(row[1] or "").strip(),
            "category_name": str(row[2] or "").strip(),
            "unit_price": float(row[3] or 0.0),
            "must_order_by_case": bool(row[4]),
            "case_pack_size": float(row[5] or 1.0),
            "safety_stock": float(row[6] or 0.0),
            "current_stock": float(row[7] or 0.0),
            "delivery_cycle_days": int(row[8] or 1),
            "delivery_template_id": int(row[9]) if row[9] is not None else None,
        }
        for row in existing_rows
    }
    now = datetime.now().isoformat()
    added_products = []
    updated_products = []
    for item in discovered:
        code = _normalize_product_code(item["product_code"])
        if not code:
            continue
        name = str(item["product_name"] or code).strip() or code
        category = str(item["category_name"] or "").strip()
        unit_price = float(item.get("unit_price") or 0.0)
        category_defaults = category_defaults_map.get(category) or {}
        current = existing.get(code)
        if current is None:
            db.exec(
                """
                INSERT INTO product_master (
                    product_code, product_name, category_name, unit_price,
                    is_train_enabled, is_predict_enabled, is_eval_enabled,
                    must_order_by_case, case_pack_size, safety_stock, current_stock, delivery_cycle_days, delivery_template_id,
                    created_at, updated_at
                ) VALUES (
                    :code, :name, :category, :unit_price,
                    1, 1, 1,
                    :must_order_by_case, :case_pack_size, :safety_stock, :current_stock, :delivery_cycle_days, :delivery_template_id,
                    :created_at, :updated_at
                )
                """,
                {
                    "code": code,
                    "name": name,
                    "category": category,
                    "unit_price": unit_price,
                    "must_order_by_case": 1 if category_defaults.get("must_order_by_case") else 0,
                    "case_pack_size": float(category_defaults.get("case_pack_size") or 1.0),
                    "safety_stock": float(category_defaults.get("safety_stock") or 0.0),
                    "current_stock": float(category_defaults.get("current_stock") or 0.0),
                    "delivery_cycle_days": int(category_defaults.get("delivery_cycle_days") or 1),
                    "delivery_template_id": int(category_defaults["delivery_template_id"]) if category_defaults.get("delivery_template_id") is not None else None,
                    "created_at": now,
                    "updated_at": now,
                },
            )
            added_products.append(
                {
                    "product_code": code,
                    "product_name": name,
                    "category_name": category,
                    "unit_price": round(unit_price, 2),
                }
            )
            continue
        next_name = current["product_name"] or name
        next_category = current["category_name"] or category
        next_must_order_by_case = current["must_order_by_case"]
        next_case_pack_size = current["case_pack_size"]
        next_safety_stock = current["safety_stock"]
        next_current_stock = current["current_stock"]
        next_delivery_cycle_days = current["delivery_cycle_days"]
        next_delivery_template_id = current["delivery_template_id"]
        if current["delivery_template_id"] is None and category_defaults.get("delivery_template_id") is not None:
            next_must_order_by_case = bool(category_defaults.get("must_order_by_case"))
            next_case_pack_size = float(category_defaults.get("case_pack_size") or 1.0)
            next_safety_stock = float(category_defaults.get("safety_stock") or 0.0)
            next_current_stock = float(category_defaults.get("current_stock") or 0.0)
            next_delivery_cycle_days = int(category_defaults.get("delivery_cycle_days") or 1)
            next_delivery_template_id = int(category_defaults["delivery_template_id"])
        if (
            (not current["product_name"] and name)
            or (not current["category_name"] and category)
            or abs(float(current["unit_price"] or 0.0) - unit_price) >= 0.01
            or next_must_order_by_case != current["must_order_by_case"]
            or abs(next_case_pack_size - current["case_pack_size"]) >= 0.01
            or abs(next_safety_stock - current["safety_stock"]) >= 0.01
            or abs(next_current_stock - current["current_stock"]) >= 0.01
            or next_delivery_cycle_days != current["delivery_cycle_days"]
            or next_delivery_template_id != current["delivery_template_id"]
        ):
            db.exec(
                """
                UPDATE product_master
                SET product_name = :name,
                    category_name = :category,
                    unit_price = :unit_price,
                    must_order_by_case = :must_order_by_case,
                    case_pack_size = :case_pack_size,
                    safety_stock = :safety_stock,
                    current_stock = :current_stock,
                    delivery_cycle_days = :delivery_cycle_days,
                    delivery_template_id = :delivery_template_id,
                    updated_at = :updated_at
                WHERE product_code = :code
                """,
                {
                    "code": code,
                    "name": next_name,
                    "category": next_category,
                    "unit_price": unit_price,
                    "must_order_by_case": 1 if next_must_order_by_case else 0,
                    "case_pack_size": next_case_pack_size,
                    "safety_stock": next_safety_stock,
                    "current_stock": next_current_stock,
                    "delivery_cycle_days": next_delivery_cycle_days,
                    "delivery_template_id": next_delivery_template_id,
                    "updated_at": now,
                },
            )
            updated_products.append(
                {
                    "product_code": code,
                    "product_name": next_name,
                    "category_name": next_category,
                    "unit_price": round(unit_price, 2),
                }
            )
    invalidate_product_master_cache()
    return {"added_products": added_products, "updated_products": updated_products}


def _read_product_master_rows():
    rows = db.fetchall(
        """
        SELECT
            product_code, product_name, category_name, unit_price,
            is_train_enabled, is_predict_enabled, is_eval_enabled,
            must_order_by_case, case_pack_size, safety_stock, current_stock, delivery_cycle_days,
            delivery_template_id,
            created_at, updated_at
        FROM product_master
        ORDER BY category_name, product_name, product_code
        """
    )
    return [
        {
            "product_code": _normalize_product_code(row[0]),
            "product_name": str(row[1] or ""),
            "category_name": str(row[2] or ""),
            "unit_price": round(float(row[3] or 0.0), 2),
            "is_train_enabled": bool(int(row[4] or 0)),
            "is_predict_enabled": bool(int(row[5] or 0)),
            "is_eval_enabled": bool(int(row[6] or 0)),
            "must_order_by_case": bool(int(row[7] or 0)),
            "case_pack_size": round(float(row[8] or 1.0), 2),
            "safety_stock": round(float(row[9] or 0.0), 2),
            "current_stock": round(float(row[10] or 0.0), 2),
            "delivery_cycle_days": int(row[11] or 1),
            "delivery_template_id": int(row[12]) if row[12] is not None else None,
            "created_at": str(row[13]),
            "updated_at": str(row[14]),
        }
        for row in rows
    ]


def list_product_master(sync_with_sources=True):
    init_product_master_db()
    if not sync_with_sources:
        # 显式不同步：始终读最新(调用方通常刚写完想看实时结果)
        return _read_product_master_rows()
    # 同步路径：短 TTL 缓存，避免预测链路里逐 horizon 重复触发昂贵的全表同步
    now = time.monotonic()
    if _PM_CACHE["rows"] is not None and (now - _PM_CACHE["ts"]) < _PM_CACHE_TTL:
        return _PM_CACHE["rows"]
    sync_product_master_from_sources()
    rows = _read_product_master_rows()
    _PM_CACHE["rows"] = rows
    _PM_CACHE["ts"] = time.monotonic()
    return rows


def update_product_master(
    product_code,
    is_train_enabled=None,
    is_predict_enabled=None,
    is_eval_enabled=None,
    must_order_by_case=None,
    case_pack_size=None,
    safety_stock=None,
    current_stock=None,
    delivery_cycle_days=None,
    delivery_template_id=_NOT_PROVIDED,
):
    init_product_master_db()
    code = _normalize_product_code(product_code)
    if not code:
        raise ValueError("商品代码不能为空")
    existing = db.fetchone(
        """
        SELECT
            product_code, is_train_enabled, is_predict_enabled, is_eval_enabled,
            must_order_by_case, case_pack_size, safety_stock, current_stock, delivery_cycle_days,
            delivery_template_id
        FROM product_master
        WHERE product_code = :code
        LIMIT 1
        """,
        {"code": code},
    )
    if not existing:
        raise ValueError("商品代码不存在，请先同步商品代码主数据")
    next_is_train_enabled = bool(existing[1]) if is_train_enabled is None else bool(is_train_enabled)
    next_is_predict_enabled = bool(existing[2]) if is_predict_enabled is None else bool(is_predict_enabled)
    next_is_eval_enabled = bool(existing[3]) if is_eval_enabled is None else bool(is_eval_enabled)
    next_must_order_by_case = bool(existing[4]) if must_order_by_case is None else bool(must_order_by_case)
    next_case_pack_size = float(existing[5] or 1.0) if case_pack_size is None else float(case_pack_size or 0.0)
    next_safety_stock = float(existing[6] or 0.0) if safety_stock is None else float(safety_stock or 0.0)
    next_current_stock = float(existing[7] or 0.0) if current_stock is None else float(current_stock or 0.0)
    next_delivery_cycle_days = int(existing[8] or 1) if delivery_cycle_days is None else int(delivery_cycle_days or 1)
    next_delivery_template_id = existing[9] if delivery_template_id is _NOT_PROVIDED else delivery_template_id
    if next_case_pack_size <= 0:
        raise ValueError("箱规必须大于 0")
    if next_safety_stock < 0:
        raise ValueError("安全库存不能小于 0")
    if next_current_stock < 0:
        raise ValueError("当前库存不能小于 0")
    if next_delivery_cycle_days < 1 or next_delivery_cycle_days > 7:
        raise ValueError("配送周期必须在 1 到 7 天之间")
    db.exec(
        """
        UPDATE product_master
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
        WHERE product_code = :code
        """,
        {
            "code": code,
            "is_train_enabled": 1 if next_is_train_enabled else 0,
            "is_predict_enabled": 1 if next_is_predict_enabled else 0,
            "is_eval_enabled": 1 if next_is_eval_enabled else 0,
            "must_order_by_case": 1 if next_must_order_by_case else 0,
            "case_pack_size": next_case_pack_size,
            "safety_stock": next_safety_stock,
            "current_stock": next_current_stock,
            "delivery_cycle_days": next_delivery_cycle_days,
            "delivery_template_id": int(next_delivery_template_id) if next_delivery_template_id not in (None, "", "null") else None,
            "updated_at": datetime.now().isoformat(),
        },
    )
    invalidate_product_master_cache()


def update_product_master_batch(items):
    rows = list(items or [])
    if not rows:
        return 0
    updated = 0
    for item in rows:
        update_product_master(
            product_code=item.get("product_code"),
            is_train_enabled=item.get("is_train_enabled"),
            is_predict_enabled=item.get("is_predict_enabled"),
            is_eval_enabled=item.get("is_eval_enabled"),
            must_order_by_case=item.get("must_order_by_case"),
            case_pack_size=item.get("case_pack_size"),
            safety_stock=item.get("safety_stock"),
            current_stock=item.get("current_stock"),
            delivery_cycle_days=item.get("delivery_cycle_days"),
            delivery_template_id=item["delivery_template_id"] if "delivery_template_id" in item else _NOT_PROVIDED,
        )
        updated += 1
    return updated


def align_products_to_category_defaults(category_name):
    init_product_master_db()
    name = str(category_name or "").strip()
    if not name:
        raise ValueError("品类不能为空")
    category_defaults = get_category_defaults_map().get(name)
    if category_defaults is None:
        raise ValueError("品类不存在，请先同步品类主数据")
    updated = db.fetchone(
        "SELECT COUNT(*) FROM product_master WHERE category_name = :category_name",
        {"category_name": name},
    )
    target_count = int((updated[0] if updated else 0) or 0)
    if target_count <= 0:
        return {"updated": 0}
    db.exec(
        """
        UPDATE product_master
        SET must_order_by_case = :must_order_by_case,
            case_pack_size = :case_pack_size,
            safety_stock = :safety_stock,
            current_stock = :current_stock,
            delivery_cycle_days = :delivery_cycle_days,
            delivery_template_id = :delivery_template_id,
            updated_at = :updated_at
        WHERE category_name = :category_name
        """,
        {
            "category_name": name,
            "must_order_by_case": 1 if category_defaults.get("must_order_by_case") else 0,
            "case_pack_size": float(category_defaults.get("case_pack_size") or 1.0),
            "safety_stock": float(category_defaults.get("safety_stock") or 0.0),
            "current_stock": float(category_defaults.get("current_stock") or 0.0),
            "delivery_cycle_days": int(category_defaults.get("delivery_cycle_days") or 1),
            "delivery_template_id": int(category_defaults["delivery_template_id"]) if category_defaults.get("delivery_template_id") is not None else None,
            "updated_at": datetime.now().isoformat(),
        },
    )
    invalidate_product_master_cache()
    return {"updated": target_count}


def _expand_product_identifiers(values):
    normalized = {_normalize_product_code(value) for value in (values or [])}
    normalized = {value for value in normalized if value}
    if not normalized:
        return set()
    expanded = set(normalized)
    placeholders = ", ".join(f":v{i}" for i in range(len(normalized)))
    params = {f"v{i}": value for i, value in enumerate(sorted(normalized))}
    try:
        rows = db.fetchall(
            f"""
            SELECT DISTINCT
                TRIM(COALESCE(商品条码, '')) AS 商品条码,
                TRIM(COALESCE(商品代码, '')) AS 商品代码
            FROM 订单明细
            WHERE TRIM(COALESCE(商品条码, '')) IN ({placeholders})
               OR TRIM(COALESCE(商品代码, '')) IN ({placeholders})
            """,
            params,
        )
    except Exception:
        return expanded
    for barcode, product_code in rows:
        barcode_text = _normalize_product_code(barcode)
        product_code_text = _normalize_product_code(product_code)
        if barcode_text:
            expanded.add(barcode_text)
        if product_code_text:
            expanded.add(product_code_text)
    return expanded


def get_product_master_df(train_only=False, predict_only=False, eval_only=False):
    rows = list_product_master()
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(
            columns=[
                "product_code", "product_name", "category_name", "unit_price",
                "is_train_enabled", "is_predict_enabled", "is_eval_enabled",
                "must_order_by_case", "case_pack_size", "safety_stock", "current_stock", "delivery_cycle_days",
                "delivery_template_id",
            ]
        )
    if train_only:
        df = df[df["is_train_enabled"] == True].copy()
    if predict_only:
        df = df[df["is_predict_enabled"] == True].copy()
    if eval_only:
        df = df[df["is_eval_enabled"] == True].copy()
    return df.reset_index(drop=True)


def _build_enabled_product_codes(flag):
    df = get_product_master_df(**{flag: True})
    if df.empty:
        return set()
    return _expand_product_identifiers(df["product_code"].astype(str).apply(_normalize_product_code).tolist())


def get_train_enabled_product_codes():
    return _cached_enabled_codes("train", lambda: _build_enabled_product_codes("train_only"))


def get_predict_enabled_product_codes():
    return _cached_enabled_codes("predict", lambda: _build_enabled_product_codes("predict_only"))


def get_eval_enabled_product_codes():
    return _cached_enabled_codes("eval", lambda: _build_enabled_product_codes("eval_only"))


def get_product_price_map():
    rows = list_product_master(sync_with_sources=False)
    return {
        _normalize_product_code(row.get("product_code")): float(row.get("unit_price") or 0.0)
        for row in rows
        if _normalize_product_code(row.get("product_code"))
    }
