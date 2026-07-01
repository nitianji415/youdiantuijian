"""白盒可配置产品评分系统。

每个产品在其品类内得到一个 0-100 的综合分，由多个【打分维度】加权得到：
- 自动维度(auto)：从 sku_level_profiles 取数(复购率/品类占比/占比趋势/稳定度)，品类内 min-max 归一化。
- 手动维度(manual)：用户在页面按固定刻度打分(如 利润水平 1-5、订货偏好 1-5)，按刻度归一化。
- 用户可新增维度、调权重、启停。

综合分 = Σ(权重 × 归一化分) / Σ(权重)。每个维度的 原始值/归一化/权重/贡献 都会回传，
保证评级"为什么是这个分"清晰可见，而非黑盒。综合分可供订货决策取舍。
"""
from datetime import datetime

import pandas as pd
from sqlalchemy import text

import db

# 内置维度。source: auto(自动取数) / manual(手动打分)。
# metric: auto 维度对应 sku_level_profiles 的列。norm: scale(按刻度) / minmax(品类内归一)。
_BUILTIN_DIMENSIONS = [
    {"dim_key": "repurchase", "display_name": "复购率", "source": "auto", "metric": "repurchase_rate",
     "direction": "high", "norm": "minmax", "weight": 1.5, "value_min": 0, "value_max": 0, "sort_order": 1},
    {"dim_key": "share", "display_name": "品类销量占比", "source": "auto", "metric": "category_share",
     "direction": "high", "norm": "minmax", "weight": 1.5, "value_min": 0, "value_max": 0, "sort_order": 2},
    {"dim_key": "trend", "display_name": "占比趋势", "source": "auto", "metric": "share_trend",
     "direction": "high", "norm": "minmax", "weight": 0.8, "value_min": 0, "value_max": 0, "sort_order": 3},
    {"dim_key": "stability", "display_name": "近期稳定度", "source": "auto", "metric": "decay_factor",
     "direction": "high", "norm": "minmax", "weight": 0.8, "value_min": 0, "value_max": 0, "sort_order": 4},
    {"dim_key": "profit", "display_name": "利润水平", "source": "manual", "metric": None,
     "direction": "high", "norm": "scale", "weight": 1.2, "value_min": 1, "value_max": 5, "sort_order": 5},
    {"dim_key": "preference", "display_name": "订货偏好", "source": "manual", "metric": None,
     "direction": "high", "norm": "scale", "weight": 1.0, "value_min": 1, "value_max": 5, "sort_order": 6},
]

_AUTO_METRIC_LABEL = {
    "repurchase_rate": "复购率",
    "category_share": "品类销量占比",
    "share_trend": "占比趋势",
    "decay_factor": "近期稳定度(近7天/前28天均量)",
}


def init_scoring_db():
    db.exec(
        """
        CREATE TABLE IF NOT EXISTS scoring_dimensions (
            id INT AUTO_INCREMENT PRIMARY KEY,
            dim_key VARCHAR(64) NOT NULL UNIQUE,
            display_name VARCHAR(128) NOT NULL,
            source VARCHAR(16) NOT NULL DEFAULT 'manual',
            metric VARCHAR(64),
            direction VARCHAR(8) NOT NULL DEFAULT 'high',
            norm VARCHAR(16) NOT NULL DEFAULT 'scale',
            weight DOUBLE NOT NULL DEFAULT 1.0,
            value_min DOUBLE NOT NULL DEFAULT 1,
            value_max DOUBLE NOT NULL DEFAULT 5,
            enabled INT NOT NULL DEFAULT 1,
            is_builtin INT NOT NULL DEFAULT 0,
            sort_order INT NOT NULL DEFAULT 100,
            updated_at TEXT
        )
        """
    )
    db.exec(
        """
        CREATE TABLE IF NOT EXISTS product_score_inputs (
            id INT AUTO_INCREMENT PRIMARY KEY,
            store_id VARCHAR(64) NOT NULL,
            category_name VARCHAR(255) NOT NULL,
            product_code VARCHAR(255) NOT NULL,
            dim_key VARCHAR(64) NOT NULL,
            value DOUBLE,
            updated_at TEXT,
            UNIQUE KEY uq_score_input (store_id, category_name, product_code, dim_key)
        )
        """
    )
    # 首次写入内置维度
    existing = {r[0] for r in db.fetchall("SELECT dim_key FROM scoring_dimensions")}
    now = datetime.now().isoformat()
    for d in _BUILTIN_DIMENSIONS:
        if d["dim_key"] in existing:
            continue
        db.exec(
            """
            INSERT INTO scoring_dimensions
                (dim_key, display_name, source, metric, direction, norm, weight, value_min, value_max, enabled, is_builtin, sort_order, updated_at)
            VALUES (:dim_key,:display_name,:source,:metric,:direction,:norm,:weight,:value_min,:value_max,1,1,:sort_order,:updated_at)
            """,
            {**d, "updated_at": now},
        )


def get_dimensions(only_enabled=False):
    init_scoring_db()
    sql = "SELECT dim_key, display_name, source, metric, direction, norm, weight, value_min, value_max, enabled, is_builtin, sort_order FROM scoring_dimensions"
    if only_enabled:
        sql += " WHERE enabled = 1"
    sql += " ORDER BY sort_order, id"
    rows = db.fetchall(sql)
    out = []
    for r in rows:
        out.append({
            "dim_key": r[0], "display_name": r[1], "source": r[2], "metric": r[3],
            "direction": r[4], "norm": r[5], "weight": float(r[6] or 0.0),
            "value_min": float(r[7] or 0.0), "value_max": float(r[8] or 0.0),
            "enabled": int(r[9] or 0), "is_builtin": int(r[10] or 0), "sort_order": int(r[11] or 100),
            "metric_label": _AUTO_METRIC_LABEL.get(r[3], r[1]),
        })
    return out


def update_dimension_weights(weight_map, enabled_map=None):
    init_scoring_db()
    now = datetime.now().isoformat()
    enabled_map = enabled_map or {}
    for dim_key, w in (weight_map or {}).items():
        try:
            w = max(0.0, float(w))
        except Exception:
            continue
        en = 1 if enabled_map.get(dim_key, True) else 0
        db.exec(
            "UPDATE scoring_dimensions SET weight=:w, enabled=:en, updated_at=:t WHERE dim_key=:k",
            {"w": w, "en": en, "t": now, "k": dim_key},
        )


def add_dimension(display_name, weight=1.0, direction="high", value_min=1, value_max=5):
    init_scoring_db()
    name = str(display_name or "").strip()
    if not name:
        raise ValueError("维度名称不能为空")
    # 生成 dim_key
    base = "custom_" + "".join(ch for ch in name if ch.isalnum())[:24].lower()
    existing = {r[0] for r in db.fetchall("SELECT dim_key FROM scoring_dimensions")}
    dim_key = base or "custom_dim"
    i = 1
    while dim_key in existing:
        dim_key = f"{base}_{i}"; i += 1
    max_order = db.fetchone("SELECT COALESCE(MAX(sort_order),0) FROM scoring_dimensions")
    db.exec(
        """
        INSERT INTO scoring_dimensions
            (dim_key, display_name, source, metric, direction, norm, weight, value_min, value_max, enabled, is_builtin, sort_order, updated_at)
        VALUES (:k,:n,'manual',NULL,:dir,'scale',:w,:vmin,:vmax,1,0,:so,:t)
        """,
        {"k": dim_key, "n": name, "dir": "low" if str(direction) == "low" else "high",
         "w": max(0.0, float(weight or 1.0)), "vmin": float(value_min or 1), "vmax": float(value_max or 5),
         "so": int(max_order[0] or 0) + 1, "t": datetime.now().isoformat()},
    )
    return dim_key


def delete_dimension(dim_key):
    init_scoring_db()
    row = db.fetchone("SELECT is_builtin FROM scoring_dimensions WHERE dim_key=:k", {"k": dim_key})
    if not row:
        return
    if int(row[0] or 0) == 1:
        raise ValueError("内置维度不可删除，可将权重设为 0 或停用")
    db.exec("DELETE FROM scoring_dimensions WHERE dim_key=:k", {"k": dim_key})
    db.exec("DELETE FROM product_score_inputs WHERE dim_key=:k", {"k": dim_key})


def save_manual_inputs(store_id, category_name, inputs):
    """inputs: list of {product_code, dim_key, value}。"""
    init_scoring_db()
    now = datetime.now().isoformat()
    for item in inputs or []:
        pc = str(item.get("product_code") or "").strip()
        dk = str(item.get("dim_key") or "").strip()
        if not pc or not dk:
            continue
        val = item.get("value")
        try:
            val = float(val) if val not in (None, "") else None
        except Exception:
            val = None
        db.exec(
            """
            INSERT INTO product_score_inputs (store_id, category_name, product_code, dim_key, value, updated_at)
            VALUES (:s,:c,:p,:d,:v,:t)
            ON DUPLICATE KEY UPDATE value=VALUES(value), updated_at=VALUES(updated_at)
            """,
            {"s": str(store_id), "c": str(category_name), "p": pc, "d": dk, "v": val, "t": now},
        )


def _get_manual_inputs(store_id, category_name):
    rows = db.fetchall(
        "SELECT product_code, dim_key, value FROM product_score_inputs WHERE store_id=:s AND category_name=:c",
        {"s": str(store_id), "c": str(category_name)},
    )
    out = {}
    for pc, dk, v in rows:
        out.setdefault(str(pc), {})[str(dk)] = (float(v) if v is not None else None)
    return out


def _product_name_map():
    try:
        rows = db.fetchall("SELECT product_code, product_name FROM product_master")
        return {str(r[0]): str(r[1] or "") for r in rows}
    except Exception:
        return {}


def list_categories(store_id=None):
    init_scoring_db()
    if store_id:
        rows = db.fetchall(
            "SELECT DISTINCT category_name FROM sku_level_profiles WHERE store_id=:s ORDER BY category_name",
            {"s": str(store_id)},
        )
    else:
        rows = db.fetchall("SELECT DISTINCT category_name FROM sku_level_profiles ORDER BY category_name")
    return [str(r[0]) for r in rows if r[0]]


def list_stores():
    init_scoring_db()
    rows = db.fetchall("SELECT DISTINCT store_id FROM sku_level_profiles ORDER BY store_id")
    return [str(r[0]) for r in rows if r[0]]


def _normalize_series(values, mode, direction, vmin, vmax):
    """返回 0-100 的归一化分数列表。"""
    vals = [float(v) if v is not None else None for v in values]
    present = [v for v in vals if v is not None]
    if mode == "scale":
        lo, hi = float(vmin), float(vmax)
        rng = hi - lo if hi > lo else 1.0
        norm = [((v - lo) / rng * 100.0) if v is not None else None for v in vals]
    else:  # minmax 品类内
        if not present:
            return [None] * len(vals)
        lo, hi = min(present), max(present)
        rng = hi - lo
        if rng <= 1e-12:
            norm = [50.0 if v is not None else None for v in vals]
        else:
            norm = [((v - lo) / rng * 100.0) if v is not None else None for v in vals]
    if direction == "low":
        norm = [(100.0 - x) if x is not None else None for x in norm]
    return [max(0.0, min(100.0, x)) if x is not None else None for x in norm]


def compute_category_scores(store_id, category_name):
    """返回该品类下每个产品的综合分 + 各维度明细(原始值/归一化/权重/贡献)，按综合分降序。"""
    init_scoring_db()
    # 确保 sku_level_profiles 含复购率等新列(兼容尚未用新代码重算等级的旧库)
    try:
        from services.sku_level_service import init_sku_level_db
        init_sku_level_db()
    except Exception:
        pass
    dims = get_dimensions(only_enabled=True)
    prof = db.fetchall(
        """
        SELECT product_code, sku_level, category_share, decay_factor, share_trend,
               repurchase_rate, repurchase_customers, recent28_qty, recent7_avg_qty
        FROM sku_level_profiles WHERE store_id=:s AND category_name=:c
        """,
        {"s": str(store_id), "c": str(category_name)},
    )
    if not prof:
        return {"dimensions": dims, "products": []}
    name_map = _product_name_map()
    manual = _get_manual_inputs(store_id, category_name)
    auto_cols = {"repurchase_rate": 5, "category_share": 2, "share_trend": 4, "decay_factor": 3}
    products = []
    for r in prof:
        pc = str(r[0])
        products.append({
            "product_code": pc,
            "product_name": name_map.get(pc, pc),
            "old_level": str(r[1] or "D"),
            "category_share": float(r[2] or 0.0),
            "decay_factor": float(r[3] or 0.0),
            "share_trend": float(r[4] or 0.0),
            "repurchase_rate": float(r[5] or 0.0),
            "repurchase_customers": int(r[6] or 0),
            "recent28_qty": float(r[7] or 0.0),
            "recent7_avg_qty": float(r[8] or 0.0),
            "_dims": {},
        })
    total_weight = sum(d["weight"] for d in dims) or 1.0
    # 每个维度算归一化
    for d in dims:
        dk = d["dim_key"]
        if d["source"] == "auto" and d["metric"] in auto_cols:
            raw = [p[d["metric"]] for p in products]
        else:
            raw = [manual.get(p["product_code"], {}).get(dk) for p in products]
        norm = _normalize_series(raw, d["norm"], d["direction"], d["value_min"], d["value_max"])
        for p, rv, nv in zip(products, raw, norm):
            contrib = (nv * d["weight"] / total_weight) if nv is not None else 0.0
            p["_dims"][dk] = {
                "raw": rv,
                "norm": round(nv, 1) if nv is not None else None,
                "weight": d["weight"],
                "contribution": round(contrib, 1),
                "is_missing": nv is None,
            }
    # 综合分 = Σ贡献 (缺失维度按该维度品类均值代偿，避免拉低)
    for p in products:
        contribs, used_w = 0.0, 0.0
        for d in dims:
            cell = p["_dims"][d["dim_key"]]
            if cell["norm"] is not None:
                contribs += cell["norm"] * d["weight"]
                used_w += d["weight"]
        p["final_score"] = round(contribs / used_w, 1) if used_w > 0 else 0.0
    products.sort(key=lambda x: x["final_score"], reverse=True)
    n = len(products)
    for i, p in enumerate(products):
        p["rank"] = i + 1
        q = (i + 1) / n if n else 1
        p["score_level"] = "A" if q <= 0.25 else "B" if q <= 0.5 else "C" if q <= 0.75 else "D"
    return {"dimensions": dims, "products": products, "total_weight": round(total_weight, 2)}


def get_composite_scores(store_id, category_name):
    """供订货决策机制调用：返回 {product_code: final_score(0-100)}。"""
    res = compute_category_scores(store_id, category_name)
    return {p["product_code"]: p["final_score"] for p in res.get("products", [])}
