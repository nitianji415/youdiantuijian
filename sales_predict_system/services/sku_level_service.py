from datetime import datetime

import pandas as pd
from sqlalchemy import text

import db
from ml.sku import load_sku_sales_data
from services.repurchase_service import compute_product_repurchase_rates


def init_sku_level_db():
    db.exec(
        """
        CREATE TABLE IF NOT EXISTS sku_level_profiles (
            id INT AUTO_INCREMENT PRIMARY KEY,
            store_id VARCHAR(64) NOT NULL,
            category_name VARCHAR(255) NOT NULL,
            product_code VARCHAR(255) NOT NULL,
            sku_level VARCHAR(8) NOT NULL,
            category_share DOUBLE,
            decay_factor DOUBLE,
            share_trend DOUBLE,
            recent28_qty DOUBLE,
            prev28_qty DOUBLE,
            recent7_avg_qty DOUBLE,
            repurchase_rate DOUBLE,
            repurchase_customers INT,
            repurchase_buyers INT,
            updated_at TEXT NOT NULL,
            UNIQUE KEY uq_sku_level_profile (store_id, category_name, product_code)
        )
        """
    )
    # 兼容已存在的旧表：缺列则补列
    for col, ddl in [
        ("repurchase_rate", "ADD COLUMN repurchase_rate DOUBLE"),
        ("repurchase_customers", "ADD COLUMN repurchase_customers INT"),
        ("repurchase_buyers", "ADD COLUMN repurchase_buyers INT"),
    ]:
        exists = db.fetchone(
            "SELECT COUNT(*) FROM information_schema.COLUMNS WHERE TABLE_SCHEMA=DATABASE() "
            "AND TABLE_NAME='sku_level_profiles' AND COLUMN_NAME=:c",
            {"c": col},
        )
        if exists and int(exists[0]) == 0:
            try:
                db.exec(f"ALTER TABLE sku_level_profiles {ddl}")
            except Exception:
                pass


def _compute_level_rows(snapshot_date=None):
    df = load_sku_sales_data()
    if df is None or df.empty:
        return []
    df = df.copy()
    df["日期"] = pd.to_datetime(df["日期"], errors="coerce").dt.tz_localize(None).dt.normalize()
    snapshot_ts = pd.Timestamp(snapshot_date).normalize() if snapshot_date is not None else pd.Timestamp(df["日期"].max()).normalize()
    df = df[df["日期"] < snapshot_ts].copy()
    if df.empty:
        return []

    end_recent = snapshot_ts - pd.Timedelta(days=1)
    recent28_start = end_recent - pd.Timedelta(days=27)
    prev28_end = recent28_start - pd.Timedelta(days=1)
    prev28_start = prev28_end - pd.Timedelta(days=27)
    recent7_start = end_recent - pd.Timedelta(days=6)

    recent28 = df[(df["日期"] >= recent28_start) & (df["日期"] <= end_recent)].copy()
    prev28 = df[(df["日期"] >= prev28_start) & (df["日期"] <= prev28_end)].copy()
    recent7 = df[(df["日期"] >= recent7_start) & (df["日期"] <= end_recent)].copy()

    base_keys = ["门店编码", "商品类别", "商品代码"]
    recent28_sku = recent28.groupby(base_keys, as_index=False)["当日销售量"].sum().rename(columns={"当日销售量": "recent28_qty"})
    prev28_sku = prev28.groupby(base_keys, as_index=False)["当日销售量"].sum().rename(columns={"当日销售量": "prev28_qty"})
    recent7_sku = recent7.groupby(base_keys, as_index=False)["当日销售量"].mean().rename(columns={"当日销售量": "recent7_avg_qty"})
    recent28_cat = recent28.groupby(["门店编码", "商品类别"], as_index=False)["当日销售量"].sum().rename(columns={"当日销售量": "recent28_cat_qty"})
    prev28_cat = prev28.groupby(["门店编码", "商品类别"], as_index=False)["当日销售量"].sum().rename(columns={"当日销售量": "prev28_cat_qty"})

    scored = recent28_sku.merge(prev28_sku, on=base_keys, how="outer")
    scored = scored.merge(recent7_sku, on=base_keys, how="left")
    scored = scored.merge(recent28_cat, on=["门店编码", "商品类别"], how="left")
    scored = scored.merge(prev28_cat, on=["门店编码", "商品类别"], how="left")
    for col in ["recent28_qty", "prev28_qty", "recent7_avg_qty", "recent28_cat_qty", "prev28_cat_qty"]:
        scored[col] = pd.to_numeric(scored[col], errors="coerce").fillna(0.0)
    scored["category_share"] = scored["recent28_qty"] / scored["recent28_cat_qty"].replace(0, pd.NA)
    scored["category_share"] = scored["category_share"].fillna(0.0)
    prev_share = scored["prev28_qty"] / scored["prev28_cat_qty"].replace(0, pd.NA)
    prev_share = prev_share.fillna(0.0)
    scored["share_trend"] = scored["category_share"] - prev_share
    prev28_avg = scored["prev28_qty"] / 28.0
    scored["decay_factor"] = scored["recent7_avg_qty"] / prev28_avg.replace(0, pd.NA)
    scored["decay_factor"] = scored["decay_factor"].fillna(1.0)

    # 复购率（顾客忠诚度）：来自 支付记录×订单明细。按 (门店,商品) 合并到评分。
    repurchase = compute_product_repurchase_rates()
    if repurchase is not None and not repurchase.empty:
        scored["_店"] = scored["门店编码"].astype(str)
        scored["_商"] = scored["商品代码"].astype(str)
        rp = repurchase.rename(columns={"门店编码": "_店", "商品代码": "_商"})
        scored = scored.merge(rp, on=["_店", "_商"], how="left").drop(columns=["_店", "_商"])
    for col in ["repurchase_rate", "repurchase_customers", "repurchase_buyers", "repurchase_reliable"]:
        if col not in scored.columns:
            scored[col] = 0.0
        scored[col] = pd.to_numeric(scored[col], errors="coerce").fillna(0.0)

    _UP = {"B": "A", "C": "B", "D": "C"}
    all_rows = []
    for (_, _), group in scored.groupby(["门店编码", "商品类别"], sort=False):
        g = group.sort_values(["category_share", "decay_factor", "share_trend"], ascending=[False, False, False]).reset_index(drop=True)
        n = len(g)
        cut_a = max(1, int((n * 0.25) + 0.9999))
        cut_b = max(cut_a, int((n * 0.50) + 0.9999))
        cut_c = max(cut_b, int((n * 0.75) + 0.9999))
        # 品类内"高复购"阈值：可靠样本(顾客数达标)复购率的 2/3 分位，且 > 0
        rel = g[(g["repurchase_reliable"] > 0) & (g["repurchase_rate"] > 0)]["repurchase_rate"]
        loyal_threshold = float(rel.quantile(0.667)) if len(rel) >= 3 else None
        levels = []
        for idx, row in g.iterrows():
            pos = idx + 1
            if pos <= cut_a:
                level = "A"
            elif pos <= cut_b:
                level = "B"
            elif pos <= cut_c:
                level = "C"
            else:
                level = "D"
            if float(row["decay_factor"] or 0.0) < 0.60 and level in {"A", "B"}:
                level = "C" if level == "B" else "B"
            if float(row["category_share"] or 0.0) < 0.05 and float(row["decay_factor"] or 0.0) < 0.70:
                level = "D"
            # 复购升级：顾客忠诚度高的招牌品在品类内升一级(最高 A)，奖励"愿意回头买"
            if (
                loyal_threshold is not None
                and float(row.get("repurchase_reliable") or 0.0) > 0
                and float(row.get("repurchase_rate") or 0.0) >= loyal_threshold
            ):
                level = _UP.get(level, level)
            levels.append(level)
        g["sku_level"] = levels
        all_rows.extend(g.to_dict(orient="records"))
    return all_rows


def recalculate_sku_levels(snapshot_date=None):
    init_sku_level_db()
    rows = _compute_level_rows(snapshot_date=snapshot_date)
    now = datetime.now().isoformat()
    with db.get_engine().begin() as conn:
        conn.execute(text("DELETE FROM sku_level_profiles"))
        if rows:
            conn.execute(
                text(
                    """
                    INSERT INTO sku_level_profiles (
                        store_id, category_name, product_code, sku_level, category_share,
                        decay_factor, share_trend, recent28_qty, prev28_qty, recent7_avg_qty,
                        repurchase_rate, repurchase_customers, repurchase_buyers, updated_at
                    ) VALUES (
                        :store_id, :category_name, :product_code, :sku_level, :category_share,
                        :decay_factor, :share_trend, :recent28_qty, :prev28_qty, :recent7_avg_qty,
                        :repurchase_rate, :repurchase_customers, :repurchase_buyers, :updated_at
                    )
                    """
                ),
                [
                    {
                        "store_id": str(item.get("门店编码") or ""),
                        "category_name": str(item.get("商品类别") or ""),
                        "product_code": str(item.get("商品代码") or ""),
                        "sku_level": str(item.get("sku_level") or "D"),
                        "category_share": float(item.get("category_share") or 0.0),
                        "decay_factor": float(item.get("decay_factor") or 1.0),
                        "share_trend": float(item.get("share_trend") or 0.0),
                        "recent28_qty": float(item.get("recent28_qty") or 0.0),
                        "prev28_qty": float(item.get("prev28_qty") or 0.0),
                        "recent7_avg_qty": float(item.get("recent7_avg_qty") or 0.0),
                        "repurchase_rate": float(item.get("repurchase_rate") or 0.0),
                        "repurchase_customers": int(item.get("repurchase_customers") or 0),
                        "repurchase_buyers": int(item.get("repurchase_buyers") or 0),
                        "updated_at": now,
                    }
                    for item in rows
                ],
            )
    return {"count": len(rows), "updated_at": now}


def get_sku_level_profile_map(store_id, category_name):
    init_sku_level_db()
    rows = db.fetchall(
        """
        SELECT product_code, sku_level, category_share, decay_factor, share_trend,
               repurchase_rate, repurchase_customers
        FROM sku_level_profiles
        WHERE store_id = :store_id AND category_name = :category_name
        """,
        {"store_id": str(store_id), "category_name": str(category_name)},
    )
    return {
        str(r[0] or ""): {
            "SKU等级": str(r[1] or "D"),
            "品类占比": float(r[2]) if r[2] is not None else 0.0,
            "衰减系数": float(r[3]) if r[3] is not None else 1.0,
            "占比趋势": float(r[4]) if r[4] is not None else 0.0,
            "复购率": float(r[5]) if len(r) > 5 and r[5] is not None else 0.0,
            "复购顾客数": int(r[6]) if len(r) > 6 and r[6] is not None else 0,
        }
        for r in rows
    }
