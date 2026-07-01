"""
数据迁移：将 product_master.product_code 从旧商品代码迁移为商品条码

匹配优先级（针对每条 product_master 记录）：
  1. product_name 匹配 订单明细.商品名称 → 取该名称下销量最大的条码
  2. 名称未匹配到 → product_code 匹配 订单明细.商品代码 → 取该代码下销量最大的条码
  3. 两项都匹配不上 → 保留原 product_code 不动，打印警告

处理 PK 冲突：若目标条码已存在于 product_master，则合并（删除旧行，保留目标行的开关配置）

用法：
  cd sales_predict_system
  python3 scripts/migrate_product_code_to_barcode.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import db


def _load_barcode_map():
    """从订单明细加载 (条码, 名称, 旧代码) 三列，构建两个查找 dict。"""
    df = pd.read_sql(
        """
        SELECT
            TRIM(商品条码)  AS 商品条码,
            TRIM(商品名称)  AS 商品名称,
            TRIM(商品代码)  AS 商品代码,
            SUM(ABS(COALESCE(数量, 0))) AS qty_sum,
            MAX(DATE(日期)) AS last_date
        FROM 订单明细
        WHERE 商品条码 IS NOT NULL
          AND TRIM(商品条码) <> ''
          AND 商品名称 NOT LIKE '%%退%%'
          AND 商品名称 NOT LIKE '%%赠%%'
        GROUP BY TRIM(商品条码), TRIM(商品名称), TRIM(商品代码)
        """,
        db.get_engine(),
    )
    if df.empty:
        return {}, {}

    df["qty_sum"] = pd.to_numeric(df["qty_sum"], errors="coerce").fillna(0)
    df["last_date"] = pd.to_datetime(df["last_date"], errors="coerce")
    df = df.sort_values(["qty_sum", "last_date"], ascending=[False, False])

    # 名称 → 最优条码（同名称取销量最大的条码）
    name_to_barcode = (
        df[df["商品名称"].str.strip() != ""]
        .drop_duplicates(subset=["商品名称"], keep="first")
        .set_index("商品名称")["商品条码"]
        .to_dict()
    )

    # 旧代码 → 最优条码（同代码取销量最大的条码）
    code_to_barcode = (
        df[df["商品代码"].str.strip() != ""]
        .drop_duplicates(subset=["商品代码"], keep="first")
        .set_index("商品代码")["商品条码"]
        .to_dict()
    )

    return name_to_barcode, code_to_barcode


def _load_product_master():
    rows = db.fetchall(
        """
        SELECT product_code, product_name, category_name,
               is_train_enabled, is_predict_enabled, is_eval_enabled,
               created_at, updated_at
        FROM product_master
        ORDER BY product_code
        """
    )
    return [
        {
            "product_code":      str(r[0] or "").strip(),
            "product_name":      str(r[1] or "").strip(),
            "category_name":     str(r[2] or "").strip(),
            "is_train_enabled":  int(r[3] or 1),
            "is_predict_enabled": int(r[4] or 1),
            "is_eval_enabled":   int(r[5] or 1),
            "created_at":        str(r[6] or ""),
            "updated_at":        str(r[7] or ""),
        }
        for r in rows
    ]


def main():
    print("=== 商品条码迁移开始 ===\n")

    print("从订单明细加载条码映射...")
    name_to_barcode, code_to_barcode = _load_barcode_map()
    print(f"  名称映射 {len(name_to_barcode)} 条，代码映射 {len(code_to_barcode)} 条")

    print("加载 product_master...")
    products = _load_product_master()
    print(f"  共 {len(products)} 条商品记录\n")

    if not products:
        print("product_master 为空，无需迁移。")
        return

    stats = {"by_name": 0, "by_code": 0, "already_ok": 0, "unmatched": 0, "merged": 0}

    for p in products:
        old_code  = p["product_code"]
        name      = p["product_name"]

        # --- 匹配条码 ---
        new_barcode = name_to_barcode.get(name)
        match_via   = "name" if new_barcode else None

        if not new_barcode:
            new_barcode = code_to_barcode.get(old_code)
            match_via   = "code" if new_barcode else None

        if not new_barcode:
            print(f"  [未匹配] {old_code!r}  ({name!r})  → 保留原值")
            stats["unmatched"] += 1
            continue

        if new_barcode == old_code:
            stats["already_ok"] += 1
            continue

        # --- 迁移 ---
        target_exists = db.fetchone(
            "SELECT product_code FROM product_master WHERE product_code = :code LIMIT 1",
            {"code": new_barcode},
        )

        if target_exists:
            # 目标条码行已存在：直接删除旧行，保留目标行原有的开关配置
            db.exec(
                "DELETE FROM product_master WHERE product_code = :code",
                {"code": old_code},
            )
            print(f"  [合并]  {old_code!r} → {new_barcode!r}  via {match_via}  (目标已存在，删旧行)")
            stats["merged"] += 1
        else:
            # 目标条码行不存在：INSERT 新行后删旧行
            db.exec(
                """
                INSERT INTO product_master
                    (product_code, product_name, category_name,
                     is_train_enabled, is_predict_enabled, is_eval_enabled,
                     created_at, updated_at)
                VALUES
                    (:code, :name, :category,
                     :is_train, :is_predict, :is_eval,
                     :created_at, :updated_at)
                """,
                {
                    "code":       new_barcode,
                    "name":       p["product_name"],
                    "category":   p["category_name"],
                    "is_train":   p["is_train_enabled"],
                    "is_predict": p["is_predict_enabled"],
                    "is_eval":    p["is_eval_enabled"],
                    "created_at": p["created_at"],
                    "updated_at": p["updated_at"],
                },
            )
            db.exec(
                "DELETE FROM product_master WHERE product_code = :code",
                {"code": old_code},
            )
            print(f"  [迁移]  {old_code!r} → {new_barcode!r}  via {match_via}")

        if match_via == "name":
            stats["by_name"] += 1
        else:
            stats["by_code"] += 1

    print(f"""
=== 迁移完成 ===
  已是条码（无需变更）：{stats['already_ok']}
  按名称匹配迁移：      {stats['by_name']}
  按代码匹配迁移：      {stats['by_code']}
  合并（目标已存在）：  {stats['merged']}
  未匹配（保留原值）：  {stats['unmatched']}
  合计：                {len(products)}
""")


if __name__ == "__main__":
    main()
