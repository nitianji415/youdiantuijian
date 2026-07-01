"""商品复购率计算。
数据来源：订单明细(单据号→商品) JOIN 支付记录(单据号→消费者用户标识)。
定义：某顾客在 ≥2 个不同单据中购买过某商品 = 对该商品复购。
复购率 = 复购顾客数 / 购买过该商品的总顾客数（仅统计能关联到顾客标识的单据）。

注意：消费者用户标识是按支付渠道(微信/支付宝)区分的，同一人跨渠道无法合并，
因此绝对值偏低；但同口径下的【相对排名】可有效区分"顾客愿意回头买"的招牌品。
"""
import pandas as pd
from sqlalchemy import text

import db
from ml.common import _normalize_store_no, _normalize_p_no

_REPURCHASE_SQL = """
SELECT 门店编码, 商品条码,
       COUNT(DISTINCT 消费者用户标识) AS n_customers,
       SUM(CASE WHEN cnt >= 2 THEN 1 ELSE 0 END) AS n_repurchasers,
       SUM(cnt) AS n_orders
FROM (
    SELECT od.门店编码, od.商品条码, p.消费者用户标识,
           COUNT(DISTINCT od.单据号) AS cnt
    FROM 订单明细 od
    JOIN 支付记录 p ON od.单据号 = p.单据号
    WHERE p.消费者用户标识 IS NOT NULL AND TRIM(p.消费者用户标识) <> ''
      AND od.商品条码 IS NOT NULL AND TRIM(od.商品条码) <> ''
      AND od.商品名称 NOT LIKE '%%退%%' AND od.商品名称 NOT LIKE '%%赠%%'
    GROUP BY od.门店编码, od.商品条码, p.消费者用户标识
) t
GROUP BY 门店编码, 商品条码
"""


def compute_product_repurchase_rates(min_customers: int = 20) -> pd.DataFrame:
    """返回 DataFrame[门店编码, 商品代码, repurchase_customers, repurchase_buyers,
    repurchase_rate, repurchase_reliable]。门店编码/商品代码已规范化以便与 SKU 等级对齐。"""
    try:
        df = pd.read_sql(text(_REPURCHASE_SQL), db.get_engine())
    except Exception:
        return pd.DataFrame(
            columns=["门店编码", "商品代码", "repurchase_customers", "repurchase_buyers",
                     "repurchase_rate", "repurchase_reliable"]
        )
    if df.empty:
        return df.assign(商品代码=[], repurchase_customers=[], repurchase_buyers=[],
                         repurchase_rate=[], repurchase_reliable=[])
    df["门店编码"] = df["门店编码"].astype(str).map(_normalize_store_no)
    df["商品代码"] = df["商品条码"].astype(str).map(_normalize_p_no)
    df["repurchase_customers"] = pd.to_numeric(df["n_customers"], errors="coerce").fillna(0).astype(int)
    df["repurchase_buyers"] = pd.to_numeric(df["n_repurchasers"], errors="coerce").fillna(0).astype(int)
    df["repurchase_rate"] = (df["repurchase_buyers"] / df["repurchase_customers"].replace(0, pd.NA)).fillna(0.0)
    df["repurchase_reliable"] = (df["repurchase_customers"] >= int(min_customers)).astype(int)
    return df[["门店编码", "商品代码", "repurchase_customers", "repurchase_buyers",
               "repurchase_rate", "repurchase_reliable"]].copy()


def get_repurchase_summary(top_n: int = 50):
    """供页面/报表展示：可靠样本的复购率排行。"""
    df = compute_product_repurchase_rates()
    if df.empty:
        return []
    df = df[df["repurchase_reliable"] == 1].sort_values("repurchase_rate", ascending=False).head(int(top_n))
    return df.to_dict(orient="records")
