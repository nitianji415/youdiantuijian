from datetime import datetime

import pandas as pd
import requests

import db
from .prediction_service import DEEPSEEK_BASE_URL, DEEPSEEK_MODEL
from .settings_service import get_deepseek_api_key

WEEKDAY_CN = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]

DAILY_REPORT_PROMPT = """\
你是一位资深鲜食零售运营顾问。根据以下真实销售数据，生成 {date}（{weekday}）的门店经营分析日报。

【今日总体数据】
{summary_text}

【分品类对比（今日 / 近7天均值 / 前7天均值 / 同周几）】
{category_text}

【时段销售分布（今日 vs 近7天同时段均值）】
{hourly_text}

【Top 10 单品】
{top_sku_text}

【近7天品类逐日走势】
{trend_text}

【复购率亮点（顾客回头购买率最高的商品）】
{repurchase_text}

---
请生成结构清晰的中文经营分析日报，包含：
1. **总体表现**：今日销售额与均值/同周几对比，整体趋势判断
2. **品类分析**：重点品类表现（亮眼/下滑），各品类趋势通道
3. **时段特征**：今日销售节奏，峰值/低谷时段点评
4. **运营建议**：备货调整、重点关注品类或时段
5. **今日一句话总结**
6. 最关键的是关于经营提升的策略，或者销售上的策略。

语气专业但口语化，数据导向，适合门店管理者阅读。控制在500字以内。\
"""


def fetch_daily_report_data(date_str: str) -> dict:
    import re

    if not re.match(r"^\d{4}-\d{2}-\d{2}$", date_str):
        raise ValueError("日期格式错误")
    d = date_str
    eng = db.get_engine()
    summary = pd.read_sql(f"""
WITH base AS (
    SELECT 日期,
           COUNT(DISTINCT 单据号)  AS 订单数,
           SUM(实际销售金额)        AS 日销售额
    FROM 订单明细
    WHERE 日期 BETWEEN DATE_SUB('{d}', INTERVAL 20 DAY) AND '{d}'
    GROUP BY 日期
)
SELECT
    MAX(CASE WHEN 日期 = '{d}' THEN 日销售额 END)  AS 当日销售额,
    MAX(CASE WHEN 日期 = '{d}' THEN 订单数 END)    AS 当日订单数,
    ROUND(MAX(CASE WHEN 日期 = '{d}' THEN 日销售额 END) /
          NULLIF(MAX(CASE WHEN 日期 = '{d}' THEN 订单数 END), 0), 2) AS 客单价,
    ROUND(AVG(CASE WHEN 日期 >= DATE_SUB('{d}', INTERVAL 7 DAY) AND 日期 < '{d}' THEN 日销售额 END), 2) AS 近7天日均,
    ROUND(AVG(CASE WHEN 日期 >= DATE_SUB('{d}', INTERVAL 14 DAY) AND 日期 < DATE_SUB('{d}', INTERVAL 7 DAY) THEN 日销售额 END), 2) AS 前7天日均,
    ROUND((MAX(CASE WHEN 日期 = '{d}' THEN 日销售额 END) -
           AVG(CASE WHEN 日期 >= DATE_SUB('{d}', INTERVAL 7 DAY) AND 日期 < '{d}' THEN 日销售额 END)) * 100.0 /
          NULLIF(AVG(CASE WHEN 日期 >= DATE_SUB('{d}', INTERVAL 7 DAY) AND 日期 < '{d}' THEN 日销售额 END), 0), 1) AS 当日_vs_近7天_pct,
    ROUND((AVG(CASE WHEN 日期 >= DATE_SUB('{d}', INTERVAL 7 DAY) AND 日期 < '{d}' THEN 日销售额 END) -
           AVG(CASE WHEN 日期 >= DATE_SUB('{d}', INTERVAL 14 DAY) AND 日期 < DATE_SUB('{d}', INTERVAL 7 DAY) THEN 日销售额 END)) * 100.0 /
          NULLIF(AVG(CASE WHEN 日期 >= DATE_SUB('{d}', INTERVAL 14 DAY) AND 日期 < DATE_SUB('{d}', INTERVAL 7 DAY) THEN 日销售额 END), 0), 1) AS 近7天_vs_前7天_趋势_pct,
    MAX(CASE WHEN 日期 = DATE_SUB('{d}', INTERVAL 7 DAY)  THEN 日销售额 END) AS 上周同周几,
    MAX(CASE WHEN 日期 = DATE_SUB('{d}', INTERVAL 14 DAY) THEN 日销售额 END) AS 上上周同周几,
    ROUND((MAX(CASE WHEN 日期 = '{d}' THEN 日销售额 END) -
           MAX(CASE WHEN 日期 = DATE_SUB('{d}', INTERVAL 7 DAY) THEN 日销售额 END)) * 100.0 /
          NULLIF(MAX(CASE WHEN 日期 = DATE_SUB('{d}', INTERVAL 7 DAY) THEN 日销售额 END), 0), 1) AS 同周几_周环比_pct
FROM base""", eng).to_dict(orient="records")

    category = pd.read_sql(f"""
WITH cat_base AS (
    SELECT 日期, 商品类别,
           SUM(实际销售金额) AS 品类销售额,
           SUM(数量)         AS 品类件数
    FROM 订单明细
    WHERE 日期 BETWEEN DATE_SUB('{d}', INTERVAL 20 DAY) AND '{d}'
    GROUP BY 日期, 商品类别
),
store_today AS (SELECT SUM(实际销售金额) AS 日总额 FROM 订单明细 WHERE 日期 = '{d}'),
store_w7 AS (SELECT AVG(s) AS 均 FROM (SELECT 日期, SUM(实际销售金额) AS s FROM 订单明细 WHERE 日期 >= DATE_SUB('{d}', INTERVAL 7 DAY) AND 日期 < '{d}' GROUP BY 日期) t)
SELECT
    商品类别,
    ROUND(MAX(CASE WHEN 日期 = '{d}' THEN 品类销售额 END), 2)  AS 当日销售额,
    ROUND(MAX(CASE WHEN 日期 = '{d}' THEN 品类件数 END), 0)    AS 当日件数,
    ROUND(MAX(CASE WHEN 日期 = '{d}' THEN 品类销售额 END) * 100.0 /
          NULLIF((SELECT 日总额 FROM store_today), 0), 1)       AS 当日占比,
    ROUND(AVG(CASE WHEN 日期 >= DATE_SUB('{d}', INTERVAL 7 DAY) AND 日期 < '{d}' THEN 品类销售额 END), 2) AS 近7天日均,
    ROUND(AVG(CASE WHEN 日期 >= DATE_SUB('{d}', INTERVAL 14 DAY) AND 日期 < DATE_SUB('{d}', INTERVAL 7 DAY) THEN 品类销售额 END), 2) AS 前7天日均,
    ROUND((MAX(CASE WHEN 日期 = '{d}' THEN 品类销售额 END) -
           AVG(CASE WHEN 日期 >= DATE_SUB('{d}', INTERVAL 7 DAY) AND 日期 < '{d}' THEN 品类销售额 END)) * 100.0 /
          NULLIF(AVG(CASE WHEN 日期 >= DATE_SUB('{d}', INTERVAL 7 DAY) AND 日期 < '{d}' THEN 品类销售额 END), 0), 1) AS 当日_vs_近7天_pct,
    ROUND((AVG(CASE WHEN 日期 >= DATE_SUB('{d}', INTERVAL 7 DAY) AND 日期 < '{d}' THEN 品类销售额 END) -
           AVG(CASE WHEN 日期 >= DATE_SUB('{d}', INTERVAL 14 DAY) AND 日期 < DATE_SUB('{d}', INTERVAL 7 DAY) THEN 品类销售额 END)) * 100.0 /
          NULLIF(AVG(CASE WHEN 日期 >= DATE_SUB('{d}', INTERVAL 14 DAY) AND 日期 < DATE_SUB('{d}', INTERVAL 7 DAY) THEN 品类销售额 END), 0), 1) AS 近7天_vs_前7天_趋势_pct,
    ROUND(MAX(CASE WHEN 日期 = DATE_SUB('{d}', INTERVAL 7 DAY)  THEN 品类销售额 END), 2) AS 上周同周几,
    ROUND(MAX(CASE WHEN 日期 = DATE_SUB('{d}', INTERVAL 14 DAY) THEN 品类销售额 END), 2) AS 上上周同周几,
    ROUND((MAX(CASE WHEN 日期 = '{d}' THEN 品类销售额 END) -
           MAX(CASE WHEN 日期 = DATE_SUB('{d}', INTERVAL 7 DAY) THEN 品类销售额 END)) * 100.0 /
          NULLIF(MAX(CASE WHEN 日期 = DATE_SUB('{d}', INTERVAL 7 DAY) THEN 品类销售额 END), 0), 1) AS 同周几_周环比_pct,
    ROUND(AVG(CASE WHEN 日期 >= DATE_SUB('{d}', INTERVAL 7 DAY) AND 日期 < '{d}' THEN 品类销售额 END) * 100.0 /
          NULLIF((SELECT 均 FROM store_w7), 0), 1) AS 近7天均占比
FROM cat_base
GROUP BY 商品类别
HAVING MAX(CASE WHEN 日期 = '{d}' THEN 品类销售额 END) IS NOT NULL
ORDER BY 当日销售额 DESC""", eng).to_dict(orient="records")

    hourly = pd.read_sql(f"""
WITH h AS (
    SELECT 日期, DATE_FORMAT(收款时间, '%%H') AS 小时,
           SUM(实际销售金额)                  AS 销售额,
           COUNT(DISTINCT 单据号)             AS 订单数
    FROM 订单明细
    WHERE 日期 BETWEEN DATE_SUB('{d}', INTERVAL 7 DAY) AND '{d}'
    GROUP BY 日期, DATE_FORMAT(收款时间, '%%H')
)
SELECT 小时,
    MAX(CASE WHEN 日期 = '{d}' THEN 销售额 END)                AS 当日销售额,
    ROUND(AVG(CASE WHEN 日期 < '{d}' THEN 销售额 END), 2)      AS 近7天均,
    ROUND((MAX(CASE WHEN 日期 = '{d}' THEN 销售额 END) -
           AVG(CASE WHEN 日期 < '{d}' THEN 销售额 END)) * 100.0 /
          NULLIF(AVG(CASE WHEN 日期 < '{d}' THEN 销售额 END), 0), 1) AS 涨跌_pct
FROM h GROUP BY 小时 HAVING 当日销售额 IS NOT NULL ORDER BY 小时""", eng).to_dict(orient="records")

    top_sku = pd.read_sql(f"""
WITH s AS (
    SELECT 日期, 商品条码 AS 商品代码, 商品名称, 商品类别,
           SUM(实际销售金额) AS 销售额, SUM(数量) AS 件数
    FROM 订单明细
    WHERE 日期 BETWEEN DATE_SUB('{d}', INTERVAL 14 DAY) AND '{d}'
      AND 商品条码 IS NOT NULL
      AND TRIM(商品条码) <> ''
    GROUP BY 日期, 商品条码, 商品名称, 商品类别
)
SELECT 商品名称, 商品类别,
    ROUND(MAX(CASE WHEN 日期 = '{d}' THEN 销售额 END), 2) AS 当日销售额,
    ROUND(MAX(CASE WHEN 日期 = '{d}' THEN 件数 END), 0)   AS 当日件数,
    ROUND(AVG(CASE WHEN 日期 >= DATE_SUB('{d}', INTERVAL 7 DAY) AND 日期 < '{d}' THEN 销售额 END), 2) AS 近7天均,
    ROUND((MAX(CASE WHEN 日期 = '{d}' THEN 销售额 END) -
           AVG(CASE WHEN 日期 >= DATE_SUB('{d}', INTERVAL 7 DAY) AND 日期 < '{d}' THEN 销售额 END)) * 100.0 /
          NULLIF(AVG(CASE WHEN 日期 >= DATE_SUB('{d}', INTERVAL 7 DAY) AND 日期 < '{d}' THEN 销售额 END), 0), 1) AS 相比7天均_pct
FROM s
GROUP BY 商品代码, 商品名称, 商品类别
HAVING MAX(CASE WHEN 日期 = '{d}' THEN 销售额 END) IS NOT NULL
ORDER BY 当日销售额 DESC LIMIT 10""", eng).to_dict(orient="records")

    trend = pd.read_sql(f"""
SELECT 日期, 商品类别,
       ROUND(SUM(实际销售金额), 2) AS 销售额,
       ROUND(SUM(数量), 0)         AS 件数
FROM 订单明细
WHERE 日期 BETWEEN DATE_SUB('{d}', INTERVAL 6 DAY) AND '{d}'
GROUP BY 日期, 商品类别 ORDER BY 日期 DESC, 销售额 DESC""", eng).to_dict(orient="records")

    return dict(summary=summary, category=category, hourly=hourly, top_sku=top_sku, trend=trend)


def get_latest_data_date():
    """订单明细里最新的一天，作为看板默认日期。"""
    try:
        row = db.fetchone("SELECT MAX(DATE(日期)) FROM 订单明细 WHERE 日期 IS NOT NULL")
        return str(row[0]) if row and row[0] is not None else None
    except Exception:
        return None


def fetch_bi_overview(date_str: str) -> dict:
    """经营 BI 看板数据：复用日报数据 + 近30天 GMV 趋势 + 复购率亮点。"""
    import re

    if not re.match(r"^\d{4}-\d{2}-\d{2}$", date_str):
        raise ValueError("日期格式错误")
    data = fetch_daily_report_data(date_str)
    eng = db.get_engine()
    d = date_str
    gmv = pd.read_sql(f"""
        SELECT DATE(日期) AS 日期,
               ROUND(SUM(实际销售金额), 2) AS 销售额,
               COUNT(DISTINCT 单据号)      AS 订单数
        FROM 订单明细
        WHERE 日期 BETWEEN DATE_SUB('{d}', INTERVAL 29 DAY) AND '{d}'
        GROUP BY DATE(日期) ORDER BY DATE(日期)""", eng)
    gmv["日期"] = gmv["日期"].astype(str)
    gmv["周几"] = pd.to_datetime(gmv["日期"]).dt.weekday + 1
    gmv["是否周末"] = (gmv["周几"] >= 6).astype(int)
    data["gmv_trend"] = gmv.to_dict(orient="records")

    # 复购率亮点（来自 SKU 等级表，已含复购率）
    try:
        rep = pd.read_sql(f"""
            SELECT category_name AS 商品类别, product_code AS 商品代码,
                   ROUND(repurchase_rate*100, 1) AS 复购率, repurchase_customers AS 复购顾客
            FROM sku_level_profiles
            WHERE repurchase_customers >= 30 AND repurchase_rate > 0
            ORDER BY repurchase_rate DESC LIMIT 8""", eng)
        # 映射商品名
        names = pd.read_sql("SELECT product_code, product_name FROM product_master", eng)
        nmap = dict(zip(names["product_code"].astype(str), names["product_name"].astype(str)))
        rep["商品名称"] = rep["商品代码"].astype(str).map(nmap).fillna(rep["商品代码"])
        data["repurchase_top"] = rep.to_dict(orient="records")
    except Exception:
        data["repurchase_top"] = []
    data["date"] = date_str
    return data


def build_daily_report_prompt(data: dict, date_str: str) -> str:
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    weekday = WEEKDAY_CN[dt.weekday()]

    def _fmt_summary(rows):
        if not rows:
            return "暂无数据"
        r = rows[0]
        return (
            f"当日销售额: {r.get('当日销售额', '-')} 元 | 订单数: {r.get('当日订单数', '-')} | 客单价: {r.get('客单价', '-')} 元\n"
            f"近7天日均: {r.get('近7天日均', '-')} 元 | 前7天日均: {r.get('前7天日均', '-')} 元\n"
            f"当日 vs 近7天均: {r.get('当日_vs_近7天_pct', '-')}% | 近7天 vs 前7天趋势: {r.get('近7天_vs_前7天_趋势_pct', '-')}%\n"
            f"上周同周几: {r.get('上周同周几', '-')} 元 | 同周几周环比: {r.get('同周几_周环比_pct', '-')}%"
        )

    def _fmt_category(rows):
        if not rows:
            return "暂无数据"
        lines = ["品类 | 当日销售额 | 占比 | vs近7均 | 7天趋势 | 同周几环比"]
        for r in rows:
            lines.append(
                f"{r.get('商品类别', '-')} | {r.get('当日销售额', '-')}元 | {r.get('当日占比', '-')}% | "
                f"{r.get('当日_vs_近7天_pct', '-')}% | {r.get('近7天_vs_前7天_趋势_pct', '-')}% | {r.get('同周几_周环比_pct', '-')}%"
            )
        return "\n".join(lines)

    def _fmt_hourly(rows):
        if not rows:
            return "暂无数据"
        lines = ["时段 | 当日 | 近7天均 | 涨跌"]
        for r in rows:
            lines.append(f"{r.get('小时', '-')}时 | {r.get('当日销售额', '-')}元 | {r.get('近7天均', '-')}元 | {r.get('涨跌_pct', '-')}%")
        return "\n".join(lines)

    def _fmt_top_sku(rows):
        if not rows:
            return "暂无数据"
        lines = ["商品 | 品类 | 当日销售额 | 件数 | vs近7均"]
        for r in rows:
            lines.append(
                f"{r.get('商品名称', '-')} | {r.get('商品类别', '-')} | {r.get('当日销售额', '-')}元 | {r.get('当日件数', '-')}件 | {r.get('相比7天均_pct', '-')}%"
            )
        return "\n".join(lines)

    def _fmt_trend(rows):
        if not rows:
            return "暂无数据"
        lines = ["日期 | 品类 | 销售额 | 件数"]
        for r in rows:
            lines.append(f"{r.get('日期', '-')} | {r.get('商品类别', '-')} | {r.get('销售额', '-')}元 | {r.get('件数', '-')}件")
        return "\n".join(lines)

    def _fmt_repurchase(rows):
        if not rows:
            return "暂无复购数据"
        lines = ["商品 | 品类 | 复购率 | 复购顾客数"]
        for r in rows:
            lines.append(
                f"{r.get('商品名称', r.get('商品代码', '-'))} | {r.get('商品类别', '-')} | {r.get('复购率', '-')}% | {r.get('复购顾客', '-')}"
            )
        return "\n".join(lines)

    return DAILY_REPORT_PROMPT.format(
        date=date_str,
        weekday=weekday,
        summary_text=_fmt_summary(data["summary"]),
        category_text=_fmt_category(data["category"]),
        hourly_text=_fmt_hourly(data["hourly"]),
        top_sku_text=_fmt_top_sku(data["top_sku"]),
        trend_text=_fmt_trend(data["trend"]),
        repurchase_text=_fmt_repurchase(data.get("repurchase_top")),
    )


def generate_daily_report(date_str):
    try:
        data = fetch_bi_overview(date_str)  # 含复购率亮点，供 AI 分析
    except Exception:
        data = fetch_daily_report_data(date_str)
    if not data["summary"] or not data["summary"][0].get("当日销售额"):
        return {"ok": False, "error": f"{date_str} 暂无销售数据，请检查日期是否正确"}, 404
    api_key = get_deepseek_api_key()
    if not api_key:
        return {"ok": False, "error": "未配置 DeepSeek API Key，请在用户管理中配置"}, 400
    prompt = build_daily_report_prompt(data, date_str)
    try:
        res = requests.post(
            f"{DEEPSEEK_BASE_URL}/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"model": DEEPSEEK_MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": 0.3, "max_tokens": 800},
            timeout=45,
        )
        res.raise_for_status()
        content = res.json()["choices"][0]["message"]["content"].strip()
        return {"ok": True, "report": content, "data": data}, 200
    except Exception as exc:
        return {"ok": False, "error": f"AI 生成失败：{exc}"}, 500
