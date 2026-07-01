from datetime import date

from flask import Blueprint, render_template, request

from services.report_service import (
    fetch_bi_overview,
    fetch_daily_report_data,
    generate_daily_report,
    get_latest_data_date,
)

report_bp = Blueprint("report", __name__)


@report_bp.get("/daily_report", endpoint="daily_report_page")
def daily_report_page():
    return render_template("daily_report.html")


@report_bp.get("/daily_report/overview.json", endpoint="daily_report_overview")
def daily_report_overview():
    date_str = (request.args.get("date") or "").strip()
    if not date_str:
        date_str = get_latest_data_date() or date.today().isoformat()
    try:
        data = fetch_bi_overview(date_str)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}, 400
    except Exception as exc:
        return {"ok": False, "error": f"数据获取失败：{exc}"}, 500
    return {"ok": True, "date": date_str, "data": data}


@report_bp.post("/daily_report/generate", endpoint="daily_report_generate")
def daily_report_generate():
    date_str = request.form.get("report_date", "").strip()
    if not date_str:
        return {"ok": False, "error": "请选择日期"}, 400
    try:
        fetch_daily_report_data(date_str)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}, 400
    except Exception as exc:
        return {"ok": False, "error": f"数据获取失败：{exc}"}, 500
    payload, status = generate_daily_report(date_str)
    return payload, status
