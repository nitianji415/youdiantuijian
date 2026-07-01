from datetime import date, datetime, timedelta
from io import BytesIO

from flask import Blueprint, jsonify, redirect, render_template, request, send_file, session, url_for
from openpyxl import Workbook

import db
import pipeline
from services.asset_service import load_category_assets, load_sku_assets, load_store_assets
from services.auth_service import has_auth_users, is_default_admin_login_active, is_safe_next_path, verify_auth_user
from services.order_import_service import ORDER_DETAIL_COLUMNS, get_order_detail_date_bounds
from services.payment_import_service import PAYMENT_COLUMNS, get_payment_record_bounds
from services.settings_service import (
    DEFAULT_ADMIN_LOGIN_PASSWORD,
    DEFAULT_ADMIN_USERNAME,
    get_category_prediction_engine,
    get_store_prediction_engine,
    init_auth_db,
)

auth_bp = Blueprint("auth", __name__)

_STORE_SALES_PRESETS_CACHE = None
_STORE_SALES_PRESETS_AT = None
_STORE_SALES_PRESETS_TTL = timedelta(hours=6)


def _format_cn_date(value):
    raw = str(value or "").strip()
    if not raw:
        return ""
    try:
        dt = datetime.strptime(raw, "%Y-%m-%d")
    except ValueError:
        return raw
    return f"{dt.year}年{dt.month}月{dt.day}日"


@auth_bp.route("/login", methods=["GET", "POST"], endpoint="login_page")
def login_page():
    db_available = db.is_database_available()
    bootstrap_error = ""
    if db_available:
        try:
            init_auth_db()
        except Exception as exc:
            db_available = False
            bootstrap_error = str(exc)
    next_path = request.values.get("next", "") or url_for("index")
    if not is_safe_next_path(next_path):
        next_path = url_for("index")
    if not db_available:
        return redirect(url_for("admin.admin_users_page", db_bootstrap="1", db_error=bootstrap_error))
    if request.method == "GET" and session.get("auth_user"):
        return redirect(next_path if is_safe_next_path(next_path) else url_for("index"))

    error = None
    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        if not verify_auth_user(username=username, password=password):
            error = "账号或密码错误。"
        else:
            session["auth_user"] = username
            session["auth_login_at"] = datetime.now().isoformat()
            return redirect(next_path)

    return render_template(
        "login.html",
        error=error,
        next_path=next_path,
        has_users=has_auth_users(),
        bootstrap_admin_hint=is_default_admin_login_active(),
        default_admin_username=DEFAULT_ADMIN_USERNAME,
        default_admin_password=DEFAULT_ADMIN_LOGIN_PASSWORD,
    )


@auth_bp.get("/logout", endpoint="logout")
def logout():
    session.pop("auth_user", None)
    session.pop("auth_login_at", None)
    return redirect(url_for("auth.login_page"))


@auth_bp.get("/", endpoint="index")
def index():
    model, meta, cache = load_store_assets()
    meta = dict(meta or {})
    store_map = pipeline.get_store_map(cache["df"]) if cache and "df" in cache else pipeline.get_store_list_from_db()
    store_sales_presets = {}
    if store_map.empty:
        store_map = pipeline.get_store_list_from_db()
    trained_today = False
    if meta.get("trained_at"):
        try:
            trained_today = meta["trained_at"][:10] == date.today().isoformat()
        except Exception:
            trained_today = False
    if model and not meta.get("importance_top"):
        importance = pipeline.get_feature_importance(model)
        meta["importance_full"] = importance
        meta["importance_top"] = importance[:15]
    meta.setdefault("importance_top", [])
    meta.setdefault("importance_full", [])
    meta.setdefault("metrics", {})
    _, category_meta, _ = load_category_assets()
    _, sku_meta, _ = load_sku_assets()
    order_date_bounds = get_order_detail_date_bounds()
    order_date_bounds["min_date_display"] = _format_cn_date(order_date_bounds.get("min_date"))
    order_date_bounds["max_date_display"] = _format_cn_date(order_date_bounds.get("max_date"))
    payment_date_bounds = get_payment_record_bounds()
    payment_date_bounds["min_date_display"] = _format_cn_date(payment_date_bounds.get("min_date"))
    payment_date_bounds["max_date_display"] = _format_cn_date(payment_date_bounds.get("max_date"))
    meta["store_train_ratio_pct"] = int(round(float(meta.get("train_ratio", 0.85)) * 100))
    meta["category_train_ratio_pct"] = int(round(float((category_meta or {}).get("train_ratio", 0.85)) * 100))
    meta["sku_train_ratio_pct"] = int(round(float((sku_meta or {}).get("train_ratio", 0.85)) * 100))
    meta["store_prediction_engine"] = get_store_prediction_engine()
    meta["category_prediction_engine"] = get_category_prediction_engine()
    import_result = session.pop("order_import_result", None) or {}
    import_done = request.args.get("import_done") == "1"
    added_products = list(import_result.get("added_products") or [])
    updated_products = list(import_result.get("updated_products") or [])
    added_categories = list(import_result.get("added_categories") or [])
    return render_template(
        "index.html",
        model_ready=bool(model),
        meta=meta,
        store_map=store_map,
        store_sales_presets=store_sales_presets,
        holiday_choices=pipeline.HOLIDAY_CHOICES,
        trained_today=trained_today,
        train_error=request.args.get("train_error") == "1",
        backfill_error=request.args.get("backfill_error") == "1",
        backfill_done=request.args.get("backfill_done") == "1",
        import_done=import_done,
        import_error=(request.args.get("import_error") or "").strip(),
        import_total_rows=int(import_result.get("total_rows", request.args.get("import_total_rows") or 0)),
        import_inserted=int(import_result.get("inserted_count", request.args.get("import_inserted") or 0)),
        import_existing=int(import_result.get("existing_count", request.args.get("import_existing") or 0)),
        import_file_duplicates=int(import_result.get("duplicate_in_file_count", request.args.get("import_file_duplicates") or 0)),
        import_added_products=added_products,
        import_updated_products=updated_products,
        import_added_categories=added_categories,
        order_date_bounds=order_date_bounds,
        payment_date_bounds=payment_date_bounds,
        pay_import_done=request.args.get("pay_import_done") == "1",
        pay_import_error=(request.args.get("pay_import_error") or "").strip(),
        pay_import_total=int(request.args.get("pay_import_total") or 0),
        pay_import_inserted=int(request.args.get("pay_import_inserted") or 0),
        pay_import_existing=int(request.args.get("pay_import_existing") or 0),
    )


@auth_bp.get("/store_sales_presets.json", endpoint="store_sales_presets_json")
def store_sales_presets_json():
    global _STORE_SALES_PRESETS_CACHE, _STORE_SALES_PRESETS_AT
    now = datetime.now()
    if _STORE_SALES_PRESETS_CACHE is not None and _STORE_SALES_PRESETS_AT is not None:
        if now - _STORE_SALES_PRESETS_AT < _STORE_SALES_PRESETS_TTL:
            return jsonify({"success": True, "data": _STORE_SALES_PRESETS_CACHE})

    try:
        presets = pipeline.get_store_sales_presets()
    except Exception:
        presets = {}
    _STORE_SALES_PRESETS_CACHE = presets or {}
    _STORE_SALES_PRESETS_AT = now
    return jsonify({"success": True, "data": _STORE_SALES_PRESETS_CACHE})


@auth_bp.get("/order-import-template.xlsx", endpoint="order_import_template")
def order_import_template():
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "订单明细模板"
    sheet.append(ORDER_DETAIL_COLUMNS)
    sheet.append(
        [
            "001",
            "XS202604030001",
            "CP0001",
            "茉莉奶绿",
            "6900000000012",
            "CAT01",
            "奶茶",
            2,
            16.5,
            33.0,
            "14:35:00",
            "2026-04-03",
        ]
    )
    output = BytesIO()
    workbook.save(output)
    output.seek(0)
    return send_file(
        output,
        as_attachment=True,
        download_name="订单明细导入模板.xlsx",
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


@auth_bp.get("/payment-import-template.xlsx", endpoint="payment_import_template")
def payment_import_template():
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "支付记录模板"
    sheet.append(PAYMENT_COLUMNS)
    sheet.append(
        [
            "5396701260850040001",
            "微信条码支付",
            "2026-03-26 08:50:36",
            "支付成功",
            "2026-03-26",
            "o2-6C11GbqhJysKCQpSC0j5kBILY",
        ]
    )
    output = BytesIO()
    workbook.save(output)
    output.seek(0)
    return send_file(
        output,
        as_attachment=True,
        download_name="支付记录导入模板.xlsx",
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
