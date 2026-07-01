from flask import Blueprint, jsonify, redirect, render_template, request, session, url_for

import db
from services.category_service import list_category_master, sync_category_master_from_sources, update_category_master, update_category_master_batch
from services.auth_service import create_auth_user, current_user, delete_auth_user, is_current_user_admin, list_auth_users
from services.delivery_template_service import create_delivery_template, delete_delivery_template, list_delivery_templates, update_delivery_template
from services.holiday_adjustment_service import (
    HOLIDAY_FACTOR_LABELS,
    delete_holiday_factor,
    get_holiday_adjustment_config,
    list_holiday_factors,
    set_holiday_adjustment_config,
    upsert_holiday_factor,
)
from services.order_import_service import get_order_detail_date_bounds, import_order_detail_excel
from services.payment_import_service import import_payment_record_excel
from services.product_service import align_products_to_category_defaults, list_product_master, sync_product_master_from_sources, update_product_master, update_product_master_batch
from services.settings_service import (
    get_admin_password,
    get_category_prediction_engine,
    get_deepseek_api_key,
    get_llm_prompt_template,
    get_store_prediction_engine,
    set_app_setting,
    set_category_prediction_engine,
    set_store_prediction_engine,
    validate_llm_prompt_template,
)
from services.store_service import list_store_master, sync_store_master_from_sources, update_store_master
from services.training_service import read_progress, run_backfill_once, start_sku_level_recompute_job, start_training_job

admin_bp = Blueprint("admin", __name__)


def _form_has_checked_value(field_name):
    values = request.form.getlist(field_name)
    return any(str(value).strip() == "1" for value in values)


def is_database_bootstrap_mode():
    return not db.is_database_available()


def require_admin_user():
    if is_database_bootstrap_mode():
        return None
    if is_current_user_admin():
        return None
    return redirect(url_for("index"))


def require_admin_user_json():
    if is_database_bootstrap_mode():
        return jsonify({"success": False, "error": "数据库尚未配置，请先完成连接配置"}), 503
    if is_current_user_admin():
        return None
    return jsonify({"success": False, "error": "无权限访问"}), 403


def is_admin_password_valid(password):
    return str(password or "") == get_admin_password()


@admin_bp.get("/admin/users", endpoint="admin_users_page")
def admin_users_page():
    guard = require_admin_user()
    if guard is not None:
        return guard
    db_bootstrap = is_database_bootstrap_mode()
    if db_bootstrap:
        return render_template(
            "user_management.html",
            users=[],
            stores=[],
            products=[],
            delivery_templates=[],
            categories=[],
            create_error="",
            create_done=False,
            delete_error="",
            delete_done=False,
            settings_done=False,
            settings_error="",
            store_done=False,
            store_error="",
            store_sync_done=False,
            product_done=False,
            product_error="",
            product_sync_done=False,
            delivery_template_done=False,
            delivery_template_error="",
            category_done=False,
            category_error="",
            category_sync_done=False,
            db_done=request.args.get("db_done") == "1",
            db_error=request.args.get("db_error", "").strip() or "数据库连接不可用，请先在下方配置正确的 DATABASE_URL。",
            admin_password="",
            deepseek_api_key="",
            llm_prompt_template="",
            database_url=db.get_database_url(),
            database_source=db.get_database_source(),
            db_bootstrap=True,
        )
    holiday_cfg = get_holiday_adjustment_config()
    return render_template(
        "user_management.html",
        users=list_auth_users(),
        stores=list_store_master(sync_with_sources=False),
        products=list_product_master(sync_with_sources=False),
        delivery_templates=list_delivery_templates(),
        categories=list_category_master(sync_with_sources=False),
        create_error=request.args.get("create_error", "").strip(),
        create_done=request.args.get("create_done") == "1",
        delete_error=request.args.get("delete_error", "").strip(),
        delete_done=request.args.get("delete_done") == "1",
        settings_done=request.args.get("settings_done") == "1",
        settings_error=request.args.get("settings_error", "").strip(),
        store_done=request.args.get("store_done") == "1",
        store_error=request.args.get("store_error", "").strip(),
        store_sync_done=request.args.get("store_sync_done") == "1",
        product_done=request.args.get("product_done") == "1",
        product_error=request.args.get("product_error", "").strip(),
        product_sync_done=request.args.get("product_sync_done") == "1",
        delivery_template_done=request.args.get("delivery_template_done") == "1",
        delivery_template_error=request.args.get("delivery_template_error", "").strip(),
        category_done=request.args.get("category_done") == "1",
        category_error=request.args.get("category_error", "").strip(),
        category_sync_done=request.args.get("category_sync_done") == "1",
        db_done=request.args.get("db_done") == "1",
        db_error=request.args.get("db_error", "").strip(),
        admin_password=get_admin_password(),
        deepseek_api_key=get_deepseek_api_key(),
        llm_prompt_template=get_llm_prompt_template(),
        database_url=db.get_database_url(),
        database_source=db.get_database_source(),
        db_bootstrap=False,
        holiday_factors=list_holiday_factors(),
        holiday_factor_labels=HOLIDAY_FACTOR_LABELS,
        holiday_max_rise=holiday_cfg.get("max_rise") or "",
        holiday_max_fall=holiday_cfg.get("max_fall") or "",
        holiday_post_days=holiday_cfg.get("post_holiday_days") or 3,
        holiday_pre_days=holiday_cfg.get("pre_holiday_days") if holiday_cfg.get("pre_holiday_days") is not None else 0,
        holiday_upsert_done=request.args.get("holiday_upsert_done") == "1",
        holiday_upsert_error=request.args.get("holiday_upsert_error", "").strip(),
        holiday_delete_done=request.args.get("holiday_delete_done") == "1",
        holiday_delete_error=request.args.get("holiday_delete_error", "").strip(),
        holiday_settings_done=request.args.get("holiday_settings_done") == "1",
        holiday_settings_error=request.args.get("holiday_settings_error", "").strip(),
    )


@admin_bp.post("/admin/users/create", endpoint="admin_users_create")
def admin_users_create():
    guard = require_admin_user()
    if guard is not None:
        return guard
    try:
        create_auth_user(
            username=(request.form.get("username") or "").strip(),
            password=request.form.get("password") or "",
            is_admin=False,
        )
    except ValueError as exc:
        return redirect(url_for("admin.admin_users_page", create_error=str(exc)))
    except Exception:
        return redirect(url_for("admin.admin_users_page", create_error="创建账号失败"))
    return redirect(url_for("admin.admin_users_page", create_done="1"))


@admin_bp.post("/admin/users/delete", endpoint="admin_users_delete")
def admin_users_delete():
    guard = require_admin_user()
    if guard is not None:
        return guard
    try:
        delete_auth_user(request.form.get("username"))
    except ValueError as exc:
        return redirect(url_for("admin.admin_users_page", delete_error=str(exc)))
    except Exception:
        return redirect(url_for("admin.admin_users_page", delete_error="删除账号失败"))
    return redirect(url_for("admin.admin_users_page", delete_done="1"))


@admin_bp.post("/admin/settings", endpoint="admin_settings_update")
def admin_settings_update():
    guard = require_admin_user()
    if guard is not None:
        return guard
    if is_database_bootstrap_mode():
        return redirect(url_for("admin.admin_users_page", db_error="数据库尚未配置，暂时不能保存系统设置"))
    admin_password = request.form.get("admin_password", "")
    deepseek_api_key = request.form.get("deepseek_api_key", "")
    llm_prompt_template = request.form.get("llm_prompt_template", "")
    missing = validate_llm_prompt_template(llm_prompt_template)
    if missing:
        return redirect(url_for("admin.admin_users_page", settings_error=f"提示词缺少占位符：{', '.join(missing)}"))
    set_app_setting("admin_password", admin_password)
    set_app_setting("deepseek_api_key", deepseek_api_key)
    set_app_setting("llm_prompt_template", llm_prompt_template)
    return redirect(url_for("admin.admin_users_page", settings_done="1"))


@admin_bp.post("/admin/database", endpoint="admin_database_update")
def admin_database_update():
    database_url = request.form.get("database_url", "")
    try:
        db.set_database_url(database_url)
    except Exception as exc:
        return redirect(url_for("admin.admin_users_page", db_error=str(exc)))
    return redirect(url_for("admin.admin_users_page", db_done="1"))


@admin_bp.post("/admin/stores/sync", endpoint="admin_stores_sync")
def admin_stores_sync():
    guard = require_admin_user()
    if guard is not None:
        return guard
    try:
        sync_store_master_from_sources()
    except Exception as exc:
        return redirect(url_for("admin.admin_users_page", store_error=str(exc)))
    return redirect(url_for("admin.admin_users_page", store_sync_done="1"))


@admin_bp.post("/admin/stores/update", endpoint="admin_stores_update")
def admin_stores_update():
    guard = require_admin_user()
    if guard is not None:
        return guard
    try:
        update_store_master(
            store_name=request.form.get("store_name", ""),
            store_code=request.form.get("store_code", ""),
            longitude=request.form.get("longitude", ""),
            latitude=request.form.get("latitude", ""),
            is_train_enabled=_form_has_checked_value("is_train_enabled"),
            is_predict_enabled=_form_has_checked_value("is_predict_enabled"),
            is_closed=_form_has_checked_value("is_closed"),
        )
    except ValueError as exc:
        return redirect(url_for("admin.admin_users_page", store_error=str(exc)))
    except Exception:
        return redirect(url_for("admin.admin_users_page", store_error="保存门店主数据失败"))
    return redirect(url_for("admin.admin_users_page", store_done="1"))


@admin_bp.post("/admin/products/sync", endpoint="admin_products_sync")
def admin_products_sync():
    guard = require_admin_user()
    if guard is not None:
        return guard
    try:
        sync_product_master_from_sources()
    except Exception as exc:
        if request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return jsonify({"success": False, "error": str(exc)}), 400
        return redirect(url_for("admin.admin_users_page", product_error=str(exc)))
    if request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return jsonify({"success": True, "products": list_product_master(sync_with_sources=False)})
    return redirect(url_for("admin.admin_users_page", product_sync_done="1"))


@admin_bp.post("/admin/products/update", endpoint="admin_products_update")
def admin_products_update():
    guard = require_admin_user()
    if guard is not None:
        return guard
    try:
        update_product_master(
            product_code=request.form.get("product_code", ""),
            is_train_enabled=_form_has_checked_value("is_train_enabled"),
            is_predict_enabled=_form_has_checked_value("is_predict_enabled"),
            is_eval_enabled=_form_has_checked_value("is_eval_enabled"),
            must_order_by_case=_form_has_checked_value("must_order_by_case"),
            case_pack_size=request.form.get("case_pack_size", "1"),
            safety_stock=request.form.get("safety_stock", "0"),
            current_stock=request.form.get("current_stock", "0"),
            delivery_cycle_days=request.form.get("delivery_cycle_days", "1"),
            delivery_template_id=request.form.get("delivery_template_id") or None,
        )
    except ValueError as exc:
        return redirect(url_for("admin.admin_users_page", product_error=str(exc)))
    except Exception:
        return redirect(url_for("admin.admin_users_page", product_error="保存商品代码主数据失败"))
    return redirect(url_for("admin.admin_users_page", product_done="1"))


@admin_bp.post("/admin/products/batch-update", endpoint="admin_products_batch_update")
def admin_products_batch_update():
    guard = require_admin_user_json()
    if guard is not None:
        return guard
    payload = request.get_json(silent=True) or {}
    items = payload.get("items")
    if not isinstance(items, list):
        return jsonify({"success": False, "error": "提交数据格式不正确"}), 400
    try:
        updated = update_product_master_batch(items)
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except Exception:
        return jsonify({"success": False, "error": "保存商品代码主数据失败"}), 500
    return jsonify({"success": True, "updated": updated, "products": list_product_master(sync_with_sources=False)})


@admin_bp.post("/admin/delivery-templates/create", endpoint="admin_delivery_templates_create")
def admin_delivery_templates_create():
    guard = require_admin_user()
    if guard is not None:
        return guard
    try:
        create_delivery_template(
            template_name=request.form.get("template_name", ""),
            rules={str(day): request.form.get(f"rules_{day}", "").split(",") for day in range(1, 8)},
        )
    except ValueError as exc:
        return redirect(url_for("admin.admin_users_page", delivery_template_error=str(exc)))
    except Exception:
        return redirect(url_for("admin.admin_users_page", delivery_template_error="创建配送模板失败"))
    return redirect(url_for("admin.admin_users_page", delivery_template_done="1"))


@admin_bp.post("/admin/delivery-templates/update", endpoint="admin_delivery_templates_update")
def admin_delivery_templates_update():
    guard = require_admin_user()
    if guard is not None:
        return guard
    try:
        update_delivery_template(
            template_id=request.form.get("template_id", ""),
            template_name=request.form.get("template_name", ""),
            rules={str(day): request.form.get(f"rules_{day}", "").split(",") for day in range(1, 8)},
        )
    except ValueError as exc:
        return redirect(url_for("admin.admin_users_page", delivery_template_error=str(exc)))
    except Exception:
        return redirect(url_for("admin.admin_users_page", delivery_template_error="保存配送模板失败"))
    return redirect(url_for("admin.admin_users_page", delivery_template_done="1"))


@admin_bp.post("/admin/delivery-templates/delete", endpoint="admin_delivery_templates_delete")
def admin_delivery_templates_delete():
    guard = require_admin_user()
    if guard is not None:
        return guard
    try:
        delete_delivery_template(request.form.get("template_id", ""))
    except ValueError as exc:
        return redirect(url_for("admin.admin_users_page", delivery_template_error=str(exc)))
    except Exception:
        return redirect(url_for("admin.admin_users_page", delivery_template_error="删除配送模板失败"))
    return redirect(url_for("admin.admin_users_page", delivery_template_done="1"))


@admin_bp.post("/admin/categories/sync", endpoint="admin_categories_sync")
def admin_categories_sync():
    guard = require_admin_user()
    if guard is not None:
        return guard
    try:
        sync_category_master_from_sources()
    except Exception as exc:
        if request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return jsonify({"success": False, "error": str(exc)}), 400
        return redirect(url_for("admin.admin_users_page", category_error=str(exc)))
    if request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return jsonify({"success": True, "categories": list_category_master(sync_with_sources=False)})
    return redirect(url_for("admin.admin_users_page", category_sync_done="1"))


@admin_bp.post("/admin/categories/update", endpoint="admin_categories_update")
def admin_categories_update():
    guard = require_admin_user()
    if guard is not None:
        return guard
    try:
        update_category_master(
            category_name=request.form.get("category_name", ""),
            is_train_enabled=_form_has_checked_value("is_train_enabled"),
            is_predict_enabled=_form_has_checked_value("is_predict_enabled"),
            is_eval_enabled=_form_has_checked_value("is_eval_enabled"),
            must_order_by_case=_form_has_checked_value("must_order_by_case"),
            case_pack_size=request.form.get("case_pack_size", "1"),
            safety_stock=request.form.get("safety_stock", "0"),
            current_stock=request.form.get("current_stock", "0"),
            delivery_cycle_days=request.form.get("delivery_cycle_days", "1"),
            delivery_template_id=request.form.get("delivery_template_id") or None,
        )
    except ValueError as exc:
        return redirect(url_for("admin.admin_users_page", category_error=str(exc)))
    except Exception:
        return redirect(url_for("admin.admin_users_page", category_error="保存品类主数据失败"))
    return redirect(url_for("admin.admin_users_page", category_done="1"))


@admin_bp.post("/admin/categories/batch-update", endpoint="admin_categories_batch_update")
def admin_categories_batch_update():
    guard = require_admin_user_json()
    if guard is not None:
        return guard
    payload = request.get_json(silent=True) or {}
    items = payload.get("items")
    if not isinstance(items, list):
        return jsonify({"success": False, "error": "提交数据格式不正确"}), 400
    try:
        updated = update_category_master_batch(items)
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except Exception:
        return jsonify({"success": False, "error": "保存品类主数据失败"}), 500
    return jsonify({"success": True, "updated": updated, "categories": list_category_master(sync_with_sources=False)})


@admin_bp.post("/admin/categories/align-products", endpoint="admin_categories_align_products")
def admin_categories_align_products():
    guard = require_admin_user_json()
    if guard is not None:
        return guard
    payload = request.get_json(silent=True) or {}
    category_name = payload.get("category_name", "")
    try:
        result = align_products_to_category_defaults(category_name)
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except Exception:
        return jsonify({"success": False, "error": "品类商品对齐失败"}), 500
    return jsonify(
        {
            "success": True,
            "updated": int(result.get("updated") or 0),
            "categories": list_category_master(sync_with_sources=False),
            "products": list_product_master(sync_with_sources=False),
        }
    )


@admin_bp.post("/admin/orders/import", endpoint="admin_orders_import")
def admin_orders_import():
    guard = require_admin_user()
    if guard is not None:
        return guard
    try:
        result = import_order_detail_excel(request.files.get("order_excel"))
    except ValueError as exc:
        return redirect(url_for("index", import_error=str(exc)))
    except Exception as exc:
        return redirect(url_for("index", import_error=f"导入失败：{exc}"))
    session["order_import_result"] = {
        "total_rows": int(result["total_rows"]),
        "inserted_count": int(result["inserted_count"]),
        "existing_count": int(result["existing_count"]),
        "duplicate_in_file_count": int(result["duplicate_in_file_count"]),
        "added_products": result.get("added_products") or [],
        "updated_products": result.get("updated_products") or [],
        "added_categories": result.get("added_categories") or [],
    }
    return redirect(
        url_for(
            "index",
            import_done="1",
            import_total_rows=result["total_rows"],
            import_inserted=result["inserted_count"],
            import_existing=result["existing_count"],
            import_file_duplicates=result["duplicate_in_file_count"],
        )
    )


@admin_bp.post("/train", endpoint="train")
def train():
    if not is_admin_password_valid(request.form.get("admin_password", "")):
        return redirect(url_for("index", train_error="1"))
    def _parse_ratio(name, default):
        raw = (request.form.get(name, "") or "").strip()
        try:
            value = float(raw)
        except Exception:
            value = float(default)
        return min(max(value, 50.0), 95.0)

    import re
    from ml.config import (
        CATEGORY_MODEL_CONFIG,
        SKU_MODEL_CONFIG,
        STORE_MODEL_CONFIG,
    )

    cutoff_raw = (request.form.get("train_cutoff_date", "") or "").strip()
    cutoff_date = cutoff_raw if re.match(r"^\d{4}-\d{2}-\d{2}$", cutoff_raw) else None
    start_raw = (request.form.get("train_start_date", "") or "").strip()
    start_date = start_raw if re.match(r"^\d{4}-\d{2}-\d{2}$", start_raw) else None
    if start_date and cutoff_date and start_date > cutoff_date:
        return redirect(url_for("train_status", train_error_msg="训练开始日期不能晚于截止日期"))

    def _parse_num(name, default, cast):
        raw = (request.form.get(name, "") or "").strip()
        try:
            return cast(raw)
        except Exception:
            return cast(default)

    def _parse_mode(name, default):
        value = (request.form.get(name, "") or "").strip().lower()
        return value if value in {"additive", "multiplicative"} else str(default).lower()

    def _parse_seasonality(name, default):
        value = (request.form.get(name, "") or "").strip().lower()
        if value in {"auto", "true", "false"}:
            return value
        return str(default).lower()

    _store_engine = (request.form.get("store_engine") or "prophet").strip().lower()
    split_config = {
        "store_train_ratio": _parse_ratio("store_train_ratio", 85),
        "category_train_ratio": _parse_ratio("category_train_ratio", 85),
        "sku_train_ratio": _parse_ratio("sku_train_ratio", 85),
        "store_engine": _store_engine,
        "category_engine": (request.form.get("category_engine") or "prophet").strip().lower(),
        "start_date": start_date,
        "cutoff_date": cutoff_date,
        "store_model_config": {
            "seasonality_mode": _parse_mode("store_seasonality_mode", STORE_MODEL_CONFIG["seasonality_mode"]),
            "changepoint_prior_scale": _parse_num("store_changepoint_prior_scale", STORE_MODEL_CONFIG["changepoint_prior_scale"], float),
            "seasonality_prior_scale": _parse_num("store_seasonality_prior_scale", STORE_MODEL_CONFIG["seasonality_prior_scale"], float),
            "holidays_prior_scale": _parse_num("store_holidays_prior_scale", STORE_MODEL_CONFIG["holidays_prior_scale"], float),
            "yearly_seasonality": _parse_seasonality("store_yearly_seasonality", STORE_MODEL_CONFIG["yearly_seasonality"]),
            "weekly_seasonality": _parse_seasonality("store_weekly_seasonality", STORE_MODEL_CONFIG["weekly_seasonality"]),
            # 仅 Prophet 引擎用 log1p；CatBoost 引擎不传，交给 ml.config 的 ratio_sw4 默认生效
            **({"target_transform": STORE_MODEL_CONFIG.get("target_transform", "log1p")} if _store_engine != "catboost" else {}),
        },
        "category_model_config": {
            "seasonality_mode": _parse_mode("category_seasonality_mode", CATEGORY_MODEL_CONFIG["seasonality_mode"]),
            "changepoint_prior_scale": _parse_num("category_changepoint_prior_scale", CATEGORY_MODEL_CONFIG["changepoint_prior_scale"], float),
            "seasonality_prior_scale": _parse_num("category_seasonality_prior_scale", CATEGORY_MODEL_CONFIG["seasonality_prior_scale"], float),
            "holidays_prior_scale": _parse_num("category_holidays_prior_scale", CATEGORY_MODEL_CONFIG["holidays_prior_scale"], float),
            "yearly_seasonality": _parse_seasonality("category_yearly_seasonality", CATEGORY_MODEL_CONFIG["yearly_seasonality"]),
            "weekly_seasonality": _parse_seasonality("category_weekly_seasonality", CATEGORY_MODEL_CONFIG["weekly_seasonality"]),
        },
        "sku_model_config": {
            "iterations":     _parse_num("sku_iterations",    SKU_MODEL_CONFIG["iterations"],    int),
            "learning_rate":  _parse_num("sku_learning_rate", SKU_MODEL_CONFIG["learning_rate"], float),
            "depth":          _parse_num("sku_depth",         SKU_MODEL_CONFIG["depth"],         int),
            "l2_leaf_reg":    _parse_num("sku_l2",            SKU_MODEL_CONFIG["l2_leaf_reg"],   float),
            "loss_function":  SKU_MODEL_CONFIG["loss_function"],
            "eval_metric":    SKU_MODEL_CONFIG["eval_metric"],
        },
    }
    set_store_prediction_engine(request.form.get("store_prediction_engine") or "prophet")
    set_category_prediction_engine(request.form.get("category_prediction_engine") or "prophet")
    start_training_job(request.form.get("train_target", "all"), split_config=split_config)
    return redirect(url_for("train_status"))


@admin_bp.get("/admin/scoring", endpoint="admin_scoring_page")
def admin_scoring_page():
    guard = require_admin_user()
    if guard is not None:
        return guard
    from services.scoring_service import (
        init_scoring_db, list_stores, list_categories, get_dimensions, compute_category_scores,
    )
    init_scoring_db()
    stores = list_stores()
    store_id = (request.args.get("store") or (stores[0] if stores else "")).strip()
    cats = list_categories(store_id)
    category = (request.args.get("cat") or (cats[0] if cats else "")).strip()
    dimensions = get_dimensions()
    result = compute_category_scores(store_id, category) if (store_id and category) else {"dimensions": dimensions, "products": []}
    return render_template(
        "scoring_config.html",
        stores=stores, store_id=store_id, categories=cats, category=category,
        dimensions=dimensions, result=result,
        saved=request.args.get("saved") == "1",
        scoring_error=(request.args.get("scoring_error") or "").strip(),
    )


@admin_bp.post("/admin/scoring/dimensions", endpoint="admin_scoring_dimensions")
def admin_scoring_dimensions():
    guard = require_admin_user()
    if guard is not None:
        return guard
    from services.scoring_service import update_dimension_weights, add_dimension, delete_dimension, get_dimensions
    store = request.form.get("store") or ""
    cat = request.form.get("cat") or ""
    action = request.form.get("action") or "save"
    del_key = request.form.get("del_dim_key")
    try:
        if del_key:
            delete_dimension(del_key)
        elif action == "add":
            add_dimension(
                request.form.get("new_name"),
                weight=request.form.get("new_weight") or 1.0,
                direction=request.form.get("new_direction") or "high",
                value_min=request.form.get("new_min") or 1,
                value_max=request.form.get("new_max") or 5,
            )
        else:
            weight_map, enabled_map = {}, {}
            for d in get_dimensions():
                dk = d["dim_key"]
                if ("weight_" + dk) in request.form:
                    weight_map[dk] = request.form.get("weight_" + dk)
                enabled_map[dk] = request.form.get("enabled_" + dk) == "on"
            update_dimension_weights(weight_map, enabled_map)
    except ValueError as exc:
        return redirect(url_for("admin.admin_scoring_page", store=store, cat=cat, scoring_error=str(exc)))
    return redirect(url_for("admin.admin_scoring_page", store=store, cat=cat, saved="1"))


@admin_bp.post("/admin/scoring/inputs", endpoint="admin_scoring_inputs")
def admin_scoring_inputs():
    guard = require_admin_user()
    if guard is not None:
        return guard
    from services.scoring_service import save_manual_inputs
    store = request.form.get("store") or ""
    cat = request.form.get("cat") or ""
    pcs = request.form.getlist("pc[]")
    dks = request.form.getlist("dimk[]")
    vals = request.form.getlist("val[]")
    inputs = [
        {"product_code": pc, "dim_key": dk, "value": v}
        for pc, dk, v in zip(pcs, dks, vals)
    ]
    try:
        save_manual_inputs(store, cat, inputs)
    except Exception as exc:
        return redirect(url_for("admin.admin_scoring_page", store=store, cat=cat, scoring_error=f"保存失败：{exc}"))
    return redirect(url_for("admin.admin_scoring_page", store=store, cat=cat, saved="1"))


@admin_bp.post("/admin/payments/import", endpoint="admin_payments_import")
def admin_payments_import():
    guard = require_admin_user()
    if guard is not None:
        return guard
    try:
        result = import_payment_record_excel(request.files.get("payment_excel"))
    except ValueError as exc:
        return redirect(url_for("index", pay_import_error=str(exc)))
    except Exception as exc:
        return redirect(url_for("index", pay_import_error=f"导入失败：{exc}"))
    return redirect(
        url_for(
            "index",
            pay_import_done="1",
            pay_import_total=result["total_rows"],
            pay_import_inserted=result["inserted_count"],
            pay_import_existing=result["existing_count"],
        )
    )


@admin_bp.post("/backfill", endpoint="backfill")
def backfill():
    if not is_admin_password_valid(request.form.get("admin_password", "")):
        return redirect(url_for("index", backfill_error="1"))
    try:
        run_backfill_once()
    except Exception as exc:
        from services.training_service import append_log

        append_log(f"手动同步检查失败：{exc}")
        return redirect(url_for("index", backfill_error="1"))
    return redirect(url_for("index", backfill_done="1"))


@admin_bp.post("/sku_levels/recompute", endpoint="sku_levels_recompute")
def sku_levels_recompute():
    if not is_admin_password_valid(request.form.get("admin_password", "")):
        return redirect(url_for("train_status", train_error_msg="管理员密码错误，无法重算 SKU 等级"))
    started = start_sku_level_recompute_job()
    if not started:
        return redirect(url_for("train_status", train_error_msg="SKU 等级重算任务已在运行中"))
    return redirect(url_for("train_status"))


@admin_bp.get("/train_status", endpoint="train_status")
def train_status():
    from ml.config import CATEGORY_MODEL_CONFIG, SKU_MODEL_CONFIG, STORE_MODEL_CONFIG
    from services.asset_service import load_store_assets
    progress = read_progress()
    split_config = progress.get("split_config") or {}
    store_cfg = dict(STORE_MODEL_CONFIG)
    category_cfg = dict(CATEGORY_MODEL_CONFIG)
    sku_cfg = dict(SKU_MODEL_CONFIG)
    if split_config.get("store_model_config"):
        store_cfg.update(split_config["store_model_config"])
    if split_config.get("category_model_config"):
        category_cfg.update(split_config["category_model_config"])
    if split_config.get("sku_model_config"):
        sku_cfg.update(split_config["sku_model_config"])
    _, meta, _ = load_store_assets()
    date_bounds = get_order_detail_date_bounds()
    return render_template(
        "train_status.html",
        meta=meta or {},
        store_cfg=store_cfg,
        category_cfg=category_cfg,
        sku_cfg=sku_cfg,
        split_config=split_config,
        date_bounds=date_bounds,
        store_prediction_engine=get_store_prediction_engine(),
        category_prediction_engine=get_category_prediction_engine(),
        train_error_msg=(request.args.get("train_error_msg") or "").strip(),
    )


@admin_bp.get("/train_status.json", endpoint="train_status_json")
def train_status_json():
    return read_progress()


# ---------------------------------------------------------------------------
# 节假日因素配置页
# ---------------------------------------------------------------------------

@admin_bp.get("/admin/holiday-config", endpoint="admin_holiday_config")
def admin_holiday_config():
    guard = require_admin_user()
    if guard is not None:
        return guard
    cfg = get_holiday_adjustment_config()
    return render_template(
        "holiday_config.html",
        holiday_factors=list_holiday_factors(),
        factor_labels=HOLIDAY_FACTOR_LABELS,
        max_rise=cfg.get("max_rise") or "",
        max_fall=cfg.get("max_fall") or "",
        done=request.args.get("done") == "1",
        error=request.args.get("error", "").strip(),
    )


@admin_bp.post("/admin/holiday-config/upsert", endpoint="admin_holiday_factor_upsert")
def admin_holiday_factor_upsert():
    guard = require_admin_user()
    if guard is not None:
        return guard
    date_str = (request.form.get("date") or "").strip()
    label = (request.form.get("label") or "").strip()
    from_users = request.args.get("_from") == "users" or request.form.get("_from") == "users"
    try:
        upsert_holiday_factor(date_str, label)
    except ValueError as exc:
        target = url_for("admin.admin_users_page", holiday_upsert_error=str(exc)) if from_users else url_for("admin.admin_holiday_config", error=str(exc))
        return redirect(target)
    except Exception as exc:
        target = url_for("admin.admin_users_page", holiday_upsert_error=f"保存失败：{exc}") if from_users else url_for("admin.admin_holiday_config", error=f"保存失败：{exc}")
        return redirect(target)
    target = url_for("admin.admin_users_page", holiday_upsert_done="1") if from_users else url_for("admin.admin_holiday_config", done="1")
    return redirect(target)


@admin_bp.post("/admin/holiday-config/delete", endpoint="admin_holiday_factor_delete")
def admin_holiday_factor_delete():
    guard = require_admin_user()
    if guard is not None:
        return guard
    date_str = (request.form.get("date") or "").strip()
    from_users = request.args.get("_from") == "users" or request.form.get("_from") == "users"
    try:
        delete_holiday_factor(date_str)
    except ValueError as exc:
        target = url_for("admin.admin_users_page", holiday_delete_error=str(exc)) if from_users else url_for("admin.admin_holiday_config", error=str(exc))
        return redirect(target)
    except Exception as exc:
        target = url_for("admin.admin_users_page", holiday_delete_error=f"删除失败：{exc}") if from_users else url_for("admin.admin_holiday_config", error=f"删除失败：{exc}")
        return redirect(target)
    target = url_for("admin.admin_users_page", holiday_delete_done="1") if from_users else url_for("admin.admin_holiday_config", done="1")
    return redirect(target)


@admin_bp.post("/admin/holiday-config/settings", endpoint="admin_holiday_config_settings")
def admin_holiday_config_settings():
    guard = require_admin_user()
    if guard is not None:
        return guard
    max_rise_raw = (request.form.get("max_rise") or "").strip()
    max_fall_raw = (request.form.get("max_fall") or "").strip()
    post_days_raw = (request.form.get("post_holiday_days") or "").strip()
    pre_days_raw = (request.form.get("pre_holiday_days") or "").strip()
    from_users = request.args.get("_from") == "users" or request.form.get("_from") == "users"
    try:
        set_holiday_adjustment_config(
            max_rise=max_rise_raw if max_rise_raw else None,
            max_fall=max_fall_raw if max_fall_raw else None,
            post_holiday_days=post_days_raw if post_days_raw else None,
            pre_holiday_days=pre_days_raw if pre_days_raw else None,
        )
    except ValueError as exc:
        target = url_for("admin.admin_users_page", holiday_settings_error=str(exc)) if from_users else url_for("admin.admin_holiday_config", error=str(exc))
        return redirect(target)
    except Exception as exc:
        target = url_for("admin.admin_users_page", holiday_settings_error=f"保存失败：{exc}") if from_users else url_for("admin.admin_holiday_config", error=f"保存失败：{exc}")
        return redirect(target)
    target = url_for("admin.admin_users_page", holiday_settings_done="1") if from_users else url_for("admin.admin_holiday_config", done="1")
    return redirect(target)
