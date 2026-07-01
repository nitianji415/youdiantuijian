from flask import Flask, redirect, request, session, url_for

import db
from config import STATIC_DIR, TEMPLATE_DIR
from services.auth_service import current_user, get_auth_user
from services.settings_service import get_flask_secret
from services.training_service import start_backfill_scheduler, start_sku_level_scheduler, start_training_scheduler, start_weather_sync_scheduler
from .routes import ALL_BLUEPRINTS


def create_app():
    app = Flask(
        __name__,
        template_folder=str(TEMPLATE_DIR),
        static_folder=str(STATIC_DIR),
    )
    app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 60 * 60 * 24 * 7
    app.secret_key = get_flask_secret()

    @app.context_processor
    def inject_current_user():
        try:
            user = current_user()
        except Exception:
            user = None
        return {
            "current_user": user["username"] if user else None,
            "current_is_admin": bool(user and user["is_admin"]),
            "database_available": db.is_database_available(),
        }

    @app.before_request
    def require_login():
        endpoint = request.endpoint or ""
        if endpoint.startswith("static"):
            return None
        if endpoint in {"auth.login_page", "auth.logout", "login_page", "logout"}:
            return None
        database_available = db.is_database_available()
        bootstrap_endpoints = {
            "admin.admin_users_page",
            "admin_users_page",
            "admin.admin_database_update",
            "admin_database_update",
        }
        if not database_available:
            if endpoint in bootstrap_endpoints:
                return None
            return redirect(url_for("admin.admin_users_page", db_bootstrap="1"))
        try:
            if session.get("auth_user") and get_auth_user(session.get("auth_user")):
                return None
        except Exception:
            return redirect(url_for("admin.admin_users_page", db_bootstrap="1"))
        session.pop("auth_user", None)
        session.pop("auth_login_at", None)
        if request.path.endswith(".json"):
            return {"success": False, "error": "未登录，请先登录"}, 401
        next_path = (request.full_path or request.path).rstrip("?")
        return redirect(url_for("login_page", next=next_path))

    for blueprint in ALL_BLUEPRINTS:
        app.register_blueprint(blueprint)

    _register_legacy_endpoint_aliases(app)
    start_backfill_scheduler()
    start_sku_level_scheduler()
    start_weather_sync_scheduler()
    start_training_scheduler()
    return app


def _register_legacy_endpoint_aliases(app):
    aliases = [
        ("/login", "login_page", "auth.login_page", ["GET", "POST"]),
        ("/logout", "logout", "auth.logout", ["GET"]),
        ("/", "index", "auth.index", ["GET"]),
        ("/order-import-template.xlsx", "order_import_template", "auth.order_import_template", ["GET"]),
        ("/admin/users", "admin_users_page", "admin.admin_users_page", ["GET"]),
        ("/admin/users/create", "admin_users_create", "admin.admin_users_create", ["POST"]),
        ("/admin/users/delete", "admin_users_delete", "admin.admin_users_delete", ["POST"]),
        ("/admin/stores/sync", "admin_stores_sync", "admin.admin_stores_sync", ["POST"]),
        ("/admin/stores/update", "admin_stores_update", "admin.admin_stores_update", ["POST"]),
        ("/admin/products/sync", "admin_products_sync", "admin.admin_products_sync", ["POST"]),
        ("/admin/products/update", "admin_products_update", "admin.admin_products_update", ["POST"]),
        ("/admin/categories/sync", "admin_categories_sync", "admin.admin_categories_sync", ["POST"]),
        ("/admin/categories/update", "admin_categories_update", "admin.admin_categories_update", ["POST"]),
        ("/admin/orders/import", "admin_orders_import", "admin.admin_orders_import", ["POST"]),
        ("/admin/database", "admin_database_update", "admin.admin_database_update", ["POST"]),
        ("/admin/settings", "admin_settings_update", "admin.admin_settings_update", ["POST"]),
        ("/train", "train", "admin.train", ["POST"]),
        ("/backfill", "backfill", "admin.backfill", ["POST"]),
        ("/sku_levels/recompute", "sku_levels_recompute", "admin.sku_levels_recompute", ["POST"]),
        ("/train_status", "train_status", "admin.train_status", ["GET"]),
        ("/train_status.json", "train_status_json", "admin.train_status_json", ["GET"]),
        ("/predict", "predict", "prediction.predict", ["POST"]),
        ("/category_predict", "category_predict", "prediction.category_predict", ["POST"]),
        ("/annotation", "submit_annotation", "annotation.submit_annotation", ["POST"]),
        ("/annotations", "annotations_page", "annotation.annotations_page", ["GET"]),
        ("/annotations_seed", "annotations_seed", "annotation.annotations_seed", ["POST"]),
        ("/daily_report", "daily_report_page", "report.daily_report_page", ["GET"]),
        ("/daily_report/generate", "daily_report_generate", "report.daily_report_generate", ["POST"]),
        ("/sku_predict", "sku_predict_page", "prediction.sku_predict_page", ["GET"]),
        ("/sku_predict/run", "sku_predict_run", "prediction.sku_predict_run", ["POST"]),
    ]
    for rule, alias, target, methods in aliases:
        app.add_url_rule(rule, endpoint=alias, view_func=app.view_functions[target], methods=methods)
