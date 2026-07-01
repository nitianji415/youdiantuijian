import os
from datetime import datetime

from werkzeug.security import generate_password_hash

import db
from .store_service import init_store_master_db

DEFAULT_ADMIN_USERNAME = "admin"
DEFAULT_ADMIN_LOGIN_PASSWORD = "admin123"
DEFAULT_SYSTEM_ADMIN_PASSWORD = "123"
DEFAULT_STORE_PREDICTION_ENGINE = "catboost"
DEFAULT_CATEGORY_PREDICTION_ENGINE = "prophet"
DEFAULT_LLM_PROMPT_TEMPLATE = (
    "你是销售预测助手。基于最近{recent_days}天回测数据，给出简短中文解读：\n"
    "1) 之前相同周几的预测是否准？（准确/一般/较差）。\n"
    "2) 如果近期预测不太好，提示谨慎对待预测值；如果较准，提示近期预测效果不错。\n"
    "3) 若特定日期误差明显且为节假日因素导致，请提示节假日预测需谨慎。\n"
    "只返回5句话左右。对过去的解读并不用太详细。解读不用太悲观，你的解读是给实际门店店员看的。比如非节假日如果还是比较准的话，可以说的。\n"
    "如果后面有什么可能到来的节日，要提醒用户的。\n"
    "回测数据: {recent_json}\n"
    "节假日因素: {holiday_json}"
)


def get_flask_secret():
    return os.getenv("FLASK_SECRET", "sales-predict-secret")


# 进程内"已初始化"标记，按数据库 URL 记忆。init_auth_db 原本在每次 get_auth_user /
# get_app_setting / set_app_setting 时都执行(2×CREATE TABLE + information_schema +
# 多次 SELECT + init_store_master_db)，每个页面请求触发数十次远程 DB 往返，是"点击普遍卡顿"
# 的主因。建表/默认值是幂等的，进程内对同一 DB 只需做一次。DB URL 变更会自动重跑。
_AUTH_DB_READY_URL = None


def init_auth_db(force=False):
    global _AUTH_DB_READY_URL
    current_url = db.get_database_url()
    if not force and _AUTH_DB_READY_URL == current_url:
        return
    db.exec(
        """
        CREATE TABLE IF NOT EXISTS auth_users (
            username VARCHAR(100) PRIMARY KEY,
            password_hash TEXT NOT NULL,
            is_admin INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        )
        """
    )
    db.exec(
        """
        CREATE TABLE IF NOT EXISTS app_settings (
            `key` VARCHAR(200) PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    row = db.fetchone(
        "SELECT COUNT(*) FROM information_schema.COLUMNS "
        "WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'auth_users' AND COLUMN_NAME = 'is_admin'"
    )
    if row and int(row[0]) == 0:
        db.exec("ALTER TABLE auth_users ADD COLUMN is_admin INTEGER NOT NULL DEFAULT 0")

    admin_row = db.fetchone(
        "SELECT username FROM auth_users WHERE is_admin = 1 ORDER BY created_at LIMIT 1"
    )
    if not admin_row:
        existing_admin = db.fetchone(
            "SELECT username FROM auth_users WHERE LOWER(username) = :u LIMIT 1",
            {"u": DEFAULT_ADMIN_USERNAME},
        )
        if existing_admin:
            db.exec(
                "UPDATE auth_users SET is_admin = 1 WHERE username = :u",
                {"u": existing_admin[0]},
            )
        else:
            db.exec(
                "INSERT INTO auth_users (username, password_hash, is_admin, created_at) VALUES (:u, :ph, 1, :ca)",
                {
                    "u": DEFAULT_ADMIN_USERNAME,
                    "ph": generate_password_hash(DEFAULT_ADMIN_LOGIN_PASSWORD),
                    "ca": datetime.now().isoformat(),
                },
            )

    for key, default_val in [
        ("admin_password", DEFAULT_SYSTEM_ADMIN_PASSWORD),
        ("deepseek_api_key", ""),
        ("llm_prompt_template", DEFAULT_LLM_PROMPT_TEMPLATE),
        ("store_prediction_engine", DEFAULT_STORE_PREDICTION_ENGINE),
        ("category_prediction_engine", DEFAULT_CATEGORY_PREDICTION_ENGINE),
    ]:
        existing = db.fetchone("SELECT value FROM app_settings WHERE `key` = :k LIMIT 1", {"k": key})
        if not existing:
            db.exec(
                "INSERT INTO app_settings (`key`, value, updated_at) VALUES (:k, :v, :t)",
                {"k": key, "v": str(default_val), "t": datetime.now().isoformat()},
            )
    init_store_master_db()
    _AUTH_DB_READY_URL = current_url


def get_app_setting(key, default=""):
    init_auth_db()
    row = db.fetchone("SELECT value FROM app_settings WHERE `key` = :k LIMIT 1", {"k": str(key)})
    return row[0] if row else default


def set_app_setting(key, value):
    init_auth_db()
    db.exec(
        "INSERT INTO app_settings (`key`, value, updated_at) VALUES (:k, :v, :t) "
        "ON DUPLICATE KEY UPDATE value = VALUES(value), updated_at = VALUES(updated_at)",
        {"k": str(key), "v": str(value or ""), "t": datetime.now().isoformat()},
    )


def get_admin_password():
    return get_app_setting("admin_password", DEFAULT_SYSTEM_ADMIN_PASSWORD)


def get_deepseek_api_key():
    return get_app_setting("deepseek_api_key", "")


def get_llm_prompt_template():
    return get_app_setting("llm_prompt_template", DEFAULT_LLM_PROMPT_TEMPLATE)


def validate_llm_prompt_template(prompt):
    text = str(prompt or "").strip()
    required = ["{recent_days}", "{recent_json}", "{holiday_json}"]
    return [token for token in required if token not in text]


def _normalize_model_engine(value, default="prophet"):
    engine = str(value or "").strip().lower()
    if engine in {"prophet", "catboost"}:
        return engine
    return str(default or "prophet").strip().lower()


def get_store_prediction_engine():
    return _normalize_model_engine(
        get_app_setting("store_prediction_engine", DEFAULT_STORE_PREDICTION_ENGINE),
        default=DEFAULT_STORE_PREDICTION_ENGINE,
    )


def set_store_prediction_engine(engine):
    set_app_setting("store_prediction_engine", _normalize_model_engine(engine, default=DEFAULT_STORE_PREDICTION_ENGINE))


def get_category_prediction_engine():
    return _normalize_model_engine(
        get_app_setting("category_prediction_engine", DEFAULT_CATEGORY_PREDICTION_ENGINE),
        default=DEFAULT_CATEGORY_PREDICTION_ENGINE,
    )


def set_category_prediction_engine(engine):
    set_app_setting("category_prediction_engine", _normalize_model_engine(engine, default=DEFAULT_CATEGORY_PREDICTION_ENGINE))
