"""
集中管理数据库连接。
优先读取本地运行配置文件，其次读取环境变量 DATABASE_URL。
"""
import json
import os
import time

from sqlalchemy import bindparam, create_engine, text

from config import RUNTIME_SETTINGS_PATH

DEFAULT_DATABASE_URL = "mysql+pymysql://root:1234@localhost:3306/youdiantuijian?charset=utf8mb4"

_engine = None


def _load_runtime_settings():
    if not RUNTIME_SETTINGS_PATH.exists():
        return {}
    try:
        return json.loads(RUNTIME_SETTINGS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_runtime_settings(data):
    payload = dict(data or {})
    RUNTIME_SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RUNTIME_SETTINGS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def get_database_url():
    runtime_url = str(_load_runtime_settings().get("database_url") or "").strip()
    if runtime_url:
        return runtime_url
    env_url = str(os.getenv("DATABASE_URL", "") or "").strip()
    if env_url:
        return env_url
    return DEFAULT_DATABASE_URL


def get_database_source():
    runtime_url = str(_load_runtime_settings().get("database_url") or "").strip()
    if runtime_url:
        return "runtime_file"
    env_url = str(os.getenv("DATABASE_URL", "") or "").strip()
    if env_url:
        return "env"
    return "default"


def reset_engine():
    global _engine
    if _engine is not None:
        try:
            _engine.dispose()
        except Exception:
            pass
    _engine = None
    _DB_AVAIL_CACHE["url"] = None  # DB 连接串变更后强制重新探测可用性


def _create_db_engine(database_url):
    return create_engine(
        str(database_url).strip(),
        pool_pre_ping=True,
        pool_recycle=3600,
        pool_size=5,
        max_overflow=10,
    )


def validate_database_url(database_url):
    engine = _create_db_engine(database_url)
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    finally:
        engine.dispose()


def set_database_url(database_url):
    url = str(database_url or "").strip()
    if not url:
        raise ValueError("数据库连接串不能为空")
    validate_database_url(url)
    settings = _load_runtime_settings()
    settings["database_url"] = url
    _save_runtime_settings(settings)
    reset_engine()
    return url


def get_engine():
    global _engine
    if _engine is None:
        _engine = _create_db_engine(get_database_url())
    return _engine


_DB_AVAIL_CACHE = {"url": None, "ts": 0.0, "ok": False}
_DB_AVAIL_TTL = 10.0


def is_database_available(database_url=None):
    # 默认连接：复用共享连接池(pool_pre_ping)并缓存结果 ~10s。
    # 原实现每次新建引擎+连接+断开，而 before_request/context_processor 每个请求都调 2 次，
    # 对远程 MySQL 是每次点击的主要延迟来源之一。显式传入 database_url(校验新连接串)时不缓存。
    if database_url is None:
        url = get_database_url()
        now = time.monotonic()
        if _DB_AVAIL_CACHE["url"] == url and (now - _DB_AVAIL_CACHE["ts"]) < _DB_AVAIL_TTL:
            return _DB_AVAIL_CACHE["ok"]
        try:
            with get_engine().connect() as conn:
                conn.execute(text("SELECT 1"))
            ok = True
        except Exception:
            ok = False
        _DB_AVAIL_CACHE.update(url=url, ts=now, ok=ok)
        return ok
    engine = None
    try:
        engine = _create_db_engine(database_url)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False
    finally:
        if engine is not None:
            try:
                engine.dispose()
            except Exception:
                pass


def exec(sql, params=None):
    with get_engine().connect() as conn:
        conn.execute(text(sql), params or {})
        conn.commit()


def execmany(sql, rows):
    if not rows:
        return
    with get_engine().connect() as conn:
        conn.execute(text(sql), rows)
        conn.commit()


def fetchall(sql, params=None):
    with get_engine().connect() as conn:
        return conn.execute(text(sql), params or {}).fetchall()


def fetchone(sql, params=None):
    with get_engine().connect() as conn:
        return conn.execute(text(sql), params or {}).fetchone()


def fetchall_in(sql_template, fixed_params, in_key, in_values):
    stmt = text(sql_template).bindparams(bindparam(in_key, expanding=True))
    params = dict(fixed_params or {})
    params[in_key] = list(in_values)
    with get_engine().connect() as conn:
        return conn.execute(stmt, params).fetchall()
