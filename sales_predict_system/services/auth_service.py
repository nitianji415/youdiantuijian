from flask import session
from werkzeug.security import check_password_hash, generate_password_hash

import db

from .settings_service import DEFAULT_ADMIN_LOGIN_PASSWORD, DEFAULT_ADMIN_USERNAME, init_auth_db


def get_auth_user(username):
    if not username:
        return None
    init_auth_db()
    row = db.fetchone(
        "SELECT username, password_hash, is_admin, created_at FROM auth_users WHERE username = :u LIMIT 1",
        {"u": str(username).strip()},
    )
    if not row:
        return None
    return {"username": row[0], "password_hash": row[1], "is_admin": bool(row[2]), "created_at": row[3]}


def has_auth_users():
    init_auth_db()
    row = db.fetchone("SELECT COUNT(1) FROM auth_users")
    return bool(row and int(row[0]) > 0)


def create_auth_user(username, password, is_admin=False):
    name = str(username or "").strip()
    if not name:
        raise ValueError("账号不能为空")
    if len(name) < 3:
        raise ValueError("账号长度至少 3 位")
    if len(name) > 40:
        raise ValueError("账号长度不能超过 40 位")
    if any(ch.isspace() for ch in name):
        raise ValueError("账号不能包含空格")

    pwd = str(password or "")
    if len(pwd) < 6:
        raise ValueError("密码长度至少 6 位")
    if len(pwd) > 128:
        raise ValueError("密码长度不能超过 128 位")

    if get_auth_user(name):
        raise ValueError("账号已存在")

    init_auth_db()
    db.exec(
        "INSERT INTO auth_users (username, password_hash, is_admin, created_at) VALUES (:u, :ph, :ia, :ca)",
        {"u": name, "ph": generate_password_hash(pwd), "ia": 1 if is_admin else 0, "ca": __import__("datetime").datetime.now().isoformat()},
    )


def verify_auth_user(username, password):
    user = get_auth_user(username)
    if not user:
        return False
    try:
        return check_password_hash(user["password_hash"], str(password or ""))
    except Exception:
        return False


def list_auth_users():
    init_auth_db()
    rows = db.fetchall("SELECT username, is_admin, created_at FROM auth_users ORDER BY is_admin DESC, username ASC")
    return [{"username": r[0], "is_admin": bool(r[1]), "created_at": r[2]} for r in rows]


def delete_auth_user(username):
    name = str(username or "").strip()
    if not name:
        raise ValueError("缺少账号")
    user = get_auth_user(name)
    if not user:
        raise ValueError("账号不存在")
    if user["is_admin"]:
        raise ValueError("管理员账号不能删除")
    current_user = session.get("auth_user")
    if current_user and current_user == name:
        raise ValueError("不能删除当前登录账号")
    init_auth_db()
    db.exec("DELETE FROM auth_users WHERE username = :u", {"u": name})


def is_safe_next_path(path):
    text = str(path or "").strip()
    return text.startswith("/") and not text.startswith("//")


def current_user():
    return get_auth_user(session.get("auth_user"))


def is_current_user_admin():
    user = current_user()
    return bool(user and user["is_admin"])


def is_default_admin_login_active():
    admin_user = get_auth_user(DEFAULT_ADMIN_USERNAME)
    if not admin_user:
        return False
    return check_password_hash(admin_user["password_hash"], DEFAULT_ADMIN_LOGIN_PASSWORD)
