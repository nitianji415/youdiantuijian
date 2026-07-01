import json
from datetime import datetime

import db

WEEKDAY_LABELS = {
    1: "周一",
    2: "周二",
    3: "周三",
    4: "周四",
    5: "周五",
    6: "周六",
    7: "周日",
}

_WEEKDAY_ALIASES = {
    "1": 1, "周一": 1, "星期一": 1, "礼拜一": 1, "一": 1,
    "2": 2, "周二": 2, "星期二": 2, "礼拜二": 2, "二": 2,
    "3": 3, "周三": 3, "星期三": 3, "礼拜三": 3, "三": 3,
    "4": 4, "周四": 4, "星期四": 4, "礼拜四": 4, "四": 4,
    "5": 5, "周五": 5, "星期五": 5, "礼拜五": 5, "五": 5,
    "6": 6, "周六": 6, "星期六": 6, "礼拜六": 6, "六": 6,
    "7": 7, "周日": 7, "星期日": 7, "星期天": 7, "礼拜天": 7, "礼拜日": 7, "日": 7, "天": 7,
}


def init_delivery_template_db():
    db.exec(
        """
        CREATE TABLE IF NOT EXISTS delivery_templates (
            id INT AUTO_INCREMENT PRIMARY KEY,
            template_name VARCHAR(100) NOT NULL,
            rules_json LONGTEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE KEY uq_delivery_template_name (template_name)
        )
        """
    )


def _normalize_rule_values(values):
    normalized = []
    for raw in values or []:
        for piece in str(raw or "").replace("，", ",").replace("、", ",").replace("/", ",").split(","):
            key = _WEEKDAY_ALIASES.get(piece.strip())
            if key and key not in normalized:
                normalized.append(key)
    return normalized


def _parse_rules_map(raw_rules):
    rules = {}
    for order_day in range(1, 8):
        raw_values = []
        if isinstance(raw_rules, dict):
            raw_values = raw_rules.get(str(order_day), raw_rules.get(order_day, [])) or []
        values = _normalize_rule_values(raw_values)
        if values:
            rules[str(order_day)] = values
    return rules


def _serialize_rules_map(rules):
    return json.dumps(_parse_rules_map(rules), ensure_ascii=False)


def _display_rules_map(rules):
    parsed = _parse_rules_map(rules)
    return {
        str(order_day): "/".join(WEEKDAY_LABELS[item] for item in parsed.get(str(order_day), []))
        for order_day in range(1, 8)
    }


def list_delivery_templates():
    init_delivery_template_db()
    rows = db.fetchall(
        """
        SELECT id, template_name, rules_json, created_at, updated_at
        FROM delivery_templates
        ORDER BY template_name ASC, id ASC
        """
    )
    result = []
    for row in rows:
        try:
            rules = json.loads(row[2] or "{}")
        except Exception:
            rules = {}
        parsed = _parse_rules_map(rules)
        result.append(
            {
                "id": int(row[0]),
                "template_name": str(row[1] or ""),
                "rules": parsed,
                "rules_display": _display_rules_map(parsed),
                "created_at": str(row[3] or ""),
                "updated_at": str(row[4] or ""),
            }
        )
    return result


def get_delivery_template(template_id):
    if not template_id:
        return None
    try:
        target_id = int(template_id)
    except Exception:
        return None
    for item in list_delivery_templates():
        if int(item["id"]) == target_id:
            return item
    return None


def create_delivery_template(template_name, rules):
    init_delivery_template_db()
    name = str(template_name or "").strip()
    if not name:
        raise ValueError("模板名称不能为空")
    parsed = _parse_rules_map(rules)
    if not parsed:
        raise ValueError("至少配置一个订货日规则")
    now = datetime.now().isoformat()
    db.exec(
        """
        INSERT INTO delivery_templates (template_name, rules_json, created_at, updated_at)
        VALUES (:name, :rules_json, :created_at, :updated_at)
        """,
        {"name": name, "rules_json": _serialize_rules_map(parsed), "created_at": now, "updated_at": now},
    )


def update_delivery_template(template_id, template_name, rules):
    init_delivery_template_db()
    try:
        target_id = int(template_id)
    except Exception:
        raise ValueError("模板编号不正确")
    name = str(template_name or "").strip()
    if not name:
        raise ValueError("模板名称不能为空")
    parsed = _parse_rules_map(rules)
    if not parsed:
        raise ValueError("至少配置一个订货日规则")
    now = datetime.now().isoformat()
    db.exec(
        """
        UPDATE delivery_templates
        SET template_name = :name,
            rules_json = :rules_json,
            updated_at = :updated_at
        WHERE id = :id
        """,
        {"id": target_id, "name": name, "rules_json": _serialize_rules_map(parsed), "updated_at": now},
    )


def delete_delivery_template(template_id):
    try:
        target_id = int(template_id)
    except Exception:
        raise ValueError("模板编号不正确")
    db.exec("DELETE FROM delivery_templates WHERE id = :id", {"id": target_id})
