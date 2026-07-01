from datetime import datetime

import pandas as pd

import db


def _normalize_store_code(value, width=3):
    text = str(value or "").strip()
    if not text:
        return ""
    try:
        return str(int(float(text))).zfill(width)
    except Exception:
        return text.zfill(width) if text.isdigit() else text


def init_store_master_db():
    db.exec(
        """
        CREATE TABLE IF NOT EXISTS store_master (
            store_name VARCHAR(200) PRIMARY KEY,
            store_code VARCHAR(32) NOT NULL,
            area VARCHAR(255) NOT NULL DEFAULT '',
            longitude DOUBLE,
            latitude DOUBLE,
            is_train_enabled INTEGER NOT NULL DEFAULT 1,
            is_predict_enabled INTEGER NOT NULL DEFAULT 1,
            is_closed INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    for ddl in [
        "ALTER TABLE store_master ADD COLUMN longitude DOUBLE NULL",
        "ALTER TABLE store_master ADD COLUMN latitude DOUBLE NULL",
    ]:
        try:
            db.exec(ddl)
        except Exception:
            pass


def _next_store_code(used_codes):
    numeric_codes = []
    for code in used_codes:
        normalized = _normalize_store_code(code)
        if normalized.isdigit():
            numeric_codes.append(int(normalized))
    next_value = max(numeric_codes, default=0) + 1
    while str(next_value).zfill(3) in used_codes:
        next_value += 1
    return str(next_value).zfill(3)


def _load_discovered_stores():
    discovered = {}
    existing_rows = db.fetchall("SELECT store_name, store_code, area, longitude, latitude FROM store_master ORDER BY store_name")
    existing_by_code = {}
    for row in existing_rows:
        name = str(row[0] or "").strip()
        code = _normalize_store_code(row[1])
        area = str(row[2] or "").strip()
        longitude = None if row[3] is None else float(row[3])
        latitude = None if row[4] is None else float(row[4])
        if code:
            existing_by_code[code] = {
                "store_name": name or code,
                "store_code": code,
                "area": area,
                "longitude": longitude,
                "latitude": latitude,
            }
    try:
        order_df = pd.read_sql(
            "SELECT DISTINCT 门店编码 FROM 订单明细 WHERE 门店编码 IS NOT NULL AND TRIM(门店编码) <> '' ORDER BY 门店编码",
            db.get_engine(),
        )
    except Exception:
        order_df = pd.DataFrame(columns=["门店编码"])
    if not order_df.empty:
        for row in order_df.itertuples(index=False):
            code = _normalize_store_code(getattr(row, "门店编码", ""))
            if code:
                discovered.setdefault(
                    code,
                    existing_by_code.get(
                        code,
                        {"store_name": code, "store_code": code, "area": "", "longitude": None, "latitude": None},
                    ),
                )
    return discovered


def sync_store_master_from_sources():
    init_store_master_db()
    discovered = _load_discovered_stores()
    existing_rows = db.fetchall(
        "SELECT store_name, store_code, area, longitude, latitude FROM store_master ORDER BY store_name"
    )
    existing = {
        str(row[0]): {
            "store_code": _normalize_store_code(row[1]),
            "area": str(row[2] or "").strip(),
            "longitude": None if row[3] is None else float(row[3]),
            "latitude": None if row[4] is None else float(row[4]),
        }
        for row in existing_rows
    }
    existing_name_by_code = {
        info["store_code"]: name
        for name, info in existing.items()
        if info["store_code"]
    }
    used_codes = {info["store_code"] for info in existing.values() if info["store_code"]}
    now = datetime.now().isoformat()
    for key in sorted(discovered):
        discovered_item = discovered[key]
        store_name = str(discovered_item.get("store_name") or key).strip()
        source_code = _normalize_store_code(discovered_item.get("store_code") or key)
        source_area = str(discovered_item.get("area") or "").strip()
        existing_info = existing.get(store_name)
        existing_code = existing_info["store_code"] if existing_info else ""
        if source_code and source_code in existing_name_by_code:
            existing_store_name = existing_name_by_code[source_code]
            if existing_store_name != store_name:
                if source_area and not existing[existing_store_name]["area"]:
                    db.exec(
                        "UPDATE store_master SET area = :area, updated_at = :updated_at WHERE store_name = :name",
                        {"name": existing_store_name, "area": source_area, "updated_at": now},
                    )
                continue
        if store_name not in existing:
            target_code = source_code or _next_store_code(used_codes)
            used_codes.add(target_code)
            db.exec(
                """
                INSERT INTO store_master (
                    store_name, store_code, area, longitude, latitude, is_train_enabled, is_predict_enabled, is_closed, created_at, updated_at
                ) VALUES (:name, :code, :area, :longitude, :latitude, 1, 1, 0, :created_at, :updated_at)
                """,
                {
                    "name": store_name,
                    "code": target_code,
                    "area": source_area,
                    "longitude": discovered_item.get("longitude"),
                    "latitude": discovered_item.get("latitude"),
                    "created_at": now,
                    "updated_at": now,
                },
            )
            continue
        if not existing_code and source_code:
            db.exec(
                """
                UPDATE store_master
                SET store_code = :code,
                    area = :area,
                    longitude = COALESCE(longitude, :longitude),
                    latitude = COALESCE(latitude, :latitude),
                    updated_at = :updated_at
                WHERE store_name = :name
                """,
                {
                    "name": store_name,
                    "code": source_code,
                    "area": source_area or existing_info["area"],
                    "longitude": discovered_item.get("longitude"),
                    "latitude": discovered_item.get("latitude"),
                    "updated_at": now,
                },
            )
            used_codes.add(source_code)
        elif source_area and existing_info and not existing_info["area"]:
            db.exec(
                "UPDATE store_master SET area = :area, updated_at = :updated_at WHERE store_name = :name",
                {"name": store_name, "area": source_area, "updated_at": now},
            )


def list_store_master(sync_with_sources=True):
    init_store_master_db()
    if sync_with_sources:
        sync_store_master_from_sources()
    rows = db.fetchall(
        """
        SELECT store_name, store_code, is_train_enabled, is_predict_enabled, is_closed, created_at, updated_at, area, longitude, latitude
        FROM store_master
        ORDER BY store_code, store_name
        """
    )
    return [
        {
            "store_name": str(row[0]),
            "store_code": _normalize_store_code(row[1]),
            "is_train_enabled": bool(int(row[2] or 0)),
            "is_predict_enabled": bool(int(row[3] or 0)),
            "is_closed": bool(int(row[4] or 0)),
            "created_at": str(row[5]),
            "updated_at": str(row[6]),
            "area": str(row[7] or ""),
            "longitude": None if row[8] is None else float(row[8]),
            "latitude": None if row[9] is None else float(row[9]),
        }
        for row in rows
    ]


def update_store_master(store_name, store_code, is_train_enabled, is_predict_enabled, is_closed, longitude=None, latitude=None):
    init_store_master_db()
    name = str(store_name or "").strip()
    code = _normalize_store_code(store_code)
    if not name:
        raise ValueError("门店名称不能为空")
    if not code:
        raise ValueError("门店编码不能为空")
    duplicate = db.fetchone(
        "SELECT store_name FROM store_master WHERE store_code = :code AND store_name <> :name LIMIT 1",
        {"code": code, "name": name},
    )
    if duplicate:
        raise ValueError(f"门店编码 {code} 已被 {duplicate[0]} 使用")
    existing = db.fetchone("SELECT store_name FROM store_master WHERE store_name = :name LIMIT 1", {"name": name})
    if not existing:
        raise ValueError("门店不存在，请先同步门店主数据")
    next_longitude = None if str(longitude or "").strip() == "" else float(longitude)
    next_latitude = None if str(latitude or "").strip() == "" else float(latitude)
    if next_longitude is not None and (next_longitude < -180 or next_longitude > 180):
        raise ValueError("经度必须在 -180 到 180 之间")
    if next_latitude is not None and (next_latitude < -90 or next_latitude > 90):
        raise ValueError("纬度必须在 -90 到 90 之间")
    db.exec(
        """
        UPDATE store_master
        SET store_code = :code,
            longitude = :longitude,
            latitude = :latitude,
            is_train_enabled = :is_train_enabled,
            is_predict_enabled = :is_predict_enabled,
            is_closed = :is_closed,
            updated_at = :updated_at
        WHERE store_name = :name
        """,
        {
            "name": name,
            "code": code,
            "longitude": next_longitude,
            "latitude": next_latitude,
            "is_train_enabled": 1 if is_train_enabled else 0,
            "is_predict_enabled": 1 if is_predict_enabled else 0,
            "is_closed": 1 if is_closed else 0,
            "updated_at": datetime.now().isoformat(),
        },
    )


def get_store_master_df(active_only=False, train_only=False, predict_only=False):
    rows = list_store_master()
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["store_name", "store_code", "longitude", "latitude", "is_train_enabled", "is_predict_enabled", "is_closed"])
    if active_only:
        df = df[df["is_closed"] == False].copy()
    if train_only:
        df = df[(df["is_train_enabled"] == True) & (df["is_closed"] == False)].copy()
    if predict_only:
        df = df[(df["is_predict_enabled"] == True) & (df["is_closed"] == False)].copy()
    return df.reset_index(drop=True)


def get_store_name_to_code_map(active_only=False, train_only=False, predict_only=False):
    df = get_store_master_df(active_only=active_only, train_only=train_only, predict_only=predict_only)
    if df.empty:
        return {}
    return {
        str(row.store_name).strip(): _normalize_store_code(row.store_code)
        for row in df.itertuples(index=False)
        if str(row.store_name).strip()
    }


def get_store_code_to_name_map(active_only=False, train_only=False, predict_only=False):
    mapping = get_store_name_to_code_map(active_only=active_only, train_only=train_only, predict_only=predict_only)
    return {code: name for name, code in mapping.items()}
