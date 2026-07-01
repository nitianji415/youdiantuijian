from __future__ import annotations

from datetime import datetime
from threading import Lock
from time import sleep

import pandas as pd
import requests

import db
from services.store_service import list_store_master

INITIAL_START_DATE = "2024-01-01"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
DAILY_FIELDS = ["temperature_2m_max", "temperature_2m_min", "precipitation_sum"]
FORECAST_DAYS = 7
REQUEST_DELAY_SECONDS = 1.8
RATE_LIMIT_WAIT_SECONDS = 65
MAX_RETRIES_PER_STORE = 4
STORE_WEATHER_TABLE = "store_weather_daily"

_WEATHER_SYNC_LOCK = Lock()


def init_store_weather_db():
    db.exec(
        f"""
        CREATE TABLE IF NOT EXISTS {STORE_WEATHER_TABLE} (
            store_code VARCHAR(32) NOT NULL,
            store_name VARCHAR(200) NOT NULL,
            longitude DOUBLE NOT NULL,
            latitude DOUBLE NOT NULL,
            weather_date DATE NOT NULL,
            max_temperature DOUBLE DEFAULT NULL,
            min_temperature DOUBLE DEFAULT NULL,
            precipitation DOUBLE DEFAULT NULL,
            temp_diff DOUBLE DEFAULT NULL,
            source_type VARCHAR(32) NOT NULL DEFAULT 'archive',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (store_code, weather_date),
            KEY idx_store_weather_date (weather_date)
        )
        """
    )


def _iter_weather_enabled_stores():
    for store in list_store_master(sync_with_sources=False):
        code = str(store.get("store_code") or "").strip()
        name = str(store.get("store_name") or "").strip()
        longitude = store.get("longitude")
        latitude = store.get("latitude")
        if not code or not name or longitude is None or latitude is None:
            continue
        yield {
            "store_code": code,
            "store_name": name,
            "longitude": float(longitude),
            "latitude": float(latitude),
        }


def _latest_weather_date_on_or_before(store_code, cutoff_date):
    row = db.fetchone(
        f"""
        SELECT MAX(weather_date)
        FROM {STORE_WEATHER_TABLE}
        WHERE store_code = :store_code
          AND weather_date <= :cutoff_date
        """,
        {"store_code": store_code, "cutoff_date": cutoff_date},
    )
    if not row or row[0] is None:
        return None
    return str(row[0])


def _upsert_store_weather(weather_df):
    if weather_df.empty:
        return 0
    now = datetime.now().isoformat()
    rows = []
    for record in weather_df.to_dict("records"):
        rows.append(
            {
                "store_code": str(record["store_code"] or "").strip(),
                "store_name": str(record["store_name"] or "").strip(),
                "longitude": float(record["longitude"]),
                "latitude": float(record["latitude"]),
                "weather_date": pd.Timestamp(record["weather_date"]).strftime("%Y-%m-%d"),
                "max_temperature": None if pd.isna(record["max_temperature"]) else float(record["max_temperature"]),
                "min_temperature": None if pd.isna(record["min_temperature"]) else float(record["min_temperature"]),
                "precipitation": None if pd.isna(record["precipitation"]) else float(record["precipitation"]),
                "temp_diff": None if pd.isna(record["temp_diff"]) else float(record["temp_diff"]),
                "source_type": str(record["source_type"] or "archive").strip() or "archive",
                "created_at": now,
                "updated_at": now,
            }
        )
    db.execmany(
        f"""
        INSERT INTO {STORE_WEATHER_TABLE} (
            store_code, store_name, longitude, latitude, weather_date,
            max_temperature, min_temperature, precipitation, temp_diff, source_type, created_at, updated_at
        ) VALUES (
            :store_code, :store_name, :longitude, :latitude, :weather_date,
            :max_temperature, :min_temperature, :precipitation, :temp_diff, :source_type, :created_at, :updated_at
        )
        ON DUPLICATE KEY UPDATE
            store_name = VALUES(store_name),
            longitude = VALUES(longitude),
            latitude = VALUES(latitude),
            max_temperature = VALUES(max_temperature),
            min_temperature = VALUES(min_temperature),
            precipitation = VALUES(precipitation),
            temp_diff = VALUES(temp_diff),
            source_type = VALUES(source_type),
            updated_at = VALUES(updated_at)
        """,
        rows,
    )
    return len(rows)


def _fetch_weather_rows(store, start_date, end_date, api_url, source_type):
    response = requests.get(
        api_url,
        params={
            "latitude": float(store["latitude"]),
            "longitude": float(store["longitude"]),
            "daily": ",".join(DAILY_FIELDS),
            "timezone": "Asia/Shanghai",
            "start_date": start_date,
            "end_date": end_date,
        },
        timeout=45,
    )
    response.raise_for_status()
    payload = response.json()
    daily = payload.get("daily") or {}
    dates = daily.get("time") or []
    max_values = daily.get("temperature_2m_max") or []
    min_values = daily.get("temperature_2m_min") or []
    precip_values = daily.get("precipitation_sum") or []
    length = min(len(dates), len(max_values), len(min_values), len(precip_values))
    if length <= 0:
        return pd.DataFrame(columns=["store_code", "store_name", "longitude", "latitude", "weather_date", "max_temperature", "min_temperature", "precipitation", "temp_diff", "source_type"])
    rows = []
    for idx in range(length):
        max_temp = pd.to_numeric(pd.Series([max_values[idx]]), errors="coerce").iloc[0]
        min_temp = pd.to_numeric(pd.Series([min_values[idx]]), errors="coerce").iloc[0]
        precip = pd.to_numeric(pd.Series([precip_values[idx]]), errors="coerce").iloc[0]
        rows.append(
            {
                "store_code": store["store_code"],
                "store_name": store["store_name"],
                "longitude": float(store["longitude"]),
                "latitude": float(store["latitude"]),
                "weather_date": pd.Timestamp(dates[idx]).normalize(),
                "max_temperature": max_temp,
                "min_temperature": min_temp,
                "precipitation": precip,
                "temp_diff": (max_temp - min_temp) if pd.notna(max_temp) and pd.notna(min_temp) else None,
                "source_type": source_type,
            }
        )
    return pd.DataFrame(rows)


def _fetch_store_weather_with_retry(store, start_date, end_date, api_url, source_type):
    last_error = None
    for attempt in range(1, MAX_RETRIES_PER_STORE + 1):
        try:
            return _fetch_weather_rows(store, start_date, end_date, api_url, source_type)
        except Exception as exc:
            last_error = exc
            message = str(exc)
            is_rate_limited = "429" in message or "Minutely API request limit exceeded" in message
            if is_rate_limited and attempt < MAX_RETRIES_PER_STORE:
                sleep(RATE_LIMIT_WAIT_SECONDS)
                continue
            if attempt < MAX_RETRIES_PER_STORE:
                sleep(min(REQUEST_DELAY_SECONDS * attempt, 6))
    if last_error is not None:
        raise last_error
    return pd.DataFrame()


def sync_store_weather():
    with _WEATHER_SYNC_LOCK:
        init_store_weather_db()
        today = pd.Timestamp.now(tz="Asia/Shanghai").tz_localize(None).normalize()
        forecast_end = today + pd.Timedelta(days=FORECAST_DAYS)
        stores = list(_iter_weather_enabled_stores())
        total_rows = 0
        skipped = 0
        failures = []
        for index, store in enumerate(stores, start=1):
            try:
                history_start = _latest_weather_date_on_or_before(store["store_code"], today.strftime("%Y-%m-%d"))
                history_start = INITIAL_START_DATE if history_start is None else (pd.Timestamp(history_start) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
                weather_parts = []
                if pd.Timestamp(history_start) <= today:
                    weather_parts.append(
                        _fetch_store_weather_with_retry(
                            store,
                            history_start,
                            today.strftime("%Y-%m-%d"),
                            ARCHIVE_URL,
                            "archive",
                        )
                    )
                forecast_start = (today + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
                if pd.Timestamp(forecast_start) <= forecast_end:
                    weather_parts.append(
                        _fetch_store_weather_with_retry(
                            store,
                            forecast_start,
                            forecast_end.strftime("%Y-%m-%d"),
                            FORECAST_URL,
                            "forecast",
                        )
                    )
                merged = pd.concat([part for part in weather_parts if part is not None and not part.empty], ignore_index=True) if weather_parts else pd.DataFrame()
                if merged.empty:
                    skipped += 1
                else:
                    total_rows += _upsert_store_weather(merged)
                sleep(REQUEST_DELAY_SECONDS)
            except Exception as exc:
                failures.append({"store_code": store["store_code"], "store_name": store["store_name"], "error": str(exc)})
        return {
            "stores": len(stores),
            "written_rows": total_rows,
            "skipped": skipped,
            "failed": failures,
            "target_end_date": forecast_end.strftime("%Y-%m-%d"),
        }


def get_store_weather_summary():
    init_store_weather_db()
    row = db.fetchone(
        f"""
        SELECT COUNT(*), MIN(weather_date), MAX(weather_date), COUNT(DISTINCT store_code)
        FROM {STORE_WEATHER_TABLE}
        """
    )
    return {
        "row_count": int((row or [0])[0] or 0),
        "min_date": None if not row or row[1] is None else str(row[1]),
        "max_date": None if not row or row[2] is None else str(row[2]),
        "store_count": int((row or [0, None, None, 0])[3] or 0),
    }
