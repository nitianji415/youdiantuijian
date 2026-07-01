import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"
MODELS_DIR = BASE_DIR / "models"
TRAIN_PROGRESS_PATH = MODELS_DIR / "train_progress.json"
RUNTIME_SETTINGS_PATH = BASE_DIR / "runtime_settings.json"

BACKFILL_TARGET_HOUR = int(os.getenv("BACKFILL_TARGET_HOUR", "7"))
BACKFILL_TARGET_MINUTE = int(os.getenv("BACKFILL_TARGET_MINUTE", "0"))
SKU_LEVEL_TARGET_HOUR = int(os.getenv("SKU_LEVEL_TARGET_HOUR", "5"))
SKU_LEVEL_TARGET_MINUTE = int(os.getenv("SKU_LEVEL_TARGET_MINUTE", "0"))
WEATHER_SYNC_TARGET_HOUR = int(os.getenv("WEATHER_SYNC_TARGET_HOUR", "23"))
WEATHER_SYNC_TARGET_MINUTE = int(os.getenv("WEATHER_SYNC_TARGET_MINUTE", "10"))

# 每晚自动重训（门店/品类/SKU + 重算 SKU 等级）。默认凌晨 3:00，低峰期。
# 关闭：环境变量 TRAIN_SCHEDULE_ENABLED=0
TRAIN_TARGET_HOUR = int(os.getenv("TRAIN_TARGET_HOUR", "3"))
TRAIN_TARGET_MINUTE = int(os.getenv("TRAIN_TARGET_MINUTE", "0"))
TRAIN_SCHEDULE_ENABLED = str(os.getenv("TRAIN_SCHEDULE_ENABLED", "1")).strip().lower() not in ("0", "false", "no", "")
