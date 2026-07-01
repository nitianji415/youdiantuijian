import json
import os
from threading import Lock, Thread
from time import sleep

import pipeline
from config import BACKFILL_TARGET_HOUR, BACKFILL_TARGET_MINUTE, SKU_LEVEL_TARGET_HOUR, SKU_LEVEL_TARGET_MINUTE, TRAIN_PROGRESS_PATH, TRAIN_SCHEDULE_ENABLED, TRAIN_TARGET_HOUR, TRAIN_TARGET_MINUTE, WEATHER_SYNC_TARGET_HOUR, WEATHER_SYNC_TARGET_MINUTE

from .asset_service import load_sku_assets, set_category_assets, set_sku_assets, set_store_assets
from .sku_level_service import recalculate_sku_levels
from .weather_sync_service import sync_store_weather

_TRAIN_LOCK = Lock()
_BACKFILL_SCHEDULER_STARTED = False
_SKU_LEVEL_SCHEDULER_STARTED = False
_WEATHER_SYNC_SCHEDULER_STARTED = False
_TRAINING_SCHEDULER_STARTED = False
_SKU_LEVEL_LOCK = Lock()
_PROGRESS_LOCK = Lock()


def read_progress():
    if TRAIN_PROGRESS_PATH.exists():
        try:
            return json.loads(TRAIN_PROGRESS_PATH.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, ValueError):
            # 文件损坏(历史上非原子写并发交叠会残留旧尾巴)时自愈为 idle，不再让 /train_status 500
            return {"status": "idle"}
    return {"status": "idle"}


def _write_progress_atomic(data):
    TRAIN_PROGRESS_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2)
    # 原子写：先写临时文件再 os.replace，保证读到的永远是一份完整 JSON，杜绝并发拼接/半截
    tmp = TRAIN_PROGRESS_PATH.with_name(TRAIN_PROGRESS_PATH.name + ".tmp")
    tmp.write_text(payload, encoding="utf-8")
    os.replace(tmp, TRAIN_PROGRESS_PATH)


def write_progress(data):
    with _PROGRESS_LOCK:
        _write_progress_atomic(data)


def append_log(message):
    # 整个 读-改-写 在锁内完成，避免并发 append 互相覆盖丢日志
    with _PROGRESS_LOCK:
        prog = read_progress()
        logs = prog.get("logs", [])
        logs.append({"ts": __import__("datetime").date.today().isoformat(), "message": message})
        prog["logs"] = logs[-200:]
        _write_progress_atomic(prog)


def extract_curve(evals):
    if not evals:
        return None
    train_key = "learn"
    valid_key = "validation"
    if train_key not in evals or valid_key not in evals:
        return None
    metric_name = list(evals[train_key].keys())[0]
    return {"metric": metric_name, "train": evals[train_key][metric_name], "valid": evals[valid_key][metric_name]}


def _format_metric_log(model_name, metrics):
    return (
        f"{model_name}训练完成：平均绝对误差 {metrics.get('mae', 0):.2f}，"
        f"均方根误差 {metrics.get('rmse', 0):.2f}，"
        f"决定系数 {metrics.get('r2', 0):.4f}，"
        f"MAPE {metrics.get('mape', 0) * 100:.2f}%，"
        f"WMAPE {metrics.get('wmape', 0) * 100:.2f}%"
    )


def start_backfill_scheduler():
    global _BACKFILL_SCHEDULER_STARTED
    if _BACKFILL_SCHEDULER_STARTED:
        return
    _BACKFILL_SCHEDULER_STARTED = True

    def _loop():
        while True:
            wait_seconds = pipeline.seconds_until_next_run(
                target_hour=BACKFILL_TARGET_HOUR,
                target_minute=BACKFILL_TARGET_MINUTE,
            )
            sleep(wait_seconds)
            try:
                pipeline.run_daily_backfill_jobs()
            except Exception as exc:
                append_log(f"每日同步检查失败：{exc}")
            else:
                append_log("每日同步检查完成（SQLite 模式无远程补数）。")

    Thread(target=_loop, daemon=True).start()


def run_backfill_once():
    pipeline.run_daily_backfill_jobs()
    append_log("手动同步检查完成（SQLite 模式无远程补数）。")


def start_sku_level_scheduler():
    global _SKU_LEVEL_SCHEDULER_STARTED
    if _SKU_LEVEL_SCHEDULER_STARTED:
        return
    _SKU_LEVEL_SCHEDULER_STARTED = True

    def _loop():
        while True:
            wait_seconds = pipeline.seconds_until_next_run(
                target_hour=SKU_LEVEL_TARGET_HOUR,
                target_minute=SKU_LEVEL_TARGET_MINUTE,
            )
            sleep(wait_seconds)
            try:
                result = recalculate_sku_levels()
            except Exception as exc:
                append_log(f"每日 SKU 等级重算失败：{exc}")
            else:
                append_log(f"每日 SKU 等级重算完成，共更新 {int(result.get('count') or 0)} 条。")

    Thread(target=_loop, daemon=True).start()


def start_weather_sync_scheduler():
    global _WEATHER_SYNC_SCHEDULER_STARTED
    if _WEATHER_SYNC_SCHEDULER_STARTED:
        return
    _WEATHER_SYNC_SCHEDULER_STARTED = True

    def _loop():
        while True:
            wait_seconds = pipeline.seconds_until_next_run(
                target_hour=WEATHER_SYNC_TARGET_HOUR,
                target_minute=WEATHER_SYNC_TARGET_MINUTE,
            )
            sleep(wait_seconds)
            try:
                result = sync_store_weather()
            except Exception as exc:
                append_log(f"每日门店天气同步失败：{exc}")
            else:
                append_log(
                    f"每日门店天气同步完成，共写入 {int(result.get('written_rows') or 0)} 行，"
                    f"覆盖 {int(result.get('stores') or 0)} 家门店。"
                )

    Thread(target=_loop, daemon=True).start()


def start_sku_level_recompute_job():
    if _SKU_LEVEL_LOCK.locked():
        return False

    def _job():
        with _SKU_LEVEL_LOCK:
            try:
                append_log("开始重算 SKU 等级（按品类内占比 + 衰减系数）...")
                result = recalculate_sku_levels()
            except Exception as exc:
                append_log(f"SKU 等级重算失败：{exc}")
            else:
                append_log(f"SKU 等级重算完成，共更新 {int(result.get('count') or 0)} 条。")

    Thread(target=_job, daemon=True).start()
    return True


def start_training_scheduler():
    """每晚自动重训：门店→品类→SKU→重算 SKU 等级（复用 start_training_job 全流程）。
    训练引擎跟随当前线上预测引擎设置，保证重训的是实际在用的那套模型。"""
    global _TRAINING_SCHEDULER_STARTED
    if _TRAINING_SCHEDULER_STARTED or not TRAIN_SCHEDULE_ENABLED:
        return
    _TRAINING_SCHEDULER_STARTED = True

    def _loop():
        while True:
            wait_seconds = pipeline.seconds_until_next_run(
                target_hour=TRAIN_TARGET_HOUR,
                target_minute=TRAIN_TARGET_MINUTE,
            )
            sleep(wait_seconds)
            try:
                from .settings_service import get_category_prediction_engine, get_store_prediction_engine
                if read_progress().get("status") == "running":
                    append_log("每晚自动重训跳过：已有训练任务在运行。")
                else:
                    start_training_job(
                        target="all",
                        split_config={
                            "store_engine": get_store_prediction_engine(),
                            "category_engine": get_category_prediction_engine(),
                        },
                    )
                    append_log(f"每晚自动重训已触发（{TRAIN_TARGET_HOUR:02d}:{TRAIN_TARGET_MINUTE:02d}），训练完成后会自动重算 SKU 等级。")
            except Exception as exc:
                append_log(f"每晚自动重训触发失败：{exc}")

    Thread(target=_loop, daemon=True).start()


def start_training_job(target="all", split_config=None):
    with _TRAIN_LOCK:
        progress = read_progress()
        if progress.get("status") == "running":
            return
        split_config = {
            "store_train_ratio": float((split_config or {}).get("store_train_ratio", 85)),
            "category_train_ratio": float((split_config or {}).get("category_train_ratio", 85)),
            "sku_train_ratio": float((split_config or {}).get("sku_train_ratio", 85)),
            "store_engine": str((split_config or {}).get("store_engine", "catboost") or "catboost").strip().lower(),
            "category_engine": str((split_config or {}).get("category_engine", "prophet") or "prophet").strip().lower(),
            "start_date": (split_config or {}).get("start_date") or None,
            "cutoff_date": (split_config or {}).get("cutoff_date") or None,
            "store_model_config": (split_config or {}).get("store_model_config") or None,
            "category_model_config": (split_config or {}).get("category_model_config") or None,
            "sku_model_config": (split_config or {}).get("sku_model_config") or None,
        }
        write_progress(
            {
                "status": "running",
                "phase": "store_model",
                "store_model": {"status": "pending"},
                "category_model": {"status": "pending"},
                "sku_model": {"status": "pending"},
                "split_config": split_config,
                "logs": [],
            }
        )

        def _job():
            try:
                prog = read_progress()
                prog["store_model"]["status"] = "running"
                prog["phase"] = "store_model"
                write_progress(prog)
                start_date = split_config.get("start_date")
                cutoff_date = split_config.get("cutoff_date")
                date_desc_parts = []
                if start_date:
                    date_desc_parts.append(f"开始日期 {start_date}")
                if cutoff_date:
                    date_desc_parts.append(f"截止日期 {cutoff_date}")
                date_desc = f"，{'，'.join(date_desc_parts)}" if date_desc_parts else ""
                append_log(
                    f"正在拉取门店模型训练数据（{split_config['store_engine'].upper()}，数据库/天气/节假日），"
                    f"训练集占比 {split_config['store_train_ratio']:.0f}%{date_desc} ..."
                )

                model, meta, _, evals = pipeline.train_and_cache(
                    future_days=14,
                    train_ratio=split_config["store_train_ratio"] / 100.0,
                    start_date=start_date,
                    cutoff_date=cutoff_date,
                    model_config=split_config.get("store_model_config"),
                    engine=split_config["store_engine"],
                )
                prog = read_progress()
                prog["store_model"] = {"status": "done", "curve": extract_curve(evals)}
                write_progress(prog)
                if meta and meta.get("metrics"):
                    m = meta["metrics"]
                    append_log(_format_metric_log("门店模型", m))
                set_store_assets(model, meta, None, engine=split_config["store_engine"])

                prog = read_progress()
                prog["category_model"]["status"] = "running"
                prog["phase"] = "category_model"
                write_progress(prog)
                append_log(
                    f"正在训练分品类 T+1 GMV 模型（{split_config['category_engine'].upper()}），"
                    f"训练集占比 {split_config['category_train_ratio']:.0f}%{date_desc} ..."
                )

                category_model, category_meta, _, category_evals = pipeline.train_category_and_cache(
                    future_days=14,
                    train_ratio=split_config["category_train_ratio"] / 100.0,
                    start_date=start_date,
                    cutoff_date=cutoff_date,
                    model_config=split_config.get("category_model_config"),
                    engine=split_config["category_engine"],
                )
                prog = read_progress()
                prog["category_model"] = {"status": "done", "curve": extract_curve(category_evals)}
                write_progress(prog)
                if category_meta and category_meta.get("metrics"):
                    m = category_meta["metrics"]
                    append_log(_format_metric_log("品类模型", m))
                set_category_assets(category_model, category_meta, None, engine=split_config["category_engine"])

                prog = read_progress()
                prog["sku_model"]["status"] = "running"
                prog["phase"] = "sku_model"
                write_progress(prog)
                append_log(f"正在训练 SKU DirRec 五阶段模型（T+1/T+2/T+3/T+4/T+5），训练集占比 {split_config['sku_train_ratio']:.0f}%{date_desc} ...")

                sku_models, sku_metas, _, sku_evals_map = pipeline.train_sku_and_cache_v3(
                    future_days=5,
                    train_ratio=split_config["sku_train_ratio"] / 100.0,
                    start_date=start_date,
                    cutoff_date=cutoff_date,
                    model_config=split_config.get("sku_model_config"),
                )
                prog = read_progress()
                prog["sku_model"] = {"status": "done", "curve": extract_curve(sku_evals_map.get("t1"))}
                write_progress(prog)
                for hz_label, hz_key in [
                    ("SKU T+1 模型", "t1"),
                    ("SKU T+2 模型", "t2"),
                    ("SKU T+3 模型", "t3"),
                    ("SKU T+4 模型", "t4"),
                    ("SKU T+5 模型", "t5"),
                ]:
                    if sku_metas and sku_metas.get(hz_key) and sku_metas[hz_key].get("metrics"):
                        append_log(_format_metric_log(hz_label, sku_metas[hz_key]["metrics"]))

                _, _, sku_cache = pipeline.load_sku_model_v3()  # force fresh load from disk
                set_sku_assets(sku_models, sku_metas, sku_cache)
                try:
                    level_result = recalculate_sku_levels()
                except Exception as exc:
                    append_log(f"训练完成后重算 SKU 等级失败：{exc}")
                else:
                    append_log(f"训练完成后已重算 SKU 等级，共更新 {int(level_result.get('count') or 0)} 条。")

                prog = read_progress()
                prog["status"] = "done"
                prog["phase"] = "done"
                write_progress(prog)
            except Exception as exc:
                prog = read_progress()
                prog["status"] = "error"
                prog["error"] = str(exc)
                write_progress(prog)
                append_log(f"训练失败：{exc}")

        Thread(target=_job, daemon=True).start()
