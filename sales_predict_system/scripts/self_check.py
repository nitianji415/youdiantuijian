from pathlib import Path
import ast
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REQUIRED_FILES = [
    "app.py",
    "config.py",
    "pipeline.py",
    "db.py",
    "README_ARCHITECTURE.md",
    "web/app_factory.py",
    "web/routes/auth_routes.py",
    "web/routes/admin_routes.py",
    "web/routes/prediction_routes.py",
    "services/training_service.py",
    "services/prediction_service.py",
    "services/store_service.py",
    "ml/config.py",
    "ml/common.py",
    "ml/store.py",
    "ml/category.py",
    "ml/sku.py",
    "ml/sku_legacy.py",
    "ml/legacy_pipeline_impl.py",
]

PIPELINE_EXPECTED_EXPORTS = {
    "HOLIDAY_CHOICES",
    "build_sku_trend_map_v2",
    "build_tomorrow_features",
    "fetch_order_amount_range",
    "get_feature_importance",
    "get_store_list_from_db",
    "get_store_map",
    "get_store_sales_presets",
    "load_category_model_and_cache",
    "load_model_and_cache",
    "load_sku_model_v2",
    "load_sku_model_v3",
    "make_category_forecast_payload",
    "make_prediction_payload",
    "predict_sku_multi_day_v2",
    "predict_sku_multi_day_v3",
    "predict_sku_next_day_v2",
    "run_daily_backfill_jobs",
    "seconds_until_next_run",
    "train_and_cache",
    "train_category_and_cache",
    "train_sku_and_cache_v2",
    "train_sku_and_cache_v3",
    "write_gmv_prediction_debug_log",
}


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig")


def validate_required_files() -> list[str]:
    errors = []
    for relative_path in REQUIRED_FILES:
        full_path = PROJECT_ROOT / relative_path
        if not full_path.exists():
            errors.append(f"missing file: {relative_path}")
    return errors


def validate_python_syntax() -> list[str]:
    errors = []
    for path in PROJECT_ROOT.rglob("*.py"):
        relative_path = path.relative_to(PROJECT_ROOT)
        try:
            compile(read_text(path), str(relative_path), "exec")
        except SyntaxError as exc:
            errors.append(f"syntax error in {relative_path}: {exc}")
    return errors


def validate_pipeline_exports() -> list[str]:
    pipeline_path = PROJECT_ROOT / "pipeline.py"
    module = ast.parse(read_text(pipeline_path), filename="pipeline.py")
    actual_exports = None
    for node in module.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    actual_exports = ast.literal_eval(node.value)
                    break
    if actual_exports is None:
        return ["pipeline.py is missing __all__"]
    export_set = set(actual_exports)
    missing = sorted(PIPELINE_EXPECTED_EXPORTS - export_set)
    extra = sorted(export_set - PIPELINE_EXPECTED_EXPORTS)
    errors = []
    if missing:
        errors.append(f"pipeline.py missing exports: {', '.join(missing)}")
    if extra:
        errors.append(f"pipeline.py unexpected exports: {', '.join(extra)}")
    return errors


def main() -> int:
    checks = [
        ("required files", validate_required_files),
        ("python syntax", validate_python_syntax),
        ("pipeline exports", validate_pipeline_exports),
    ]
    failures = []
    for name, func in checks:
        errors = func()
        if errors:
            failures.extend(errors)
            print(f"[FAIL] {name}")
            for item in errors:
                print(f"  - {item}")
        else:
            print(f"[OK] {name}")
    if failures:
        return 1
    print("[OK] self check complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
