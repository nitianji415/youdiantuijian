from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from services.weather_sync_service import get_store_weather_summary, sync_store_weather


def main():
    result = sync_store_weather()
    summary = get_store_weather_summary()
    print(
        f"门店天气同步完成: 门店 {int(result.get('stores') or 0)} 家, "
        f"写入 {int(result.get('written_rows') or 0)} 行, "
        f"失败 {len(result.get('failed') or [])} 家"
    )
    print(
        f"天气表汇总: 共 {int(summary.get('row_count') or 0)} 行, "
        f"日期范围 {summary.get('min_date') or '-'} ~ {summary.get('max_date') or '-'}"
    )
    for item in result.get("failed") or []:
        print(f"失败: {item.get('store_code')} {item.get('store_name')} -> {item.get('error')}")


if __name__ == "__main__":
    main()
