import argparse
import sys
from pathlib import Path

from .helpers import GOLDEN_DATASET, load_data
from .reports import run_drift, run_quality
from .tests import check_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Валидация данных для CI/CD")
    parser.add_argument(
        "--current_data", required=True, help="Путь к проверяемым данным (parquet)"
    )
    parser.add_argument(
        "--reference_data",
        default=str(GOLDEN_DATASET),
        help="Путь к эталонным данным (по умолчанию golden_dataset.parquet)",
    )
    args = parser.parse_args()

    current_path = Path(args.current_data).resolve()
    reference_path = Path(args.reference_data).resolve()

    if not current_path.exists():
        print(f"❌ Ошибка: файл {current_path} не найден", file=sys.stderr)
        return 1
    if not reference_path.exists():
        print(f"❌ Ошибка: файл {reference_path} не найден", file=sys.stderr)
        return 1

    current = load_data(current_path)
    reference = load_data(reference_path)

    quality_report = run_quality(current)
    drift_report = run_drift(current, reference)

    quality_ok = check_report(quality_report)
    drift_ok = check_report(drift_report)

    print(f"Quality check: {'✅ PASSED' if quality_ok else '❌ FAILED'}")
    print(f"Drift check:   {'✅ PASSED' if drift_ok else '❌ FAILED'}")

    if quality_ok and drift_ok:
        print("✅ Все проверки пройдены.")
        return 0
    else:
        print("❌ Обнаружены проблемы с данными. Пайплайн остановлен.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
