import pandas as pd
from evidently import Dataset, Report
from evidently.metrics import (
    ColumnCount,
    DatasetCorrelations,
    DatasetMissingValueCount,
    DuplicatedRowCount,
    MinValue,
)
from evidently.presets import DataDriftPreset
from evidently.tests import eq, gte, lt

from .helpers import _get_definition


def _ensure_dataset(data: pd.DataFrame | Dataset) -> Dataset:
    """Приводит входные данные к формату Evidently Dataset."""
    if isinstance(data, Dataset):
        return data
    if isinstance(data, pd.DataFrame):
        definition = _get_definition(data)
        return Dataset.from_pandas(data, data_definition=definition)
    raise TypeError(f"'data' must be DataFrame or Dataset, got {type(data)}")


def run_quality(current_data: pd.DataFrame | Dataset) -> Report:
    """Проверка качества данных (пропуски, дубликаты, схема)."""
    dataset = _ensure_dataset(current_data)

    # Создаем Report с метриками и сразу навешиваем на них тесты с порогами
    report = Report(
        [
            ColumnCount(tests=[eq(2)]),
            DatasetMissingValueCount(
                share_tests=[lt(0.01)]
            ),  # Менее 1% пропусков в датасете
            DuplicatedRowCount(
                share_tests=[lt(0.01)]
            ),  # Менее 1% полных дубликатов строк
            DatasetCorrelations(),  # Константные признаки дадут NaN в корреляции
            MinValue(column="target", tests=[gte(0)]),  # Проверка, что таргет >= 0
        ],
        include_tests=True,
    )

    return report.run(current_data=dataset)


def run_drift(
    current_data: pd.DataFrame | Dataset,
    reference_data: pd.DataFrame | Dataset,
) -> Report:
    """Проверка дрейфа данных с настроенными порогами."""
    current = _ensure_dataset(current_data)
    reference = _ensure_dataset(reference_data)

    # Настраиваем DataDriftPreset:
    # drift_share=1.0 -> падаем только если дрейфанули ВООБЩЕ ВСЕ колонки (и текст, и таргет).
    # Это защищает от ложных срабатываний, когда меняются сами пароли (текст).
    # cat_threshold=0.3 -> делаем порог более терпимым для строковых значений.
    report = Report(
        [
            DataDriftPreset(
                columns=["target"],
                drift_share=1.0,
                cat_method="hellinger",
                cat_threshold=0.3,
            )
        ],
        include_tests=True,
    )

    return report.run(current_data=current, reference_data=reference)
