from datetime import datetime
from typing import Union
import pandas as pd
from evidently import Report, Dataset
from evidently.presets import DataSummaryPreset, DataDriftPreset

from .helpers import _get_definition


def _ensure_dataset(data: Union[pd.DataFrame, Dataset]) -> Dataset:
    """Приводит входные данные к Evidently Dataset."""
    if isinstance(data, Dataset):
        return data
    if isinstance(data, pd.DataFrame):
        definition = _get_definition(data)
        return Dataset.from_pandas(data, data_definition=definition)
    raise TypeError(f"'data' must be DataFrame or Dataset, got {type(data)}")


def run_quality(current_data: Union[pd.DataFrame, Dataset]) -> Report:
    """Запускает проверку качества данных (Data Summary + тесты)."""
    dataset = _ensure_dataset(current_data)
    report = Report([DataSummaryPreset()], include_tests=True)
    return report.run(current_data=dataset)


def run_drift(
    current_data: Union[pd.DataFrame, Dataset],
    reference_data: Union[pd.DataFrame, Dataset],
) -> Report:
    """Запускает проверку дрейфа данных относительно эталона."""
    current = _ensure_dataset(current_data)
    reference = _ensure_dataset(reference_data)

    report = Report([DataDriftPreset()], include_tests=True)
    return report.run(current_data=current, reference_data=reference)