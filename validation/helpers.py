from pathlib import Path

import pandas as pd
from evidently import DataDefinition, Dataset

WS_PATH = Path(__file__).resolve().parent / "Workspaces"
GOLDEN_DATASET = (
    Path(__file__).resolve().parent.parent / "data" / "golden_dataset.parquet"
)


def _get_definition(data: pd.DataFrame) -> DataDefinition:
    """Автоматически определяет типы колонок для Evidently."""
    column_map = {"Numerical": [], "Categorical": [], "Date": []}
    for column in data.columns:
        dtype = data[column].dtype
        if pd.api.types.is_datetime64_any_dtype(dtype):
            column_map["Date"].append(column)
        elif pd.api.types.is_numeric_dtype(dtype):
            column_map["Numerical"].append(column)
        else:
            column_map["Categorical"].append(column)
    return DataDefinition(
        numerical_columns=column_map["Numerical"],
        categorical_columns=column_map["Categorical"],
        datetime_columns=column_map["Date"],
    )


def load_data(fpath: str | Path) -> Dataset:
    """Загружает parquet-файл и оборачивает его в Evidently Dataset."""
    fpath = Path(fpath)
    if not fpath.exists():
        raise FileNotFoundError(f"File '{fpath}' not found!")
    data = pd.read_parquet(fpath)
    definition = _get_definition(data)
    return Dataset.from_pandas(data, data_definition=definition)
