import base64
import io
from argparse import ArgumentParser
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests

# Объявление аргументов
parser = ArgumentParser(description=f"Аргументы для {Path(__file__).name}")
parser.add_argument(
    "--urlb64",
    type=str,
    required=True,
    help="Обязательный параметр, который содержит в себе эндпоинт, возвращающий данные",
)

# Фиксированные пути для DVC
BASE_DIR = Path(__file__).resolve().parent.parent / "data"

if not BASE_DIR.exists():
    BASE_DIR.mkdir()

RAW_PATH = BASE_DIR / "raw.parquet"
PREPARED_PATH = BASE_DIR / "prepared.parquet"


def _get_raw_data_from_url(url: str) -> None:
    if not isinstance(url, str):
        url = str(url)

    # 1. Очищаем URL от возможных невидимых символов (\r, \n, пробелов)
    url = url.strip()

    print(f"DEBUG_CI: URL = {url}")

    # 2. Заголовки, чтобы S3 не блокировал запрос (маскируемся под curl)
    headers = {
        "User-Agent": "curl/7.68.0",
        "Accept": "*/*",
        "Accept-Encoding": "identity",
    }

    # 3. Скачиваем файл
    response = requests.get(url, headers=headers, timeout=30.0)
    response.raise_for_status()

    # 4. Определяем формат файла
    # urlparse отрезает всё, что идет после '?' (токены авторизации)
    parsed_url = urlparse(url)
    path_lower = parsed_url.path.lower()
    content_type = response.headers.get("content-type", "").lower()

    # 5. Читаем данные в зависимости от формата
    if path_lower.endswith(".csv") or "csv" in content_type:
        df = pd.read_csv(io.BytesIO(response.content))
    elif path_lower.endswith(".json") or "json" in content_type:
        df = pd.DataFrame(response.json())
    elif path_lower.endswith(".parquet") or "parquet" in content_type:
        df = pd.read_parquet(io.BytesIO(response.content))
    else:
        # Если расширение неизвестно, пробуем по очереди
        try:
            df = pd.read_csv(io.BytesIO(response.content))
        except Exception:  # noqa: BLE001
            df = pd.read_parquet(io.BytesIO(response.content))

    # 6. Сохраняем в фиксированный RAW_PATH
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(RAW_PATH, index=False)

    print(f"Raw data saved to {RAW_PATH}")


def _prepare_and_unload_data(target_col: str = "target", feature_col: str = "column1"):
    df = pd.read_parquet(RAW_PATH)

    if df.empty or len(df.columns) == 0:
        raise ValueError("DataFrame is empty or has no columns")

    # 1. Переименовываем последнюю колонку в 'target'
    last_col_name = df.columns[-1]
    if last_col_name != target_col:
        df = df.rename(columns={last_col_name: target_col})

    # 2. Переименовываем первую колонку в 'column1' (как в golden_dataset)
    first_col_name = df.columns[0]
    if first_col_name != feature_col:
        df = df.rename(columns={first_col_name: feature_col})

    df.to_parquet(PREPARED_PATH, index=False)

    print(f"Prepared data saved to {PREPARED_PATH}")


if __name__ == "__main__":
    urlb64 = parser.parse_args().urlb64
    url = base64.b64decode(urlb64).decode("utf-8")

    if url is None:
        raise ValueError("The 'URL' must be passed!")

    _get_raw_data_from_url(url)

    _prepare_and_unload_data()

    print(f"Data from '{url}' were prepared and saved!")
