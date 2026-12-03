import base64
import io
from argparse import ArgumentParser
from pathlib import Path

import requests
import pandas as pd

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

    print(f"DEBUG_CI: URL length = {len(url)}")
    print(f"DEBUG_CI: URL = {url}")
    
    headers = {
        "User-Agent": "curl/7.68.0",
        "Accept": "*/*",
        "Accept-Encoding": "identity", 
    }
    
    url = url.strip()

    response = requests.head(url, headers=headers, timeout=30.0)
    response.raise_for_status()

    content_type = response.headers.get("content-type", "").lower()
    url_lower = url.lower()

    # ВАЖНО: умное определение формата (поддержка CSV, JSON, Parquet)
    if url_lower.endswith(".csv") or "csv" in content_type:
        df = pd.read_csv(io.BytesIO(response.content))
    elif "json" in content_type or url_lower.endswith(".json"):
        df = pd.DataFrame(response.json())
    else:
        # По умолчанию пробуем parquet
        df = pd.read_parquet(io.BytesIO(response.content))

    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)

    df.to_parquet(RAW_PATH, index=False)

    print(f"Raw data saved to {RAW_PATH}")


def _prepare_and_unload_data(target_col: str = "target"):
    df = pd.read_parquet(RAW_PATH)

    if df.empty or len(df.columns) == 0:
        raise ValueError("DataFrame is empty or has no columns")

    last_col_name = df.columns[-1]

    if last_col_name != target_col:
        if target_col in df.columns:
            raise ValueError(f"Column '{target_col}' already exists in DataFrame!")

        df = df.rename(columns={last_col_name: target_col})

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
