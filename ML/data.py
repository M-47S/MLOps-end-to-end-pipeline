import httpx
import hashlib
from urllib.parse import urlparse
import pandas as pd
from typing import Union, Tuple
from pathlib import Path
import sys
import io

# Фиксированные пути для DVC
BASE_DIR = Path(__file__).resolve().parent.parent / "data"  
RAW_PATH = BASE_DIR / "raw.parquet"
PREPARED_PATH = BASE_DIR / "prepared.parquet"

def _get_raw_data_from_url(url: str) -> None:
    if not isinstance(url, str):
        url = str(url)
    
    response = httpx.get(url, follow_redirects=True, timeout=30.0)
    response.raise_for_status()
    
    content_type = response.headers.get("content-type", "")
    
    if "json" in content_type:
        df = pd.DataFrame(response.json())
    else:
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
    url = sys.argv[1] if len(sys.argv) > 1 else None
    
    if url is None:
        raise ValueError("The “URL” must be passed!")
    
    raw_fpath = _get_raw_data_from_url(url)
    
    actual_fpath = _prepare_and_unload_data(raw_fpath)
    
    print(f"Data from “{url}” were prepared and saved!")