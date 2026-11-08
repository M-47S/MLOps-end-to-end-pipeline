import httpx
import hashlib
from urllib.parse import urlparse
import pandas as pd
from typing import Union, Tuple
from pathlib import Path
import sys
import io

BASE_DIR = Path(__file__).resolve().parent.parent / "data"  

def _get_raw_data_from_url(url: str) -> Path:
    if not isinstance(url, str):
        url = str(url)
    
    response = httpx.get(url, follow_redirects=True, timeout=30.0)
    response.raise_for_status()
    
    content_type = response.headers.get("content-type", "")
    
    if "json" in content_type:
        df = pd.DataFrame(response.json())
    else:
        df = pd.read_parquet(io.BytesIO(response.content))
    
    parsed_url = urlparse(url)
    base_name = Path(parsed_url.path).stem
    
    if not base_name:
        base_name = "dataset"
    
    url_hash = hashlib.md5(url.encode()).hexdigest()[:8]
    fname = f"{base_name}_{url_hash}.parquet"
    
    fpath = BASE_DIR / fname
    fpath.parent.mkdir(parents=True, exist_ok=True)
    
    df.to_parquet(fpath, index=False)
    
    return fpath.resolve()

def _prepare_and_unload_data(
    file: Union[Path, str],
    target_col: str = "target"
) -> Path:
    if isinstance(file, str):
        file = Path(file)
    elif not isinstance(file, Path):
        raise ValueError(f"arg 'file' must have type 'str' or 'Path' only, got {type(file)}")
    
    if not file.exists():
        raise FileNotFoundError(f"File not found: {file}")
    
    df = pd.read_parquet(file)
    
    if df.empty or len(df.columns) == 0:
        raise ValueError("DataFrame is empty or has no columns")
    
    last_col_name = df.columns[-1]
    
    if last_col_name != target_col:
        if target_col in df.columns:
            raise ValueError(f"Column '{target_col}' already exists in DataFrame!")
        
        df = df.rename(columns={last_col_name: target_col})
    
    fpath = file.parent/f"PREPARED_{file.name}"
    
    df.to_parquet(fpath, index=False)
    
    return fpath.resolve()

if __name__ == "__main__":
    url = sys.argv[1] if len(sys.argv) > 1 else None
    
    if url is None:
        raise ValueError("The “URL” must be passed!")
    
    raw_fpath = _get_raw_data_from_url(url)
    
    actual_fpath = _prepare_and_unload_data(raw_fpath)
    
    print(f"Data from “{url}” were prepared and saved into <{actual_fpath}>")