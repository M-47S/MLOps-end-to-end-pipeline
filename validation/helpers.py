from evidently import Report, DataDefinition, Dataset
from evidently.ui.workspace import Workspace, Project, Snapshot, ProjectID 
from pathlib import Path 
import pandas as pd
from typing import Dict, List, Tuple
from datetime import timezone, timedelta

MSK_ZONE = timezone(timedelta(hours=3), name = "MSK")
WS_PATH: Path = Path(__file__).resolve().parent / "Workspaces"
GOLDEN_DATASET: Path = Path(__file__).resolve().parent.parent / "data" / "golden_dataset.parquet"

def init_project(w_name: str, p_name: str) -> Tuple[Workspace, Project]:
    wpath = WS_PATH / w_name
    
    if not wpath.exists():
        ws = Workspace.create(wpath)
        project = ws.create_project(p_name)
    else:
        ws = Workspace(wpath)
        try:
            project = ws.search_project(p_name)[-1]
        except:
            project = ws.create_project(p_name)
    
    return ws, project

def _get_definition(data: pd.DataFrame) -> DataDefinition:
    column_map: Dict[str, List[str]] = {
        "Numerical": [],
        "Categorical": [],
        "Date": []
    }
    
    for column in data.columns:
        dtype = data[column].dtype
        
        # Сначала проверяем даты, так как они не являются числами
        if pd.api.types.is_datetime64_any_dtype(dtype):
            column_map["Date"].append(column)
        # is_numeric_dtype возвращает True для int, float и bool
        elif pd.api.types.is_numeric_dtype(dtype):
            column_map["Numerical"].append(column)
        # Всё остальное (object, string, category) считаем категориальным
        else:
            column_map["Categorical"].append(column)
            
    return DataDefinition(
        numerical_columns = column_map["Numerical"],
        categorical_columns = column_map["Categorical"],
        datetime_columns = column_map["Date"],
    )    

def load_data(fpath: str | Path) -> Dataset:
    fpath = Path(fpath)
    
    if not fpath.exists():
        raise FileExistsError(f"File '{fpath}' not found!")
    
    data = pd.read_parquet(fpath)
    
    definition = _get_definition(data=data)
    
    return Dataset.from_pandas(
        data = data,
        data_definition = definition
    )
    

    