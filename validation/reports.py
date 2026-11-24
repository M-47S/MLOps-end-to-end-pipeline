import pandas as pd
from .helpers import MSK_ZONE, GOLDEN_DATASET, load_data, _get_definition

from evidently import Report, Dataset
from evidently.presets import DataDriftPreset, DataSummaryPreset
from evidently.ui.workspace import Workspace, Project, Snapshot, ProjectID 
from pathlib import Path  
from typing import Union
from datetime import datetime


REPORT_QUALITY = Report([DataSummaryPreset()], tags=["quality"], include_tests=True)
REPORT_DRIFT = Report([DataDriftPreset()], tags=["drift"], include_tests=True)
GOLDEN_SET = load_data(GOLDEN_DATASET)


def run_quality(
    current_data: Union[pd.DataFrame, Dataset]
) -> Snapshot:
    
    if isinstance(current_data, Dataset):
        pass
    elif isinstance(current_data, pd.DataFrame):
        definition = _get_definition(current_data)
        current_data = Dataset.from_pandas(
            data = current_data,
            data_definition = definition
        )
    else:
        raise TypeError(
            f""" 
            'current_data' must have type 'DataFrame' or 'Dataset'!
            But a '{type(current_data)}' type was passed.
            """
        )
        
    global REPORT_QUALITY
        
    result = REPORT_QUALITY.run(
        current_data = current_data,
        timestamp = datetime.now(MSK_ZONE)
    )
    
    return result

def run_drift(
    current_data: Union[pd.DataFrame, Dataset],
    reference_data: Union[pd.DataFrame, Dataset, None] = None
) -> Snapshot:
    
    if isinstance(current_data, Dataset):
        pass
    elif isinstance(current_data, pd.DataFrame):
        definition = _get_definition(current_data)
        current_data = Dataset.from_pandas(
            data = current_data,
            data_definition = definition
        )
    else:
        raise TypeError(
            f""" 
            'current_data' must have type 'DataFrame' or 'Dataset'!
            But a '{type(current_data)}' type was passed.
            """
        )

    if reference_data is None:
        global GOLDEN_DATASET
        reference_data = GOLDEN_DATASET
    elif isinstance(reference_data, Dataset):
        pass
    elif isinstance(reference_data, pd.DataFrame):
        definition = _get_definition(reference_data)
        reference_data = Dataset.from_pandas(
            data = reference_data,
            data_definition = definition
        )
    else:
        raise TypeError(
            f""" 
            'reference_data' must have type 'DataFrame' or 'Dataset'!
            But a '{type(reference_data)}' type was passed.
            """
        )
        
    global REPORT_DRIFT
    
    result = REPORT_DRIFT.run(
        current_data=current_data, 
        reference_data=reference_data,
        timestamp = datetime.now(MSK_ZONE)
    )

    return result

