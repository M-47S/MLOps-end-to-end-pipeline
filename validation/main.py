from argparse import ArgumentParser
from pathlib import Path

from .helpers import load_data, init_project, GOLDEN_DATASET
from .reports import run_quality, run_drift
from .dashboards import run_dash

from .tests import check_test

import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning, module="scipy.stats")

PARSER = ArgumentParser(description=f"Аргументы для {Path(__file__).name}")
PARSER.add_argument(
    "--workspace", type=str, 
    required=True, help="Обязательный параметр, содержащий в себе название workspace, к которому будут привязаны проекты.")
PARSER.add_argument(
    "--project", type=str, 
    required=True, help="Обязательный параметр, содержащий в себе название проекта, к которому будут привязаны вычисления.")
PARSER.add_argument(
    "--current_data", type=str, 
    required=True, help="Обязательный параметр, который содержит в себе путь до актуальных данных.")
PARSER.add_argument(
    "--reference_data", type=str, 
    required=False, help="Необязательный параметр, который содержит в себе путь до эталоных данных. По умолчанию: ../data/golden_dataset.parquet")

if __name__ == "__main__":
    args = PARSER.parse_args()
    
    cdpath = Path(args.current_data).resolve()
    rdpath = args.reference_data
    w_name = args.workspace
    p_name = args.project
    
    if not rdpath is None:
        rdpath = Path(rdpath).resolve()
    else:
        rdpath = GOLDEN_DATASET
    
    reference = load_data(rdpath)
    current = load_data(cdpath)
    
    ws, project = init_project(w_name, p_name)
    
    quality = run_quality(current)
    drift = run_drift(current, reference)
   
    ws.add_run(project.id, quality)
    ws.add_run(project.id, drift)

    print(f"Quality: {check_test(quality)}")
    print(f"Drift: {check_test(drift)}")
    
    run_dash(project, "Model Inference")
    
    
    
    
    
    