import mlflow
from mlflow.entities import ViewType
from mlflow.tracking import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.base import BaseEstimator
import os
from multipledispatch import dispatch
from typing import Union, Optional, List, Any, Literal
from .structs import MLFLOW_CONFIG, Model

import tempfile
from pathlib import Path

CLIENT: MlflowClient = MlflowClient()
STAGE = Literal["prod", "test", "archive"]
_DEFAULT_EXCLUDE = {"steps"}   # структура пайплайна, а не гиперпараметр


def init_mlflow(config: MLFLOW_CONFIG) -> None:
    global CLIENT
    
    if config.TRACKING_URI:
        os.environ["MLFLOW_TRACKING_URI"] = config.TRACKING_URI
        mlflow.set_tracking_uri(config.TRACKING_URI)
    if config.TRACKING_USERNAME:
        os.environ["MLFLOW_TRACKING_USERNAME"] = config.TRACKING_USERNAME
    if config.TRACKING_PASSWORD:
        os.environ["MLFLOW_TRACKING_PASSWORD"] = config.TRACKING_PASSWORD
    if config.S3_ENDPOINT_URL:
        os.environ["MLFLOW_S3_ENDPOINT_URL"] = config.S3_ENDPOINT_URL
    
    CLIENT = MlflowClient()


def init_experiment(name: str) -> str:
    "return experiment id"  
    global CLIENT
    
    experiments = CLIENT.search_experiments(
        view_type=ViewType.ALL,
        filter_string=f"name = '{name}'",
        max_results=1,
    )
    
    if not experiments:
        exp_id = CLIENT.create_experiment(name)
    else:
        exp = experiments[0]
        
        if exp.lifecycle_stage == "deleted":
            CLIENT.restore_experiment(exp.experiment_id)
            
        exp_id = exp.experiment_id
        
    mlflow.set_experiment(experiment_id=exp_id)
        
    return exp_id


def update_alias(registry_name: str, alias: STAGE, version: Union[str, int]):
    version_str = str(version)
    prod_version = None
    
    if alias == "prod":        
        try:
            prod_version = CLIENT.get_model_version_by_alias(
                name=registry_name,
                alias="prod"
            )
        except MlflowException as e:
            if e.error_code != "RESOURCE_DOES_NOT_EXIST":
                raise
            
            
        if (prod_version is not None) and (str(prod_version.version) != version_str):
            CLIENT.set_registered_model_alias(
                    name=registry_name,
                    alias="archive",
                    version=str(prod_version.version)   
            )
                
    CLIENT.set_registered_model_alias(
        name=registry_name,
        alias=alias,
        version=str(version)
    )


def _log_sklearn_model_via_artifacts(model: BaseEstimator, run_id: str) -> None:
    """
    Обходной путь для серверов MLflow, не поддерживающих API /logged-models.
    Сохраняет модель как обычный артефакт, обходя баги Windows с путями.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        local_model_path = Path(tmpdir) / "model"
        # Сохраняем модель локально
        mlflow.sklearn.save_model(model, str(local_model_path))

        with mlflow.start_run(run_id=run_id):
            # Итерируемся по всем файлам (MLmodel, conda.yaml, model.pkl и т.д.)
            for file_path in local_model_path.rglob("*"):
                if file_path.is_file():
                    # Вычисляем относительный путь файла от корня папки
                    rel_path = file_path.relative_to(local_model_path)
                    
                    # Формируем путь внутри артефактов, используя .as_posix() для замены '\' на '/'
                    artifact_dir = (Path("model") / rel_path.parent).as_posix()
                    
                    # Загружаем каждый файл по отдельности
                    mlflow.log_artifact(str(file_path), artifact_path=artifact_dir)


def register_is_exists(registry_name: str) -> bool:
    global CLIENT
    
    try:
        CLIENT.get_registered_model(registry_name)
    except MlflowException as e:
        if e.error_code == "RESOURCE_DOES_NOT_EXIST":
            return False
        
        raise
    
    return True


def register_model(
    model: BaseEstimator, 
    registry_name: str, 
    run_id: Optional[str] = None,
    alias: Optional[STAGE] = None,
    message: str | None = None,
):
    global CLIENT
    
    if not register_is_exists(registry_name): 
        CLIENT.create_registered_model(registry_name)
    
    active = mlflow.active_run()
    if run_id is None and active is not None:
        run_id = active.info.run_id
        # ИСПОЛЬЗУЕМ ОБХОДНОЙ ПУТЬ: вместо mlflow.sklearn.log_model (может дать 404)
        _log_sklearn_model_via_artifacts(model, run_id)
    elif run_id is not None and active is not None and active.info.run_id == run_id:
        _log_sklearn_model_via_artifacts(model, run_id)
    elif run_id is not None:
        _log_sklearn_model_via_artifacts(model, run_id)
    else:
        with mlflow.start_run(run_name=f"Saving model to '{registry_name}'") as run:
            run_id = run.info.run_id
            _log_sklearn_model_via_artifacts(model, run_id)
        
    model_uri = f"runs:/{run_id}/model"
            
    model_version = CLIENT.create_model_version(
        name=registry_name,
        source=model_uri,
        run_id=run_id,
        description=message
    )
    
    if alias is not None:
        update_alias(registry_name, alias, version=model_version.version)
        

def get_loggable_params(
    model: BaseEstimator,
    exclude: set[str] | None = None,
    max_len: int = 500,
) -> dict[str, str]:
    """Плоский dict всех гиперпараметров, безопасный для mlflow.log_params.

    Исключает:
      - ключи из `exclude` (по умолчанию 'steps')
      - значения None (MLflow не принимает)
      - callable-объекты, кроме str/int/float/bool (tokenizer, preprocessor, …)
    Обрезает str-представление до `max_len` символов.
    """
    exclude = _DEFAULT_EXCLUDE if exclude is None else exclude
    params = model.get_params(deep=True)

    out: dict[str, str] = {}
    for key, value in params.items():
        if key in exclude:
            continue
        if value is None:
            continue
        if callable(value) and not isinstance(value, (str, int, float, bool)):
            continue
        s = str(value)
        if len(s) > max_len:
            s = f"{s[:max_len]}..."
        out[key] = s
    return out


def log_pipeline_params(
    model: BaseEstimator,
    run_id: str,
    tuned_params: dict[str, Any] | None = None,
) -> None:
    """Логирует все параметры модели. Если передан `tuned_params`
    (обычно `search.best_params_`), дополнительно помечает тюненные
    ключи префиксом `tuned__`, а фиксированные — `fixed__`.
    """
    all_params = get_loggable_params(model)
    tuned = set(tuned_params or {})

    if not tuned:
        mlflow.log_params(all_params, run_id=run_id)
        return

    fixed = {f"fixed__{k}": v for k, v in all_params.items() if k not in tuned}
    tuned_logged = {f"tuned__{k}": all_params[k] for k in tuned if k in all_params}
    mlflow.log_params({**fixed, **tuned_logged})