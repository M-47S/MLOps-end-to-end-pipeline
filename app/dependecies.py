from .services.model_manager import ModelManager
from .config import MLFLOW_CONFIG

MANAGER: ModelManager | None

def get_model_manager() -> ModelManager:
    model_name = MLFLOW_CONFIG["REGISTRY_NAME"]
    alias = "prod"
    
    global MANAGER
    
    if MANAGER is None:
        MANAGER = ModelManager(
            model_name=model_name,
            alias=alias,
            config=MLFLOW_CONFIG
        )
        
        MANAGER.ensure_model_is_fresh()
    
    return MANAGER

