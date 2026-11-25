from fastapi import FastAPI

from contextlib import asynccontextmanager
from typing import List

from .api import predict
from .services.model_manager import ModelManager
from .config import MLFLOW_CONFIG

asynccontextmanager
async def lifespan(app: FastAPI):
    # === STARTUP ===
    print("App is starting")
    
    print("[1]^ Model loading begins...")
    app.state.model = ModelManager(
        model_name=MLFLOW_CONFIG["REGISTRY_NAME"],
        alias="prod",
        config=MLFLOW_CONFIG
    )
    app.state.model.ensure_model_is_fresh()
    print("[1]* The model is loaded!")
    
    yield

ml_app: FastAPI = FastAPI(lifespan=lifespan)
ml_app.include_router(predict.ROUTER)