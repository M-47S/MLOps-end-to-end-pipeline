from fastapi import FastAPI

from contextlib import asynccontextmanager
from typing import List
import logging

from .api import predict, trigger
from .services.model_manager import ModelManager
from .services.trigger_pipeline import TriggerPipeline
from .config import MLFLOW_CONFIG, GITLAB_CONFIG 

logger = logging.getLogger(__file__) 

@asynccontextmanager
async def lifespan(app: FastAPI):
    # === STARTUP ===
    logger.info("App is starting")
    
    
    logger.info("[1]^ Model loading begins...")
    app.state.model = ModelManager(
        model_name=MLFLOW_CONFIG["REGISTRY_NAME"],
        alias="prod",
        config=MLFLOW_CONFIG
    )
    
    app.state.model.load_initial_model()
    logger.info("[1]* The model is loaded!")
    
    logger.info("[2]^ Prepare Daemon...")
    app.state.model.start_background_polling()
    logger.info("[2]^ Daemon is ready")
    
    logger.info("[3]^ Create trigger pipeline...")
    app.state.trigger = TriggerPipeline(
        config=GITLAB_CONFIG,
        logger=logger
    )
    
    logger.info("[3]* Trigger pipeline is ready!")
    
    yield

ml_app: FastAPI = FastAPI(lifespan=lifespan)
ml_app.include_router(predict.ROUTER)
ml_app.include_router(trigger.ROUTER)