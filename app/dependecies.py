from fastapi import Request

from .config import MLFLOW_CONFIG
from .schemas import ModelLike


def get_model(request: Request) -> ModelLike:
    return request.app.state.model

