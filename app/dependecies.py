from collections.abc import Callable

from fastapi import Request
from gitlab.v4.objects import ProjectPipeline

from .schemas import ModelLike


def get_model(request: Request) -> ModelLike:
    """
    Возвращает sklearn модель из реестра Mlflow
    """
    return request.app.state.model


def get_trigger(request: Request) -> Callable[[str, str], ProjectPipeline]:
    """
    Возращает функцию:
    start_trigger(data_url: str, ref: str = "main") -> ProjectPipeline
    Запускающая процесс обучения модели, на основе данных переданных по эндпоинту
    """
    return request.app.state.trigger.start_trigger
