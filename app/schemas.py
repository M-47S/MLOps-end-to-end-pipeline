from typing import Any, Protocol

from numpy import ndarray
from pydantic import BaseModel, HttpUrl


class ModelLike(Protocol):
    def predict(self, X: list[Any]) -> ndarray[Any]: ...


class PredictRequest(BaseModel):
    Password: list[str]


class PredictResponse(BaseModel):
    Times: list[float]


class TriggerRequest(BaseModel):
    data_url: HttpUrl


class TriggerResponse(BaseModel):
    status: str
    message: str
