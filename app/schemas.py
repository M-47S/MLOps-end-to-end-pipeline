from typing import Any, Protocol

from numpy import ndarray
from pydantic import BaseModel


class ModelLike(Protocol):
    def predict(self, X: list[Any]) -> ndarray[Any]: ...


class PredictRequest(BaseModel):
    Password: list[str]


class PredictResponse(BaseModel):
    Times: list[float]


class TriggerRequest(BaseModel):
    data_url: str


class TriggerResponse(BaseModel):
    status: str
    message: str
