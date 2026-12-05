from typing import Annotated

from fastapi import APIRouter, Body, Depends

from ..dependecies import get_model
from ..schemas import ModelLike, PredictRequest, PredictResponse

ROUTER = APIRouter(prefix="/predict", tags=["predict"])

ModelDep = Annotated[ModelLike, Depends(get_model)]


@ROUTER.post("/", response_model=PredictResponse)
def predict(
    request: Annotated[PredictRequest, Body()], model: ModelDep
) -> PredictResponse:
    passwords: list[str] = request.Password

    times = model.predict(passwords)

    return PredictResponse(Times=times)
