from fastapi import APIRouter, Body, Depends

from typing import Annotated, List

from ..schemas import (
    ModelLike,
    PredictRequest, 
    PredictResponse
)
from ..services.model_manager import ModelManager
from ..dependecies import get_model

ROUTER = APIRouter(
    prefix="/predict",
    tags=["predict"]
)

@ROUTER.post("/", response_model=PredictResponse)
def predict(
    request: Annotated[PredictRequest, Body()], 
    model: ModelLike = Depends(get_model)
) -> PredictResponse:
    passwords: List[str] = request.Password

    times = model.predict(passwords)
    
    return PredictResponse(Times=times)