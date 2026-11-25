from fastapi import APIRouter, Body, Depends

from typing import Annotated, List

from ..schemas import (
    PredictRequest, 
    PredictResponse
)
from ..services.model_manager import ModelManager
from ..dependecies import get_model_manager

ROUTER = APIRouter(
    prefix="/predict",
    tags=["predict"]
)

@ROUTER.post("/", response_model=PredictRequest)
def predict(
    passwords: Annotated[PredictRequest, Body()],
    model: ModelManager = Depends(get_model_manager)
) -> PredictRequest:
    
    times: List[float] = model.predict(passwords)
    
    return PredictResponse(Times=times)