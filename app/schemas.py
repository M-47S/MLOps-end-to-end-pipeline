from pydantic import BaseModel
from typing import List, Protocol, Any
from numpy import ndarray

class ModelLike(Protocol):
    def predict(self, X: List[Any]) -> ndarray[Any]: ...

class PredictRequest(BaseModel):
    Password: List[str]
    
class PredictResponse(BaseModel):
    Times: List[float]
    
