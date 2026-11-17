from fastapi import FastAPI, Depends, Body
from pydantic import BaseModel
from typing import List
import pandas as pd

from contextlib import asynccontextmanager
from typing import Annotated
import os
from pathlib import Path

dpath = Path(__file__).parent / Path("data.parquet")
DATA: pd.DataFrame | None = None

class DataRequest(BaseModel):
    column1: List[str]
    column2: List[float]
    
    def to_dict(self):
        return {
            "column1" : self.column1,
            "column2" : self.column2
        }

class Status(BaseModel):
    status: str
    description: str | None = None

class UrlResponse(BaseModel):
    column1: list[str]
    column2: list[float]
    
@asynccontextmanager
async def lifespan(app: FastAPI):
    global DATA
    
    print("App is starting")
    
    DATA = pd.read_parquet(dpath)
    
    yield
    
    print("Shutting down")
    
test_app: FastAPI = FastAPI(lifespan=lifespan)

@test_app.get("/data", response_model=UrlResponse)
def get_data() -> UrlResponse:
    return UrlResponse(
        column1=DATA.iloc[:, 0].tolist(),
        column2=DATA.iloc[:, 1].tolist(),
        )
    
@test_app.post("/add", response_model=Status)
def add_data(data: DataRequest) -> Status:
    global DATA
    new_df = pd.DataFrame(data.to_dict())
    
    try:
        DATA = pd.concat([DATA, new_df], axis=0, ignore_index=True)
        DATA.to_parquet(Path(__file__).parent / "data.parquet")
        
    except BaseException as e:
        return Status(
            status="bad",
            description=f"Error: {e}"
        )
        
    return Status(
        status="ok",
        description="The operation was successfull!"
    )