from fastapi import APIRouter, BackgroundTasks, status, Depends

from typing import Callable

from ..schemas import (
    TriggerRequest,
    TriggerResponse
)
from ..dependecies import get_trigger

ROUTER = APIRouter(
    prefix="/trigger",
    tags=["trigger"]
)


@ROUTER.post("/", response_model=TriggerResponse, status_code=status.HTTP_202_ACCEPTED)
async def trigger(request: TriggerRequest, background_tasks: BackgroundTasks, trigger: Callable = Depends(get_trigger)):
    """
    Эндпоинт для запуска пайплайна обучения.
    Мгновенно возвращает 202 Accepted и запускает задачу в фоне.
    """
    background_tasks.add_task(trigger, str(request.data_url), "develop")
    
    return TriggerResponse(
        status="ok",
        message="Pipeline has been launched"
    )
    