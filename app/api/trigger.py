from collections.abc import Callable
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, status

from ..dependecies import get_trigger
from ..schemas import TriggerRequest, TriggerResponse

ROUTER = APIRouter(prefix="/trigger", tags=["trigger"])

TriggerDep = Annotated[Callable, Depends(get_trigger)]


@ROUTER.post("/", response_model=TriggerResponse, status_code=status.HTTP_202_ACCEPTED)
async def trigger(
    request: TriggerRequest, background_tasks: BackgroundTasks, trigger: TriggerDep
):
    """
    Эндпоинт для запуска пайплайна обучения.
    Мгновенно возвращает 202 Accepted и запускает задачу в фоне.
    """
    background_tasks.add_task(trigger, str(request.data_url), "develop")

    return TriggerResponse(status="ok", message="Pipeline has been launched")
