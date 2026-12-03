import logging
from collections.abc import Callable
from typing import Annotated

import httpx
from fastapi import APIRouter, BackgroundTasks, Depends, status

from ..dependecies import get_trigger
from ..schemas import TriggerRequest, TriggerResponse

ROUTER = APIRouter(prefix="/trigger", tags=["trigger"])

TriggerDep = Annotated[Callable, Depends(get_trigger)]

logger = logging.getLogger(__name__)


@ROUTER.post("/", response_model=TriggerResponse, status_code=status.HTTP_202_ACCEPTED)
async def trigger(
    request: TriggerRequest, background_tasks: BackgroundTasks, trigger: TriggerDep
):
    """
    Эндпоинт для запуска пайплайна обучения.
    Мгновенно возвращает 202 Accepted и запускает задачу в фоне.
    """
    url = request.data_url
    try:
        resp = httpx.get(url, timeout=10.0)  # noqa: ASYNC210
        logger.info(f"DEBUG_TRIGGER: Status={resp.status_code} | URL={url[:100]}...")
    except Exception as e:  # noqa: BLE001
        logger.error(f"DEBUG_TRIGGER_ERROR: {e} | URL={url[:100]}...")

    background_tasks.add_task(trigger, str(request.data_url), "develop")

    return TriggerResponse(status="ok", message="Pipeline has been launched")
