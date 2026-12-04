import base64
import logging
import subprocess
from collections.abc import Callable
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, status

from ml.data import PREPARED_PATH

from ..dependecies import get_trigger
from ..schemas import TriggerRequest, TriggerResponse

ROUTER = APIRouter(prefix="/trigger", tags=["trigger"])
TriggerDep = Annotated[Callable, Depends(get_trigger)]
logger = logging.getLogger(__name__)


def load_and_save_data(urlb64: str, trigger_func: Callable):
    try:
        # 1. Скачиваем и подготавливаем данные
        subprocess.run(["python", "-m", "ml.data", "--urlb64", urlb64], check=True)
        
        # 2. Фиксируем в DVC
        subprocess.run(["dvc", "commit", "-f", str(PREPARED_PATH)], check=True)
        
        # 3. Пушим в S3
        subprocess.run(["dvc", "push"], check=True)
        
        # 4. Читаем обновленный dvc.lock
        with open("dvc.lock", "r") as f:
            dvc_lock_content = f.read()
        dvc_lock_b64 = base64.b64encode(dvc_lock_content.encode("utf-8")).decode("utf-8")
        
        # 5. Триггерим пайплайн (ИСПОЛЬЗУЕМ ОТНОСИТЕЛЬНЫЙ ПУТЬ!)
        relative_path = "data/prepared.parquet"
        trigger_func(relative_path, "develop", dvc_lock_b64)
        
    except subprocess.CalledProcessError as e:
        logger.error(f"Ошибка при выполнении команды: {e}")

@ROUTER.post("/", response_model=TriggerResponse, status_code=status.HTTP_202_ACCEPTED)
async def trigger(
    request: TriggerRequest, background_tasks: BackgroundTasks, trigger: TriggerDep
):
    url = request.data_url
    urlb64 = base64.b64encode(url.encode("utf-8")).decode("utf-8")

    # Передаем функцию trigger в фоновую задачу
    background_tasks.add_task(load_and_save_data, urlb64, trigger)

    return TriggerResponse(status="ok", message="Pipeline has been launched")
