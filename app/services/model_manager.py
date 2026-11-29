import mlflow
from mlflow.tracking import MlflowClient
from mlflow.entities.model_registry import ModelVersion 

import threading
from typing import Dict, List, Any
import os

from ..config import MLFLOW_CONFIG
from ..schemas import ModelLike

class ModelManager:
    def __init__(self, model_name: str, alias: str = "prod", config: Dict = MLFLOW_CONFIG):
        self.model_name = model_name
        self.alias = alias
        self.model: ModelLike | None = None
        self._version: str | None = None
        self._lock = threading.Lock()  # Блокировка для потокобезопасности
        self._client = self.get_mlflow_client(config=config)
        self._stop_event = threading.Event()        
        
    def _get_current_version(self) -> str:
        try:
            model_version = self._client.get_model_version_by_alias(
                name = self.model_name,
                alias = self.alias
                )
            
            version = model_version.version
        except Exception:
            return None
        
        return version
    
    def _poll_mlflow(self, interval: int = 30):
        """Фоновый поток, который проверяет MLflow."""
        while not self._stop_event.is_set():
            try:
                current_version = self._get_current_version()
                if current_version and current_version != self._version:
                    print(f"Фон: обнаружена новая версия {current_version}. Скачиваем...")
                    # Скачивание идет в фоне! /predict не блокируется.
                    model_uri = f"models:/{self.model_name}@{self.alias}"
                    new_model = mlflow.pyfunc.load_model(model_uri=model_uri)
                    
                    # Атомарная замена (под защитой Lock)
                    with self._lock:
                        self.model = new_model
                        self._version = current_version
                    print("Фон: модель успешно обновлена в памяти!")
            except Exception as e:
                print(f"Ошибка фонового обновления: {e}")
            
            # Ждем 30 секунд (или пока не придет сигнал остановки)
            self._stop_event.wait(interval)

    def load_initial_model(self):
        """Синхронно загружает первую модель перед запуском сервера."""
        
        current_version = self._get_current_version()
        model_uri = f"models:/{self.model_name}@{self.alias}"
        
        if current_version and current_version != self._version:
            with self._lock:
                print(f"Найдена новая версия модели: {current_version}.\nЗагрузка...")
                self.model = mlflow.sklearn.load_model(model_uri=model_uri)
                self._version = current_version
                print("Модель обновлена!")

    def start_background_polling(self):
        """Запускается при старте FastAPI"""
        thread = threading.Thread(target=self._poll_mlflow, daemon=True)
        thread.start()
    
    def predict(self, data: List[Any]) -> List[Any]:
        with self._lock:
            current_model = self.model 

        if current_model is None:
            raise RuntimeError("Модель еще не загружена!")
            
        result = self.model.predict(data).tolist()
        
        return result
    
    @staticmethod
    def get_mlflow_client(config: Dict) -> MlflowClient:
        """Создаёт MlflowClient, используя переданный словарь конфигурации."""
        
        if config.get("TRACKING_USERNAME"):
            os.environ["MLFLOW_TRACKING_USERNAME"] = config["TRACKING_USERNAME"]
            
        if config.get("TRACKING_PASSWORD"):
            os.environ["MLFLOW_TRACKING_PASSWORD"] = config["TRACKING_PASSWORD"]

        if config.get("ACCESS_KEY_ID"):
            os.environ["AWS_ACCESS_KEY_ID"] = config["ACCESS_KEY_ID"]
            
        if config.get("SECRET_ACCESS_KEY"):
            os.environ["AWS_SECRET_ACCESS_KEY"] = config["SECRET_ACCESS_KEY"]
            
        if config.get("S3_ENDPOINT_URL"):
            os.environ["MLFLOW_S3_ENDPOINT_URL"] = config["S3_ENDPOINT_URL"]
            
        client = MlflowClient(
            tracking_uri=config["TRACKING_URI"],
            registry_uri=config["TRACKING_URI"]
        )
        
        return client