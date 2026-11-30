"""
Unit-тесты для app: config, dependencies, schemas, api (predict/trigger),
services (model_manager, trigger_pipeline) и main (lifespan).

Запуск из корня проекта:
    python -m pytest -v tests/unit/test_app.py
"""

import importlib
import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi import FastAPI
from pydantic import ValidationError
from starlette.testclient import TestClient

from mlflow.exceptions import MlflowException


config_mod = importlib.import_module("app.config")
deps_mod = importlib.import_module("app.dependecies")
schemas_mod = importlib.import_module("app.schemas")
main_mod = importlib.import_module("app.main")
predict_mod = importlib.import_module("app.api.predict")
trigger_mod = importlib.import_module("app.api.trigger")
mm_mod = importlib.import_module("app.services.model_manager")
tp_mod = importlib.import_module("app.services.trigger_pipeline")

from app.dependecies import get_model, get_trigger
from app.schemas import PredictRequest, PredictResponse, TriggerRequest, TriggerResponse
from app.services.model_manager import ModelManager
from app.services.trigger_pipeline import TriggerPipeline

MLFLOW_KEYS = {
    "TRACKING_URI",
    "REGISTRY_NAME",
    "TRACKING_USERNAME",
    "TRACKING_PASSWORD",
    "ACCESS_KEY_ID",
    "SECRET_ACCESS_KEY",
    "S3_ENDPOINT_URL",
}
GITLAB_KEYS = {"URL", "TOKEN", "PROJECT", "TRIGGER"}


# ---------------------------------------------------------------------------
# config.py
# ---------------------------------------------------------------------------


class TestConfig:
    def test_mlflow_config_keys(self):
        assert MLFLOW_KEYS <= set(config_mod.MLFLOW_CONFIG)

    def test_gitlab_config_keys(self):
        assert GITLAB_KEYS <= set(config_mod.GITLAB_CONFIG)

    def test_env_reading_and_missing_values(self, monkeypatch):
        """Reload конфига с подменённым dotenv.load_dotenv: значения берутся
        только из os.environ, а не из .env-файла."""
        keys = (
            "MLFLOW_TRACKING_URI",
            "MLFLOW_REGISTRY_NAME",
            "GITLAB_TOKEN",
            "GITLAB_URL",
        )
        saved = {k: os.environ.get(k) for k in keys}
        try:
            # патчим источник: при reload config.py заново делает
            # `from dotenv import load_dotenv` и получит нашу заглушку
            monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)

            os.environ["MLFLOW_TRACKING_URI"] = "http://mlflow:5000"
            os.environ["GITLAB_TOKEN"] = "tok"
            os.environ.pop("MLFLOW_REGISTRY_NAME", None)
            os.environ.pop("GITLAB_URL", None)

            reloaded = importlib.reload(config_mod)

            assert reloaded.MLFLOW_CONFIG["TRACKING_URI"] == "http://mlflow:5000"
            assert reloaded.MLFLOW_CONFIG["REGISTRY_NAME"] is None
            assert reloaded.GITLAB_CONFIG["TOKEN"] == "tok"
            assert reloaded.GITLAB_CONFIG["URL"] is None
        finally:
            # возвращаем окружение и перезагружаем модуль в исходное состояние
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            importlib.reload(config_mod)


# ---------------------------------------------------------------------------
# dependecies.py
# ---------------------------------------------------------------------------


class TestDependencies:
    def test_get_model_returns_state_model(self):
        req = MagicMock()
        req.app.state.model = "MODEL_SENTINEL"
        assert get_model(req) == "MODEL_SENTINEL"

    def test_get_trigger_returns_start_trigger(self):
        req = MagicMock()
        req.app.state.trigger = SimpleNamespace(start_trigger="TRIGGER_FUNC")
        assert get_trigger(req) == "TRIGGER_FUNC"


# ---------------------------------------------------------------------------
# schemas.py
# ---------------------------------------------------------------------------


class TestSchemas:
    def test_predict_request_ok(self):
        req = PredictRequest(Password=["abc", "123"])
        assert req.Password == ["abc", "123"]

    def test_predict_request_requires_password(self):
        with pytest.raises(ValidationError):
            PredictRequest()

    def test_predict_response(self):
        resp = PredictResponse(Times=[0.1, 0.2])
        assert resp.Times == [0.1, 0.2]

    def test_trigger_request_valid_url(self):
        req = TriggerRequest(data_url="https://example.com/data.parquet")
        assert str(req.data_url).startswith("https://example.com")

    def test_trigger_request_invalid_url_raises(self):
        with pytest.raises(ValidationError):
            TriggerRequest(data_url="not-a-url")

    def test_trigger_response(self):
        resp = TriggerResponse(status="ok", message="Pipeline has been launched")
        assert resp.status == "ok"


# ---------------------------------------------------------------------------
# api: общие фикстуры (свежий FastAPI без lifespan — state кладём вручную)
# ---------------------------------------------------------------------------


@pytest.fixture
def test_app():
    app = FastAPI()
    app.include_router(predict_mod.ROUTER)
    app.include_router(trigger_mod.ROUTER)
    return app


class TestPredictApi:
    def test_predict_returns_times(self, test_app):
        # state.model — это ModelManager, его predict возвращает .tolist()
        model = MagicMock()
        model.predict.return_value = [0.5, 1.5]
        test_app.state.model = model
        client = TestClient(test_app)

        resp = client.post("/predict/", json={"Password": ["abc", "123"]})

        assert resp.status_code == 200
        assert resp.json() == {"Times": [0.5, 1.5]}
        model.predict.assert_called_once_with(["abc", "123"])

    def test_predict_missing_password_422(self, test_app):
        test_app.state.model = MagicMock()
        client = TestClient(test_app)
        assert client.post("/predict/", json={}).status_code == 422

    def test_predict_wrong_type_422(self, test_app):
        test_app.state.model = MagicMock()
        client = TestClient(test_app)
        assert client.post("/predict/", json={"Password": "abc"}).status_code == 422


class TestTriggerApi:
    def test_trigger_returns_202_and_runs_background(self, test_app):
        start = MagicMock(return_value=MagicMock(name="pipeline"))
        test_app.state.trigger = SimpleNamespace(start_trigger=start)
        client = TestClient(test_app)

        resp = client.post(
            "/trigger/",
            json={"data_url": "https://example.com/new.parquet"},
        )

        assert resp.status_code == 202
        assert resp.json() == {"status": "ok", "message": "Pipeline has been launched"}
        # В TestClient фоновые задачи выполняются до возврата из post()
        start.assert_called_once_with("https://example.com/new.parquet", "develop")

    def test_trigger_invalid_url_422(self, test_app):
        test_app.state.trigger = SimpleNamespace(start_trigger=MagicMock())
        client = TestClient(test_app)
        assert (
            client.post("/trigger/", json={"data_url": "not-a-url"}).status_code == 422
        )


# ---------------------------------------------------------------------------
# services/model_manager.py
# ---------------------------------------------------------------------------


@pytest.fixture
def mm_and_client(monkeypatch):
    client = MagicMock()
    monkeypatch.setattr(
        ModelManager,
        "get_mlflow_client",
        staticmethod(lambda config: client),
    )
    manager = ModelManager(
        model_name="pass_model",
        alias="prod",
        config={"TRACKING_URI": "http://fake:5000"},
    )
    return manager, client


class TestModelManager:
    def test_init_stores_settings(self, mm_and_client):
        mm, client = mm_and_client
        assert mm.model_name == "pass_model"
        assert mm.alias == "prod"
        assert mm.model is None
        assert mm._version is None
        assert mm._client is client

    def test_get_current_version_ok(self, mm_and_client):
        mm, client = mm_and_client
        client.get_model_version_by_alias.return_value.version = "3"

        assert mm._get_current_version() == "3"
        client.get_model_version_by_alias.assert_called_once_with(
            name="pass_model", alias="prod"
        )

    def test_get_current_version_failure_returns_none(self, mm_and_client):
        mm, client = mm_and_client
        client.get_model_version_by_alias.side_effect = MlflowException(
            "mlflow down", error_code="INTERNAL_ERROR"
        )
        assert mm._get_current_version() is None


    def test_load_initial_model(self, mm_and_client, monkeypatch):
        mm, client = mm_and_client
        client.get_model_version_by_alias.return_value.version = "2"

        fake_mlflow = MagicMock()
        fake_model = MagicMock(name="loaded_model")
        fake_mlflow.sklearn.load_model.return_value = fake_model
        monkeypatch.setattr(mm_mod, "mlflow", fake_mlflow)

        mm.load_initial_model()

        fake_mlflow.sklearn.load_model.assert_called_once_with(
            model_uri="models:/pass_model@prod"
        )
        assert mm.model is fake_model
        assert mm._version == "2"

    def test_load_initial_model_skips_same_version(self, mm_and_client, monkeypatch):
        mm, client = mm_and_client
        mm._version = "2"
        client.get_model_version_by_alias.return_value.version = "2"

        fake_mlflow = MagicMock()
        monkeypatch.setattr(mm_mod, "mlflow", fake_mlflow)

        mm.load_initial_model()

        fake_mlflow.sklearn.load_model.assert_not_called()
        assert mm.model is None

    def test_predict_returns_list(self, mm_and_client):
        mm, _ = mm_and_client
        mm.model = MagicMock()
        mm.model.predict.return_value = np.array([1.5, 2.5])

        assert mm.predict(["abc", "123"]) == [1.5, 2.5]

    def test_predict_raises_when_model_not_loaded(self, mm_and_client):
        mm, _ = mm_and_client
        with pytest.raises(RuntimeError, match="не загружена"):
            mm.predict(["abc"])

    def test_poll_replaces_model_atomically(self, mm_and_client, monkeypatch):
        mm, client = mm_and_client
        mm._version = "1"
        client.get_model_version_by_alias.return_value.version = "2"

        fake_mlflow = MagicMock()
        new_model = MagicMock(name="new_model")
        fake_mlflow.pyfunc.load_model.return_value = new_model
        monkeypatch.setattr(mm_mod, "mlflow", fake_mlflow)

        # wait() при первом же вызове ставит стоп — цикл сделает ровно одну итерацию
        mm._stop_event.wait = lambda interval: mm._stop_event.set()

        mm._poll_mlflow(interval=0)

        fake_mlflow.pyfunc.load_model.assert_called_once_with(
            model_uri="models:/pass_model@prod"
        )
        assert mm.model is new_model
        assert mm._version == "2"

    def test_poll_failure_keeps_old_model(self, mm_and_client, monkeypatch, capsys):
        mm, _ = mm_and_client
        old_model = MagicMock(name="old_model")
        mm.model = old_model
        mm._version = "1"

        # версия изменилась, но скачивание падает — именно это ловит except в _poll_mlflow
        monkeypatch.setattr(mm, "_get_current_version", lambda: "2")
        fake_mlflow = MagicMock()
        fake_mlflow.pyfunc.load_model.side_effect = MlflowException(
            "download failed", error_code="INTERNAL_ERROR"
        )
        monkeypatch.setattr(mm_mod, "mlflow", fake_mlflow)

        mm._stop_event.wait = lambda interval: mm._stop_event.set()
        mm._poll_mlflow(interval=0)

        assert mm.model is old_model
        assert mm._version == "1"
        assert "Ошибка фонового обновления" in capsys.readouterr().out


    def test_start_background_polling_starts_daemon_thread(
        self, mm_and_client, monkeypatch
    ):
        mm, _ = mm_and_client
        thread_cls = MagicMock()
        monkeypatch.setattr(mm_mod.threading, "Thread", thread_cls)

        mm.start_background_polling()

        thread_cls.assert_called_once()
        kwargs = thread_cls.call_args.kwargs
        assert kwargs["daemon"] is True
        assert kwargs["target"] == mm._poll_mlflow
        thread_cls.return_value.start.assert_called_once_with()


class TestMlflowClientFactory:
    def test_sets_env_and_creates_client(self, monkeypatch):
        for name in (
            "MLFLOW_TRACKING_USERNAME",
            "MLFLOW_TRACKING_PASSWORD",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "MLFLOW_S3_ENDPOINT_URL",
        ):
            monkeypatch.delenv(name, raising=False)

        client_cls = MagicMock()
        monkeypatch.setattr(mm_mod, "MlflowClient", client_cls)

        config = {
            "TRACKING_URI": "http://mlflow:5000",
            "TRACKING_USERNAME": "user",
            "TRACKING_PASSWORD": "pass",
            "ACCESS_KEY_ID": "key",
            "SECRET_ACCESS_KEY": "secret",
            "S3_ENDPOINT_URL": "http://s3:9000",
        }
        client = ModelManager.get_mlflow_client(config=config)

        assert client is client_cls.return_value
        assert os.environ["MLFLOW_TRACKING_USERNAME"] == "user"
        assert os.environ["MLFLOW_TRACKING_PASSWORD"] == "pass"
        assert os.environ["AWS_ACCESS_KEY_ID"] == "key"
        assert os.environ["AWS_SECRET_ACCESS_KEY"] == "secret"
        assert os.environ["MLFLOW_S3_ENDPOINT_URL"] == "http://s3:9000"
        client_cls.assert_called_once_with(
            tracking_uri="http://mlflow:5000",
            registry_uri="http://mlflow:5000",
        )

    def test_skips_missing_credentials(self, monkeypatch):
        for name in (
            "MLFLOW_TRACKING_USERNAME",
            "MLFLOW_TRACKING_PASSWORD",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "MLFLOW_S3_ENDPOINT_URL",
        ):
            monkeypatch.delenv(name, raising=False)

        client_cls = MagicMock()
        monkeypatch.setattr(mm_mod, "MlflowClient", client_cls)

        ModelManager.get_mlflow_client(config={"TRACKING_URI": "http://x:5000"})

        for name in (
            "MLFLOW_TRACKING_USERNAME",
            "MLFLOW_TRACKING_PASSWORD",
            "AWS_ACCESS_KEY_ID",
            "MLFLOW_S3_ENDPOINT_URL",
        ):
            assert name not in os.environ


# ---------------------------------------------------------------------------
# services/trigger_pipeline.py
# ---------------------------------------------------------------------------


@pytest.fixture
def tp_and_mocks(monkeypatch):
    gitlab_cls = MagicMock()
    monkeypatch.setattr(tp_mod, "Gitlab", gitlab_cls)
    project = MagicMock()
    project.id = 42
    gitlab_cls.return_value.projects.get.return_value = project
    logger = MagicMock()

    config = {
        "URL": "https://gitlab.example.com",
        "TOKEN": "glpat-123",
        "PROJECT": "42",
        "TRIGGER": "trigger-token",
    }
    tp = TriggerPipeline(config=config, logger=logger)
    return tp, gitlab_cls, project, logger


class TestTriggerPipeline:
    def test_init_connects_and_loads_project(self, tp_and_mocks):
        tp, gitlab_cls, project, logger = tp_and_mocks

        gitlab_cls.assert_called_once_with(
            url="https://gitlab.example.com",
            private_token="glpat-123",
        )
        gitlab_cls.return_value.projects.get.assert_called_once_with("42")
        assert tp.project is project
        assert tp.trigger_token == "trigger-token"
        logger.info.assert_called_once()
        assert "42" in logger.info.call_args.args[0]

    def test_init_without_logger_silent(self, monkeypatch):
        gitlab_cls = MagicMock()
        monkeypatch.setattr(tp_mod, "Gitlab", gitlab_cls)
        gitlab_cls.return_value.projects.get.return_value = MagicMock(id=1)

        tp = TriggerPipeline(
            config={
                "URL": "https://gitlab.example.com",
                "TOKEN": "t",
                "PROJECT": "1",
                "TRIGGER": "tok",
            },
            logger=None,
        )

        assert tp.project is gitlab_cls.return_value.projects.get.return_value

    def test_start_trigger_calls_project(self, tp_and_mocks):
        tp, _, project, logger = tp_and_mocks
        pipeline = MagicMock(name="pipeline")
        project.trigger_pipeline.return_value = pipeline

        logger.info.reset_mock()  # не считаем лог из __init__

        result = tp.start_trigger("https://example.com/data.parquet", ref="develop")

        assert result is pipeline
        project.trigger_pipeline.assert_called_once_with(
            ref="develop",
            token="trigger-token",
            variables={"DATA_URL": "https://example.com/data.parquet"},
        )
        logger.info.assert_called_once()

    def test_start_trigger_default_ref_main(self, tp_and_mocks):
        tp, _, project, _ = tp_and_mocks

        tp.start_trigger("https://example.com/data.parquet")

        assert project.trigger_pipeline.call_args.kwargs["ref"] == "main"

    def test_get_gitlab_static(self, monkeypatch):
        gitlab_cls = MagicMock()
        monkeypatch.setattr(tp_mod, "Gitlab", gitlab_cls)

        gl = TriggerPipeline.get_gitlab(
            {"URL": "https://gl.example.com", "TOKEN": "tok"}
        )

        assert gl is gitlab_cls.return_value
        gitlab_cls.assert_called_once_with(
            url="https://gl.example.com", private_token="tok"
        )


# ---------------------------------------------------------------------------
# main.py: wiring и lifespan
# ---------------------------------------------------------------------------


class TestAppWiring:
    @staticmethod
    def _patch_lifespan(monkeypatch):
        mm_instance = MagicMock(name="model_manager")
        mm_cls = MagicMock(return_value=mm_instance)
        tp_cls = MagicMock(return_value=MagicMock(name="trigger_pipeline"))
        monkeypatch.setattr(main_mod, "ModelManager", mm_cls)
        monkeypatch.setattr(main_mod, "TriggerPipeline", tp_cls)
        return mm_cls, mm_instance, tp_cls

    def test_routers_registered(self, monkeypatch):
        self._patch_lifespan(monkeypatch)

        paths = set(main_mod.ml_app.openapi()["paths"].keys())

        assert "/predict/" in paths
        assert "/trigger/" in paths

    def test_predict_endpoint_end_to_end(self, monkeypatch):
        """Живой запрос к ml_app через реальный lifespan с моками."""
        _, mm_instance, _ = self._patch_lifespan(monkeypatch)
        mm_instance.predict.return_value = [0.5]

        with TestClient(main_mod.ml_app) as client:
            resp = client.post("/predict/", json={"Password": ["abc"]})

        assert resp.status_code == 200
        assert resp.json() == {"Times": [0.5]}
