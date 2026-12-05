"""
Интеграционные тесты app: реальное FastAPI-приложение с реальным lifespan,
настоящие ModelManager и TriggerPipeline, включая фоновый демон поллинга.
Замоканы только границы: MLflow-сервер, загрузчики моделей, GitLab.

Запуск из корня проекта:
    python -m pytest -v tests/integration/test_integration_app.py
"""

import importlib
import os
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from starlette.testclient import TestClient

mm_mod = importlib.import_module("app.services.model_manager")
tp_mod = importlib.import_module("app.services.trigger_pipeline")
main_mod = importlib.import_module("app.main")

from ml.model import make_pipeline  # реальный пайплайн из ML-части

ENV_KEYS = (
    "MLFLOW_TRACKING_URI",
    "MLFLOW_TRACKING_USERNAME",
    "MLFLOW_TRACKING_PASSWORD",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "MLFLOW_S3_ENDPOINT_URL",
)


@pytest.fixture
def clean_env():
    """ModelManager.get_mlflow_client пишет в os.environ напрямую —
    сохраняем и возвращаем значения, до которых monkeypatch не дотягивается."""
    saved = {k: os.environ.get(k) for k in ENV_KEYS}
    yield
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def _fitted_pipeline(offset: float = 0.0):
    """Настоящий пайплайн из ml.model, обученный на игрушечных данных.
    offset делает предсказания 'старой' и 'новой' моделей разными."""
    X = ["abc", "xyz", "password", "12345", "qwerty", "hello", "secure", "admin"]
    y = [v + offset for v in (0.1, 0.4, 0.7, 0.2, 0.9, 0.3, 0.5, 0.6)]
    p = make_pipeline()
    p.fit(X, y)
    return p


@pytest.fixture
def wired_app(monkeypatch, clean_env):
    client = MagicMock()
    client.get_model_version_by_alias.return_value.version = "1"
    monkeypatch.setattr(mm_mod, "MlflowClient", MagicMock(return_value=client))

    fake_mlflow = MagicMock()
    old_model = _fitted_pipeline(offset=0.0)
    fake_mlflow.sklearn.load_model.return_value = old_model
    fake_mlflow.pyfunc.load_model.return_value = old_model
    monkeypatch.setattr(mm_mod, "mlflow", fake_mlflow)

    gitlab_cls = MagicMock()
    project = MagicMock()
    project.id = 42
    gitlab_cls.return_value.projects.get.return_value = project
    monkeypatch.setattr(tp_mod, "Gitlab", gitlab_cls)

    with TestClient(main_mod.ml_app) as tc:
        yield SimpleNamespace(
            http=tc,
            model=main_mod.ml_app.state.model,
            mlflow_client=client,
            fake_mlflow=fake_mlflow,
            gitlab_project=project,
        )

    model = getattr(main_mod.ml_app.state, "model", None)
    if model is not None:
        model._stop_event.set()  # останавливаем фоновый демон после теста


class TestStartupAndPredict:
    def test_lifespan_loads_real_model_manager(self, wired_app):
        mm = wired_app.model
        assert isinstance(mm, mm_mod.ModelManager)
        assert mm._version == "1"
        assert mm.model is wired_app.fake_mlflow.sklearn.load_model.return_value

    def test_predict_endpoint_uses_loaded_model(self, wired_app):
        resp = wired_app.http.post(
            "/predict/", json={"Password": ["abc", "qwerty", "admin"]}
        )
        assert resp.status_code == 200
        times = resp.json()["Times"]
        assert len(times) == 3
        assert all(isinstance(t, float) for t in times)


class TestDaemon:
    """Демон поллинга: запускается в lifespan и работает в фоне."""

    def test_background_polling_started_by_lifespan(self, wired_app):
        mm = wired_app.model
        # lifespan запустил демон: стоп-событие не выставлено,
        # среди живых потоков есть демон
        assert not mm._stop_event.is_set()
        assert any(t.is_alive() and t.daemon for t in threading.enumerate())

    def test_first_poll_does_not_reload_same_version(self, wired_app):
        mm = wired_app.model
        same_model = mm.model

        # Демон опрашивает реестр: версия та же -> перезагрузки нет
        mm._stop_event.wait = lambda interval: mm._stop_event.set()
        mm._poll_mlflow(interval=0)

        assert mm.model is same_model
        assert mm._version == "1"
        wired_app.fake_mlflow.pyfunc.load_model.assert_not_called()


class TestHotReload:
    def test_background_poll_swaps_model_without_restart(self, wired_app):
        old_times = wired_app.http.post(
            "/predict/", json={"Password": ["password"]}
        ).json()["Times"]

        # В реестре появилась новая версия
        wired_app.mlflow_client.get_model_version_by_alias.return_value.version = "2"
        new_model = _fitted_pipeline(offset=5.0)
        wired_app.fake_mlflow.pyfunc.load_model.return_value = new_model

        mm = wired_app.model
        # wait() при первом же вызове ставит стоп — ровно одна итерация поллинга
        mm._stop_event.wait = lambda interval: mm._stop_event.set()
        mm._poll_mlflow(interval=0)

        assert mm._version == "2"
        new_times = wired_app.http.post(
            "/predict/", json={"Password": ["password"]}
        ).json()["Times"]
        assert new_times != old_times  # эндпоинт отдаёт предсказания новой модели


class TestTriggerFlow:
    def test_trigger_launches_real_pipeline_object(self, wired_app):
        resp = wired_app.http.post(
            "/trigger/", json={"data_url": "https://example.com/new.parquet"}
        )

        assert resp.status_code == 202
        body = resp.json()
        assert body["status"] == "ok"
        assert body["message"] == "Pipeline has been launched"

        # Фоновая задача отработала до возврата из post() —
        # реальный TriggerPipeline запустил пайплайн в (замоканом) GitLab
        kwargs = wired_app.gitlab_project.trigger_pipeline.call_args.kwargs
        assert kwargs["variables"] == {"DATA_URL": "https://example.com/new.parquet"}
        assert kwargs["token"] == main_mod.GITLAB_CONFIG["TRIGGER"]
        assert kwargs["ref"] == "develop"  # эндпоинт передаёт ветку явно
