"""
Интеграционные тесты ml-модуля: реальное обучение, реальный локальный MLflow
(file-store), реальный реестр моделей и загрузка через ModelManager.
Внешний мир не нужен: MLflow живёт в tmp_path, данные отдаются локальным
HTTP-сервером.

Запуск из корня проекта:
    python -m pytest -v tests/integration/test_integration_ml.py
"""

import importlib
import io
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

data_mod = importlib.import_module("ml.data")

from app.services.model_manager import ModelManager
from ml.data import _get_raw_data_from_url, _prepare_and_unload_data
from ml.model import make_pipeline
from ml.registry import init_experiment, init_mlflow, register_model
from ml.structs import MLFLOW_CONFIG
from ml.train import load_data, split_data, train


@pytest.fixture
def raw_paths(tmp_path, monkeypatch):
    raw = tmp_path / "raw.parquet"
    prep = tmp_path / "prepared.parquet"
    monkeypatch.setattr(data_mod, "RAW_PATH", raw)
    monkeypatch.setattr(data_mod, "PREPARED_PATH", prep)
    return raw, prep


@pytest.fixture
def prepared_df():
    return pd.DataFrame(
        {
            "text": [
                "abc",
                "defgh",
                "xy",
                "longer",
                "pass",
                "word",
                "z",
                "abcd",
                "ef",
                "ghij",
            ],
            "target": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        }
    )


@pytest.fixture
def local_mlflow(tmp_path, monkeypatch):
    """Реальный MLflow с sqlite-бэкендом в tmp_path — сервер не нужен.

    FileStore в новых версиях MLflow заблокирован (maintenance mode),
    поэтому используем рекомендованный sqlite: тот же API, реальный реестр.
    """
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    init_mlflow(
        MLFLOW_CONFIG(
            TRACKING_URI=uri,
            TRACKING_USERNAME="user",
            TRACKING_PASSWORD="pass",
            S3_ENDPOINT_URL="http://s3:9000",
        )
    )
    return uri


@pytest.fixture
def parquet_server():
    """Локальный HTTP-сервер, отдающий реальный parquet — настоящий httpx.get."""
    buf = io.BytesIO()
    pd.DataFrame(
        {
            "text": [
                "abc",
                "defgh",
                "xy",
                "longer",
                "pass",
                "word",
                "z",
                "abcd",
                "ef",
                "ghij",
                "klm",
                "nop",
                "qrst",
                "uvwx",
                "yzab",
                "cdef",
                "ghij",
                "klmn",
                "opqr",
                "stuv",
            ],
            "score": np.linspace(0.0, 1.0, 20),
        }
    ).to_parquet(buf, index=False)
    payload = buf.getvalue()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("content-type", "application/octet-stream")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/data.parquet"
    server.shutdown()
    server.server_close()


class TestDataPipeline:
    def test_download_prepare_split(self, parquet_server, raw_paths):
        _raw, prep = raw_paths

        _get_raw_data_from_url(parquet_server)
        _prepare_and_unload_data()

        df = pd.read_parquet(prep)
        assert list(df.columns) == ["text", "target"]

        X_train, X_test, y_train, y_test = split_data(df)
        assert len(X_train) + len(X_test) == len(df)
        assert len(X_train) == len(y_train) and len(X_test) == len(y_test)


class TestTrainingWithRealMlflow:
    def test_train_logs_metrics_to_real_tracking(self, local_mlflow, prepared_df):
        exp_id = init_experiment("integration_train")

        _model, run_id = train(prepared_df, model=make_pipeline(), experiment_id=exp_id)

        client = MlflowClient(tracking_uri=local_mlflow)
        run = client.get_run(run_id)

        assert run.info.experiment_id == exp_id
        assert {"mae", "rmse", "r2"} <= set(run.data.metrics)
        assert all(np.isfinite(v) for v in run.data.metrics.values())
        assert len(run.data.params) > 0


class TestRegistryLoop:
    """Реальный реестр: регистрация версий и перезд alias'ов.

    Ветку «первая регистрация с alias=prod при его отсутствии» не проверяем:
    код ошибки, который отдаёт MLflow при отсутствующем alias, зависит от
    версии сервера. Вместо неё воспроизводим реальный жизненный цикл:
    версия уже в проде -> выходит новая -> prod переезжает, старая в archive.
    """

    def test_register_alias_and_archive(self, local_mlflow, prepared_df):
        exp_id = init_experiment("integration_registry")
        client = MlflowClient(tracking_uri=local_mlflow)

        # v1: регистрируем с alias="test" — этот путь не зависит от версии MLflow
        model1, run_id1 = train(
            prepared_df, model=make_pipeline(), experiment_id=exp_id
        )
        register_model(model1, "integration_model", alias="test", run_id=run_id1)

        # version в MLflow 2.x — str, в 3.x — int: сравниваем нормализованно
        assert (
            str(
                client.get_model_version_by_alias(
                    name="integration_model", alias="test"
                ).version
            )
            == "1"
        )

        # Считаем, что v1 уже в проде (как после реального деплоя)
        client.set_registered_model_alias(
            name="integration_model", alias="prod", version="1"
        )

        # v2: prod переезжает на новую версию, v1 уходит в archive
        model2, run_id2 = train(
            prepared_df, model=make_pipeline(), experiment_id=exp_id
        )
        register_model(model2, "integration_model", alias="prod", run_id=run_id2)

        assert (
            str(
                client.get_model_version_by_alias(
                    name="integration_model", alias="prod"
                ).version
            )
            == "2"
        )
        assert (
            str(
                client.get_model_version_by_alias(
                    name="integration_model", alias="archive"
                ).version
            )
            == "1"
        )


class TestFullLoop:
    """Капстоун: HTTP → parquet → prepare → train → registry → ModelManager."""

    def test_from_download_to_served_predictions(
        self, parquet_server, raw_paths, local_mlflow
    ):
        _raw, prep = raw_paths

        # 1. Данные приходят по HTTP (реальный httpx, локальный сервер)
        #    и готовятся в parquet
        _get_raw_data_from_url(parquet_server)
        _prepare_and_unload_data()
        df = load_data(str(prep))

        assert list(df.columns) == ["text", "target"]

        # 2. Обучение: реальный GridSearchCV, метрики уходят в реальный MLflow
        exp_id = init_experiment("integration_e2e")
        model, run_id = train(df, model=make_pipeline(), experiment_id=exp_id)

        # 3. Регистрация: run обучения уже завершён — register_model возобновляет
        #    его по run_id, докладывает артефакты и создаёт версию.
        #    alias="test" — путь, не зависящий от версии MLflow;
        #    prod ставим вручную, как после реального деплоя.
        register_model(model, "e2e_model", alias="test", run_id=run_id)

        client = MlflowClient(tracking_uri=local_mlflow)
        client.set_registered_model_alias(name="e2e_model", alias="prod", version="1")

        # 4. ModelManager подхватывает модель из реестра — как реальное
        #    приложение на старте
        mm = ModelManager(
            model_name="e2e_model",
            alias="prod",
            config={"TRACKING_URI": local_mlflow},
        )
        mm.load_initial_model()

        assert str(mm._version) == "1"
        assert mm.model is not None

        # 5. Предсказания через сервис совпадают с предсказаниями модели напрямую —
        #    значит, до /predict/ доехала именно та модель, что обучилась в шаге 2
        texts = ["password", "12345", "qwerty"]
        preds = mm.predict(texts)

        expected = model.predict(texts).tolist()
        assert len(preds) == 3
        assert all(isinstance(v, float) for v in preds)
        assert preds == expected
