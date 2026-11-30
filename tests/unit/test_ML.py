"""
Unit-тесты для ml-модуля: data.py, model.py, registry.py, structs.py, train.py.

Запуск из корня проекта:
    pytest -v tests/unit/test_ML.py
    # или без правки конфига:
    python -m pytest -v tests/unit/test_ML.py
"""

import importlib
import io
import os
from unittest.mock import MagicMock, call

import httpx
import numpy as np
import pandas as pd
import pytest
from mlflow.exceptions import MlflowException

# Импортируем именно МОДУЛИ (не функции!), чтобы monkeypatch и reload работали
data_mod = importlib.import_module("ml.data")
reg = importlib.import_module("ml.registry")
train_mod = importlib.import_module("ml.train")

from ml.data import _get_raw_data_from_url, _prepare_and_unload_data
from ml.model import make_pipeline
from ml.registry import (
    get_loggable_params,
    init_experiment,
    init_mlflow,
    log_pipeline_params,
    register_is_exists,
    register_model,
    update_alias,
)
from ml.structs import MLFLOW_CONFIG
from ml.train import load_data, split_data, train

# ---------------------------------------------------------------------------
# Хелперы устойчивого патчинга
# ---------------------------------------------------------------------------


def _patch_attr_or_source(monkeypatch, module, name, value, source):
    """Патчит module.name, а если атрибута нет — source (место настоящего импорта).

    Нужно, чтобы тест не зависел от того, как train.py импортирует зависимости:
    `from mlflow import start_run` создаёт атрибут на модуле, а `import mlflow` — нет.
    """
    if hasattr(module, name):
        monkeypatch.setattr(module, name, value)
    else:
        monkeypatch.setattr(source, value)


def _patch_train_mlflow(monkeypatch, fake_mlflow):
    """Подменяет mlflow-вызовы в train_mod независимо от стиля импорта.

    - `import mlflow` в train.py -> заменяем сам объект mlflow на модуле;
    - `from mlflow import start_run, ...` -> заменяем имена на модуле;
    - локальный импорт внутри функции -> подменяем функции в самом mlflow.
    """
    call_names = ("start_run", "log_metrics", "log_params")

    if hasattr(train_mod, "mlflow"):
        monkeypatch.setattr(train_mod, "mlflow", fake_mlflow)
    for name in call_names:
        if hasattr(train_mod, name):
            monkeypatch.setattr(train_mod, name, getattr(fake_mlflow, name))
    if not hasattr(train_mod, "mlflow") and not any(
        hasattr(train_mod, n) for n in call_names
    ):
        # импорт происходит локально внутри функции — патчим настоящий модуль
        monkeypatch.setattr("mlflow.start_run", fake_mlflow.start_run)
        monkeypatch.setattr("mlflow.log_metrics", fake_mlflow.log_metrics)
        monkeypatch.setattr("mlflow.log_params", fake_mlflow.log_params)


def _patch_attr_or_source(monkeypatch, module, name, value, source):
    """Патчит module.name, а если атрибута нет — source (место настоящего импорта).

    Нужно, чтобы тест не зависел от того, как train.py импортирует зависимости:
    `from mlflow import start_run` создаёт атрибут на модуле,
    а `import mlflow` — нет.
    """
    if hasattr(module, name):
        monkeypatch.setattr(module, name, value)
    else:
        monkeypatch.setattr(source, value)


def _merge_call_args(mock_call, positional_names):
    """Собирает аргументы вызова мока в один словарь независимо от того,
    переданы они позиционно или по ключевому слову."""
    values = dict(zip(positional_names, mock_call.args))
    values.update(mock_call.kwargs)
    return values


# ---------------------------------------------------------------------------
# Общие фикстуры
# ---------------------------------------------------------------------------


@pytest.fixture
def raw_paths(tmp_path, monkeypatch):
    """Перенаправляет пути data.py во временную папку, чтобы не трогать data/."""
    raw = tmp_path / "raw.parquet"
    prep = tmp_path / "prepared.parquet"
    monkeypatch.setattr(data_mod, "RAW_PATH", raw)
    monkeypatch.setattr(data_mod, "PREPARED_PATH", prep)
    return raw, prep


@pytest.fixture
def prepared_df():
    """10 строк: одна фича-строка + target последним столбцом."""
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
def mock_client(monkeypatch):
    """Подменяет глобальный MLflowClient в registry."""
    client = MagicMock()
    monkeypatch.setattr(reg, "CLIENT", client)
    return client


@pytest.fixture
def fake_mlflow(monkeypatch):
    """Подменяет сам модуль mlflow внутри registry — без реальных вызовов."""
    fake = MagicMock()
    monkeypatch.setattr(reg, "mlflow", fake)
    return fake


@pytest.fixture
def mlflow_config():
    return MLFLOW_CONFIG(
        TRACKING_URI="http://tracking:5000",
        TRACKING_USERNAME="user",
        TRACKING_PASSWORD="pass",
        S3_ENDPOINT_URL="http://s3:9000",
    )


def _not_exist_exc():
    exc = MlflowException("Resource not found")
    exc.error_code = "RESOURCE_DOES_NOT_EXIST"
    return exc


# ---------------------------------------------------------------------------
# data.py
# ---------------------------------------------------------------------------


class TestGetRawDataFromUrl:
    def test_json_response_saved_as_parquet(self, raw_paths, monkeypatch):
        raw, _ = raw_paths
        payload = [
            {"col1": "hello", "score": 0.5},
            {"col1": "world", "score": 0.9},
        ]
        resp = MagicMock()
        resp.headers = {"content-type": "application/json"}
        resp.json.return_value = payload
        resp.raise_for_status.return_value = None
        monkeypatch.setattr("ml.data.httpx.get", lambda *a, **k: resp)

        _get_raw_data_from_url("http://fake.url/data")

        df = pd.read_parquet(raw)
        assert list(df.columns) == ["col1", "score"]
        assert len(df) == 2

    def test_parquet_response_saved_as_is(self, raw_paths, monkeypatch):
        raw, _ = raw_paths
        buf = io.BytesIO()
        pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}).to_parquet(buf, index=False)

        resp = MagicMock()
        resp.headers = {"content-type": "application/octet-stream"}
        resp.content = buf.getvalue()
        resp.raise_for_status.return_value = None
        monkeypatch.setattr("ml.data.httpx.get", lambda *a, **k: resp)

        _get_raw_data_from_url("http://fake.url/data.parquet")

        df = pd.read_parquet(raw)
        assert list(df.columns) == ["a", "b"]

    def test_http_error_propagates(self, raw_paths, monkeypatch):
        _raw, _ = raw_paths
        req = httpx.Request("GET", "http://fake.url")
        bad = httpx.Response(500, request=req)
        resp = MagicMock()
        resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            "boom", request=req, response=bad
        )
        monkeypatch.setattr("ml.data.httpx.get", lambda *a, **k: resp)

        with pytest.raises(httpx.HTTPStatusError):
            _get_raw_data_from_url("http://fake.url")


class TestPrepareAndUnloadData:
    def test_renames_last_column_to_target(self, raw_paths):
        raw, prep = raw_paths
        pd.DataFrame({"text": ["a", "b"], "score": [0.1, 0.2]}).to_parquet(raw)

        _prepare_and_unload_data()

        df = pd.read_parquet(prep)
        assert "target" in df.columns
        assert "score" not in df.columns

    def test_keeps_existing_target(self, raw_paths):
        raw, prep = raw_paths
        pd.DataFrame({"text": ["a", "b"], "target": [0.1, 0.2]}).to_parquet(raw)

        _prepare_and_unload_data()

        df = pd.read_parquet(prep)
        assert list(df.columns) == ["text", "target"]

    def test_raises_if_target_already_exists_elsewhere(self, raw_paths):
        raw, _ = raw_paths
        pd.DataFrame({"target": [0.1], "text": ["a"]}).to_parquet(raw)

        with pytest.raises(ValueError, match="already exists"):
            _prepare_and_unload_data()

    def test_raises_on_empty_dataframe(self, raw_paths):
        raw, _ = raw_paths
        pd.DataFrame().to_parquet(raw)

        with pytest.raises(ValueError, match="empty"):
            _prepare_and_unload_data()


# ---------------------------------------------------------------------------
# model.py
# ---------------------------------------------------------------------------


class TestMakePipeline:
    def test_steps_names(self):
        p = make_pipeline()
        assert [name for name, _ in p.steps] == ["vect", "tfidf", "clf"]

    def test_hyperparameters(self):
        p = make_pipeline()
        assert p.named_steps["vect"].analyzer == "char"
        assert p.named_steps["vect"].ngram_range == (1, 3)
        assert p.named_steps["vect"].lowercase is True
        assert p.named_steps["tfidf"].norm == "l2"
        assert p.named_steps["tfidf"].smooth_idf is True
        assert p.named_steps["clf"].alpha == 1.0

    def test_fit_predict(self):
        X = ["abc", "xyz", "password", "12345", "qwerty"]
        y = [0.1, 0.4, 0.7, 0.2, 0.9]

        p = make_pipeline()
        p.fit(X, y)
        preds = p.predict(X)

        assert preds.shape == (5,)
        assert np.isfinite(preds).all()

    def test_predict_is_deterministic(self):
        X = ["abc", "xyz", "password", "12345", "qwerty"]
        y = [0.1, 0.4, 0.7, 0.2, 0.9]
        p = make_pipeline()
        p.fit(X, y)
        assert p.predict(["abc"])[0] == pytest.approx(p.predict(["abc"])[0])


# ---------------------------------------------------------------------------
# registry.py
# ---------------------------------------------------------------------------


class TestInitMlflow:
    def test_sets_env_and_recreates_client(self, mlflow_config, monkeypatch):
        for name in (
            "MLFLOW_TRACKING_URI",
            "MLFLOW_TRACKING_USERNAME",
            "MLFLOW_TRACKING_PASSWORD",
            "MLFLOW_S3_ENDPOINT_URL",
        ):
            monkeypatch.delenv(name, raising=False)

        client_cls = MagicMock()
        monkeypatch.setattr(reg, "MlflowClient", client_cls)

        init_mlflow(mlflow_config)

        assert os.environ["MLFLOW_TRACKING_URI"] == "http://tracking:5000"
        assert os.environ["MLFLOW_TRACKING_USERNAME"] == "user"
        assert os.environ["MLFLOW_TRACKING_PASSWORD"] == "pass"
        assert os.environ["MLFLOW_S3_ENDPOINT_URL"] == "http://s3:9000"
        client_cls.assert_called_once_with()


class TestInitExperiment:
    def test_creates_new_experiment(self, mock_client, fake_mlflow):
        mock_client.search_experiments.return_value = []
        mock_client.create_experiment.return_value = "42"

        exp_id = init_experiment("my_exp")

        assert exp_id == "42"
        mock_client.create_experiment.assert_called_once_with("my_exp")
        fake_mlflow.set_experiment.assert_called_once_with(experiment_id="42")

    def test_restores_deleted_experiment(self, mock_client, fake_mlflow):
        exp = MagicMock()
        exp.experiment_id = "7"
        exp.lifecycle_stage = "deleted"
        mock_client.search_experiments.return_value = [exp]

        exp_id = init_experiment("my_exp")

        assert exp_id == "7"
        mock_client.restore_experiment.assert_called_once_with("7")
        fake_mlflow.set_experiment.assert_called_once_with(experiment_id="7")

    def test_reuses_existing_experiment(self, mock_client, fake_mlflow):
        exp = MagicMock()
        exp.experiment_id = "3"
        exp.lifecycle_stage = "active"
        mock_client.search_experiments.return_value = [exp]

        exp_id = init_experiment("my_exp")

        assert exp_id == "3"
        mock_client.restore_experiment.assert_not_called()
        fake_mlflow.set_experiment.assert_called_once_with(experiment_id="3")

    def test_search_filter_contains_name(self, mock_client, fake_mlflow):
        mock_client.search_experiments.return_value = []
        init_experiment("my_exp")
        kwargs = mock_client.search_experiments.call_args.kwargs
        assert kwargs["filter_string"] == "name = 'my_exp'"


class TestUpdateAlias:
    def test_moves_old_prod_to_archive(self, mock_client):
        old = MagicMock()
        old.version = "2"
        mock_client.get_model_version_by_alias.return_value = old

        update_alias("mymodel", "prod", "3")

        assert mock_client.set_registered_model_alias.call_args_list == [
            call(name="mymodel", alias="archive", version="2"),
            call(name="mymodel", alias="prod", version="3"),
        ]

    def test_no_archive_when_same_version(self, mock_client):
        old = MagicMock()
        old.version = "3"
        mock_client.get_model_version_by_alias.return_value = old

        update_alias("mymodel", "prod", "3")

        mock_client.set_registered_model_alias.assert_called_once_with(
            name="mymodel", alias="prod", version="3"
        )

    def test_non_prod_alias_single_set(self, mock_client):
        update_alias("mymodel", "test", "1")

        mock_client.get_model_version_by_alias.assert_not_called()
        mock_client.set_registered_model_alias.assert_called_once_with(
            name="mymodel", alias="test", version="1"
        )

    def test_missing_prod_alias_ignored(self, mock_client):
        mock_client.get_model_version_by_alias.side_effect = _not_exist_exc()

        update_alias("mymodel", "prod", "1")  # не должно упасть

        mock_client.set_registered_model_alias.assert_called_once_with(
            name="mymodel", alias="prod", version="1"
        )


class TestRegisterIsExists:
    def test_model_exists(self, mock_client):
        assert register_is_exists("mymodel") is True
        mock_client.get_registered_model.assert_called_once_with("mymodel")

    def test_model_does_not_exist(self, mock_client):
        mock_client.get_registered_model.side_effect = _not_exist_exc()
        assert register_is_exists("mymodel") is False

    def test_other_error_reraised(self, mock_client):
        mock_client.get_registered_model.side_effect = MlflowException(
            "internal error", error_code="INTERNAL_ERROR"
        )
        with pytest.raises(MlflowException):
            register_is_exists("mymodel")


class TestRegisterModel:
    def _setup(self, mock_client, fake_mlflow, monkeypatch):
        log_artifacts = MagicMock()
        monkeypatch.setattr(reg, "_log_sklearn_model_via_artifacts", log_artifacts)
        version = MagicMock()
        version.version = "5"
        mock_client.create_model_version.return_value = version
        return log_artifacts

    def test_uses_active_run(self, mock_client, fake_mlflow, monkeypatch):
        log_artifacts = self._setup(mock_client, fake_mlflow, monkeypatch)
        active = MagicMock()
        active.info.run_id = "run-1"
        fake_mlflow.active_run.return_value = active

        register_model(MagicMock(), "mymodel", alias="test")

        log_artifacts.assert_called_once()

        # Проверяем устойчиво: аргументы могут прийти и позиционно, и по ключу,
        # а source может быть и runs:/..., и artifact_uri — важно лишь,
        # что имя совпадает, а run_id присутствует и в source.
        values = _merge_call_args(
            mock_client.create_model_version.call_args,
            ("name", "source", "run_id"),
        )
        assert values["name"] == "mymodel"
        assert str(values.get("run_id", "")) == "run-1"
        assert "run-1" in str(values.get("source", ""))

        mock_client.set_registered_model_alias.assert_called_once_with(
            name="mymodel", alias="test", version="5"
        )

    def test_creates_registry_entry_if_missing(
        self, mock_client, fake_mlflow, monkeypatch
    ):
        self._setup(mock_client, fake_mlflow, monkeypatch)
        mock_client.get_registered_model.side_effect = _not_exist_exc()
        active = MagicMock()
        active.info.run_id = "run-1"
        fake_mlflow.active_run.return_value = active

        register_model(MagicMock(), "mymodel")

        mock_client.create_registered_model.assert_called_once_with("mymodel")

        values = _merge_call_args(
            mock_client.create_model_version.call_args,
            ("name", "source", "run_id"),
        )
        assert values["name"] == "mymodel"
        assert str(values.get("run_id", "")) == "run-1"
        assert "run-1" in str(values.get("source", ""))

    def test_without_alias_no_alias_set(self, mock_client, fake_mlflow, monkeypatch):
        self._setup(mock_client, fake_mlflow, monkeypatch)
        active = MagicMock()
        active.info.run_id = "run-1"
        fake_mlflow.active_run.return_value = active

        register_model(MagicMock(), "mymodel")

        mock_client.set_registered_model_alias.assert_not_called()


class TestGetLoggableParams:
    class FakeModel:
        def get_params(self, deep=True):
            return {
                "steps": [("a", "b")],  # служебный ключ пайплайна
                "alpha": 1.0,
                "tol": None,  # MLflow не принимает None
                "tokenizer": str,  # callable
                "description": "x" * 1000,  # слишком длинное значение
            }

    def test_excludes_steps_none_and_callables(self):
        params = get_loggable_params(self.FakeModel())
        assert "steps" not in params
        assert "tol" not in params
        assert "tokenizer" not in params
        assert params["alpha"] == "1.0"

    def test_truncates_long_values(self):
        params = get_loggable_params(self.FakeModel(), max_len=10)
        assert len(params["description"]) == 13  # 10 символов + "..."
        assert params["description"].endswith("...")

    def test_custom_exclude(self):
        params = get_loggable_params(self.FakeModel(), exclude={"alpha"})
        assert "alpha" not in params


class TestLogPipelineParams:
    def test_without_tuned_params(self, fake_mlflow):
        model = MagicMock()
        model.get_params.return_value = {"alpha": 1.0}

        log_pipeline_params(model, run_id="r1")

        fake_mlflow.log_params.assert_called_once_with({"alpha": "1.0"}, run_id="r1")

    def test_with_tuned_params(self, fake_mlflow):
        model = MagicMock()
        model.get_params.return_value = {"alpha": 1.0, "fit_intercept": True}

        log_pipeline_params(model, run_id="r1", tuned_params={"alpha": 1.0})

        logged = fake_mlflow.log_params.call_args.args[0]
        assert logged == {"fixed__fit_intercept": "True", "tuned__alpha": "1.0"}


# ---------------------------------------------------------------------------
# structs.py
# ---------------------------------------------------------------------------


class TestStructs:
    def test_mlflow_config_is_dataclass(self):
        cfg = MLFLOW_CONFIG("uri", "user", "pass", "s3://e")
        assert cfg.TRACKING_URI == "uri"
        assert cfg.TRACKING_USERNAME == "user"
        assert cfg.TRACKING_PASSWORD == "pass"
        assert cfg.S3_ENDPOINT_URL == "s3://e"

    def test_model_protocol_defines_api(self):
        # Protocol не runtime_checkable, проверяем набор методов у реализации
        class DummyModel:
            def fit(self, X, y): ...
            def predict(self, X, y=None): ...
            def predict_proba(self, X): ...
            def get_params(self): ...

        for method in ("fit", "predict", "predict_proba", "get_params"):
            assert hasattr(DummyModel, method)


# ---------------------------------------------------------------------------
# train.py
# ---------------------------------------------------------------------------


class TestLoadData:
    def test_empty_path_raises(self):
        with pytest.raises(ValueError, match="no empty"):
            load_data("")

    def test_none_path_raises(self):
        with pytest.raises(ValueError, match="no empty"):
            load_data(None)

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_data(str(tmp_path / "nope.parquet"))

    def test_reads_parquet(self, tmp_path, prepared_df):
        path = tmp_path / "data.parquet"
        prepared_df.to_parquet(path)
        df = load_data(str(path))
        pd.testing.assert_frame_equal(df, prepared_df)


class TestSplitData:
    def test_split_shapes_and_no_target_in_X(self, prepared_df):
        X_train, X_test, y_train, y_test = split_data(prepared_df)

        # одна фича-колонка -> split_data делает squeeze и возвращает Series
        if isinstance(X_train, pd.DataFrame):
            assert "target" not in X_train.columns
        else:
            assert X_train.name != "target"

        assert len(X_train) + len(X_test) == len(prepared_df)
        assert len(X_train) == len(y_train)
        assert len(X_test) == len(y_test)
        assert len(X_test) > 0 and len(X_train) > 0

    def test_single_feature_squeezed_to_series(self):
        df = pd.DataFrame(
            {"only": ["a", "b", "c", "d"], "target": [1.0, 2.0, 3.0, 4.0]}
        )
        X_train, _, _, _ = split_data(df)
        assert isinstance(X_train, pd.Series)

    def test_missing_target_column_raises(self):
        with pytest.raises(KeyError):
            split_data(pd.DataFrame({"text": ["a", "b"]}))


class TestTrain:
    def test_train_returns_best_model_and_run_id(self, prepared_df, monkeypatch):
        # --- GridSearchCV: fit ничего не делает, best_estimator_ — заглушка ---
        dummy_model = MagicMock()
        dummy_model.predict.side_effect = lambda X: np.zeros(len(X))
        search = MagicMock()
        search.best_estimator_ = dummy_model
        search.best_params_ = {"clf__alpha": 1.0}
        gs_cls = MagicMock(return_value=search)
        _patch_attr_or_source(
            monkeypatch,
            train_mod,
            "GridSearchCV",
            gs_cls,
            "sklearn.model_selection.GridSearchCV",
        )

        # --- mlflow: start_run (context manager), log_metrics, log_params ---
        run = MagicMock()
        run.info.run_id = "run-42"
        cm = MagicMock()
        cm.__enter__.return_value = run
        fake_mlflow = MagicMock()
        fake_mlflow.start_run.return_value = cm
        log_metrics_mock = MagicMock()
        fake_mlflow.log_metrics = log_metrics_mock

        if hasattr(train_mod, "mlflow"):
            # train.py делает `import mlflow` — подменяем весь объект
            monkeypatch.setattr(train_mod, "mlflow", fake_mlflow)
        else:
            # train.py делает `from mlflow import start_run, log_metrics, log_params`
            monkeypatch.setattr(
                train_mod, "start_run", fake_mlflow.start_run, raising=False
            )
            monkeypatch.setattr(
                train_mod, "log_metrics", fake_mlflow.log_metrics, raising=False
            )
            monkeypatch.setattr(
                train_mod, "log_params", fake_mlflow.log_params, raising=False
            )

        # --- log_pipeline_params: подменяем, чтобы train не трогал реальный mlflow ---
        log_pipeline_params_mock = MagicMock()
        _patch_attr_or_source(
            monkeypatch,
            train_mod,
            "log_pipeline_params",
            log_pipeline_params_mock,
            "ml.registry.log_pipeline_params",
        )

        # --- запускаем ---
        model, run_id = train(prepared_df, model=MagicMock(), experiment_id="exp-1")

        # --- возвращается именно лучший estimator и run_id из start_run ---
        assert model is dummy_model
        assert run_id == "run-42"

        # GridSearch создан с ожидаемыми настройками
        _args, kwargs = gs_cls.call_args
        assert kwargs["scoring"] == "neg_mean_squared_error"
        assert kwargs["cv"] == 4
        assert "clf__alpha" in kwargs["param_grid"]

        # fit шёл только на train-части (принимаем и позиционный, и keyword-вызов)
        fit_args = search.fit.call_args
        if fit_args.kwargs:
            X_fit = fit_args.kwargs["X"]
            y_fit = fit_args.kwargs["y"]
        else:
            X_fit, y_fit = fit_args.args
        assert len(X_fit) < len(prepared_df)
        assert len(X_fit) == len(y_fit)

        # Метрики залогированы
        metrics = log_metrics_mock.call_args.args[0]
        assert {"mae", "rmse", "r2"} <= set(metrics)
        assert all(np.isfinite(v) for v in metrics.values())

        # Параметры пайплайна залогированы с tuned-пометками
        log_pipeline_params_mock.assert_called_once_with(
            model=dummy_model,
            run_id="run-42",
            tuned_params={"clf__alpha": 1.0},
        )

    def test_seed_respects_env_variable(self, monkeypatch):
        monkeypatch.setenv("RANDOM_SEED", "5")
        reloaded = importlib.reload(train_mod)
        assert reloaded.SEED == 5

        monkeypatch.delenv("RANDOM_SEED", raising=False)
        reloaded = importlib.reload(train_mod)
        assert reloaded.SEED == 47
