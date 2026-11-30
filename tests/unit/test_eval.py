"""
Unit-тесты для validation-модуля: main.py, reports.py, tests.py, helpers.py.

Запуск из корня проекта:
    python -m pytest -v tests/unit/test_eval.py
"""

import importlib
import sys
from unittest.mock import MagicMock, call

import pandas as pd
import pytest
from evidently import DataDefinition, Dataset

# Импортируем именно МОДУЛИ (не функции!) — чтобы monkeypatch работал предсказуемо
main_mod = importlib.import_module("validation.main")
helpers_mod = importlib.import_module("validation.helpers")
reports_mod = importlib.import_module("validation.reports")
tests_mod = importlib.import_module("validation.tests")

from validation.helpers import _get_definition, load_data
from validation.main import main
from validation.reports import _ensure_dataset, run_drift, run_quality
from validation.tests import check_report

# ---------------------------------------------------------------------------
# Общие фикстуры
# ---------------------------------------------------------------------------


@pytest.fixture
def mixed_df():
    """Датасет со всеми тремя типами колонок: категориальной, числовой, датой."""
    return pd.DataFrame(
        {
            "text": ["abc", "def"],
            "value": [1.0, 2.5],
            "ts": pd.to_datetime(["2024-01-01", "2024-01-02"]),
        }
    )


@pytest.fixture
def two_files(tmp_path):
    """Реальные файлы на диске: main.py проверяет exists() до вызова load_data."""
    current = tmp_path / "current.parquet"
    reference = tmp_path / "golden.parquet"
    current.touch()
    reference.touch()
    return current, reference


@pytest.fixture
def golden_path(tmp_path, monkeypatch):
    """Подменяет GOLDEN_DATASET, чтобы дефолтный --reference_data не смотрел в data/."""
    ref = tmp_path / "golden.parquet"
    ref.touch()
    monkeypatch.setattr(main_mod, "GOLDEN_DATASET", ref)
    return ref


# ---------------------------------------------------------------------------
# helpers.py
# ---------------------------------------------------------------------------


class TestGetDefinition:
    def test_returns_data_definition(self, mixed_df):
        assert isinstance(_get_definition(mixed_df), DataDefinition)

    def test_empty_dataframe_gives_empty_lists(self):
        definition = _get_definition(pd.DataFrame())

        assert definition.categorical_columns == []
        assert definition.numerical_columns == []
        assert definition.datetime_columns == []

    def test_splits_columns_by_dtype(self, mixed_df):
        definition = _get_definition(mixed_df)

        assert definition.categorical_columns == ["text"]
        assert definition.numerical_columns == ["value"]
        assert definition.datetime_columns == ["ts"]

    def test_object_column_is_categorical(self):
        df = pd.DataFrame({"col": [1, 2, 3]})  # int -> Numerical
        assert _get_definition(df).numerical_columns == ["col"]


class TestLoadData:
    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="not found"):
            load_data(tmp_path / "nope.parquet")

    def test_returns_dataset_from_parquet(self, tmp_path, mixed_df):
        path = tmp_path / "data.parquet"
        mixed_df.to_parquet(path)

        dataset = load_data(path)

        assert isinstance(dataset, Dataset)

    def test_underlying_data_matches_file(self, tmp_path, mixed_df):
        path = tmp_path / "data.parquet"
        mixed_df.to_parquet(path)

        dataset = load_data(path)
        loaded = dataset.as_dataframe()  # API Evidently 0.7: as_dataframe(), не .data

        pd.testing.assert_frame_equal(loaded, mixed_df)


# ---------------------------------------------------------------------------
# tests.py
# ---------------------------------------------------------------------------


class TestCheckReport:
    @staticmethod
    def _report(tests):
        report = MagicMock()
        report.dict.return_value = {"tests": tests}
        return report

    def test_all_success_returns_true(self):
        report = self._report([{"status": "SUCCESS"}, {"status": "SUCCESS"}])
        assert check_report(report) is True

    def test_any_failure_returns_false(self):
        report = self._report([{"status": "SUCCESS"}, {"status": "FAIL"}])
        assert check_report(report) is False

    def test_error_status_returns_false(self):
        report = self._report([{"status": "ERROR"}])
        assert check_report(report) is False

    def test_empty_tests_returns_true(self):
        report = self._report([])
        assert check_report(report) is True

    def test_missing_tests_key_returns_true(self):
        report = MagicMock()
        report.dict.return_value = {}
        assert check_report(report) is True


# ---------------------------------------------------------------------------
# reports.py
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_ensure_dataset(monkeypatch):
    """Подменяет _ensure_dataset, чтобы не тратить время на реальный Evidently."""
    ds = MagicMock(name="dataset")
    ensure = MagicMock(return_value=ds)
    monkeypatch.setattr(reports_mod, "_ensure_dataset", ensure)
    return ensure, ds


def _patch_report_and_metrics(monkeypatch):
    """Мокает Report и все классы метрик: проверяем, ЧЕМ собирается отчёт.

    run() возвращает сам отчёт — так ведёт себя реальный Report в Evidently 0.7,
    поэтому моделируем это: report_instance.run.return_value = report_instance.
    """
    report_cls = MagicMock()
    report_instance = MagicMock()
    report_instance.run.return_value = report_instance
    report_cls.return_value = report_instance

    metric_mocks = {
        "ColumnCount": MagicMock(),
        "DatasetMissingValueCount": MagicMock(),
        "DuplicatedRowCount": MagicMock(),
        "DatasetCorrelations": MagicMock(),
    }
    monkeypatch.setattr(reports_mod, "Report", report_cls)
    for name, metric_mock in metric_mocks.items():
        monkeypatch.setattr(reports_mod, name, metric_mock)

    # lt вызывается дважды: для пропусков и дубликатов
    monkeypatch.setattr(reports_mod, "eq", MagicMock(return_value="EQ2"))
    monkeypatch.setattr(reports_mod, "lt", MagicMock(side_effect=["LT1", "LT2"]))

    return report_cls, report_instance, metric_mocks


class TestEnsureDataset:
    def test_dataframe_wrapped_into_dataset(self, mixed_df):
        _get_definition(mixed_df)

        dataset = _ensure_dataset(mixed_df)

        assert isinstance(dataset, Dataset)

    def test_dataset_passes_through(self):
        ds = MagicMock(spec=Dataset)
        assert _ensure_dataset(ds) is ds

    def test_invalid_type_raises(self):
        with pytest.raises(TypeError, match="must be DataFrame or Dataset"):
            _ensure_dataset([1, 2, 3])


class TestRunQuality:
    def test_report_built_with_expected_metrics(self, mock_ensure_dataset, monkeypatch):
        report_cls, report_instance, metric_mocks = _patch_report_and_metrics(
            monkeypatch
        )

        result = run_quality("raw-input")

        assert result is report_instance
        assert report_cls.call_args.kwargs["include_tests"] is True
        for metric_mock in metric_mocks.values():
            metric_mock.assert_called_once()
        mock_ensure_dataset[0].assert_called_once_with("raw-input")
        report_instance.run.assert_called_once_with(current_data=mock_ensure_dataset[1])

    def test_metric_thresholds(self, mock_ensure_dataset, monkeypatch):
        _report_cls, _report_instance, metric_mocks = _patch_report_and_metrics(
            monkeypatch
        )

        run_quality("raw-input")

        assert metric_mocks["ColumnCount"].call_args.kwargs["tests"] == ["EQ2"]
        assert metric_mocks["DatasetMissingValueCount"].call_args.kwargs[
            "share_tests"
        ] == ["LT1"]
        assert metric_mocks["DuplicatedRowCount"].call_args.kwargs["share_tests"] == [
            "LT2"
        ]
        # DatasetCorrelations создаётся без тестов
        assert metric_mocks["DatasetCorrelations"].call_args.kwargs == {}

    def test_dataframe_input_wrapped(self, mock_ensure_dataset, monkeypatch):
        _report_cls, _report_instance, _ = _patch_report_and_metrics(monkeypatch)

        run_quality("raw-input")

        mock_ensure_dataset[0].assert_called_once_with("raw-input")


class TestRunDrift:
    def test_report_built_with_drift_preset(self, mock_ensure_dataset, monkeypatch):
        ensure, _ = mock_ensure_dataset
        cur_ds, ref_ds = MagicMock(name="cur"), MagicMock(name="ref")
        ensure.side_effect = [
            cur_ds,
            ref_ds,
        ]  # первый вызов — current, второй — reference

        preset_cls = MagicMock()
        preset_cls.return_value = MagicMock(name="preset")
        report_cls = MagicMock()
        report_instance = MagicMock()
        report_instance.run.return_value = report_instance
        report_cls.return_value = report_instance

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(reports_mod, "DataDriftPreset", preset_cls)
            mp.setattr(reports_mod, "Report", report_cls)
            result = run_drift("cur", "ref")

        assert result is report_instance
        preset_cls.assert_called_once_with(
            drift_share=0.3,
            cat_method="hellinger",
            cat_threshold=0.1,
        )
        assert report_cls.call_args.args == ([preset_cls.return_value],)
        assert report_cls.call_args.kwargs["include_tests"] is True
        report_instance.run.assert_called_once_with(
            current_data=cur_ds, reference_data=ref_ds
        )


# ---------------------------------------------------------------------------
# main.py
# ---------------------------------------------------------------------------


class TestMain:
    def _patch_pipeline(self, monkeypatch, quality_ok, drift_ok):
        cur_ds = MagicMock(name="current_dataset")
        ref_ds = MagicMock(name="reference_dataset")
        load_data_mock = MagicMock(side_effect=[cur_ds, ref_ds])
        quality_mock = MagicMock(return_value=MagicMock(name="quality_report"))
        drift_mock = MagicMock(return_value=MagicMock(name="drift_report"))
        check_mock = MagicMock(side_effect=[quality_ok, drift_ok])

        monkeypatch.setattr(main_mod, "load_data", load_data_mock)
        monkeypatch.setattr(main_mod, "run_quality", quality_mock)
        monkeypatch.setattr(main_mod, "run_drift", drift_mock)
        monkeypatch.setattr(main_mod, "check_report", check_mock)
        return load_data_mock, quality_mock, drift_mock, check_mock, cur_ds, ref_ds

    def test_all_checks_passed_returns_zero(self, monkeypatch, two_files, capsys):
        current, reference = two_files
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "main.py",
                "--current_data",
                str(current),
                "--reference_data",
                str(reference),
            ],
        )
        self._patch_pipeline(monkeypatch, quality_ok=True, drift_ok=True)

        code = main()

        assert code == 0
        out = capsys.readouterr().out
        assert "Quality check: ✅ PASSED" in out
        assert "Drift check:   ✅ PASSED" in out
        assert "Все проверки пройдены" in out

    def test_failed_quality_returns_one(self, monkeypatch, two_files, capsys):
        current, reference = two_files
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "main.py",
                "--current_data",
                str(current),
                "--reference_data",
                str(reference),
            ],
        )
        self._patch_pipeline(monkeypatch, quality_ok=False, drift_ok=True)

        code = main()

        assert code == 1
        captured = capsys.readouterr()  # один вызов: повторный вернул бы пустой буфер
        assert "Пайплайн остановлен" in captured.err
        assert "Quality check: ❌ FAILED" in captured.out

    def test_failed_drift_returns_one(self, monkeypatch, two_files):
        current, reference = two_files
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "main.py",
                "--current_data",
                str(current),
                "--reference_data",
                str(reference),
            ],
        )
        self._patch_pipeline(monkeypatch, quality_ok=True, drift_ok=False)

        assert main() == 1

    def test_missing_current_file_returns_one_without_loading(
        self, monkeypatch, tmp_path, golden_path
    ):
        monkeypatch.setattr(
            sys,
            "argv",
            ["main.py", "--current_data", str(tmp_path / "ghost.parquet")],
        )
        load_data_mock = self._patch_pipeline(monkeypatch, True, True)[0]

        code = main()

        assert code == 1
        load_data_mock.assert_not_called()

    def test_missing_reference_file_returns_one(self, monkeypatch, tmp_path, two_files):
        current, _ = two_files
        missing_ref = tmp_path / "absent.parquet"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "main.py",
                "--current_data",
                str(current),
                "--reference_data",
                str(missing_ref),
            ],
        )
        load_data_mock = self._patch_pipeline(monkeypatch, True, True)[0]

        assert main() == 1
        load_data_mock.assert_not_called()

    def test_default_reference_from_golden_dataset(
        self, monkeypatch, two_files, golden_path
    ):
        current, _ = two_files
        monkeypatch.setattr(sys, "argv", ["main.py", "--current_data", str(current)])
        (load_data_mock, quality_mock, drift_mock, check_mock, cur_ds, ref_ds) = (
            self._patch_pipeline(monkeypatch, True, True)
        )

        code = main()

        assert code == 0
        # reference загрузили из GOLDEN_DATASET, который мы подменили
        assert load_data_mock.call_args_list == [
            call(current),
            call(golden_path),
        ]
        quality_mock.assert_called_once_with(cur_ds)
        drift_mock.assert_called_once_with(cur_ds, ref_ds)
        # check_report вызван для обоих отчётов по порядку
        assert check_mock.call_args_list == [
            call(quality_mock.return_value),
            call(drift_mock.return_value),
        ]
