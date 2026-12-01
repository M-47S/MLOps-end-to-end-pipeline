"""
Интеграционные тесты validation-модуля: реальные Evidently, реальные parquet-файлы
и полный сценарий main() (как его вызовет CI).

Запуск из корня проекта:
    python -m pytest -v tests/integration/test_integration_eval.py
"""

import sys

import numpy as np
import pandas as pd
import pytest

from validation.helpers import load_data
from validation.main import main as validation_main
from validation.reports import run_drift, run_quality
from validation.tests import check_report

GOLDEN_TEXT_POOL = ["alpha", "beta", "gamma", "delta"]


def make_df(seed, text_pool=GOLDEN_TEXT_POOL, low=0.0, high=1.0, n=400):
    """Датасет с ровно двумя колонками (ColumnCount eq(2)): категориальная + числовая."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "text": rng.choice(text_pool, size=n),
            "target": rng.uniform(low, high, size=n),
        }
    )


@pytest.fixture
def golden_path(tmp_path):
    path = tmp_path / "golden.parquet"
    make_df(seed=0).to_parquet(path)
    return path


class TestValidationPipeline:
    def test_identical_distribution_passes(
        self, tmp_path, golden_path, monkeypatch, capsys
    ):
        current_path = tmp_path / "current.parquet"
        make_df(seed=100).to_parquet(current_path)  # то же распределение, другой seed

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "main.py",
                "--current_data",
                str(current_path),
                "--reference_data",
                str(golden_path),
            ],
        )

        code = validation_main()

        out = capsys.readouterr().out
        assert code == 0
        assert "✅ Все проверки пройдены" in out
        assert "❌" not in out

    def test_drift_fails_pipeline(self, tmp_path, golden_path, monkeypatch, capsys):
        current_path = tmp_path / "current.parquet"
        # Обе колонки уехали: текст из другого пула, target из другого диапазона —
        # дрейф должен пойматься preset'ом (1 из 2 колонок > порога 0.3)
        make_df(seed=1, text_pool=["echo", "foxtrot"], low=5.0, high=6.0).to_parquet(
            current_path
        )

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "main.py",
                "--current_data",
                str(current_path),
                "--reference_data",
                str(golden_path),
            ],
        )

        code = validation_main()

        captured = capsys.readouterr()
        assert code == 1
        assert "Drift check" in captured.out
        assert "❌ FAILED" in captured.out
        assert "Пайплайн остановлен" in captured.err

    def test_quality_issues_fail_pipeline(
        self, tmp_path, golden_path, monkeypatch, capsys
    ):
        current_path = tmp_path / "current.parquet"
        df = make_df(seed=2)  # то же распределение — дрейфа не должно быть
        # 10% пропусков в target (5% от всех ячеек > порога 1%)
        df.loc[df.sample(frac=0.1, random_state=0).index, "target"] = np.nan
        # +20% полных дубликатов строк (~17% > порога 1%)
        df = pd.concat([df, df.sample(frac=0.2, random_state=1)], ignore_index=True)
        df.to_parquet(current_path)

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "main.py",
                "--current_data",
                str(current_path),
                "--reference_data",
                str(golden_path),
            ],
        )

        code = validation_main()

        captured = capsys.readouterr()
        assert code == 1
        assert "Quality check" in captured.out
        assert "❌ FAILED" in captured.out
        assert "Пайплайн остановлен" in captured.err

    def test_missing_current_file_returns_one(self, tmp_path, golden_path, monkeypatch):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "main.py",
                "--current_data",
                str(tmp_path / "ghost.parquet"),
            ],
        )
        assert validation_main() == 1

    def test_direct_reports_on_reference_like_data(self, golden_path):
        """Без CLI: те же файлы через функции напрямую — оба отчёта зелёные."""
        current = load_data(golden_path)
        reference = load_data(golden_path)

        assert check_report(run_quality(current)) is True
        assert check_report(run_drift(current, reference)) is True
