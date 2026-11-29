from typing import List, Dict
from evidently import Report
from evidently.legacy.tests.base_test import TestStatus

def check_report(report: Report) -> bool:
    """
    Проверяет, все ли тесты в отчёте прошли успешно.
    Возвращает True, если все тесты имеют статус SUCCESS (или тестов нет).
    """
    report_dict = report.dict()
    tests: List[Dict] = report_dict.get("tests", [])

    for test in tests:
        status = test.get("status")
        if status != "SUCCESS":
            return False
    return True