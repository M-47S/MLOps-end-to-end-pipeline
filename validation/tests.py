from evidently.ui.workspace import Project, Snapshot
from evidently.legacy.tests.base_test import TestStatus

from typing import Dict, List

def check_test(snapshot: Snapshot) -> bool:
    snap_dict = snapshot.dict()
    tests: List[Dict] = snap_dict.get("tests", {})
    
    for test in tests:
        status = test.get("status")
        
        if status == TestStatus.FAIL:
            return False
        
    return True