"""OPTIONAL, UNVERIFIED wrapper around the official test-suite evaluator (Zhong et al., 2020).

The exact module/function names of https://github.com/taoyds/test-suite-sql-eval must be checked by you on
your machine (clone it and read exec_eval.py). This wrapper imports ``exec_eval.eval_exec_match`` from the
cloned repository and applies it to every database variant found under <root>/<db_id>/*.sqlite.
If the import or call fails it raises, so you never silently get wrong labels.
Primary labels in this package are single-database execution match (``label_exec``); use this only after
you have verified it on a handful of known examples (see docs/GUIDE.md).
"""
from __future__ import annotations

import glob
import importlib
import sys
from pathlib import Path


class TestSuiteJudge:
    __test__ = False  # not a pytest class

    def __init__(self, root: str, repo: str | None):
        if not repo:
            raise ValueError("set test_suite_repo to the cloned test-suite-sql-eval directory")
        sys.path.insert(0, str(Path(repo).resolve()))
        self.mod = importlib.import_module("exec_eval")
        self.root = Path(root)

    def judge(self, db_id: str, pred_sql: str, gold_sql: str) -> int:
        paths = sorted(glob.glob(str(self.root / db_id / "*.sqlite")))
        if not paths:
            return -1
        for p in paths:
            ok = self.mod.eval_exec_match(p, pred_sql, gold_sql, plug_value=False, keep_distinct=False,
                                          progress_bar_for_each_datapoint=False)
            if not ok:
                return 0
        return 1
