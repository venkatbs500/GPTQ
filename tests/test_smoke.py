"""Lightweight smoke tests (no GPU, no downloads)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


class TestProjectLayout(unittest.TestCase):
    def test_src_config_paths(self) -> None:
        from src import config

        self.assertTrue(config.PROJECT_ROOT.is_dir())
        self.assertTrue((config.PROJECT_ROOT / "src" / "config.py").is_file())
        self.assertTrue((config.PROJECT_ROOT / "experiments" / "run_all.py").is_file())

    def test_results_csv_schema_header(self) -> None:
        from src import config

        p = config.RESULTS_CSV
        if not p.exists():
            self.skipTest("results.csv not created yet")
        text = p.read_text(encoding="utf-8")
        first = text.splitlines()[0]
        for col in ("model_name", "method", "status", "error_message"):
            self.assertIn(col, first)


if __name__ == "__main__":
    unittest.main()
