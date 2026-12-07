#!/usr/bin/env python3
"""Regression tests for the localizer's conditional docs_src indexing."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V1 = ROOT / "submission_localizer/skills/localize-code/scripts/localize.py"
V2 = ROOT / "submission_localizer_v2/skills/localize-code/scripts/localize.py"

DOCS_FILE = """from fastapi import FastAPI

app = FastAPI(
    title="Demo",
    license_info={
        "name": "Apache 2.0",
        "identifier": "MIT",
    },
)
"""
OTHER_FILE = """def unrelated_helper():
    return 1
"""


class LocalizerDocsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name) / "repo"
        (self.repo / "docs_src" / "metadata").mkdir(parents=True)
        (self.repo / "docs_src" / "metadata" / "tutorial001_1_py39.py").write_text(DOCS_FILE)
        (self.repo / "other.py").write_text(OTHER_FILE)

    def tearDown(self):
        self.tmp.cleanup()

    def run_localizer(self, script, query):
        result = subprocess.run(
            [sys.executable, str(script), "--root", str(self.repo), "--top", "5", "--files", "3", query],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_v1_skips_docs_src(self):
        out = self.run_localizer(V1, "Fix example of license identifier in documentation")
        self.assertNotIn("docs_src/", out)

    def test_v2_indexes_docs_src_for_docs_issues(self):
        out = self.run_localizer(V2, "Fix example of license identifier in documentation")
        self.assertIn("docs_src/metadata/tutorial001_1_py39.py", out)

    def test_v2_skips_docs_src_for_library_issues(self):
        out = self.run_localizer(V2, "unrelated helper fails")
        self.assertNotIn("docs_src/", out)
        self.assertIn("other.py", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
