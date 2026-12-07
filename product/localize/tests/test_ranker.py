"""Unit tests for the Localize ranker and CLI."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from localize import format_text, rank, to_dict, wants_docs
from localize.cli import main

DOCS_FILE = """from fastapi import FastAPI

app = FastAPI(
    title="Demo",
    license_info={
        "name": "Apache 2.0",
        "identifier": "MIT",
    },
)
"""
LIB_FILE = """def parse_retry_after(header):
    return int(header or 0)


def unrelated_helper():
    return 1
"""


class RankerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "docs_src" / "metadata").mkdir(parents=True)
        (self.root / "docs_src" / "metadata" / "tutorial001.py").write_text(DOCS_FILE)
        (self.root / "http.py").write_text(LIB_FILE)

    def tearDown(self):
        self.tmp.cleanup()

    def test_docs_query_includes_docs_src(self):
        result = rank(self.root, "Fix the license identifier example in the documentation")
        self.assertTrue(result.include_docs)
        paths = [hit.path for hit in result.files]
        self.assertIn("docs_src/metadata/tutorial001.py", paths)

    def test_library_query_skips_docs_src(self):
        result = rank(self.root, "parse retry after header returns wrong integer")
        self.assertFalse(result.include_docs)
        paths = [hit.path for hit in result.files]
        self.assertIn("http.py", paths)
        self.assertNotIn("docs_src/metadata/tutorial001.py", paths)
        self.assertEqual(result.symbols[0].name, "parse_retry_after")

    def test_explicit_overrides(self):
        result = rank(self.root, "parse retry after header", include_docs=True)
        self.assertTrue(result.include_docs)
        result = rank(self.root, "documentation example", include_docs=False)
        self.assertFalse(result.include_docs)

    def test_top_limits(self):
        result = rank(self.root, "parse retry after header", top=1, top_files=1)
        self.assertLessEqual(len(result.symbols), 1)
        self.assertLessEqual(len(result.files), 1)

    def test_empty_query_rejected(self):
        with self.assertRaises(ValueError):
            rank(self.root, "   ")

    def test_json_contract(self):
        payload = to_dict(rank(self.root, "parse retry after header"))
        json.dumps(payload)
        self.assertEqual(payload["files_scanned"], 1)
        self.assertIsInstance(payload["symbols"], list)
        self.assertIn("score", payload["symbols"][0])

    def test_text_cap(self):
        text = format_text(rank(self.root, "parse retry after header"), max_chars=40)
        self.assertLessEqual(len(text), 40)

    def test_wants_docs(self):
        self.assertTrue(wants_docs("update the tutorial example"))
        self.assertFalse(wants_docs("fix the retry header parser"))

    def test_cli_json(self):
        import contextlib
        import io

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = main(["rank", "--root", str(self.root), "--json", "parse retry after header"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["symbols"][0]["name"], "parse_retry_after")


if __name__ == "__main__":
    unittest.main(verbosity=2)
