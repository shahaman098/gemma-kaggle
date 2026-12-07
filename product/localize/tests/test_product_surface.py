"""Tests for the index, context pack, and MCP server."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from localize import build_index, rank, to_dict
from localize.cli import main
from localize.context import build_context
from localize.mcp import handle

LIB = """import os


def parse_retry_after(header):
    if header is None:
        raise ValueError("missing header")
    return int(header)


def unrelated_helper():
    return os.getcwd()
"""
EXAMPLES = """def parse_retry_after(header):
    return int(header or 0)
"""


class ProductSurfaceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "http").mkdir()
        (self.root / "http" / "retry.py").write_text(LIB)
        (self.root / "examples").mkdir()
        (self.root / "examples" / "demo.py").write_text(EXAMPLES)
        (self.root / "docs_src").mkdir()
        (self.root / "docs_src" / "tutorial.py").write_text(EXAMPLES)

    def tearDown(self):
        self.tmp.cleanup()

    def test_index_matches_rank(self):
        query = "parse retry after header raises ValueError"
        direct = rank(self.root, query, top=5, top_files=5)
        indexed = build_index(self.root).query(query, top=5, top_files=5)
        self.assertEqual([h.path for h in direct.files], [h.path for h in indexed.files])
        self.assertEqual([h.name for h in direct.symbols], [h.name for h in indexed.symbols])

    def test_examples_are_not_indexed(self):
        result = rank(self.root, "parse retry after header", top_files=10)
        self.assertNotIn("examples/demo.py", [h.path for h in result.files])

    def test_docs_are_conditional(self):
        result = rank(self.root, "parse retry after header", include_docs=True)
        self.assertIn("docs_src/tutorial.py", [h.path for h in result.files])
        result = rank(self.root, "parse retry after header", include_docs=False)
        self.assertNotIn("docs_src/tutorial.py", [h.path for h in result.files])

    def test_schema_version(self):
        payload = to_dict(rank(self.root, "parse retry after header"))
        self.assertEqual(payload["schema_version"], 1)

    def test_context_has_paths_and_line_numbers(self):
        text = build_context(self.root, "parse retry after header", top_files=2)
        self.assertIn("http/retry.py", text)
        self.assertIn("parse_retry_after", text)
        self.assertRegex(text, r"\n\s*\d+\s+def parse_retry_after")
        self.assertLessEqual(len(text), 12_000)

    def test_context_respects_budget(self):
        text = build_context(self.root, "parse retry after header", max_chars=400)
        self.assertLessEqual(len(text), 400)
        self.assertTrue(text.endswith("[truncated]\n") or len(text) <= 400)

    def test_context_rejects_empty_query(self):
        with self.assertRaises(ValueError):
            build_context(self.root, "   ")

    def test_path_stem_boost(self):
        (self.root / "panel.py").write_text("def render_console():\n    return 1\n")
        (self.root / "console.py").write_text(
            "def render_panel():\n    panel = True\n    return panel\n"
        )
        result = rank(
            self.root,
            "fix(panel) title background",
            top_files=5,
            include_docs=False,
            path_boost=5.0,
        )
        self.assertEqual(result.files[0].path, "panel.py")

    def test_definition_site_boost(self):
        (self.root / "params.py").write_text(
            "class Depends:\n    def __init__(self, dependency=None):\n        self.dependency = dependency\n"
        )
        (self.root / "utils.py").write_text(
            "from params import Depends\n\n"
            "def analyze(depends: Depends):\n    return depends\n\n"
            "def again(depends: Depends):\n    return depends\n"
        )
        result = rank(
            self.root,
            "make Depends hashable",
            top_files=5,
            include_docs=False,
            definition_boost=5.0,
        )
        self.assertEqual(result.files[0].path, "params.py")

    def test_cli_context(self):
        import contextlib
        import io

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = main(["context", "--root", str(self.root), "parse retry after header"])
        self.assertEqual(code, 0)
        self.assertIn("http/retry.py", buf.getvalue())


class McpProtocolTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "retry.py").write_text(LIB)

    def tearDown(self):
        self.tmp.cleanup()

    def test_initialize(self):
        response = handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertEqual(response["id"], 1)
        self.assertEqual(response["result"]["serverInfo"]["name"], "localize")
        self.assertIn("tools", response["result"]["capabilities"])

    def test_tools_list(self):
        response = handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        names = [tool["name"] for tool in response["result"]["tools"]]
        self.assertEqual(names, ["localize_rank", "localize_context"])

    def test_tool_call_rank(self):
        response = handle(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "localize_rank",
                    "arguments": {"root": str(self.root), "query": "parse retry after"},
                },
            }
        )
        payload = json.loads(response["result"]["content"][0]["text"])
        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(payload["files"][0]["path"], "retry.py")

    def test_tool_call_context(self):
        response = handle(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "localize_context",
                    "arguments": {"root": str(self.root), "query": "parse retry after"},
                },
            }
        )
        self.assertIn("retry.py", response["result"]["content"][0]["text"])

    def test_unknown_method(self):
        response = handle({"jsonrpc": "2.0", "id": 5, "method": "nope"})
        self.assertEqual(response["error"]["code"], -32601)

    def test_notification_has_no_response(self):
        self.assertIsNone(handle({"jsonrpc": "2.0", "method": "notifications/initialized"}))

    def test_stdio_roundtrip(self):
        messages = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        ]
        stdin = "\n".join(json.dumps(message) for message in messages) + "\n"
        proc = subprocess.run(
            [sys.executable, "-m", "localize.mcp"],
            input=stdin,
            capture_output=True,
            text=True,
            check=False,
            env={"PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        lines = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        self.assertEqual([line["id"] for line in lines], [1, 2])


if __name__ == "__main__":
    unittest.main(verbosity=2)
