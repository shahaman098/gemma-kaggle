"""Minimal Model Context Protocol (MCP) stdio server for Localize.

No SDK, no network, no writes. The server speaks JSON-RPC 2.0 over stdin/stdout
and exposes two read-only tools:

* ``localize_rank``    - files and symbols ranked against an issue
* ``localize_context`` - a line-numbered Markdown context pack

Run with ``localize mcp`` or ``python -m localize.mcp``.
"""
from __future__ import annotations

import json
import sys
from typing import Any

from .context import build_context
from .ranker import __version__, rank, to_dict

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "localize"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "localize_rank",
        "description": (
            "Rank a Python repository's files and symbols against an issue text. "
            "Deterministic, offline, read-only. Returns JSON with schema_version."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "root": {"type": "string", "description": "Repository root path."},
                "query": {"type": "string", "description": "Issue text to localize."},
                "top": {"type": "integer", "minimum": 1, "default": 15},
                "top_files": {"type": "integer", "minimum": 1, "default": 5},
                "include_docs": {
                    "type": "boolean",
                    "description": "Index docs_src/. Omit to decide from the query.",
                },
            },
            "required": ["root", "query"],
        },
    },
    {
        "name": "localize_context",
        "description": (
            "Return a compact, line-numbered Markdown context pack for the files "
            "most likely to contain the fix. Read-only."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "root": {"type": "string", "description": "Repository root path."},
                "query": {"type": "string", "description": "Issue text to localize."},
                "top_files": {"type": "integer", "minimum": 1, "default": 3},
                "max_chars": {"type": "integer", "minimum": 200, "default": 12000},
                "include_docs": {"type": "boolean"},
            },
            "required": ["root", "query"],
        },
    },
]


class ToolError(Exception):
    """A tool failed in a way the client should see as a tool result."""


def _text(value: str) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": value}]}


def call_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if name == "localize_rank":
        root = arguments.get("root")
        query = arguments.get("query")
        if not isinstance(root, str) or not isinstance(query, str) or not query.strip():
            raise ToolError("root and a non-empty query are required")
        result = rank(
            root,
            query,
            top=int(arguments.get("top", 15)),
            top_files=int(arguments.get("top_files", 5)),
            include_docs=arguments.get("include_docs"),
        )
        return _text(json.dumps(to_dict(result), indent=2))
    if name == "localize_context":
        root = arguments.get("root")
        query = arguments.get("query")
        if not isinstance(root, str) or not isinstance(query, str) or not query.strip():
            raise ToolError("root and a non-empty query are required")
        text = build_context(
            root,
            query,
            top_files=int(arguments.get("top_files", 3)),
            max_chars=int(arguments.get("max_chars", 12_000)),
            include_docs=arguments.get("include_docs"),
        )
        return _text(text)
    raise ToolError(f"unknown tool: {name}")


def handle(message: dict[str, Any]) -> dict[str, Any] | None:
    """Handle one JSON-RPC message. Return None for notifications."""
    method = message.get("method")
    request_id = message.get("id")
    params = message.get("params") or {}
    is_notification = "id" not in message

    if method == "initialize":
        result = {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": SERVER_NAME, "version": __version__},
        }
    elif method in ("notifications/initialized", "initialized"):
        return None
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        name = params.get("name", "")
        arguments = params.get("arguments") or {}
        if not isinstance(arguments, dict):
            arguments = {}
        try:
            result = call_tool(name, arguments)
        except (ToolError, ValueError, OSError) as exc:
            result = {
                "content": [{"type": "text", "text": f"localize: {exc}"}],
                "isError": True,
            }
    elif method in ("resources/list", "prompts/list"):
        result = {"resources": []} if method == "resources/list" else {"prompts": []}
    else:
        if is_notification:
            return None
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": -32601, "message": f"method not found: {method}"},
        }

    if is_notification:
        return None
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def serve(stdin=None, stdout=None) -> None:
    """Serve until EOF. Malformed lines are answered with a parse error."""
    source = stdin or sys.stdin
    sink = stdout or sys.stdout
    for line in source:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            sink.write(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": "parse error"},
                    }
                )
                + "\n"
            )
            sink.flush()
            continue
        if not isinstance(message, dict):
            continue
        response = handle(message)
        if response is not None:
            sink.write(json.dumps(response) + "\n")
            sink.flush()


def main() -> int:
    try:
        serve()
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
