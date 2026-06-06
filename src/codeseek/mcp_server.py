"""A minimal Model Context Protocol (MCP) server over stdio.

Implements just enough of the protocol — ``initialize``, ``tools/list`` and
``tools/call`` exchanged as newline-delimited JSON-RPC 2.0 — to expose a single
``search_code`` tool to any MCP client, with no third-party dependencies.
"""

from __future__ import annotations

import json
import sys
from typing import Any, Callable, Dict, List, Optional

from .search import format_results
from .store import ScoredChunk

PROTOCOL_VERSION = "2024-11-05"

SEARCH_TOOL: Dict[str, Any] = {
    "name": "search_code",
    "description": (
        "Semantic search over the indexed codebase. Returns the most relevant "
        "code chunks with their file path and line range."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "A natural-language or code query.",
            },
            "k": {
                "type": "integer",
                "description": "How many results to return (default 5).",
            },
        },
        "required": ["query"],
    },
}

# A search function takes (query, k) and returns scored chunks.
SearchFn = Callable[[str, int], List[ScoredChunk]]


class MCPServer:
    """Dispatch MCP JSON-RPC requests to a search backend."""

    def __init__(
        self,
        search_fn: SearchFn,
        *,
        server_name: str = "codeseek",
        server_version: str = "0.1.0",
    ) -> None:
        self.search_fn = search_fn
        self.server_name = server_name
        self.server_version = server_version

    def _error(self, req_id: Any, code: int, message: str) -> Dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": code, "message": message},
        }

    def handle(self, request: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Handle one request. Returns a response, or None for notifications."""
        method = request.get("method")
        req_id = request.get("id")

        if method == "initialize":
            result: Dict[str, Any] = {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {
                    "name": self.server_name,
                    "version": self.server_version,
                },
            }
        elif method == "tools/list":
            result = {"tools": [SEARCH_TOOL]}
        elif method == "tools/call":
            params = request.get("params") or {}
            if params.get("name") != "search_code":
                return self._error(
                    req_id, -32602, "unknown tool: {0}".format(params.get("name"))
                )
            args = params.get("arguments") or {}
            query = args.get("query", "")
            try:
                k = int(args.get("k", 5) or 5)
            except (TypeError, ValueError):
                k = 5
            try:
                results = self.search_fn(query, k)
                result = {"content": [{"type": "text", "text": format_results(results)}]}
            except Exception as exc:  # surface errors to the client, do not crash
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": "error: {0}".format(exc)}],
                        "isError": True,
                    },
                }
        elif method and method.startswith("notifications/"):
            return None
        else:
            return self._error(req_id, -32601, "method not found: {0}".format(method))

        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def serve(self, stdin: Any = None, stdout: Any = None) -> None:
        """Read newline-delimited JSON-RPC from stdin, write responses to stdout."""
        stdin = stdin if stdin is not None else sys.stdin
        stdout = stdout if stdout is not None else sys.stdout
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                request = json.loads(line)
            except json.JSONDecodeError:
                continue
            response = self.handle(request)
            if response is not None:
                stdout.write(json.dumps(response) + "\n")
                stdout.flush()
