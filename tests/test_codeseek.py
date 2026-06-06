"""Offline tests for codeseek. No network, no real embeddings."""

import json
import os
import tempfile

import pytest

from codeseek import embeddings
from codeseek.chunking import chunk_text
from codeseek.cli import build_parser
from codeseek.index import build_index
from codeseek.mcp_server import MCPServer
from codeseek.search import format_results, search_index
from codeseek.sources import Document, FileSource
from codeseek.store import VectorStore, cosine


# --- chunking -----------------------------------------------------------------


def test_chunk_short_text_single_chunk():
    chunks = chunk_text("a\nb\nc", max_lines=60, overlap=10)
    assert len(chunks) == 1
    assert chunks[0] == (1, 3, "a\nb\nc")


def test_chunk_overlap_and_windows():
    text = "\n".join(str(i) for i in range(1, 26))  # 25 lines
    chunks = chunk_text(text, max_lines=10, overlap=2)
    assert chunks[0][0] == 1 and chunks[0][1] == 10
    # step = 8, so second window starts at line 9
    assert chunks[1][0] == 9
    assert chunks[-1][1] == 25  # last window reaches the end


def test_chunk_empty():
    assert chunk_text("", max_lines=10) == []


# --- embeddings parsing -------------------------------------------------------


def test_parse_embeddings_ok():
    data = {"data": [{"embedding": [0.1, 0.2]}, {"embedding": [0.3, 0.4]}]}
    assert embeddings.parse_embeddings(data) == [[0.1, 0.2], [0.3, 0.4]]


def test_parse_embeddings_bad():
    with pytest.raises(embeddings.EmbeddingError):
        embeddings.parse_embeddings({"oops": 1})


def test_embed_empty_returns_empty():
    assert embeddings.embed([], model="m", api_key="k") == []


# --- store --------------------------------------------------------------------


def test_cosine_basics():
    assert cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine([0, 0], [1, 1]) == 0.0


def test_store_add_and_search():
    store = VectorStore(":memory:")
    store.add(
        [
            {"id": "a:1-1", "doc_id": "a", "path": "a.py", "start_line": 1,
             "end_line": 1, "text": "alpha", "embedding": [1.0, 0.0]},
            {"id": "b:1-1", "doc_id": "b", "path": "b.py", "start_line": 1,
             "end_line": 1, "text": "beta", "embedding": [0.0, 1.0]},
        ]
    )
    assert store.count() == 2
    results = store.search([0.9, 0.1], k=1)
    assert len(results) == 1
    assert results[0][1]["path"] == "a.py"
    store.close()


# --- sources ------------------------------------------------------------------


def test_file_source_walks_and_filters():
    with tempfile.TemporaryDirectory() as root:
        with open(os.path.join(root, "keep.py"), "w", encoding="utf-8") as f:
            f.write("print('hi')\n")
        with open(os.path.join(root, "skip.bin"), "w", encoding="utf-8") as f:
            f.write("nope\n")
        os.makedirs(os.path.join(root, "node_modules"))
        with open(os.path.join(root, "node_modules", "x.py"), "w", encoding="utf-8") as f:
            f.write("should be excluded\n")

        docs = list(FileSource(root).documents())
        ids = {d.id for d in docs}
        assert "keep.py" in ids
        assert "skip.bin" not in ids
        assert "node_modules/x.py" not in ids


# --- index (with a fake embedder) --------------------------------------------


class _FakeSource:
    def documents(self):
        yield Document(id="f.py", text="line1\nline2\nline3", metadata={"path": "f.py"})


def _fake_embedder(texts):
    # deterministic vector: [len, number of lines]
    return [[float(len(t)), float(t.count("\n") + 1)] for t in texts]


def test_build_index_counts_chunks():
    store = VectorStore(":memory:")
    count = build_index(_FakeSource(), store, _fake_embedder, max_lines=2, overlap=0)
    assert count == store.count()
    assert count >= 2  # 3 lines, 2 per chunk -> at least 2 chunks
    store.close()


def test_search_index_roundtrip():
    store = VectorStore(":memory:")
    build_index(_FakeSource(), store, _fake_embedder, max_lines=2, overlap=0)
    results = search_index(store, _fake_embedder, "line1\nline2", k=1)
    assert len(results) == 1
    assert "f.py" in results[0][1]["path"]
    store.close()


def test_search_empty_query():
    store = VectorStore(":memory:")
    assert search_index(store, _fake_embedder, "   ", k=3) == []
    store.close()


def test_format_results_empty():
    assert format_results([]) == "No matches."


# --- mcp server ---------------------------------------------------------------


def _server():
    def search_fn(query, k):
        return [(0.99, {"path": "x.py", "start_line": 1, "end_line": 2, "text": "code"})]

    return MCPServer(search_fn)


def test_mcp_initialize():
    resp = _server().handle({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert resp["result"]["protocolVersion"]
    assert resp["result"]["serverInfo"]["name"] == "codeseek"


def test_mcp_tools_list():
    resp = _server().handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = [t["name"] for t in resp["result"]["tools"]]
    assert names == ["search_code"]


def test_mcp_tools_call():
    resp = _server().handle(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "search_code", "arguments": {"query": "code", "k": 1}},
        }
    )
    assert "x.py" in resp["result"]["content"][0]["text"]


def test_mcp_unknown_tool():
    resp = _server().handle(
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "nope"}}
    )
    assert resp["error"]["code"] == -32602


def test_mcp_notification_returns_none():
    assert _server().handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None


def test_mcp_unknown_method():
    resp = _server().handle({"jsonrpc": "2.0", "id": 5, "method": "bogus"})
    assert resp["error"]["code"] == -32601


# --- cli parser ---------------------------------------------------------------


def test_parser_requires_subcommand():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_parser_index_defaults():
    args = build_parser().parse_args(["index", "src"])
    assert args.command == "index"
    assert args.path == "src"


def test_parser_search():
    args = build_parser().parse_args(["search", "how does auth work", "-k", "3"])
    assert args.command == "search"
    assert args.k == 3
