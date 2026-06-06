"""Command-line interface for codeseek."""

from __future__ import annotations

import argparse
import os
import sys
from typing import Callable, List, Optional

from . import __version__
from .embeddings import EmbeddingError, embed
from .index import build_index
from .search import format_results, search_index
from .sources import FileSource
from .store import VectorStore

DEFAULT_DB = ".codeseek.db"
DEFAULT_MODEL = "text-embedding-3-small"

Embedder = Callable[[List[str]], List[List[float]]]


def _add_provider_args(sub: argparse.ArgumentParser) -> None:
    sub.add_argument(
        "--model",
        default=os.environ.get("CODESEEK_MODEL", DEFAULT_MODEL),
        metavar="NAME",
        help="embedding model (default: {0}, or $CODESEEK_MODEL).".format(DEFAULT_MODEL),
    )
    sub.add_argument(
        "--base-url",
        default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        metavar="URL",
        help="OpenAI-compatible base URL (default: $OPENAI_BASE_URL or OpenAI).",
    )
    sub.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY"),
        metavar="KEY",
        help="embeddings API key (default: $OPENAI_API_KEY).",
    )
    sub.add_argument(
        "--db",
        default=DEFAULT_DB,
        metavar="FILE",
        help="index database path (default: {0}).".format(DEFAULT_DB),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="codeseek",
        description="Semantic code search as a CLI and an MCP server.",
    )
    parser.add_argument(
        "--version", action="version", version="%(prog)s {0}".format(__version__)
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="index a directory of code.")
    p_index.add_argument(
        "path", nargs="?", default=".", help="directory to index (default: .)."
    )
    p_index.add_argument(
        "--max-lines", type=int, default=60, help="lines per chunk (default: 60)."
    )
    p_index.add_argument(
        "--overlap", type=int, default=10, help="overlapping lines (default: 10)."
    )
    _add_provider_args(p_index)

    p_search = sub.add_parser("search", help="search the index.")
    p_search.add_argument("query", help="what to look for.")
    p_search.add_argument(
        "-k", type=int, default=5, help="number of results (default: 5)."
    )
    _add_provider_args(p_search)

    p_serve = sub.add_parser("serve", help="run the MCP server over stdio.")
    _add_provider_args(p_serve)

    return parser


def _make_embedder(args: argparse.Namespace) -> Embedder:
    def embedder(texts: List[str]) -> List[List[float]]:
        return embed(
            texts, model=args.model, api_key=args.api_key, base_url=args.base_url
        )

    return embedder


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.api_key:
        parser.exit(2, "codeseek: no API key (set $OPENAI_API_KEY or --api-key)\n")

    embedder = _make_embedder(args)

    if args.command == "index":
        source = FileSource(args.path)
        store = VectorStore(args.db)
        try:
            count = build_index(
                source,
                store,
                embedder,
                max_lines=args.max_lines,
                overlap=args.overlap,
                progress=lambda doc_id: sys.stderr.write(
                    "  indexed {0}\n".format(doc_id)
                ),
            )
        except EmbeddingError as exc:
            parser.exit(1, "codeseek: {0}\n".format(exc))
        finally:
            store.close()
        sys.stderr.write("codeseek: indexed {0} chunks into {1}\n".format(count, args.db))
        return 0

    if args.command == "search":
        store = VectorStore(args.db)
        try:
            results = search_index(store, embedder, args.query, k=args.k)
        except EmbeddingError as exc:
            parser.exit(1, "codeseek: {0}\n".format(exc))
        finally:
            store.close()
        sys.stdout.write(format_results(results) + "\n")
        return 0

    if args.command == "serve":
        from .mcp_server import MCPServer

        store = VectorStore(args.db)

        def search_fn(query: str, k: int):
            return search_index(store, embedder, query, k=k)

        MCPServer(search_fn, server_version=__version__).serve()
        store.close()
        return 0

    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
