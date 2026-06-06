"""Query the index: embed the query, return the most similar chunks."""

from __future__ import annotations

from typing import Callable, List

from .store import ScoredChunk, VectorStore

Embedder = Callable[[List[str]], List[List[float]]]


def search_index(
    store: VectorStore, embedder: Embedder, query: str, k: int = 5
) -> List[ScoredChunk]:
    """Return the top ``k`` chunks most similar to ``query``."""
    if not query.strip():
        return []
    query_vec = embedder([query])[0]
    return store.search(query_vec, k)


def format_results(results: List[ScoredChunk]) -> str:
    """Render scored chunks as readable markdown."""
    if not results:
        return "No matches."
    parts = []
    for score, row in results:
        parts.append(
            "### {0}:{1}-{2}  (score {3:.3f})\n```\n{4}\n```".format(
                row["path"], row["start_line"], row["end_line"], score, row["text"]
            )
        )
    return "\n\n".join(parts)
