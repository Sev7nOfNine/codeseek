"""Build a search index: source -> chunks -> embeddings -> store."""

from __future__ import annotations

from typing import Callable, List, Optional

from .chunking import chunk_text
from .sources import Document
from .store import VectorStore

# An embedder turns a batch of texts into a batch of vectors.
Embedder = Callable[[List[str]], List[List[float]]]
# Anything iterable of Documents (FileSource, or a future notes source).
Source = "object with a documents() iterator"


def build_index(
    source,
    store: VectorStore,
    embedder: Embedder,
    *,
    batch_size: int = 64,
    max_lines: int = 60,
    overlap: int = 10,
    progress: Optional[Callable[[str], None]] = None,
) -> int:
    """Index every document from ``source`` into ``store``. Returns chunk count."""
    store.clear()

    pending_rows: List[dict] = []
    pending_text: List[str] = []
    total = 0

    def flush() -> None:
        nonlocal total
        if not pending_text:
            return
        vectors = embedder(pending_text)
        rows = []
        for row, vec in zip(pending_rows, vectors):
            enriched = dict(row)
            enriched["embedding"] = vec
            rows.append(enriched)
        store.add(rows)
        total += len(rows)
        pending_rows.clear()
        pending_text.clear()

    for doc in source.documents():  # type: Document
        path = doc.metadata.get("path", doc.id)
        for start, end, text in chunk_text(
            doc.text, max_lines=max_lines, overlap=overlap
        ):
            pending_rows.append(
                {
                    "id": "{0}:{1}-{2}".format(doc.id, start, end),
                    "doc_id": doc.id,
                    "path": path,
                    "start_line": start,
                    "end_line": end,
                    "text": text,
                }
            )
            pending_text.append(text)
            if len(pending_text) >= batch_size:
                flush()
        if progress is not None:
            progress(doc.id)

    flush()
    return total
