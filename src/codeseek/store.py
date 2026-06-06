"""A small SQLite-backed vector store with brute-force cosine search.

Brute force is intentional: for a single repository (a few thousand chunks) a
linear scan in Python is fast enough and keeps the dependency count at zero. For
much larger corpora a real vector index would be the next step.
"""

from __future__ import annotations

import json
import math
import sqlite3
from typing import Dict, List, Optional, Sequence, Tuple

ScoredChunk = Tuple[float, Dict[str, object]]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    id         TEXT PRIMARY KEY,
    doc_id     TEXT,
    path       TEXT,
    start_line INTEGER,
    end_line   INTEGER,
    text       TEXT,
    embedding  TEXT
)
"""


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity between two equal-length vectors."""
    if len(a) != len(b):
        raise ValueError("vectors have different lengths")
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class VectorStore:
    """Persisted store of embedded text chunks."""

    def __init__(self, path: str = ":memory:") -> None:
        self.conn = sqlite3.connect(path)
        self.conn.execute(_SCHEMA)
        self.conn.commit()

    def clear(self) -> None:
        self.conn.execute("DELETE FROM chunks")
        self.conn.commit()

    def add(self, rows: List[Dict[str, object]]) -> None:
        """Insert (or replace) chunk rows. Each row carries an ``embedding`` list."""
        self.conn.executemany(
            "INSERT OR REPLACE INTO chunks "
            "(id, doc_id, path, start_line, end_line, text, embedding) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    r["id"],
                    r["doc_id"],
                    r["path"],
                    r["start_line"],
                    r["end_line"],
                    r["text"],
                    json.dumps(r["embedding"]),
                )
                for r in rows
            ],
        )
        self.conn.commit()

    def count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    def search(self, query_vec: Sequence[float], k: int = 5) -> List[ScoredChunk]:
        cur = self.conn.execute(
            "SELECT id, doc_id, path, start_line, end_line, text, embedding FROM chunks"
        )
        scored: List[ScoredChunk] = []
        for row in cur:
            embedding = json.loads(row[6])
            score = cosine(query_vec, embedding)
            scored.append(
                (
                    score,
                    {
                        "id": row[0],
                        "doc_id": row[1],
                        "path": row[2],
                        "start_line": row[3],
                        "end_line": row[4],
                        "text": row[5],
                    },
                )
            )
        scored.sort(key=lambda item: item[0], reverse=True)
        return scored[:k]

    def close(self) -> None:
        self.conn.close()
