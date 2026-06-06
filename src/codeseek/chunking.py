"""Split text into overlapping line windows for embedding."""

from __future__ import annotations

from typing import List, Tuple

# (start_line, end_line, text), with 1-based inclusive line numbers.
Chunk = Tuple[int, int, str]


def chunk_text(text: str, *, max_lines: int = 60, overlap: int = 10) -> List[Chunk]:
    """Break ``text`` into overlapping windows of at most ``max_lines`` lines."""
    if max_lines <= 0:
        raise ValueError("max_lines must be positive")
    if overlap >= max_lines:
        overlap = max_lines // 2

    lines = text.splitlines()
    if not lines:
        return []

    step = max_lines - overlap
    chunks: List[Chunk] = []
    n = len(lines)
    i = 0
    while i < n:
        window = lines[i : i + max_lines]
        start = i + 1
        end = min(i + max_lines, n)
        chunks.append((start, end, "\n".join(window)))
        if i + max_lines >= n:
            break
        i += step
    return chunks
