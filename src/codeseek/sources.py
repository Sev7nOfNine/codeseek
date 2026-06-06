"""Document sources for indexing.

A *source* is anything that yields :class:`Document` objects. The rest of
codeseek (chunking, embedding, storage, search) never cares where documents come
from, so a new source — code files, markdown notes, a wiki export — is all it
takes to point the same engine at different data.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, Iterable, Iterator, Optional, Set


@dataclass
class Document:
    """A unit of text to index."""

    id: str
    text: str
    metadata: Dict[str, str] = field(default_factory=dict)


# A pragmatic default set of source-code and text extensions.
DEFAULT_EXTENSIONS: Set[str] = {
    ".py", ".pyi", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs", ".java", ".kt",
    ".c", ".h", ".cc", ".cpp", ".hpp", ".cs", ".rb", ".php", ".swift", ".scala",
    ".sh", ".bash", ".ps1", ".lua", ".r", ".jl", ".sql", ".html", ".css", ".scss",
    ".md", ".rst", ".txt", ".toml", ".yaml", ".yml", ".json", ".ini", ".cfg",
}

DEFAULT_EXCLUDES: Set[str] = {
    ".git", ".hg", ".svn", "__pycache__", "node_modules", ".venv", "venv",
    "dist", "build", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".idea",
    ".tox", "target", "vendor",
}

# Skip files larger than this; they are usually generated or binary.
MAX_FILE_BYTES = 400_000


class FileSource:
    """Yield documents from source files under a directory tree."""

    def __init__(
        self,
        root: str,
        *,
        extensions: Optional[Iterable[str]] = None,
        exclude_dirs: Optional[Iterable[str]] = None,
        max_file_bytes: int = MAX_FILE_BYTES,
    ) -> None:
        self.root = root
        self.extensions = set(extensions) if extensions else set(DEFAULT_EXTENSIONS)
        self.exclude_dirs = set(exclude_dirs) if exclude_dirs else set(DEFAULT_EXCLUDES)
        self.max_file_bytes = max_file_bytes

    def documents(self) -> Iterator[Document]:
        for dirpath, dirnames, filenames in os.walk(self.root):
            # Prune excluded directories in place so os.walk does not descend.
            dirnames[:] = [d for d in dirnames if d not in self.exclude_dirs]
            for name in filenames:
                ext = os.path.splitext(name)[1].lower()
                if ext not in self.extensions:
                    continue
                full = os.path.join(dirpath, name)
                try:
                    if os.path.getsize(full) > self.max_file_bytes:
                        continue
                    with open(full, "r", encoding="utf-8") as handle:
                        text = handle.read()
                except (OSError, UnicodeDecodeError):
                    continue
                if not text.strip():
                    continue
                rel = os.path.relpath(full, self.root).replace(os.sep, "/")
                yield Document(id=rel, text=text, metadata={"path": rel})
