"""Atomic artifact output: JSON, JSONL, and torch checkpoints.

Whole-file writes go to ``<path>.tmp``, are fsynced, and then ``os.replace`` the
target, so a reader never sees a partially written file. JSONL appends serialize all
lines first and issue one ``O_APPEND`` write, so concurrent or interrupted appends
never interleave partial lines from one call.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any


def _dumps_line(record: Mapping[str, Any]) -> str:
    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _replace_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def write_json_atomic(path: str | Path, obj: Any) -> None:
    """Write ``obj`` as sorted, indented JSON via temp file and ``os.replace``."""
    text = json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
    _replace_atomic(Path(path), text.encode("utf-8"))


def write_bytes_atomic(path: str | Path, data: bytes) -> None:
    """Write raw bytes (text, images) via temp file and ``os.replace``."""
    _replace_atomic(Path(path), bytes(data))


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


class ImmutableFileError(FileExistsError):
    """An immutable artifact already exists with different content."""


def write_json_immutable(path: str | Path, obj: Any) -> bool:
    """Write ``obj`` once. An existing file must hold identical content.

    Returns ``True`` if written and ``False`` if an identical file already exists.
    """
    path = Path(path)
    if path.exists():
        if read_json(path) != json.loads(json.dumps(obj, allow_nan=False)):
            raise ImmutableFileError(f"{path} exists with different content and is immutable")
        return False
    write_json_atomic(path, obj)
    return True


def append_jsonl_atomic(path: str | Path, records: Iterable[Mapping[str, Any]]) -> int:
    """Append records as JSON lines with one ``O_APPEND`` write; returns the count."""
    lines = [_dumps_line(r) for r in records]
    if not lines:
        return 0
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = ("\n".join(lines) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            view = view[written:]
        os.fsync(fd)
    finally:
        os.close(fd)
    return len(lines)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def rewrite_jsonl_atomic(path: str | Path, records: Iterable[Mapping[str, Any]]) -> None:
    """Replace a JSONL file with exactly ``records`` (used to reconcile on resume)."""
    lines = [_dumps_line(r) for r in records]
    _replace_atomic(Path(path), ("".join(line + "\n" for line in lines)).encode("utf-8"))


def save_torch_atomic(obj: Any, path: str | Path) -> None:
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as fh:
        torch.save(obj, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
