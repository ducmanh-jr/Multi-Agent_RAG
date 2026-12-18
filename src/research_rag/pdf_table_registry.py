"""A persistent runtime index of tables backed by a specific PDF byte stream."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .pdf_table_grid import extract_registered_tables


@contextmanager
def _registry_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a+b") as handle:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield  # Closing the file releases either OS lock.


def _write_index(path: Path, data: dict):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temporary:
        name = Path(temporary.name)
        try:
            json.dump(data, temporary, ensure_ascii=False, indent=2)
            temporary.write("\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        except BaseException:
            temporary.close()
            name.unlink(missing_ok=True)
            raise
    try:
        os.replace(name, path)
    finally:
        name.unlink(missing_ok=True)


def _extract_pdf_tables(data: bytes):
    import fitz

    extracted, detected, unreadable = [], False, False
    numbers = Counter()
    with fitz.open(stream=data, filetype="pdf") as document:
        for page in document:
            if not page.get_text("words"):
                unreadable = True
                continue
            try:
                tables, potential, captions = extract_registered_tables(page)
            except (RuntimeError, ValueError):
                unreadable = True
                continue
            detected |= potential
            numbers.update(captions)
            extracted.extend(tables)
    tables = [table for table in extracted if numbers[table["number"]] == 1]
    status = "extracted" if tables else "unverified_structure" if detected or unreadable else "no_table_detected"
    return {"origin": "automatic", "status": status, "tables": tables}


def register_uploaded_pdf(data: bytes, *, runtime_path: Path, audited_path: Path):
    """Register validated upload bytes. Expensive extraction runs outside the lock."""
    sha = sha256(data).hexdigest()
    audited = json.loads(audited_path.read_text(encoding="utf-8")) if audited_path.is_file() else {}

    def load():
        saved = json.loads(runtime_path.read_text(encoding="utf-8")) if runtime_path.is_file() else {}
        return {**saved, **audited}

    with _registry_lock(runtime_path):
        index = load()
        if sha in index:
            if not runtime_path.is_file():
                _write_index(runtime_path, index)
            return sha, index[sha], True

    entry = _extract_pdf_tables(data)
    with _registry_lock(runtime_path):
        index = load()
        cached = sha in index
        if not cached:
            index[sha] = entry
            _write_index(runtime_path, index)
        return sha, index[sha], cached
