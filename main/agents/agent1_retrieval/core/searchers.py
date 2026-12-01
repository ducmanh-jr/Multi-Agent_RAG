"""Shared PDF path resolution, searcher builder, and fingerprint-based index cache."""

from __future__ import annotations

import hashlib
import os
from typing import Any, Callable, Optional

from agents.agent1_retrieval.tools.bm25 import SimpleBM25
from agents.agent1_retrieval.tools.fts5_search import SQLiteFTS5Searcher
from core.tools import load_or_parse_selected_pdf


def resolve_pdf_paths(
    pdf_path: Optional[str] = None,
    pdf_paths: Optional[list[str]] = None,
) -> dict[str, Any]:
    """
    Resolves and deduplicates `pdf_path` and `pdf_paths` deterministically.
    Returns:
      - requested_paths: unique normalized paths requested
      - valid_paths: existing files
      - missing_paths: requested paths that do not exist on disk
      - selection_status: NO_SELECTION | MISSING | PARTIAL | OK
    """
    raw_items: list[str] = []
    if pdf_path:
        raw_items.append(str(pdf_path))
    if pdf_paths:
        for p in pdf_paths:
            if p:
                raw_items.append(str(p))

    requested_paths: list[str] = []
    seen_norm: set[str] = set()
    for item in raw_items:
        trimmed = item.strip()
        if not trimmed:
            continue
        norm = os.path.normpath(os.path.abspath(trimmed))
        if norm not in seen_norm:
            seen_norm.add(norm)
            requested_paths.append(trimmed)

    if not requested_paths:
        return {
            "requested_paths": [],
            "valid_paths": [],
            "missing_paths": [],
            "selection_status": "NO_SELECTION",
        }

    valid_paths = [p for p in requested_paths if os.path.isfile(p)]
    missing_paths = [p for p in requested_paths if not os.path.isfile(p)]

    if not valid_paths:
        status = "MISSING"
    elif missing_paths:
        status = "PARTIAL"
    else:
        status = "OK"

    return {
        "requested_paths": requested_paths,
        "valid_paths": valid_paths,
        "missing_paths": missing_paths,
        "selection_status": status,
    }


def compute_file_fingerprint(path: str) -> tuple[str, int, int, str]:
    """
    Computes a fast, content-aware fingerprint for cache invalidation:
    (abs_path, size_bytes, mtime_ns, sha256_head_tail).
    """
    abs_p = os.path.normpath(os.path.abspath(path))
    st = os.stat(abs_p)
    h = hashlib.sha256()
    with open(abs_p, "rb") as f:
        head = f.read(65536)
        h.update(head)
        if st.st_size > 65536:
            f.seek(max(0, st.st_size - 65536))
            h.update(f.read(65536))
    return (abs_p, st.st_size, st.st_mtime_ns, h.hexdigest()[:16])


def build_active_searchers(
    *,
    pdf_path: Optional[str] = None,
    pdf_paths: Optional[list[str]] = None,
    default_fts5: Optional[SQLiteFTS5Searcher] = None,
    default_bm25: Optional[SimpleBM25] = None,
    pdf_loader: Optional[Callable[[str], list[dict[str, Any]]]] = None,
    index_cache: Optional[dict[Any, tuple[SQLiteFTS5Searcher, SimpleBM25]]] = None,
    max_cache_size: int = 8,
) -> dict[str, Any]:
    """
    Builds or retrieves cached FTS5 + BM25 searchers scoped to selected PDF(s).
    Never silently falls back to `default_fts5`/`default_bm25` when PDF(s) were explicitly requested.
    """
    sel = resolve_pdf_paths(pdf_path=pdf_path, pdf_paths=pdf_paths)
    sel_status = sel["selection_status"]
    valid_paths: list[str] = sel["valid_paths"]
    missing_paths: list[str] = sel["missing_paths"]

    if sel_status == "NO_SELECTION":
        return {
            "fts5": default_fts5,
            "bm25": default_bm25,
            "pdf_chunks": [],
            "pdf_status": "NO_SELECTION",
            "valid_paths": [],
            "missing_paths": [],
            "failed_paths": [],
            "errors": [],
            "cache_hit": False,
        }

    errors: list[str] = [f"Selected PDF not found: {p}" for p in missing_paths]
    if not valid_paths:
        return {
            "fts5": None,
            "bm25": None,
            "pdf_chunks": [],
            "pdf_status": "MISSING",
            "valid_paths": [],
            "missing_paths": missing_paths,
            "failed_paths": [],
            "errors": errors,
            "cache_hit": False,
        }

    loader = pdf_loader or load_or_parse_selected_pdf
    pdf_chunks: list[dict[str, Any]] = []
    loaded_paths: list[str] = []
    failed_paths: list[str] = []

    for p in valid_paths:
        try:
            if pdf_loader is None and p.lower().endswith(".pdf"):
                import fitz
                try:
                    _doc = fitz.open(p)
                    _doc.close()
                except Exception as pdf_exc:
                    failed_paths.append(p)
                    errors.append(f"Corrupted or unreadable PDF {p}: {pdf_exc}")
                    continue
            chunks = loader(p)
            if chunks:
                pdf_chunks.extend(chunks)
                loaded_paths.append(p)
            else:
                failed_paths.append(p)
                errors.append(f"PDF yielded no extractable chunks: {p}")
        except Exception as exc:
            failed_paths.append(p)
            errors.append(f"Failed to load PDF {p}: {exc}")

    if not pdf_chunks:
        return {
            "fts5": None,
            "bm25": None,
            "pdf_chunks": [],
            "pdf_status": "TOTAL_FAILURE",
            "valid_paths": valid_paths,
            "missing_paths": missing_paths,
            "failed_paths": failed_paths,
            "errors": errors,
            "cache_hit": False,
        }

    pdf_status = "PARTIAL" if (missing_paths or failed_paths) else "SUCCESS"

    # Build fingerprint-based cache key across loaded files + chunk boundaries
    file_fps = tuple(compute_file_fingerprint(p) for p in loaded_paths)
    cache_key = (
        file_fps,
        len(pdf_chunks),
        str(pdf_chunks[0].get("id", "")),
        str(pdf_chunks[-1].get("id", "")),
    )

    if index_cache is not None and cache_key in index_cache:
        cached_fts, cached_bm25 = index_cache[cache_key]
        return {
            "fts5": cached_fts,
            "bm25": cached_bm25,
            "pdf_chunks": pdf_chunks,
            "pdf_status": pdf_status,
            "valid_paths": valid_paths,
            "missing_paths": missing_paths,
            "failed_paths": failed_paths,
            "errors": errors,
            "cache_hit": True,
        }

    active_fts = SQLiteFTS5Searcher()
    active_fts.fit(pdf_chunks)
    active_bm25 = SimpleBM25()
    active_bm25.fit(pdf_chunks)

    if index_cache is not None:
        if len(index_cache) >= max_cache_size:
            oldest_key = next(iter(index_cache))
            index_cache.pop(oldest_key, None)
        index_cache[cache_key] = (active_fts, active_bm25)

    return {
        "fts5": active_fts,
        "bm25": active_bm25,
        "pdf_chunks": pdf_chunks,
        "pdf_status": pdf_status,
        "valid_paths": valid_paths,
        "missing_paths": missing_paths,
        "failed_paths": failed_paths,
        "errors": errors,
        "cache_hit": False,
    }
