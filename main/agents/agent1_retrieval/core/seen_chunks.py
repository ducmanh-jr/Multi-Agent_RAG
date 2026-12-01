"""Shared seen_chunks normalization, deduplication, and provenance isolation for Retrieval."""

from __future__ import annotations

from typing import Any, Optional

from core.state import merge_seen_chunks, normalize_seen_chunks


def _chunk_dedup_key(doc: dict[str, Any]) -> str:
    """Stable dedup key: prefers `id`, falls back to `context_hash` (never content-only)."""
    raw_id = str(doc.get("id") or "").strip()
    if raw_id:
        return f"id:{raw_id}"
    c_hash = str(doc.get("context_hash") or "").strip()
    if c_hash:
        return f"hash:{c_hash}"
    return ""


def apply_seen_chunks_dedup(
    raw_seen: Any,
    fused_docs: list[dict[str, Any]],
    *,
    top_k: int,
    retry_count: int = 0,
    merge_seen_into_output: bool = False,
    output_limit: Optional[int] = None,
) -> dict[str, Any]:
    """
    Normalizes `raw_seen`, deduplicates `fused_docs` against previously seen chunks,
    computes `no_new_evidence`, and returns updated `seen_chunks` + `retrieved_docs`.
    Legacy `_legacy_id_only` entries are used ONLY for dedup and never emitted in `retrieved_docs`.
    """
    norm_seen = normalize_seen_chunks(raw_seen)
    seen_keys = {k for c in norm_seen if (k := _chunk_dedup_key(c))}

    fresh_docs: list[dict[str, Any]] = []
    for doc in fused_docs or []:
        if not isinstance(doc, dict):
            continue
        k = _chunk_dedup_key(doc)
        if k and k in seen_keys:
            continue
        fresh_docs.append(doc)

    no_new_evidence = bool(retry_count > 0 and len(fresh_docs) == 0)
    cap = output_limit if output_limit is not None else top_k

    if merge_seen_into_output:
        valid_prior = [c for c in norm_seen if not c.get("_legacy_id_only")]
        merged_docs = list(valid_prior)
        merged_keys = {k for c in merged_docs if (k := _chunk_dedup_key(c))}
        for d in fresh_docs:
            k = _chunk_dedup_key(d)
            if not k or k not in merged_keys:
                merged_docs.append(d)
                if k:
                    merged_keys.add(k)
        final_docs = merged_docs[:cap]
    else:
        final_docs = (fresh_docs if fresh_docs else list(fused_docs or []))[:cap]

    updated_seen = merge_seen_chunks(norm_seen, final_docs)

    return {
        "retrieved_docs": final_docs,
        "fresh_docs": fresh_docs,
        "seen_chunks": updated_seen,
        "no_new_evidence": no_new_evidence,
    }
