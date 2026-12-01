"""Shared Retrieval Core modules (corpus loading, PDF/searcher building, lexical RRF, seen-chunk dedup)."""

from agents.agent1_retrieval.core.corpus import load_corpus_into_searchers
from agents.agent1_retrieval.core.lexical_rrf import (
    apply_entity_priority_boost,
    execute_lexical_rrf_search,
)
from agents.agent1_retrieval.core.searchers import (
    build_active_searchers,
    compute_file_fingerprint,
    resolve_pdf_paths,
)
from agents.agent1_retrieval.core.seen_chunks import apply_seen_chunks_dedup

__all__ = [
    "load_corpus_into_searchers",
    "resolve_pdf_paths",
    "compute_file_fingerprint",
    "build_active_searchers",
    "execute_lexical_rrf_search",
    "apply_entity_priority_boost",
    "apply_seen_chunks_dedup",
]
