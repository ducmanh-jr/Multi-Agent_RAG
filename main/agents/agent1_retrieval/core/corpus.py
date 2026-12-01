"""Shared JSONL corpus loader for SQLiteFTS5Searcher and SimpleBM25."""

from __future__ import annotations

import json
import os
from typing import Any

from agents.agent1_retrieval.tools.bm25 import SimpleBM25
from agents.agent1_retrieval.tools.fts5_search import SQLiteFTS5Searcher
from utils.logger import logger


def load_corpus_into_searchers(
    corpus_path: str,
    fts5_searcher: SQLiteFTS5Searcher,
    bm25_searcher: SimpleBM25,
) -> int:
    """Loads JSONL documents from `corpus_path` into both lexical searchers. Returns loaded count."""
    if not corpus_path or not os.path.exists(corpus_path):
        return 0

    docs: list[dict[str, Any]] = []
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                docs.append(json.loads(line))

    if docs:
        fts5_searcher.fit(docs)
        bm25_searcher.fit(docs)
        logger.info(f"[Retrieval Core] Loaded {len(docs)} chunks from corpus: {corpus_path}")

    return len(docs)
