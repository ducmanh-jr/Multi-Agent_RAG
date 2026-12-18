"""Minimal sentence boundary regex dependency imported by research_rag.pdf_*_evidence."""

import re

SENTENCE_BREAK = re.compile(
    r"(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bvs\.)(?<!\bal\.)(?<!\bDr\.)(?<!\bFig\.)(?<!\bEq\.)"
    r"(?<=[.!?;])\s+(?=[^\W_])",
    re.I,
)
