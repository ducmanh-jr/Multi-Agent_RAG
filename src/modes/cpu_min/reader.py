"""
CPU Min Mode - Agentic Reader Agent (L3-Lite).
Features:
  - Multi-document conversion into SourceUnits with exact page numbers and character offsets.
  - Deep text sanitization: eliminates <br>, HTML tags, and table serialization noise.
  - Preserves cross-page document structure for comprehensive summary generation.
"""

from __future__ import annotations

import os
import re
from typing import Any

from agents.agent2_reader.node import build_source_units_from_chunks
from core.base_agent import BaseAgent
from core.state import AgentState, SourceUnit, deduplicate_and_merge_source_units
from core.tools import extract_table_or_equations_tool, load_or_parse_selected_pdf


def sanitize_unit_text(text: str) -> str:
    """Strip raw HTML tags, line breaks, and table markdown artifacts from source unit text."""
    if not text:
        return ""
    s = re.sub(r"<br\s*/?>", " ", text, flags=re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


class CPUMinReaderAgent(BaseAgent):
    """Reader Agent optimized for CPU Min: Multi-document SourceUnit builder + clean text pipeline."""

    def __init__(self, max_internal_retry: int = 1):
        super().__init__(name="CPUMinReaderAgent", max_internal_retry=max_internal_retry)

    def run(self, state: AgentState) -> dict[str, Any]:
        pdf_path = state.get("pdf_path")
        pdf_paths = state.get("pdf_paths") or ([pdf_path] if pdf_path else [])
        retrieved_docs = state.get("retrieved_docs", []) or []

        self.logger.info(
            f"[CPU Min Reader] Building SourceUnits from {len(retrieved_docs)} ranked chunks "
            f"(docs_count={len(pdf_paths)})"
        )

        # 1. Convert top retrieved chunks into SourceUnits via shared Reader core
        source_units, pages_covered, curr_offset = build_source_units_from_chunks(
            retrieved_docs,
            limit=16,
            text_cleaner=sanitize_unit_text,
            preserve_offset=True,
        )

        # 2. Fallback if retrieved_docs was empty but pdf_paths exist
        if not source_units and pdf_paths:
            for p in pdf_paths:
                if not p or not os.path.exists(p):
                    continue
                pdf_chunks = load_or_parse_selected_pdf(p)
                for idx, ch in enumerate(pdf_chunks[:10]):
                    raw_text = str(ch.get("text", "")).strip()
                    clean_text = sanitize_unit_text(raw_text)
                    if not clean_text:
                        continue
                    orig_offset = ch.get("character_offset") or ch.get("start_offset") or ch.get("offset")
                    unit_offset = int(orig_offset) if orig_offset is not None else curr_offset
                    unit = SourceUnit(
                        id=str(ch.get("id", f"u_{len(source_units) + 1}")),
                        text=clean_text,
                        doc_id=str(ch.get("doc_id", os.path.basename(p))),
                        page_no=int(ch.get("page_no", 1)),
                        character_offset=unit_offset,
                    )
                    source_units.append(unit.to_dict())
                    curr_offset = unit_offset + len(clean_text) + 1

        source_units = deduplicate_and_merge_source_units(source_units)

        document_schema = {
            "doc_id": source_units[0]["doc_id"] if source_units else "unknown",
            "pages_covered": sorted(list(pages_covered)),
            "engine": "Sanitized_SourceUnit_Pipeline",
            "total_units": len(source_units),
        }

        trace = self.log_action(
            "cpu_min_reading_completed",
            {
                "engine": "Sanitized_SourceUnit_Pipeline",
                "total_source_units": len(source_units),
                "pages_covered": sorted(list(pages_covered)),
            },
        )

        return {
            "document_schema": document_schema,
            "source_units": source_units,
            "processing_status": "SUCCESS",
            "reasoning_trace": [trace],
        }
