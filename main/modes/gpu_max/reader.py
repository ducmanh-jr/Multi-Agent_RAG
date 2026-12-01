"""
GPU Max Mode - Agentic Reader Agent (L3-L4 32B Reasoning on Dual T4).
Converts ranked retrieved chunks from the selected PDF into SourceUnits and extracts
structured Markdown tables on top hit pages.
"""

from __future__ import annotations

import os
from typing import Any

from agents.agent2_reader.node import build_source_units_from_chunks, extract_local_tables_for_pages
from agents.agent2_reader.tools.pdf_parser import parse_pdf_document
from core.base_agent import BaseAgent
from core.state import AgentState, deduplicate_and_merge_source_units


class GPUMaxReaderAgent(BaseAgent):
    """Reader Agent for GPU Max Mode: Ranked SourceUnit builder + Table Extractor."""

    def __init__(self, max_internal_retry: int = 2):
        super().__init__(name="GPUMaxReaderAgent", max_internal_retry=max_internal_retry)

    def run(self, state: AgentState) -> dict[str, Any]:
        pdf_path = state.get("pdf_path")
        pdf_paths = state.get("pdf_paths") or ([pdf_path] if pdf_path else [])
        retrieved_docs = state.get("retrieved_docs", []) or []

        self.logger.info(
            f"[GPU Max Reader] Building SourceUnits from {len(retrieved_docs)} chunks "
            f"(pdf_paths={len(pdf_paths)})"
        )

        document_schema: dict[str, Any] = {}
        source_units, pages_covered, curr_offset = build_source_units_from_chunks(retrieved_docs, limit=10)
        table_units, curr_offset = extract_local_tables_for_pages(pdf_paths, pages_covered, max_pages=3, start_offset=curr_offset)
        source_units.extend(table_units)

        for p_path in pdf_paths:
            if p_path and os.path.exists(str(p_path)) and not source_units:
                schema, units = parse_pdf_document(p_path)
                document_schema = schema
                source_units.extend([u.to_dict() for u in units[:12]])

        source_units = deduplicate_and_merge_source_units(source_units)

        if not document_schema:
            document_schema = {
                "doc_id": source_units[0]["doc_id"] if source_units else "unknown",
                "pages_covered": sorted(list(pages_covered)),
                "total_units": len(source_units),
            }

        trace = self.log_action(
            "gpu_max_reading_completed",
            {
                "has_pdf": bool(pdf_path),
                "total_units": len(source_units),
                "pages_covered": sorted(list(pages_covered)),
            },
        )

        return {
            "document_schema": document_schema,
            "source_units": source_units,
            "processing_status": "SUCCESS",
            "reasoning_trace": [trace],
        }


