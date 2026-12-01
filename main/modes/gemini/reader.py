"""
Gemini Mode - Agentic Reader Agent (L3-L4).
Converts ranked retrieved chunks into SourceUnits and extracts structured Markdown tables
from top hit PDF pages when numeric or comparative analysis is needed.
"""

from __future__ import annotations

import os
from typing import Any

from agents.agent2_reader.node import build_source_units_from_chunks, extract_local_tables_for_pages
from agents.agent2_reader.tools.pdf_parser import parse_pdf_document
from core.base_agent import BaseAgent
from core.state import AgentState, deduplicate_and_merge_source_units


class GeminiReaderAgent(BaseAgent):
    """Reader Agent for Gemini Mode: Ranked SourceUnit builder + Table Extractor."""

    def __init__(self, max_internal_retry: int = 2):
        super().__init__(name="GeminiReaderAgent", max_internal_retry=max_internal_retry)

    def run(self, state: AgentState) -> dict[str, Any]:
        pdf_path = state.get("pdf_path")
        pdf_paths = state.get("pdf_paths") or ([pdf_path] if pdf_path else [])
        retrieved_docs = state.get("retrieved_docs", []) or []

        self.logger.info(
            f"[Gemini Reader] Parsing pdf_path={os.path.basename(pdf_path) if pdf_path else 'None'}, "
            f"retrieved={len(retrieved_docs)}"
        )

        document_schema: dict[str, Any] = {}
        # 1. Convert top ranked retrieved_docs into SourceUnits via shared Reader core
        source_units, pages_covered, curr_offset = build_source_units_from_chunks(retrieved_docs, limit=10)

        # 2. Extract Markdown tables from top hit pages when a PDF is selected
        if pdf_path and os.path.exists(str(pdf_path)):
            table_units, curr_offset = extract_local_tables_for_pages([str(pdf_path)], pages_covered, max_pages=3, start_offset=curr_offset)
            source_units.extend(table_units)

            if not source_units:
                for p in pdf_paths:
                    if p and os.path.exists(p):
                        schema, units = parse_pdf_document(p)
                        if not document_schema:
                            document_schema = schema
                        source_units.extend([u.to_dict() for u in units[:8]])

        source_units = deduplicate_and_merge_source_units(source_units)

        if not document_schema:
            document_schema = {
                "doc_id": source_units[0]["doc_id"] if source_units else "unknown",
                "pages_covered": sorted(list(pages_covered)),
                "total_units": len(source_units),
            }

        trace = self.log_action(
            "gemini_reading_completed",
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
