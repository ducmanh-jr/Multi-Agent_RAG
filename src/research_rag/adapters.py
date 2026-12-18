"""Small adapters around the existing agents; no model is loaded on import."""

from __future__ import annotations

import hashlib
import importlib
import re
import math
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .state import SourceChunk
from .pdf_cell_context import coordinate_chunks
from .pdf_direct_evidence import corpus_annotation_page_priority
from .pdf_scoped_evidence import corroborating_page_priority
from .pdf_explanatory_evidence import explanation_page_priority
from .pdf_table_grid import named_tables, registered_table_chunks, table_rows
from .planning import evidence_query


class ReaderBatchError(RuntimeError):
    """Keep page decisions when a batch fails, without publishing rejected text."""
    def __init__(self, diagnostics: dict):
        super().__init__("Reader did not accept the selected page batch")
        self.diagnostics = diagnostics


class PdfReader:
    def __init__(self, agent: Any = None, *, max_pages: int = 20, max_chunk_chars: int = 2000,
                 table_coordinates: dict | None = None) -> None:
        if max_pages < 1 or max_chunk_chars < 1:
            raise ValueError("Reader limits must be positive")
        self.agent = agent
        self.max_pages = max_pages
        self.max_chunk_chars = max_chunk_chars
        self.table_coordinates = table_coordinates or {}

    def read(self, pdf_path: str) -> list[SourceChunk]:
        """Compatibility entry point for extraction evaluations: read every permitted page."""
        return self._read(pdf_path, question="", excluded_pages=[], page_batch=None)["chunks"]

    def read_for_question(self, pdf_path: str, *, question: str, excluded_pages: list[int],
                          page_batch: int = 3) -> dict:
        return self._read(pdf_path, question=question, excluded_pages=excluded_pages, page_batch=page_batch)

    def recover_for_question(self, pdf_path: str, *, question: str, excluded_pages: list[int],
                             deadline_at: float) -> dict:
        return self._read(pdf_path, question=question, excluded_pages=excluded_pages, page_batch=None,
                          native_deadline=deadline_at)

    def _read(self, pdf_path: str, *, question: str, excluded_pages: list[int], page_batch: int | None,
              native_deadline: float | None = None) -> dict:
        import fitz

        path = Path(pdf_path).resolve()
        if not path.is_file() or path.suffix.lower() != ".pdf":
            raise ValueError("pdf_path must point to an existing PDF")
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for part in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(part)
        document_hash = digest.hexdigest()[:16]
        with fitz.open(path) as document:
            page_count = len(document)
            if page_count > self.max_pages:
                raise ValueError(f"PDF has {page_count} pages, above max_pages={self.max_pages}")
            candidates = [i for i in range(page_count) if i not in excluded_pages]
            terms = set(re.findall(r"\w+", evidence_query(question).casefold()))
            # Cheap lexical preview selects expensive OCR/layout work. Empty/scanned pages
            # remain candidates and are visited on subsequent requests, never deemed irrelevant.
            previews = {i: document[i].get_text() for i in candidates}
            tokens = {i: set(re.findall(r"\w+", text.casefold())) for i, text in previews.items()}
            weights = {term: 1 + math.log((1 + len(candidates)) / (1 + sum(term in t for t in tokens.values()))) for term in terms}
            requested = named_tables(question)
            def rank(i):
                captions = set(re.findall(r"(?im)^\s*(?:table|bảng)\s+(\d+[a-z]?)\s*[:.]", previews[i]))
                abstract = bool(terms & {"objective", "aim", "goal", "mục", "tiêu"}) and bool(re.search(r"(?im)^abstract\s*$", previews[i]))
                return (-len(requested & {c.casefold() for c in captions}), -int(abstract),
                        -corpus_annotation_page_priority(question, previews[i]) if i == 0 else 0,
                        -corroborating_page_priority(question, previews[i]),
                        -explanation_page_priority(question, previews[i]),
                        -sum(weights[t] for t in terms & tokens[i]), i)
            ranked = sorted(candidates, key=rank)
            selected = ranked if page_batch is None else ranked[:page_batch]
            tables = self.table_coordinates.get(digest.hexdigest(), [])
            if isinstance(tables, dict) and tables.get("origin") == "automatic":
                automatic = tables["tables"]
                cells_by_page = {
                    i: registered_table_chunks(document[i], document_hash,
                                              [table for table in automatic if table["page"] == i + 1])
                    for i in selected
                }
            else:
                cells_by_page = {
                    i: coordinate_chunks(document[i], document_hash, [table for table in tables if table["page"] == i + 1])
                    for i in selected
                } if tables else {}
            grids_by_page = {i: table_rows(document[i], document_hash, question) for i in selected} if requested else {}
            native_blocks = {}
            if native_deadline is not None:
                for i in selected:
                    if time.time() >= native_deadline:
                        raise TimeoutError("PDF recovery deadline reached")
                    native_blocks[i] = [
                        SimpleNamespace(text=block[4], bbox=block[:4], label="text", source_tool="pdf_native_recovery")
                        for block in document[i].get_text("blocks", sort=True) if block[6] == 0 and block[4].strip()
                    ]
        if native_deadline is None and self.agent is None:
            agent_class = importlib.import_module("train_agent2_reader.reader_agent").ReaderAgent
            model_dir = Path(__file__).resolve().parents[1] / "train_agent2_reader" / "layoutlmv3_doclaynet_model"
            self.agent = agent_class(layoutlmv3_model_dir=str(model_dir))

        chunks: list[SourceChunk] = []
        page_trials = []
        diagnostics = {"page_count": page_count, "selected_pages": selected,
                       "page_trials": page_trials,
                       "selection_method": "lexical_preview" if question else "all_pages"}
        if native_deadline is not None:
            diagnostics["selection_method"] = "native_text_recovery"
            diagnostics["unreadable_pages"] = [i for i in selected if not native_blocks[i]]
        for page_no in selected:
            try:
                if native_deadline is None:
                    result = self.agent.process_page(str(path), page_no)
                else:
                    result = {"success": bool(native_blocks[page_no]), "blocks": native_blocks[page_no],
                              "final_tool": "pdf_native_recovery"}
            except Exception as exc:
                page_trials.append({"page_no": page_no, "accepted": False,
                                    "error_type": type(exc).__name__})
                raise ReaderBatchError(diagnostics) from exc
            page_trials.append({"page_no": page_no, "attempts": result.get("attempts", []),
                                "final_tool": result.get("final_tool"), "accepted": result.get("success") is True})
            if result.get("success") is not True:
                if native_deadline is not None:
                    continue
                raise ReaderBatchError(diagnostics)
            chunks.extend(cells_by_page.get(page_no, []))
            chunks.extend(grids_by_page.get(page_no, []))
            for block_no, block in enumerate(result.get("blocks", [])):
                text = str(block.text).strip()
                if not text:
                    continue
                for part_no, start in enumerate(range(0, len(text), self.max_chunk_chars)):
                    part = text[start:start + self.max_chunk_chars]
                    source_id = f"pdf:{document_hash}:p{page_no}:b{block_no}:c{part_no}"
                    chunks.append({
                        "doc_id": source_id,
                        "source_id": source_id,
                        "text": part,
                        "metadata": {
                            "page_no": page_no,
                            "bbox": list(block.bbox),
                            "label": block.label,
                            "source_tool": block.source_tool,
                        },
                        "score": 0.0,
                        "method": "reader",
                    })
        read_pages = [i for i in selected if i not in diagnostics.get("unreadable_pages", [])]
        return {"chunks": chunks, "read_pages": read_pages,
                "remaining_pages": [i for i in candidates if i not in read_pages],
                "diagnostics": diagnostics}
