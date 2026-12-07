"""
Unified Agentic Tool Registry & Document-Scoped Tool Executor.
Provides 7 standardized tools for L3-L4 Autonomous RAG Agents across all 6 modes:
  1. search_selected_doc(query, top_k=5)
  2. search_hybrid_corpus(query, alpha=0.5, top_k=5)
  3. read_pdf_page(doc_id_or_path, page_number)
  4. extract_table_or_equations(doc_id_or_path, page_number)
  5. python_math_eval(expression)
  6. request_more_context(missing_points)
  7. finish_answer(answer, citations, confidence)

Also resolves the Critical Retrieval Scope Bug by ensuring user-selected PDFs
(state["pdf_path"]) are dynamically parsed, cached, and prioritized across EVERY mode.
"""

from __future__ import annotations

import ast
import math
import operator
import os
import re
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Optional

from core.config import settings
from utils.logger import logger


# In-memory LRU cache of parsed PDF chunks keyed by absolute file path + mtime
_PDF_CHUNK_CACHE: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
_PDF_CACHE_LOCK = threading.Lock()
_MAX_PDF_CACHE_ENTRIES = 16

def clear_pdf_cache() -> None:
    """Clears the in-memory parsed PDF chunks cache to free memory and force re-index."""
    with _PDF_CACHE_LOCK:
        _PDF_CHUNK_CACHE.clear()


def _ocr_scanned_pages_cached(
    resolved_path: str,
    pdf_doc: Any,
    scanned_indices: list[int],
    mtime: float,
    max_uncached_pages: int = 60,
) -> dict[int, str]:
    """Run parallel OCR on scanned PDF pages with disk JSON cache keyed by mtime."""
    import json
    from concurrent.futures import ThreadPoolExecutor

    cache_path = Path(f"{resolved_path}.ocr_cache.json")
    cached_pages: dict[str, str] = {}
    if cache_path.exists():
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            if abs(float(payload.get("mtime", -1)) - float(mtime)) < 1e-3:
                cached_pages = {str(k): str(v) for k, v in (payload.get("pages") or {}).items()}
        except Exception:
            cached_pages = {}

    results: dict[int, str] = {}
    to_ocr: list[tuple[int, bytes]] = []
    for idx in scanned_indices:
        pno = idx + 1
        if str(pno) in cached_pages:
            txt = cached_pages[str(pno)].strip()
            if txt:
                results[pno] = txt
        elif len(to_ocr) < max_uncached_pages:
            try:
                png = pdf_doc[idx].get_pixmap(dpi=150).tobytes("png")
                to_ocr.append((pno, png))
            except Exception:
                continue

    if to_ocr:
        try:
            from core.figure_reader import _recognize

            def _ocr_one(item: tuple[int, bytes]) -> tuple[int, str]:
                pno, png = item
                _eng, txt = _recognize(png)
                return pno, re.sub(r"[ \t]+", " ", txt or "").strip()

            with ThreadPoolExecutor(max_workers=4) as pool:
                for pno, txt in pool.map(_ocr_one, to_ocr):
                    cached_pages[str(pno)] = txt
                    if txt:
                        results[pno] = txt

            try:
                cache_path.write_text(
                    json.dumps({"mtime": mtime, "pages": cached_pages}, ensure_ascii=False),
                    encoding="utf-8",
                )
            except Exception:
                pass
        except Exception as exc:
            logger.debug(f"[OCR] Scanned PDF OCR skipped: {exc}")

    return results


def load_or_parse_selected_pdf(
    pdf_path: Optional[str],
    chunk_size_words: Any = 240,
    overlap_words: int = 50,
    root_dir: Optional[str] = None,
) -> list[dict[str, Any]]:
    """
    Dynamically parses and caches the user-selected PDF document with sentence-window preservation.
    Guarantees that when a user selects a document in the UI, ALL 6 modes (CPU Min, CPU Max,
    Gemini, Kaggle FN, Kaggle Max, Hybrid) retrieve directly from that document!
    """
    if not pdf_path:
        return []
    # Support legacy/convenience call load_or_parse_selected_pdf(selected_doc, root_dir_str)
    if isinstance(chunk_size_words, (str, Path)):
        root_dir = str(chunk_size_words)
        chunk_size_words = 240
    else:
        try:
            chunk_size_words = int(chunk_size_words)
        except Exception:
            chunk_size_words = 240

    resolved = str(pdf_path).strip()
    if not os.path.exists(resolved):
        candidate = os.path.join(settings.UPLOAD_DIR, os.path.basename(resolved))
        if os.path.exists(candidate):
            resolved = candidate
        elif root_dir and os.path.exists(os.path.join(root_dir, "uploads", os.path.basename(resolved))):
            resolved = os.path.join(root_dir, "uploads", os.path.basename(resolved))
        else:
            return []

    try:
        mtime = os.path.getmtime(resolved)
    except Exception:
        mtime = 0.0
    cache_key = f"{os.path.abspath(resolved)}::{mtime}"
    with _PDF_CACHE_LOCK:
        if cache_key in _PDF_CHUNK_CACHE:
            _PDF_CHUNK_CACHE.move_to_end(cache_key)
            return _PDF_CHUNK_CACHE[cache_key]

    doc_title = Path(resolved).stem
    doc_title = re.sub(r"^[0-9a-f]{8}_", "", doc_title)
    ext = Path(resolved).suffix.lower()
    chunks: list[dict[str, Any]] = []

    # 1. Standard PDF Parsing with PyMuPDF
    if ext == ".pdf":
        try:
            import fitz  # PyMuPDF

            pdf_doc = fitz.open(resolved)
            try:
                page_texts: dict[int, str] = {}
                scanned_indices: list[int] = []
                for page_idx, page in enumerate(pdf_doc):
                    raw_text = page.get_text("text") or ""
                    raw_text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]+", " ", raw_text)
                    clean_text = re.sub(r"[ \t]+", " ", raw_text).strip()
                    if clean_text:
                        page_texts[page_idx + 1] = clean_text
                    else:
                        scanned_indices.append(page_idx)

                if scanned_indices:
                    ocr_map = _ocr_scanned_pages_cached(resolved, pdf_doc, scanned_indices, mtime)
                    page_texts.update(ocr_map)

                for page_no in sorted(page_texts.keys()):
                    clean_text = page_texts[page_no]
                    if not clean_text:
                        continue

                    # Split into sentences first so chunks never cut mid-sentence
                    sentences = [
                        s.strip()
                        for s in re.split(r"(?<=[.!?।])\s+|\n{2,}", clean_text)
                        if len(s.strip()) > 12
                    ]
                    if not sentences:
                        sentences = [clean_text]

                    current_sents: list[str] = []
                    current_words = 0
                    sub_idx = 1

                    for sent in sentences:
                        w_count = len(sent.split())
                        if current_words + w_count > chunk_size_words and current_sents:
                            chunk_body = " ".join(current_sents).strip()
                            cid = f"{doc_title}_p{page_no}_c{sub_idx}"
                            chunks.append(
                                {
                                    "id": cid,
                                    "chunk_id": cid,
                                    "doc_id": doc_title,
                                    "title": doc_title,
                                    "page_no": page_no,
                                    "page": page_no,
                                    "text": chunk_body,
                                    "content": chunk_body,
                                    "sentences": list(current_sents),
                                    "source_path": resolved,
                                    "is_selected_pdf": True,
                                }
                            )
                            sub_idx += 1
                            current_sents = current_sents[-2:] if len(current_sents) >= 2 else current_sents[-1:]
                            current_words = sum(len(x.split()) for x in current_sents)

                        current_sents.append(sent)
                        current_words += w_count

                    if current_sents:
                        chunk_body = " ".join(current_sents).strip()
                        cid = f"{doc_title}_p{page_no}_c{sub_idx}"
                        chunks.append(
                            {
                                "id": cid,
                                "chunk_id": cid,
                                "doc_id": doc_title,
                                "title": doc_title,
                                "page_no": page_no,
                                "page": page_no,
                                "text": chunk_body,
                                "content": chunk_body,
                                "sentences": list(current_sents),
                                "source_path": resolved,
                                "is_selected_pdf": True,
                            }
                        )
            finally:
                pdf_doc.close()
        except Exception as exc:
            logger.warning(f"[ToolRegistry] PyMuPDF parse failed on '{resolved}', falling back to text: {exc}")

    # 2. Multi-Format Text/Markdown/DOCX/Log Parsing (or PDF Fallback)
    if not chunks:
        raw_text = ""
        if ext == ".docx":
            try:
                import docx
                doc = docx.Document(resolved)
                paras = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
                for tbl in doc.tables:
                    for row in tbl.rows:
                        row_vals = [c.text.strip() for c in row.cells]
                        if any(row_vals):
                            paras.append(" | ".join(row_vals))
                raw_text = "\n\n".join(paras)
            except Exception as exc:
                logger.warning(f"[ToolRegistry] DOCX parse error on '{resolved}': {exc}")
        else:
            for enc in ["utf-8", "utf-8-sig", "latin-1"]:
                try:
                    with open(resolved, "r", encoding=enc, errors="replace") as f:
                        raw_text = f.read()
                    break
                except Exception:
                    continue

        if raw_text and raw_text.strip():
            clean_text = raw_text.strip()
            # Split by section headers, form feeds, or horizontal rules to preserve structure
            sections = re.split(r"(?:\x0c|\n(?=#+\s)|\n-{3,}\n)", clean_text)
            page_no = 1
            sub_idx = 1
            current_page_words = 0
            current_sents = []
            current_words = 0

            for sec in sections:
                sec = sec.strip()
                if not sec:
                    continue
                sentences = [
                    s.strip()
                    for s in re.split(r"(?<=[.!?।])\s+|\n{2,}", sec)
                    if len(s.strip()) > 8
                ]
                if not sentences:
                    sentences = [sec]

                for sent in sentences:
                    w_count = len(sent.split())
                    # Virtual page break around ~400 words per page
                    if current_page_words + w_count > 400 and current_sents:
                        page_no += 1
                        current_page_words = 0
                        sub_idx = 1

                    if current_words + w_count > chunk_size_words and current_sents:
                        chunk_body = " ".join(current_sents).strip()
                        cid = f"{doc_title}_p{page_no}_c{sub_idx}"
                        chunks.append(
                            {
                                "id": cid,
                                "chunk_id": cid,
                                "doc_id": doc_title,
                                "title": doc_title,
                                "page_no": page_no,
                                "page": page_no,
                                "text": chunk_body,
                                "content": chunk_body,
                                "sentences": list(current_sents),
                                "source_path": resolved,
                                "is_selected_pdf": True,
                            }
                        )
                        sub_idx += 1
                        current_sents = current_sents[-2:] if len(current_sents) >= 2 else current_sents[-1:]
                        current_words = sum(len(x.split()) for x in current_sents)

                    current_sents.append(sent)
                    current_words += w_count
                    current_page_words += w_count

            if current_sents:
                chunk_body = " ".join(current_sents).strip()
                cid = f"{doc_title}_p{page_no}_c{sub_idx}"
                chunks.append(
                    {
                        "id": cid,
                        "chunk_id": cid,
                        "doc_id": doc_title,
                        "title": doc_title,
                        "page_no": page_no,
                        "page": page_no,
                        "text": chunk_body,
                        "content": chunk_body,
                        "sentences": list(current_sents),
                        "source_path": resolved,
                        "is_selected_pdf": True,
                    }
                )

    if chunks:
        with _PDF_CACHE_LOCK:
            if cache_key in _PDF_CHUNK_CACHE:
                _PDF_CHUNK_CACHE.move_to_end(cache_key)
            else:
                if len(_PDF_CHUNK_CACHE) >= _MAX_PDF_CACHE_ENTRIES:
                    _PDF_CHUNK_CACHE.popitem(last=False)
            _PDF_CHUNK_CACHE[cache_key] = chunks
    return chunks


def read_pdf_page_tool(pdf_path: Optional[str], page_number: int = 1) -> str:
    """Reads the full text of a specific page (1-indexed) from the selected PDF."""
    chunks = load_or_parse_selected_pdf(pdf_path)
    if not chunks:
        return f"Không tìm thấy tài liệu PDF tại đường dẫn: {pdf_path}"
    page_chunks = [c["text"] for c in chunks if int(c.get("page_no", 1)) == int(page_number)]
    if not page_chunks:
        max_page = max((int(c.get("page_no", 1)) for c in chunks), default=1)
        return f"Trang {page_number} không có nội dung (Tài liệu có tối đa {max_page} trang)."
    return f"[Trang {page_number}]:\n" + "\n\n".join(page_chunks)


def extract_table_or_equations_tool(pdf_path: Optional[str], page_number: int = 1) -> str:
    """Extracts structured tables and numerical rows from a specific PDF page using PyMuPDF find_tables() or markdown tables."""
    if not pdf_path or not os.path.exists(str(pdf_path)):
        return "Không có đường dẫn tài liệu hợp lệ để trích xuất bảng."

    ext = Path(str(pdf_path)).suffix.lower()
    if ext != ".pdf":
        # Extract markdown table rows from text/markdown file
        chunks = load_or_parse_selected_pdf(pdf_path)
        matching_chunks = [c for c in chunks if int(c.get("page_no") or 1) == page_number] or chunks
        tables = []
        for c in matching_chunks:
            txt = c.get("text", "")
            if "|" in txt:
                table_lines = [line.strip() for line in txt.splitlines() if "|" in line]
                if len(table_lines) >= 2:
                    tables.append("\n".join(table_lines))
        if tables:
            return f"### Bảng (Trang {page_number})\n" + "\n\n".join(tables[:2])
        return f"Không phát hiện bảng biểu trên trang {page_number}."

    try:
        import fitz

        doc = fitz.open(str(pdf_path))
        try:
            if page_number < 1 or page_number > len(doc):
                return f"Số trang {page_number} nằm ngoài phạm vi tài liệu (1..{len(doc)})."
            page = doc[page_number - 1]
            markdown_tables: list[str] = []
            seen_sigs: set[str] = set()
            # 1. Extract LaTeX booktabs tables FIRST (clean multi-column alignment without <br>/ColN artifacts)
            try:
                from core.pdf_booktabs import extract_booktabs_tables_from_page

                bt_tables = extract_booktabs_tables_from_page(page, fitz.Matrix(1, 1))
                for _bbox, rows in bt_tables:
                    if not rows or len(rows) < 2:
                        continue
                    # Flatten 2-row or 3-row grouped headers (e.g. BLEU / Model / EN-DE EN-FR)
                    norm_rows = [list(r) for r in rows]
                    if (
                        len(norm_rows) >= 4
                        and sum(1 for c in norm_rows[1] if str(c or "").strip()) == 1
                        and not any(re.match(r"^\d[\d\s.,]*$", str(c or "").strip()) for c in norm_rows[1] if str(c or "").strip())
                        and any(str(c or "").strip() == "" for c in norm_rows[0])
                    ):
                        for ci, val in enumerate(norm_rows[1]):
                            v = str(val or "").strip()
                            if v and not str(norm_rows[0][ci] or "").strip():
                                norm_rows[0][ci] = v
                        norm_rows.pop(1)
                    if (
                        len(norm_rows) >= 3
                        and len(norm_rows[0]) == len(norm_rows[1])
                        and any(str(c or "").strip() == "" for c in norm_rows[0])
                        and sum(1 for c in norm_rows[1] if str(c or "").strip() and not re.match(r"^\d[\d\s.,]*$", str(c).strip())) >= max(2, len(norm_rows[1]) - 2)
                    ):
                        r0 = [str(c or "").strip() for c in norm_rows[0]]
                        r1 = [str(c or "").strip() for c in norm_rows[1]]
                        merged_hdr = []
                        last_grp = ""
                        for i in range(len(r0)):
                            grp = r0[i]
                            if grp:
                                last_grp = grp
                            elif r1[i]:
                                if i + 1 < len(r0) and r0[i + 1]:
                                    grp = r0[i + 1]
                                elif last_grp and i > 0 and r1[i - 1]:
                                    grp = last_grp
                            sub = r1[i]
                            if grp and sub and grp != sub:
                                merged_hdr.append(f"{grp} ({sub})")
                            else:
                                merged_hdr.append(grp or sub)
                        norm_rows = [merged_hdr] + norm_rows[2:]
                    header = " | ".join(str(c or "").strip() for c in norm_rows[0])
                    sep = " | ".join("---" for _ in norm_rows[0])
                    body = "\n".join("| " + " | ".join(str(c or "").strip() for c in r) + " |" for r in norm_rows[1:])
                    md_bt = f"| {header} |\n| {sep} |\n{body}"
                    sig = re.sub(r"\s+", "", md_bt)[:120]
                    if sig not in seen_sigs:
                        seen_sigs.add(sig)
                        markdown_tables.append(f"### Bảng trích xuất (Trang {page_number})\n{md_bt}")
            except Exception:
                pass
            # 2. Fallback/supplement with PyMuPDF find_tables(), skipping <br>/ColN-mangled duplicates when booktabs already succeeded
            if hasattr(page, "find_tables"):
                tabs = page.find_tables()
                for idx, tab in enumerate(tabs.tables):
                    try:
                        md = tab.to_markdown()
                        if md and md.strip():
                            if markdown_tables and ("<br>" in md or re.search(r"\|Col\d+\|", md)):
                                continue
                            sig = re.sub(r"\s+", "", md)[:120]
                            if sig not in seen_sigs:
                                seen_sigs.add(sig)
                                markdown_tables.append(f"### Bảng trích xuất (Trang {page_number})\n{md.strip()}")
                    except Exception:
                        pass
            if not markdown_tables:
                return f"Không phát hiện bảng biểu trên trang {page_number}."
            return "\n\n".join(markdown_tables)
        finally:
            doc.close()
    except Exception as exc:
        return f"Lỗi trích xuất bảng biểu: {exc}"


def _safe_pow(base: float, exp: float) -> float:
    """Safe power calculation strictly bounded to avoid CPU/RAM exhaustion DoS."""
    if abs(exp) > 100:
        raise ValueError(f"Số mũ {exp} vượt quá giới hạn an toàn (tối đa 100).")
    if abs(base) > 1e6 and exp > 10:
        raise ValueError("Cơ số và số mũ quá lớn, có nguy cơ gây tràn tài nguyên.")
    try:
        res = operator.pow(base, exp)
        if math.isinf(res) or math.isnan(res):
            raise OverflowError("Kết quả lũy thừa vượt quá giá trị số thực.")
        return float(res)
    except OverflowError:
        raise OverflowError("Phép tính lũy thừa gây tràn số học.")


_SAFE_OPS: dict[type, Callable[..., Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: _safe_pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_math_eval(expression: str) -> str:
    """Safely evaluates mathematical expressions (sum, diff, percentage, ratio) without eval()."""
    def _eval_node(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Num):  # Python 3.7 compat
            return float(node.n)  # type: ignore[arg-type]
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
            return float(_SAFE_OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right)))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
            return float(_SAFE_OPS[type(node.op)](_eval_node(node.operand)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn_name = node.func.id
            args = [_eval_node(a) for a in node.args]
            safe_funcs = {
                "round": round,
                "abs": abs,
                "min": min,
                "max": max,
                "sqrt": math.sqrt,
            }
            if fn_name in safe_funcs:
                return float(safe_funcs[fn_name](*args))
        raise ValueError(f"Biểu thức không được phép: {ast.dump(node)}")

    try:
        clean_expr = expression.strip().replace("%", "/100.0")
        tree = ast.parse(clean_expr, mode="eval")
        result = _eval_node(tree)
        return f"{result:.6g}"
    except Exception as exc:
        return f"MathError: {exc}"


def get_gemini_tool_declarations() -> list[dict[str, Any]]:
    """Returns OpenAI / Gemini compatible tool schemas for L3-L4 ReAct agents."""
    return [
        {
            "name": "search_selected_doc",
            "description": "Tìm kiếm đoạn văn bản trong tài liệu PDF người dùng đang chọn theo câu truy vấn.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "query": {"type": "STRING", "description": "Câu truy vấn tìm kiếm cụ thể."},
                    "top_k": {"type": "INTEGER", "description": "Số lượng đoạn văn cần lấy (mặc định 5)."},
                },
                "required": ["query"],
            },
        },
        {
            "name": "read_pdf_page",
            "description": "Đọc toàn văn nội dung của một trang cụ thể trong tài liệu PDF đang chọn.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "page_number": {"type": "INTEGER", "description": "Số trang PDF cần đọc (bắt đầu từ 1)."},
                },
                "required": ["page_number"],
            },
        },
        {
            "name": "extract_table_or_equations",
            "description": "Trích xuất bảng số liệu hoặc công thức từ một trang PDF cụ thể dưới dạng Markdown.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "page_number": {"type": "INTEGER", "description": "Số trang PDF chứa bảng biểu."},
                },
                "required": ["page_number"],
            },
        },
        {
            "name": "python_math_eval",
            "description": "Tính toán biểu thức toán học chính xác (tỷ lệ %, tổng, hiệu, trung bình).",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "expression": {"type": "STRING", "description": "Biểu thức số học hợp lệ, ví dụ '(125 - 100) / 100 * 100'."},
                },
                "required": ["expression"],
            },
        },
    ]
