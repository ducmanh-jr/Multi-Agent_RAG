"""Bind figures selected by the graph to the PDFs selected for this run."""

import os
import re
from urllib.parse import quote


_FIGURE_ID = re.compile(r"fig-[0-9a-f]{24}-p([1-9]\d*)-f[1-9]\d*")


def _path_key(path):
    return os.path.normcase(os.path.realpath(path))


def _valid_bbox(raw):
    if not isinstance(raw, (list, tuple)) or len(raw) < 4:
        return None
    try:
        x0, y0, x1, y1 = (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))
    except (TypeError, ValueError):
        return None
    if x1 <= x0 or y1 <= y0:
        return None
    return [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)]


def _hydrate_figure_region(doc_path: str | None, page: int, figure_id: str, raw_bbox=None) -> tuple[list[float] | None, dict | None]:
    bbox = _valid_bbox(raw_bbox)
    if bbox is None and doc_path and os.path.isfile(doc_path):
        try:
            from core.pdf_figures import extract_pdf_figures

            for item in extract_pdf_figures(doc_path):
                if item.get("figure_id") == figure_id:
                    bbox = _valid_bbox(item.get("bbox"))
                    break
        except Exception:
            bbox = None
    region = None
    if bbox is not None and doc_path and os.path.isfile(doc_path):
        try:
            bbox_pts = [round(float(v), 2) for v in bbox[:4]]
            region = {"bbox": bbox_pts, "page_rotation": 0, "coordinate_space": "pdf_points_top_left"}
        except Exception:
            region = None
    return bbox, region


def pin_answer_figures(trace: list, documents: list, selected_paths: list) -> None:
    """Replace graph-local paths with catalog IDs before exposing or saving a trace."""
    events = [entry for entry in trace if entry.get("action") == "answer_figures"]
    if not events:
        return
    selected = {_path_key(path) for path in selected_paths if path}
    by_path = {}
    for doc in documents:
        path = doc.get("path")
        if path:
            key = _path_key(path)
            if key in selected:
                by_path.setdefault(key, []).append(doc)
    for event in events:
        pinned = []
        seen = set()
        for ref in event.get("figures") or []:
            if not isinstance(ref, dict) or not isinstance(ref.get("source_path"), str):
                continue
            match = _FIGURE_ID.fullmatch(str(ref.get("figure_id", "")))
            page = ref.get("page_no")
            if not match or type(page) is not int or str(page) != match[1]:
                continue
            matches = by_path.get(_path_key(ref["source_path"]), [])
            if len(matches) != 1:
                continue
            doc = matches[0]
            key = (doc["id"], ref["figure_id"])
            if key in seen:
                continue
            seen.add(key)
            bbox, pdfjs_region = _hydrate_figure_region(doc.get("path"), page, ref["figure_id"], ref.get("bbox"))
            entry = {
                "figure_id": ref["figure_id"], "document_id": doc["id"],
                "document_name": doc.get("name") or doc["id"], "page": page,
                "label": str(ref.get("label") or ""), "caption": str(ref.get("caption") or ""),
            }
            if bbox is not None:
                entry["bbox"] = bbox
            if pdfjs_region is not None:
                entry["pdfjs_region"] = pdfjs_region
            pinned.append(entry)
        event["figures"] = pinned


def answer_figures(trace: list) -> list[dict]:
    for event in reversed(trace):
        if event.get("action") == "answer_figures":
            results = []
            for ref in event.get("figures") or []:
                if not (
                    isinstance(ref, dict)
                    and isinstance(ref.get("document_id"), str)
                    and _FIGURE_ID.fullmatch(str(ref.get("figure_id", "")))
                ):
                    continue
                item = {
                    **ref,
                    "image_url": f"/api/documents/{quote(ref['document_id'], safe='')}/figures/{ref['figure_id']}?v=20261203_v11",
                }
                if not item.get("bbox") or not item.get("pdfjs_region"):
                    try:
                        from core import db

                        doc = db.get_document(ref["document_id"])
                        doc_path = (doc or {}).get("path")
                        page_no = int(ref.get("page") or 1)
                        bbox, region = _hydrate_figure_region(doc_path, page_no, ref["figure_id"], item.get("bbox"))
                        if bbox is not None:
                            item["bbox"] = bbox
                        if region is not None:
                            item["pdfjs_region"] = region
                    except Exception:
                        pass
                results.append(item)
            return results
    return []
