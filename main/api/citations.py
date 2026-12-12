"""Persist audited evidence and resolve document routes in the local catalog."""

import hashlib
import os
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

from core.citation_audit import citation_location, citation_source_units, evidence_quote, get_citation_audit
from core.state import AgentState, compute_context_hash


def _norm_path_key(raw: str | Path) -> str:
    return os.path.normcase(os.path.normpath(os.path.abspath(str(raw))))


def file_sha256(path: Path) -> str | None:
    try:
        with path.open("rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest()
    except OSError:
        return None


def _document_aliases(documents: list[dict[str, Any]]) -> dict[str, set[str]]:
    aliases = defaultdict(set)
    for document in documents:
        document_id = document["id"]
        aliases[document_id].add(document_id)
        sha = str(document.get("sha256") or "").strip().lower()
        for field in ("name", "path"):
            raw = document.get(field)
            if raw:
                path = PurePosixPath(raw.replace("\\", "/"))
                for alias in {raw, path.name, path.stem}:
                    aliases[alias].add(document_id)
                if sha:
                    aliases[f"{path.stem}__{sha[:8]}"].add(document_id)
                    # Strip leading upload prefix if present to match display_title__sha8 too
                    clean_stem = path.stem
                    for pref in (f"{document_id}_",):
                        if clean_stem.startswith(pref):
                            clean_stem = clean_stem[len(pref):]
                    aliases[f"{clean_stem}__{sha[:8]}"].add(document_id)
    return aliases


def _valid_bbox(raw: Any) -> list[float] | None:
    if not isinstance(raw, (list, tuple)) or len(raw) < 4:
        return None
    try:
        x0, y0, x1, y1 = (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))
    except (TypeError, ValueError):
        return None
    if x1 <= x0 or y1 <= y0:
        return None
    return [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)]


def citation_references(
    trace: list[dict[str, Any]], spans: list[dict[str, Any]], documents: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    references = get_citation_audit(trace).get("references") or []
    if not references:
        return []

    aliases = _document_aliases(documents)
    docs_by_id = {document["id"]: document for document in documents}
    catalog_ids = set(docs_by_id)
    spans_by_id = {
        span["id"]: span
        for span in spans
        if isinstance(span, dict) and isinstance(span.get("id"), str)
    }
    locations = {sid: citation_location(sp) for sid, sp in spans_by_id.items()}
    resolved = []
    for ref in references:
        if not isinstance(ref, dict) or type(ref.get("ref_id")) is not int or ref["ref_id"] < 1:
            continue
        loc = citation_location(ref)
        evidence_id = ref.get("evidence_id")
        if not loc or not isinstance(evidence_id, str) or locations.get(evidence_id) != loc:
            continue
        source_id, page = loc
        if "catalog_id" in ref:
            document_id = ref["catalog_id"]
        else:
            matches = aliases.get(source_id, set())
            document_id = next(iter(matches)) if len(matches) == 1 else None
        if document_id in catalog_ids:
            entry: dict[str, Any] = {
                "ref_id": ref["ref_id"],
                "document_id": document_id,
                "page": page,
                "evidence_id": evidence_id,
            }
            span_obj = spans_by_id.get(evidence_id) or {}
            version = docs_by_id[document_id].get("sha256")
            if version:
                if span_obj.get("document_sha256") not in (None, "", version):
                    continue
                entry["document_sha256"] = version
            if span_obj.get("quote"):
                entry["quote"] = span_obj["quote"]
            bbox = _valid_bbox(ref.get("bbox") or span_obj.get("bbox"))
            if bbox is not None:
                entry["bbox"] = bbox
                bbox_q = ",".join(f"{v:.2f}" for v in bbox)
                entry["crop_url"] = f"/api/documents/{document_id}/crop?page={page}&bbox={bbox_q}"
                if version:
                    entry["crop_url"] += f"&sha256={version}"
                doc_path = (docs_by_id.get(document_id) or {}).get("path")
                if doc_path and Path(doc_path).exists():
                    try:
                        from core.pdf_ingest import build_pdfjs_region_descriptor

                        region_desc = build_pdfjs_region_descriptor(doc_path, page, bbox)
                        if region_desc:
                            entry["pdfjs_region"] = region_desc
                    except Exception:
                        pass
            resolved.append(entry)
    return resolved


def pin_citation_provenance(
    trace: list[dict[str, Any]], state: AgentState, documents: list[dict[str, Any]]
) -> None:
    """Freeze the Reader content and its run-scoped document association for audited spans."""
    audit = get_citation_audit(trace)
    if not audit:
        return
    evidence_ids = {
        eid for check in audit["claims"].values()
        if check["status"] == "verified" for eid in check["evidence_ids"]
    }
    from core.document_identity import resolve_source

    units = citation_source_units(state, evidence_ids)
    spans = {s["id"]: s for s in state.get("evidence_spans") or [] if isinstance(s, dict) and s.get("id")}
    aliases = _document_aliases(documents)
    by_id = {document["id"]: document for document in documents}
    by_path = {_norm_path_key(document["path"]): document["id"] for document in documents if document.get("path")}
    file_versions: dict[str, str | None] = {}
    provenance = {}
    for evidence_id in sorted(evidence_ids):
        entry = provenance[evidence_id] = {"status": "unresolved_source_unit"}
        unit = units.get(evidence_id)
        if unit is None:
            continue
        location = citation_location(unit)
        if not location:
            continue
        doc_id, page_no = location
        text = evidence_quote(unit)
        digest = compute_context_hash(text, doc_id, page_no)
        if unit.get("context_hash") not in (None, "", digest):
            continue
        entry["source_unit"] = {
            "id": unit["id"], "text": text, "doc_id": doc_id, "page_no": page_no,
            "context_hash": digest, "character_offset": unit.get("character_offset"),
            "bbox": unit.get("bbox"),
            "unit_type": unit.get("unit_type") or "text",
            "extraction_method": unit.get("extraction_method") or "native_text",
            "confidence": unit.get("confidence", 1.0),
        }
        path = unit.get("source_path")
        if isinstance(path, str) and path:
            source_id = by_path.get(_norm_path_key(path))
        else:
            matches = aliases.get(doc_id, set())
            if len(matches) > 1:
                entry["status"] = "ambiguous_document"
                continue
            source_id = next(iter(matches), None)
        if source_id is None:
            entry["status"] = "unresolved_document"
            continue
        document = by_id[source_id]
        span = spans.get(evidence_id) or {}
        if any(
            (obj.get("document_sha256") and obj["document_sha256"] != document.get("sha256"))
            or (obj.get("document_id") and obj["document_id"] != source_id)
            or (obj.get("doc_id") in by_id and obj["doc_id"] != source_id)
            or (obj.get("source_path") and resolve_source(obj, documents).document_id != source_id)
            for obj in (unit, span)
        ):
            entry["status"] = "source_changed"
            continue
        entry["source_unit"]["document_sha256"] = unit.get("document_sha256")
        if source_id not in file_versions:
            file_versions[source_id] = file_sha256(Path(document["path"]))
        current = file_versions[source_id]
        if current is None:
            entry["status"] = "source_unavailable"
        elif current != document["sha256"]:
            entry["status"] = "source_changed"
        else:
            entry["status"] = "linked"
            entry["document"] = {key: document[key] for key in ("id", "name", "sha256")}
    audit["evidence_provenance"] = provenance

    for ref in audit.get("references") or []:
        source = provenance.get(ref.get("evidence_id"), {}).get("document", {}).get("id")
        ref["catalog_id"] = source if source and by_id[source]["catalogued"] else None


def republish_valid_claims(trace: list[dict], state: AgentState, documents: list[dict]) -> dict | None:
    """Drop whole claims with invalid dependencies and regenerate every visible surface once."""
    from core.citation_audit import published_claim_id, write_with_citation_audit
    from modes.cpu_min.writer import CPUMinWriterAgent

    audit = get_citation_audit(trace)
    valid = {eid for eid, item in audit.get("evidence_provenance", {}).items() if item.get("status") == "linked"}
    keep, dropped = [], []
    for pos, claim in enumerate(state.get("verified_claims") or [], 1):
        cid = published_claim_id(claim, pos)
        ids = audit["claims"].get(cid, {}).get("evidence_ids") or []
        if ids and set(ids) <= valid:
            keep.append({**claim, "evidence_ids": ids})
        else:
            dropped.append({"claim_id": cid, "status": "UNVERIFIED", "reason": "source_unavailable"})
    if not keep or not dropped:
        return None
    subset = dict(state, verified_claims=keep, unverified_claims=dropped, answer="", short_answer="",
                  answer_status="PARTIAL_EVIDENCE", evidence_gaps=[{"missing_aspect": "source_unavailable"}],
                  evidence_spans=[s for s in state.get("evidence_spans") or [] if s.get("id") in valid])
    result = write_with_citation_audit(subset, CPUMinWriterAgent().run)
    result["evidence_spans"] = subset["evidence_spans"]
    pin_citation_provenance(result["reasoning_trace"], subset, documents)
    checked = get_citation_audit(result["reasoning_trace"]).get("evidence_provenance") or {}
    if not checked or any(entry["status"] != "linked" for entry in checked.values()):
        return None
    return result


def format_run_evidence(spans: list[Any], references: list[dict[str, Any]]) -> list[dict[str, Any]]:
    spans_by_id = {s["id"]: s for s in spans if isinstance(s, dict) and isinstance(s.get("id"), str)}
    refs_by_ev_id = {
        ref["evidence_id"]: ref
        for ref in references
        if isinstance(ref, dict) and isinstance(ref.get("evidence_id"), str)
    }
    canonical_docs = {
        citation_location(spans_by_id[ref["evidence_id"]]): ref["document_id"]
        for ref in references
        if ref.get("evidence_id") in spans_by_id
    }
    # Also map by source `doc_id` stem across pages so unreferenced sibling pages of the same
    # paper still resolve to their exact catalog `document_id` (preventing dead clicks in Sidecar).
    canonical_by_doc: dict[str, set[str]] = defaultdict(set)
    for loc_key, cat_id in canonical_docs.items():
        if loc_key and loc_key[0] and cat_id:
            canonical_by_doc[loc_key[0]].add(cat_id)
    unique_doc_catalog = {
        stem: next(iter(cat_ids))
        for stem, cat_ids in canonical_by_doc.items()
        if len(cat_ids) == 1
    }
    evidence = []
    for i, raw in enumerate(spans, start=1):
        span = raw if isinstance(raw, dict) else {"quote": str(raw)}
        location = citation_location(span)
        doc_id, page = location or ("", None)
        ev_id = span.get("id") or f"legacy_ev_{i}"
        matched_ref = refs_by_ev_id.get(ev_id) or {}
        resolved_doc_id = (
            matched_ref.get("document_id")
            or canonical_docs.get(location)
            or unique_doc_catalog.get(doc_id)
            or doc_id
        )
        regions = list(span.get("regions") or [])
        if not regions:
            if isinstance(matched_ref.get("pdfjs_region"), dict):
                regions = [matched_ref["pdfjs_region"]]
            else:
                bbox = _valid_bbox(span.get("bbox") or matched_ref.get("bbox"))
                if bbox is not None:
                    regions = [{"page": page, "bbox": bbox}]
        ev_entry: dict[str, Any] = {
            "id": ev_id,
            "document_id": resolved_doc_id,
            "filename": doc_id,
            "quote": evidence_quote(span),
            "page": page,
            "start": span.get("start"),
            "end": span.get("end"),
            "relevance": "Đoạn bằng chứng do hệ thống thu thập",
            "chunk_id": span.get("source_unit_id") or span.get("unit_id") or f"legacy_ch_{i}",
            "regions": regions,
        }
        if span.get("unit_type"):
            ev_entry["unit_type"] = span["unit_type"]
        if span.get("extraction_method"):
            ev_entry["extraction_method"] = span["extraction_method"]
        if span.get("extraction_confidence") is not None:
            ev_entry["confidence"] = span["extraction_confidence"]
        elif span.get("confidence") is not None:
            ev_entry["confidence"] = span["confidence"]
        evidence.append(ev_entry)
    return evidence
