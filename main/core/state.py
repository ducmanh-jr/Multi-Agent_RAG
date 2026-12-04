"""
Unified State and Data Contracts for Multi-Agent Research RAG System (L3-L4 Agentic Upgrade).
Combines:
  1. LangGraph StateGraph Reducer compatibility (TypedDict + operator.add).
  2. Research-assist strict contracts (SourceUnits, Claims, Evidence Gaps, Verification Guards).
  3. PaperQA2 Context Hashing & Citation Provenance IDs.
  4. Stanford STORM Multi-Perspective Inquiry attributes.
  5. Two-Tier Critic & Cross-Model Verification metadata for Hybrid & 5 upgraded modes.
"""

from __future__ import annotations

import hashlib
import operator
from dataclasses import asdict, dataclass, field
from typing import Annotated, Any, Literal, Optional, TypedDict


def compute_context_hash(text: str, doc_id: str = "", page_no: int = 0) -> str:
    """Computes a SHA-256 fingerprint for a chunk/quote to guarantee citation provenance."""
    raw = f"{doc_id}:{page_no}:{text.strip()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def compute_content_hash(text: str) -> str:
    """Computes a whitespace-normalized SHA-256 hash for exact-text deduplication across PDFs."""
    normalized = " ".join((text or "").split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


@dataclass
class SourceUnit:
    """Verbatim text unit extracted directly from a source document with multi-source & region provenance."""
    id: str
    text: str
    doc_id: str = "unknown"
    page_no: int = 1
    bbox: Optional[list[float]] = None
    character_offset: int = 0
    context_hash: str = ""
    provenance: list[dict[str, Any]] = field(default_factory=list)
    unit_type: str = "text"
    document_sha256: str = ""
    page_rotation: int = 0
    coordinate_space: str = "pdf_points_top_left"
    extractor_version: str = ""
    source_path: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.context_hash:
            self.context_hash = compute_context_hash(self.text, self.doc_id, self.page_no)
        primary = {
            "doc_id": self.doc_id,
            "page_no": self.page_no,
            "unit_id": self.id,
            "context_hash": self.context_hash,
        }
        if self.source_path:
            primary["source_path"] = self.source_path
        if self.document_sha256:
            primary["document_sha256"] = self.document_sha256
        if not self.provenance:
            self.provenance = [primary]
        else:
            keys = {
                (p.get("doc_id"), p.get("page_no"), p.get("unit_id"), p.get("source_path"))
                for p in self.provenance
                if isinstance(p, dict)
            }
            if (self.doc_id, self.page_no, self.id, self.source_path) not in keys:
                self.provenance.insert(0, primary)

    def merge_provenance(self, other: "SourceUnit") -> None:
        """Retains provenance pointers from another identical-text SourceUnit without altering primary context_hash."""
        existing_keys = {
            (p.get("doc_id"), p.get("page_no"), p.get("unit_id"), p.get("source_path"))
            for p in self.provenance
            if isinstance(p, dict)
        }
        fallback_entry: dict[str, Any] = {
            "doc_id": other.doc_id,
            "page_no": other.page_no,
            "unit_id": other.id,
            "context_hash": other.context_hash,
        }
        if other.source_path:
            fallback_entry["source_path"] = other.source_path
        if other.document_sha256:
            fallback_entry["document_sha256"] = other.document_sha256
        other_entries = other.provenance or [fallback_entry]
        for entry in other_entries:
            if not isinstance(entry, dict):
                continue
            key = (entry.get("doc_id"), entry.get("page_no"), entry.get("unit_id"), entry.get("source_path"))
            if key not in existing_keys:
                existing_keys.add(key)
                self.provenance.append(dict(entry))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EvidenceSpan:
    """A verified quotation extracted by the Reader/Summarizer with offset tracking.
    Flexible constructor supporting unit_id, source_unit_id, quote, text, and optional id.
    """
    def __init__(
        self,
        id: Optional[str] = None,
        quote: str = "",
        source_unit_id: Optional[str] = None,
        doc_id: str = "doc",
        page_no: int = 1,
        context_hash: str = "",
        relevance_score: float = 1.0,
        bbox: Optional[list[float]] = None,
        unit_id: Optional[str] = None,
        text: Optional[str] = None,
        **kwargs: Any,
    ):
        import uuid
        self.id = id or kwargs.get("ev_id") or f"ev_{uuid.uuid4().hex[:8]}"
        self.quote = quote or text or kwargs.get("content", "")
        self.source_unit_id = source_unit_id or unit_id or kwargs.get("evidence_id") or "u1"
        self.unit_id = self.source_unit_id
        self.doc_id = doc_id or "doc"
        try:
            self.page_no = int(page_no)
        except Exception:
            self.page_no = 1
        self.context_hash = context_hash or compute_context_hash(self.quote, self.doc_id, self.page_no)
        self.relevance_score = float(relevance_score) if relevance_score is not None else 1.0
        self.bbox = bbox
        self.page_rotation = int(kwargs.get("page_rotation") or 0)
        self.unit_type = str(kwargs.get("unit_type") or "text")
        self.document_sha256 = str(kwargs.get("document_sha256") or "")
        self.region_id = kwargs.get("region_id") or kwargs.get("cell_id")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "quote": self.quote,
            "text": self.quote,
            "source_unit_id": self.source_unit_id,
            "unit_id": self.source_unit_id,
            "doc_id": self.doc_id,
            "page_no": self.page_no,
            "context_hash": self.context_hash,
            "relevance_score": self.relevance_score,
            "bbox": self.bbox,
        }
        if self.page_rotation:
            payload["page_rotation"] = self.page_rotation
        if self.unit_type and self.unit_type != "text":
            payload["unit_type"] = self.unit_type
        if self.document_sha256:
            payload["document_sha256"] = self.document_sha256
        if self.region_id:
            payload["region_id"] = self.region_id
        return payload


class AtomicClaim:
    """An atomic, independently verifiable proposition generated by the Summarizer.
    Flexible constructor supporting legacy and cross-mode kwargs (unit_id, claim, text)
    as well as structured `derived_claim` specifications (`claim_type`, `derivation`).
    """
    def __init__(
        self,
        id: Optional[str] = None,
        text: str = "",
        evidence_ids: Optional[list[str]] = None,
        confidence: float = 1.0,
        unit_id: Optional[str] = None,
        claim_type: Optional[str] = None,
        derivation: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ):
        import uuid
        self.text = text or kwargs.get("claim") or kwargs.get("claim_text") or ""
        self.claim = self.text
        self.claim_text = self.text
        default_id = (
            f"claim_{hashlib.sha256(self.text.strip().encode('utf-8')).hexdigest()[:12]}"
            if self.text.strip()
            else f"claim_{uuid.uuid4().hex[:8]}"
        )
        self.id = id or kwargs.get("claim_id") or default_id
        ev = list(evidence_ids) if evidence_ids is not None else []
        u_id = unit_id or kwargs.get("evidence_unit_id") or kwargs.get("source_unit_id")
        if u_id and u_id not in ev:
            ev.append(u_id)
        raw_deriv = derivation or kwargs.get("derivation_spec")
        self.derivation: Optional[dict[str, Any]] = dict(raw_deriv) if isinstance(raw_deriv, dict) else None
        if self.derivation:
            for op in self.derivation.get("operands") or []:
                if isinstance(op, dict):
                    op_ev = op.get("evidence_id") or op.get("source_id") or op.get("unit_id")
                    if isinstance(op_ev, str) and op_ev and op_ev not in ev:
                        ev.append(op_ev)
        self.evidence_ids = ev
        self.confidence = float(confidence) if confidence is not None else 1.0
        self.unit_id = u_id or (ev[0] if ev else None)
        self.claim_type = str(claim_type or ("derived_claim" if self.derivation else "extractive_claim"))

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "claim_id": self.id,
            "text": self.text,
            "claim": self.text,
            "claim_text": self.text,
            "evidence_ids": self.evidence_ids,
            "confidence": self.confidence,
            "unit_id": self.unit_id,
            "claim_type": self.claim_type,
        }
        if self.derivation is not None:
            payload["derivation"] = self.derivation
        return payload


class ClaimCheckResult:
    """Fact-checker decision on an atomic claim.
    Flexible constructor supporting legacy 'claim', 'rationale', and new 'claim_text', 'reason' kwargs,
    plus `claim_type` and `derivation` metadata for derived calculations.
    """
    def __init__(
        self,
        claim_id: str = "",
        claim_text: str = "",
        claim: str = "",
        text: str = "",
        status: str = "SUPPORT",
        reason: str = "",
        rationale: str = "",
        numerical_passed: bool = True,
        dates_passed: bool = True,
        confidence_score: float = 1.0,
        confidence: float = 1.0,
        contradicting_evidence: Optional[list[str]] = None,
        claim_type: Optional[str] = None,
        derivation: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ):
        self.claim_text = claim_text or claim or text or ""
        self.claim = self.claim_text
        self.text = self.claim_text
        digest = hashlib.sha256(self.claim_text.strip().encode("utf-8")).hexdigest()[:12]
        self.claim_id = claim_id or f"claim_{digest}"
        self.status = str(status).upper() if status else "SUPPORT"
        self.reason = reason or rationale or "Verified by Fact-Checker"
        self.rationale = self.reason
        self.numerical_passed = bool(numerical_passed)
        self.dates_passed = bool(dates_passed)
        self.confidence_score = float(
            confidence_score if confidence_score is not None else (confidence or 1.0)
        )
        self.confidence = self.confidence_score
        self.contradicting_evidence = list(contradicting_evidence or [])
        raw_deriv = derivation or kwargs.get("derivation_spec")
        self.derivation: Optional[dict[str, Any]] = dict(raw_deriv) if isinstance(raw_deriv, dict) else None
        self.claim_type = str(claim_type or ("derived_claim" if self.derivation else "extractive_claim"))

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "claim_id": self.claim_id,
            "claim_text": self.claim_text,
            "claim": self.claim_text,
            "text": self.claim_text,
            "status": self.status,
            "reason": self.reason,
            "rationale": self.rationale,
            "numerical_passed": self.numerical_passed,
            "dates_passed": self.dates_passed,
            "confidence_score": self.confidence_score,
            "confidence": self.confidence,
            "contradicting_evidence": self.contradicting_evidence,
            "claim_type": self.claim_type,
        }
        if self.derivation is not None:
            payload["derivation"] = self.derivation
        return payload


@dataclass
class EvidenceGap:
    """An information void identified by Fact-Checker or Summarizer requiring iterative retrieval."""
    missing_aspect: str
    suggested_query: str
    perspective: str = "general"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AgentState(TypedDict, total=False):
    """
    Unified LangGraph StateGraph state passed across all 5 Agent nodes.
    Supports incremental state updates and reducer accumulation via Annotated[..., operator.add] (e.g. reasoning_trace).
    """
    # 1. User & Supervisor Planning Context
    query: str
    query_language: Optional[str]
    answer_language: Optional[str]
    source_language: Optional[str]
    intent: str
    complexity: str  # "LOW" | "MEDIUM" | "HIGH"
    required_entities: list[str]
    is_numeric_query: bool
    is_comparative_query: bool
    pdf_path: Optional[str]
    pdf_paths: Optional[list[str]]
    perspectives: list[str]

    # 2. Retrieval Stage
    sub_queries: list[str]
    retrieved_docs: list[dict[str, Any]]
    seen_chunks: list[dict[str, Any]]
    retrieval_strategy: str
    alpha: float
    top_k: int

    # 3. Document Reading Stage
    document_schema: dict[str, Any]
    source_units: list[dict[str, Any]]

    # 4. Summarization & Inner Critic Stage
    answer: str
    evidence_spans: list[dict[str, Any]]
    claims: list[dict[str, Any]]
    critic_action: str  # "approve" | "rewrite" | "request_more_context" | "lower_confidence"
    critic_feedback: dict[str, Any]
    thinking_trace: str
    generator_model_family: str

    # 5. Fact-Checking & Cross-Model Verification Stage
    verified_claims: list[dict[str, Any]]
    rejected_claims: list[dict[str, Any]]
    unverified_claims: list[dict[str, Any]]
    evidence_gaps: list[dict[str, Any]]
    fact_check_label: Literal["support", "contradict", "not_enough_info"]
    statistical_audit: Optional[dict[str, Any]]
    code_verification: Optional[dict[str, Any]]
    verifier_model_family: str

    # 6. Report Generation Stage
    final_report: str
    short_answer: Optional[str]
    answer_status: Optional[str]
    written_report_data: dict[str, Any]
    publication_policy: Literal["strict", "partial_verified"]

    # 7. Orchestration & Budget Controls
    run_id: Optional[str]
    source_run_id: Optional[str]
    retry_count: int
    max_reflection_loops: int
    enable_reader_handoff: bool
    enable_retrieval_strategy_switch: bool
    allow_scout_handoff: bool
    disabled_agent_handoffs: list[str]
    handoff_budgets: dict[str, int]
    handoff_budget_limits: dict[str, int]
    hub_token_budget: Optional[int]
    token_usage: dict[str, int]
    dag_round_index: int
    draft_revision_needed: bool
    budget_exhausted: bool
    verification_incomplete: bool
    research_completed: bool
    agent_decision: Optional[dict[str, Any]]
    supervisor_mode: str  # "pipeline" | "hub"
    pending_tasks: list[dict[str, Any]]
    committed_task_commits: dict[str, dict[str, Any]]
    task_proposals: list[dict[str, Any]]
    last_result: dict[str, Any]
    agent_messages: Annotated[list[dict[str, Any]], operator.add]
    chat_history: list[dict[str, str]]
    query_with_context: Optional[str]
    resolved_query: Optional[str]
    inherited_entities: list[str]
    document_scope: list[dict[str, Any]]
    factcheck_calls: int
    confidence: Literal["high", "low"]
    no_new_evidence: bool
    reasoning_trace: Annotated[list[dict[str, Any]], operator.add]
