"""
Unified Schemas & Contracts (Single Source of Truth) across:
  - training_lab/agent1_retrieval/schemas.py
  - training_lab/agent3_summarizer/Code/prompts_generator.py & prompts_critic.py
  - All 6 Official Execution Modes: cpu_min, cpu_max, gpu_finetune, gpu_max, hybrid, gemini
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Optional


# Legacy RAG sub-intents (preserved for backward compatibility)
IntentType = Literal[
    "summarize",
    "compare",
    "methodology",
    "results",
    "limitation",
    "code_request",
    "general_question",
    "academic_research",
    "numeric_fact",
]

# General-Purpose AI Assistant Primary Intents (AGENT.md Section 7)
PrimaryIntentType = Literal[
    "DOCUMENT_QA",
    "GENERAL_QA",
    "WEB_RESEARCH",
    "MIXED_QA",
    "TASK_ASSISTED_RESPONSE",
    "TASK_EXECUTION",
    "CLARIFICATION_REQUIRED",
    "SAFETY_RESTRICTED",
    "UNSUPPORTED_CAPABILITY",
]

# 4 Independent State Groups (AGENT.md Section 9)
InputStatus = Literal[
    "OK",
    "NO_DOCUMENT_SELECTED",
]

QueryResolutionStatus = Literal[
    "CLEAR",
    "AMBIGUOUS",
    "CLARIFICATION_REQUIRED",
]

ProcessingStatus = Literal[
    "PENDING",
    "RUNNING",
    "SUCCESS",
    "RETRIEVAL_FAILED",
    "EXTRACTION_FAILED",
    "PARSING_FAILED",
    "VERIFICATION_FAILED",
    "LLM_FAILED",
    "TOOL_FAILED",
    "TIMEOUT",
    "CANCELLED",
]

EvidenceStatus = Literal[
    "NOT_APPLICABLE",
    "FOUND",
    "PARTIAL",
    "NOT_FOUND",
    "CONFLICTING_EVIDENCE",
]

VALID_PRIMARY_INTENTS: frozenset[str] = frozenset(
    {
        "DOCUMENT_QA",
        "GENERAL_QA",
        "WEB_RESEARCH",
        "MIXED_QA",
        "TASK_ASSISTED_RESPONSE",
        "TASK_EXECUTION",
        "CLARIFICATION_REQUIRED",
        "SAFETY_RESTRICTED",
        "UNSUPPORTED_CAPABILITY",
    }
)
VALID_INPUT_STATUSES: frozenset[str] = frozenset({"OK", "NO_DOCUMENT_SELECTED"})
VALID_QUERY_RESOLUTION_STATUSES: frozenset[str] = frozenset(
    {"CLEAR", "AMBIGUOUS", "CLARIFICATION_REQUIRED"}
)
VALID_PROCESSING_STATUSES: frozenset[str] = frozenset(
    {
        "PENDING",
        "RUNNING",
        "SUCCESS",
        "RETRIEVAL_FAILED",
        "EXTRACTION_FAILED",
        "PARSING_FAILED",
        "VERIFICATION_FAILED",
        "LLM_FAILED",
        "TOOL_FAILED",
        "TIMEOUT",
        "CANCELLED",
    }
)
VALID_EVIDENCE_STATUSES: frozenset[str] = frozenset(
    {
        "NOT_APPLICABLE",
        "FOUND",
        "PARTIAL",
        "NOT_FOUND",
        "CONFLICTING_EVIDENCE",
    }
)


def map_evidence_to_legacy_fact_check_label(
    evidence_status: str,
) -> Literal["support", "contradict", "not_enough_info"]:
    """Projects the new EvidenceStatus onto legacy fact_check_label for API/Frontend compatibility."""
    norm = (evidence_status or "").strip().upper()
    if norm in ("FOUND", "NOT_APPLICABLE"):
        return "support"
    if norm == "CONFLICTING_EVIDENCE":
        return "contradict"
    return "not_enough_info"


CriticActionType = Literal[
    "approve",
    "rewrite",
    "request_more_context",
    "lower_confidence",
    "verification_failed",
]

ComplexityLevel = Literal["LOW", "MEDIUM", "HIGH"]


# Canonical Adapter Name Map between main/modes/kaggle_fn and kaggle/kaggle_worker.ipynb
ADAPTER_ALIASES: dict[str, str] = {
    "router": "router",
    "agent1_router": "router",
    "retrieval": "router",
    "fn_router_planner": "router",
    "generator": "generator",
    "generator_qlora": "generator",
    "summarizer": "generator",
    "fn_generator": "generator",
    "critic": "critic",
    "critic_qlora": "critic",
    "factchecker": "critic",
    "fn_critic": "critic",
    "writer": "writer",
    "agent5_writer": "writer",
    "fn_writer": "writer",
    "direct_assistant": "writer",
    "general_qa": "writer",
    "assistant": "writer",
}


def canonical_adapter_name(name: Optional[str]) -> str:
    """Normalizes any adapter alias ('generator_qlora', 'agent1_router', etc.) to canonical worker adapter name."""
    if not name:
        return "generator"
    clean = name.strip().lower()
    return ADAPTER_ALIASES.get(clean, clean)


@dataclass
class ContextCoverage:
    """Tracks how much of the retrieved/parsed context fit within the LLM token budget."""
    total_units: int = 0
    included_units: int = 0
    omitted_units: int = 0
    truncated: bool = False
    omitted_unit_ids: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ContextCoverage":
        if not isinstance(data, dict):
            return cls()
        total = max(0, int(data.get("total_units", 0)))
        included = max(0, int(data.get("included_units", 0)))
        omitted = max(0, int(data.get("omitted_units", max(0, total - included))))
        omitted_ids = [str(x) for x in (data.get("omitted_unit_ids") or []) if str(x).strip()]
        return cls(
            total_units=total,
            included_units=included,
            omitted_units=omitted,
            truncated=bool(data.get("truncated", omitted > 0)),
            omitted_unit_ids=omitted_ids,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RouterPlanOutput:
    """Output contract of Agent 0 / Agent 1 Router & Supervisor Planner (matches training_lab/agent1_retrieval/schemas.py)."""
    intent: str = "academic_research"
    complexity: ComplexityLevel = "MEDIUM"
    sub_queries: list[str] = field(default_factory=list)
    required_entities: list[str] = field(default_factory=list)
    is_numeric_query: bool = False
    is_comparative_query: bool = False
    requires_figure_inspection: Optional[bool] = None
    alpha: float = 0.5
    top_k: int = 6
    reasoning: str = ""
    recommended_generator: str = "auto"
    recommended_verifier: str = "auto"
    # General-Purpose AI Assistant routing fields (AGENT.md Sections 7-9)
    primary_intent: PrimaryIntentType = "DOCUMENT_QA"
    sub_intent: str = ""
    query_resolution: QueryResolutionStatus = "CLEAR"
    input_status: InputStatus = "OK"
    needs_scout: bool = False
    needs_retrieval: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any], default_query: str = "") -> "RouterPlanOutput":
        if not isinstance(data, dict):
            data = {}
        subs = data.get("sub_queries") or ([default_query] if default_query else [])
        if isinstance(subs, str):
            subs = [subs]
        subs = [str(s).strip() for s in subs if str(s).strip()][:4]
        if not subs and default_query:
            subs = [default_query]
        try:
            alpha = float(data.get("alpha", 0.5))
            alpha = max(0.0, min(1.0, alpha))
        except Exception:
            alpha = 0.5
        try:
            top_k = int(data.get("top_k", 6))
            top_k = max(2, min(15, top_k))
        except Exception:
            top_k = 6

        complexity = str(data.get("complexity", "MEDIUM")).upper()
        if complexity not in ("LOW", "MEDIUM", "HIGH"):
            complexity = "MEDIUM"

        raw_primary = str(data.get("primary_intent", "DOCUMENT_QA")).upper().strip()
        if raw_primary not in VALID_PRIMARY_INTENTS:
            raw_primary = "DOCUMENT_QA"

        raw_qres = str(data.get("query_resolution", "CLEAR")).upper().strip()
        if raw_qres not in VALID_QUERY_RESOLUTION_STATUSES:
            raw_qres = "CLEAR"

        raw_input = str(data.get("input_status", "OK")).upper().strip()
        if raw_input not in VALID_INPUT_STATUSES:
            raw_input = "OK"

        req_fig_raw = data.get("requires_figure_inspection")
        req_fig = req_fig_raw if isinstance(req_fig_raw, bool) else None

        return cls(
            intent=str(data.get("intent", "academic_research")),
            complexity=complexity,  # type: ignore[arg-type]
            sub_queries=subs,
            required_entities=[str(x) for x in (data.get("required_entities") or [])],
            is_numeric_query=bool(data.get("is_numeric_query", False)),
            is_comparative_query=bool(data.get("is_comparative_query", False)),
            requires_figure_inspection=req_fig,
            alpha=alpha,
            top_k=top_k,
            reasoning=str(data.get("reasoning", "")),
            recommended_generator=str(data.get("recommended_generator", "auto")),
            recommended_verifier=str(data.get("recommended_verifier", "auto")),
            primary_intent=raw_primary,  # type: ignore[arg-type]
            sub_intent=str(data.get("sub_intent", "")),
            query_resolution=raw_qres,  # type: ignore[arg-type]
            input_status=raw_input,  # type: ignore[arg-type]
            needs_scout=bool(data.get("needs_scout", False)),
            needs_retrieval=bool(data.get("needs_retrieval", True)),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SummarizerGeneratorOutput:
    """Output contract of Summarizer Generator (matches training_lab/agent3_summarizer/Code/prompts_generator.py)."""
    answer: str = ""
    evidence_spans: list[Any] = field(default_factory=list)
    claims: list[dict[str, Any]] = field(default_factory=list)
    thinking: str = ""
    model_family: str = "unknown"

    @classmethod
    def from_dict(cls, data: dict[str, Any], **kwargs: Any) -> "SummarizerGeneratorOutput":
        if not isinstance(data, dict):
            return cls(answer=str(data))
        ans = str(data.get("answer") or data.get("summary") or data.get("raw_text") or "").strip()
        # Extract <think>...</think> if embedded in answer
        thinking = str(data.get("thinking") or "").strip()
        think_match = re.search(r"<think>(.*?)</think>", ans, flags=re.DOTALL)
        if think_match:
            if not thinking:
                thinking = think_match.group(1).strip()
            ans = re.sub(r"<think>.*?</think>", "", ans, flags=re.DOTALL).strip()

        ev_spans = data.get("evidence_spans") or []
        if not isinstance(ev_spans, list):
            ev_spans = []
        claims = data.get("claims") or []
        if not isinstance(claims, list):
            claims = []

        # Unwrap nested/raw JSON string if the model returned JSON inside 'answer' or 'raw_text'
        if ans:
            import json as _json
            stripped_json = re.sub(r"^```(?:json)?\s*|\s*```$", "", ans, flags=re.IGNORECASE).strip()
            if stripped_json.startswith("{") and ('"answer"' in stripped_json or '"claims"' in stripped_json):
                try:
                    inner = _json.loads(stripped_json)
                    if isinstance(inner, dict):
                        if inner.get("answer"):
                            ans = str(inner["answer"]).strip()
                        if not claims and isinstance(inner.get("claims"), list):
                            claims = inner["claims"]
                        if not ev_spans and isinstance(inner.get("evidence_spans"), list):
                            ev_spans = inner["evidence_spans"]
                except Exception:
                    m_ans = re.search(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"', stripped_json, flags=re.DOTALL)
                    if m_ans:
                        try:
                            ans = _json.loads(f'"{m_ans.group(1)}"').strip()
                        except Exception:
                            ans = m_ans.group(1).replace("\\n", "\n").replace('\\"', '"').strip()

        # Strip any leaked internal system prompt rules from answer & claims
        _leak_pat = re.compile(
            r"(?:Nhiệm vụ của bạn là đọc hiểu ngữ cảnh[^\n]*|QUY TẮC BẮT BUỘC\s*:[\s\S]*?(?=\n\n|\Z)|CHỈ sử dụng định dạng JSON hợp lệ\s*:[\s\S]*?(?=\n\n|\Z))",
            flags=re.IGNORECASE,
        )
        ans = _leak_pat.sub("", ans).strip()
        cleaned_claims = []
        for c in claims:
            c_txt = c.get("text") or c.get("claim_text") or "" if isinstance(c, dict) else str(c)
            if any(k in c_txt for k in ("Nhiệm vụ của bạn là đọc hiểu ngữ cảnh", "QUY TẮC BẮT BUỘC", "CHỈ sử dụng định dạng JSON hợp lệ")):
                continue
            cleaned_claims.append(c)
        claims = cleaned_claims

        return cls(
            answer=ans,
            evidence_spans=ev_spans,
            claims=claims,
            thinking=thinking,
            model_family=str(data.get("model_family", "unknown")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SummarizerCriticOutput:
    """Output contract of Summarizer Critic (matches training_lab/agent3_summarizer/Code/prompts_critic.py)."""
    is_supported: bool = True
    unsupported_claims: list[str] = field(default_factory=list)
    missing_key_points: list[str] = field(default_factory=list)
    action: CriticActionType = "approve"
    confidence: float = 0.9
    critique_rationale: str = ""
    issues_found: list[str] = field(default_factory=list)

    @property
    def critique(self) -> str:
        return self.critique_rationale

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SummarizerCriticOutput":
        if not isinstance(data, dict):
            return cls()
        is_sup = bool(data.get("is_supported", True))
        unsup = (
            data.get("unsupported_claims")
            or data.get("Unsupported_claims")
            or data.get("rejected_claims")
            or []
        )
        if not isinstance(unsup, list):
            unsup = [str(unsup)]
        missing = (
            data.get("missing_key_points")
            or data.get("Missing_key_points")
            or data.get("evidence_gaps")
            or []
        )
        if not isinstance(missing, list):
            missing = [str(missing)]

        issues = data.get("issues_found")
        issues_clean = [u for u in issues if isinstance(u, str) and u.strip()] if isinstance(issues, list) else []

        raw_action = str(data.get("action") or data.get("critic_action") or ("approve" if is_sup else "rewrite")).lower().strip()
        if raw_action == "accept":
            raw_action = "approve"
        if raw_action == "approve" and (not is_sup or unsup or missing or issues_clean):
            raw_action = "rewrite"
        if raw_action not in ("approve", "rewrite", "request_more_context", "lower_confidence", "verification_failed"):
            raw_action = "approve" if is_sup else "rewrite"

        try:
            conf = float(data.get("confidence", 0.9 if is_sup else 0.45))
        except Exception:
            conf = 0.9 if is_sup else 0.45

        return cls(
            is_supported=is_sup,
            unsupported_claims=[str(u) for u in unsup if str(u).strip()],
            missing_key_points=[str(m) for m in missing if str(m).strip()],
            issues_found=issues_clean,
            action=raw_action,  # type: ignore[arg-type]
            confidence=conf,
            critique_rationale=str(data.get("critique_rationale") or data.get("reason") or data.get("critique") or ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_supported": self.is_supported,
            "unsupported_claims": self.unsupported_claims,
            "Unsupported_claims": self.unsupported_claims,
            "missing_key_points": self.missing_key_points,
            "Missing_key_points": self.missing_key_points,
            "issues_found": self.issues_found,
            "action": self.action,
            "confidence": self.confidence,
            "critique_rationale": self.critique_rationale,
        }


def canonical_claim_id(claim: Any, fallback_index: int = 0) -> str:
    """Returns a stable identifier for a claim dict/object/string for VerificationResult & Publication Gate."""
    if isinstance(claim, dict):
        explicit = str(claim.get("id") or claim.get("claim_id") or "").strip()
        if explicit:
            return explicit
        text = " ".join(str(claim.get("text") or claim.get("claim") or claim.get("statement") or "").split()).strip()
        if text:
            import hashlib
            return f"clm_{hashlib.sha256(text.encode('utf-8')).hexdigest()[:12]}"
    elif isinstance(claim, str) and claim.strip():
        import hashlib
        text = " ".join(claim.split()).strip()
        return f"clm_{hashlib.sha256(text.encode('utf-8')).hexdigest()[:12]}"
    return f"clm_idx_{fallback_index}"


_REJECTED_CLAIM_STATUSES = frozenset({"reject", "rejected", "contradict", "contradicted", "refuted", "unsupported", "failed"})
_UNVERIFIED_CLAIM_STATUSES = frozenset({"unverified", "pending", "not_enough_info", "unknown", "skipped"})


@dataclass
class VerificationResult:
    """
    Structured output of Fact-Checker verification consumed by the hard Publication Gate.
    Separates verified, rejected, and unverified claim IDs alongside explicit `verification_complete`
    and `budget_exhausted` flags.
    """

    verified_claim_ids: list[str] = field(default_factory=list)
    rejected_claim_ids: list[str] = field(default_factory=list)
    unverified_claim_ids: list[str] = field(default_factory=list)
    verification_complete: bool = False
    fact_check_label: str = "not_enough_info"
    budget_exhausted: bool = False
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "verified_claim_ids": list(self.verified_claim_ids),
            "rejected_claim_ids": list(self.rejected_claim_ids),
            "unverified_claim_ids": list(self.unverified_claim_ids),
            "verification_complete": bool(self.verification_complete),
            "fact_check_label": self.fact_check_label,
            "budget_exhausted": bool(self.budget_exhausted),
            "reason": self.reason,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any] | Any) -> "VerificationResult":
        if not isinstance(state, dict):
            return cls(reason="invalid_state")

        doc_schema = state.get("document_schema") if isinstance(state.get("document_schema"), dict) else {}
        dag_meta = doc_schema.get("research_dag") if isinstance(doc_schema.get("research_dag"), dict) else {}
        explicit_vr = doc_schema.get("verification_result") if isinstance(doc_schema.get("verification_result"), dict) else None

        rejected_ids: list[str] = []
        rejected_set: set[str] = set()
        for idx, item in enumerate(state.get("rejected_claims") or []):
            cid = canonical_claim_id(item, fallback_index=idx)
            if cid not in rejected_set:
                rejected_set.add(cid)
                rejected_ids.append(cid)

        verified_ids: list[str] = []
        verified_set: set[str] = set()
        unverified_ids: list[str] = []
        unverified_set: set[str] = set()

        for idx, item in enumerate(state.get("verified_claims") or []):
            cid = canonical_claim_id(item, fallback_index=idx)
            status_val = str(item.get("status") or item.get("verification_status") or "").strip().lower() if isinstance(item, dict) else ""
            if status_val in _REJECTED_CLAIM_STATUSES or cid in rejected_set:
                if cid not in rejected_set:
                    rejected_set.add(cid)
                    rejected_ids.append(cid)
                continue
            if status_val in _UNVERIFIED_CLAIM_STATUSES:
                if cid not in unverified_set:
                    unverified_set.add(cid)
                    unverified_ids.append(cid)
                continue
            if cid not in verified_set:
                verified_set.add(cid)
                verified_ids.append(cid)

        for idx, item in enumerate(state.get("claims") or []):
            cid = canonical_claim_id(item, fallback_index=idx)
            if cid in verified_set or cid in rejected_set:
                continue
            if cid not in unverified_set:
                unverified_set.add(cid)
                unverified_ids.append(cid)

        if explicit_vr:
            for cid in explicit_vr.get("unverified_claim_ids") or []:
                s = str(cid).strip()
                if s and s not in verified_set and s not in rejected_set and s not in unverified_set:
                    unverified_set.add(s)
                    unverified_ids.append(s)

        budget_exhausted = bool(
            state.get("budget_exhausted")
            or dag_meta.get("budget_exhausted")
            or (explicit_vr.get("budget_exhausted") if explicit_vr else False)
        )
        fc_label = str(state.get("fact_check_label") or "not_enough_info").strip().lower()
        draft_revision_needed = bool(state.get("draft_revision_needed"))
        dag_verif_incomplete = bool(dag_meta.get("verification_incomplete"))

        dag_nodes = dag_meta.get("nodes") if isinstance(dag_meta.get("nodes"), list) else []
        active_round = int(dag_meta.get("round_index", 0) or 0)
        pending_verify_in_active_round = any(
            isinstance(n, dict)
            and n.get("kind") == "verify"
            and int(n.get("round_index", 0) or 0) == active_round
            and str(n.get("status") or "").upper() == "PENDING"
            for n in dag_nodes
        )

        incomplete_reasons: list[str] = []
        if draft_revision_needed:
            incomplete_reasons.append("draft_revision_needed")
        if unverified_ids:
            incomplete_reasons.append(f"unverified_claims:{len(unverified_ids)}")
        if dag_verif_incomplete:
            incomplete_reasons.append("dag_verification_incomplete")
        if pending_verify_in_active_round and not (fc_label in {"support", "supported"} and verified_ids and not rejected_ids):
            incomplete_reasons.append("pending_dag_verify_stage")
        if budget_exhausted and (rejected_ids or unverified_ids or state.get("evidence_gaps") or not verified_ids):
            incomplete_reasons.append("budget_exhausted_before_full_verification")
        if state.get("verification_incomplete") is True:
            incomplete_reasons.append("explicit_verification_incomplete")

        verification_complete = len(incomplete_reasons) == 0
        return cls(
            verified_claim_ids=verified_ids,
            rejected_claim_ids=rejected_ids,
            unverified_claim_ids=unverified_ids,
            verification_complete=verification_complete,
            fact_check_label=fc_label,
            budget_exhausted=budget_exhausted,
            reason="; ".join(incomplete_reasons) if incomplete_reasons else "verified",
        )
