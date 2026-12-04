"""
Gemini Mode - Citation-Grounded Writer Agent (M1 Locked Architecture).
Enforces:
  1. Never feeds raw `source_units` to the Writer LLM.
  2. Orders approved `verified_claims` by relevance (`claim_order` JSON permutation) while
     leaving citation numbering and prose rendering to the deterministic `build_academic_report`
     and `write_with_citation_audit` post-Writer gate.
"""

from __future__ import annotations

import json
import re
from typing import Any

from agents.agent5_writer.components.report_builder import build_academic_report
from core.base_agent import BaseAgent
from core.citation_audit import _numeric_literals, claim_text
from core.provider_router import is_gemini_permitted
from core.state import AgentState
from utils.llm_client import llm_client

_TABLE_REQUEST_RE = re.compile(
    r"(?:\b(?:lập\s+bảng|tạo\s+bảng|dạng\s+bảng|bảng\s+so\s+sánh|bảng\s+tổng\s+hợp|"
    r"kẻ\s+bảng|xuất\s+bảng|comparison\s+table|summary\s+table|markdown\s+table|"
    r"in\s+a\s+table|create\s+a\s+table|build\s+a\s+table|tabulate|table\s+comparing)\b)",
    re.IGNORECASE,
)

GEMINI_WRITER_ORDER_SYSTEM_PROMPT = (
    "Order all supplied verified findings by relevance to the user's question. "
    "Return ONLY valid JSON with key 'claim_order', a permutation of the supplied integer indices. "
    "Do not add, rewrite, summarize, or drop any finding."
)

GEMINI_WRITER_TABLE_SYSTEM_PROMPT = (
    "Format the supplied already-verified findings into a clean, publication-quality comparison table. "
    "Return ONLY valid JSON with keys 'headers' (list of 2 to 6 short column names, ending with "
    "'Nguồn' for Vietnamese or 'Source' for English) and 'rows' (list of string arrays, each exact same length as 'headers'). "
    "STRICT ZERO-HALLUCINATION RULES: "
    "1. Use ONLY entities, numbers, units, and exact citation markers (e.g. [1], [2]) explicitly present in the supplied findings. "
    "2. Put '—' if a metric is not reported for a row; NEVER invent, interpolate, or calculate unstated numbers. "
    "3. Keep cells crisp and readable; preserve exact numeric precision (e.g. '9.46 ± 0.11') and LaTeX math if present. "
    "4. Match the user's language for column headers."
)


class GeminiWriterAgent(BaseAgent):
    """Writer Agent for Gemini Mode: Claim-ordering + deterministic span-level citation compiler."""

    def __init__(self, max_internal_retry: int = 2):
        super().__init__(name="GeminiWriterAgent", max_internal_retry=max_internal_retry)

    def _order_verified_claims(
        self,
        *,
        query: str,
        verified_claims: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], bool]:
        if not self.settings.GEMINI_API_KEY or not is_gemini_permitted("gemini", role="writer"):
            return verified_claims, False

        candidates = [
            {"index": idx, "claim_text": claim_text(claim)}
            for idx, claim in enumerate(verified_claims)
            if isinstance(claim, dict) and claim_text(claim).strip() and (claim.get("evidence_ids") or [])
        ]
        if len(candidates) <= 1:
            return verified_claims, False

        indices = {item["index"] for item in candidates}
        user_prompt = json.dumps({"query": query, "claims": candidates}, ensure_ascii=False)
        try:
            raw = llm_client.generate(
                user_prompt,
                system_instruction=GEMINI_WRITER_ORDER_SYSTEM_PROMPT,
                temperature=0.0,
                max_tokens=256,
                agent="writer",
            )
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "").strip(), flags=re.I)
            match = re.search(r"\{[\s\S]*\}", cleaned)
            if not match:
                return verified_claims, False
            parsed = json.loads(match.group(0))
            order = parsed.get("claim_order") if isinstance(parsed, dict) else None
            if (
                isinstance(order, list)
                and len(order) == len(indices)
                and all(type(i) is int for i in order)
                and set(order) == indices
            ):
                remaining = [c for i, c in enumerate(verified_claims) if i not in indices]
                ordered = [verified_claims[i] for i in order] + remaining
                return ordered, True
        except Exception as exc:
            self.logger.warning(f"[Gemini Writer] Claim ordering skipped ({exc}); keeping verified finding order.")
        return verified_claims, False

    def _compile_verified_table_if_requested(
        self,
        *,
        query: str,
        report_data: dict[str, Any],
        lang: str,
    ) -> str | None:
        """
        When the user explicitly asks for a comparison/summary table and >=2 verified claims exist,
        compiles a clean Markdown table strictly over the already-verified findings (NEVER raw sources)
        and deterministically audits every numeric literal and citation marker before publishing.
        """
        if not _TABLE_REQUEST_RE.search(query or ""):
            return None
        if report_data.get("status") != "ANSWERED_DIRECT_QUOTE":
            return None
        if not self.settings.GEMINI_API_KEY or not is_gemini_permitted("gemini", role="writer"):
            return None

        answer_text = str(report_data.get("answer") or "").strip()
        finding_lines = [ln.strip() for ln in answer_text.split("\n\n") if ln.strip() and not ln.strip().startswith(">")]
        if len(finding_lines) < 2:
            return None

        allowed_ref_ids = {
            int(r["ref_id"])
            for r in (report_data.get("citation_references") or [])
            if isinstance(r, dict) and isinstance(r.get("ref_id"), int)
        }
        if not allowed_ref_ids:
            return None

        payload_prompt = json.dumps(
            {
                "query": query,
                "language": "en" if str(lang or "").lower().startswith("en") else "vi",
                "verified_findings": finding_lines,
            },
            ensure_ascii=False,
        )
        try:
            raw = llm_client.call_gemini_cached(
                prompt=payload_prompt,
                system_instruction=GEMINI_WRITER_TABLE_SYSTEM_PROMPT,
                temperature=0.0,
                max_tokens=1024,
                json_mode=True,
                agent="writer",
            )
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "").strip(), flags=re.I)
            match = re.search(r"\{[\s\S]*\}", cleaned)
            if not match:
                return None
            parsed = json.loads(match.group(0))
            headers = parsed.get("headers") if isinstance(parsed, dict) else None
            rows = parsed.get("rows") if isinstance(parsed, dict) else None
            if (
                not isinstance(headers, list)
                or not (2 <= len(headers) <= 7)
                or not all(isinstance(h, str) and h.strip() for h in headers)
                or not isinstance(rows, list)
                or len(rows) < 2
            ):
                return None

            def _clean_cell(val: Any) -> str:
                s = " ".join(str(val or "").split()).strip()
                # Escape bare pipes outside `$...$` math spans so GFM columns never shift
                parts = re.split(r"(\$[^$\n]+\$)", s)
                s = "".join(p if (p.startswith("$") and p.endswith("$")) else p.replace("|", "\\|") for p in parts)
                return s or "—"

            clean_headers = [_clean_cell(h) for h in headers]
            clean_rows: list[list[str]] = []
            for row in rows:
                if not isinstance(row, list) or len(row) != len(clean_headers):
                    return None
                clean_rows.append([_clean_cell(cell) for cell in row])

            # Build aligned GFM table: left-align first column, center-align numeric/citation columns
            align_cells = [":---"]
            for col_idx in range(1, len(clean_headers)):
                col_vals = [r[col_idx] for r in clean_rows]
                mostly_num_or_cite = all(
                    v == "—" or bool(re.search(r"(?:\d|\[\d+\])", v))
                    for v in col_vals
                )
                align_cells.append(":---:" if mostly_num_or_cite else ":---")

            md_lines = [
                "| " + " | ".join(clean_headers) + " |",
                "| " + " | ".join(align_cells) + " |",
                *["| " + " | ".join(r) + " |" for r in clean_rows],
            ]
            table_md = "\n".join(md_lines)

            # Strict zero-hallucination audit: every number and [N] marker MUST exist in verified findings!
            allowed_nums = _numeric_literals("\n".join(finding_lines), for_source=True)
            table_nums = _numeric_literals(table_md)
            if not (table_nums <= allowed_nums):
                self.logger.warning(
                    "[Gemini Writer] Discarding table due to unapproved numeric literals: %s",
                    sorted(table_nums - allowed_nums),
                )
                return None
            cited_in_table = {int(m.group(1)) for m in re.finditer(r"(?<!\\)\[(\d+)\]", table_md)}
            if not cited_in_table or not (cited_in_table <= allowed_ref_ids):
                self.logger.warning(
                    "[Gemini Writer] Discarding table due to invalid citations: %s (allowed=%s)",
                    sorted(cited_in_table),
                    sorted(allowed_ref_ids),
                )
                return None
            return table_md
        except Exception as exc:
            self.logger.warning(f"[Gemini Writer] Verified table formatting skipped ({exc}); using prose findings.")
            return None

    def run(self, state: AgentState) -> dict[str, Any]:
        query = state.get("query", "")
        answer = state.get("answer", "")
        verified_claims = list(state.get("verified_claims", []) or [])
        rejected_claims = state.get("rejected_claims", []) or []
        retrieved_docs = state.get("retrieved_docs", []) or []
        evidence_spans = state.get("evidence_spans", []) or []

        self.logger.info(
            f"[Gemini Writer] Compiling verified academic report for: '{query[:60]}' "
            f"({len(verified_claims)} verified claims)"
        )

        ordered_claims, ordered_with_llm = self._order_verified_claims(
            query=query,
            verified_claims=verified_claims,
        )

        final_report, report_data = build_academic_report(
            query=query,
            verified_claims=ordered_claims,
            rejected_claims=rejected_claims,
            retrieved_docs=retrieved_docs,
            answer=answer,
            answer_status=state.get("answer_status"),
            evidence_spans=evidence_spans,
            statistical_audit=state.get("statistical_audit"),
            code_verification=state.get("code_verification"),
            answer_language=state.get("answer_language"),
            verification_status=state.get("verification_status"),
            verification_summary=state.get("verification_summary"),
            evidence_gaps=state.get("evidence_gaps") or [],
            unverified_claims=state.get("unverified_claims") or [],
        )

        table_md = self._compile_verified_table_if_requested(
            query=query,
            report_data=report_data,
            lang=str(report_data.get("answer_language") or state.get("answer_language") or "vi"),
        )
        if table_md:
            final_report, report_data = build_academic_report(
                query=query,
                verified_claims=ordered_claims,
                rejected_claims=rejected_claims,
                retrieved_docs=retrieved_docs,
                answer=answer,
                answer_status=state.get("answer_status"),
                evidence_spans=evidence_spans,
                statistical_audit=state.get("statistical_audit"),
                code_verification=state.get("code_verification"),
                answer_language=state.get("answer_language"),
                verified_table_md=table_md,
                verification_status=state.get("verification_status"),
                verification_summary=state.get("verification_summary"),
                evidence_gaps=state.get("evidence_gaps") or [],
                unverified_claims=state.get("unverified_claims") or [],
            )

        report_data["engine"] = "Gemini_Cloud_Agentic"
        report_data["synthesized_with_llm"] = False
        report_data["ordered_with_llm"] = ordered_with_llm
        report_data["has_verified_table"] = bool(table_md)

        trace = self.log_action(
            "gemini_report_written",
            {
                "length": len(final_report),
                "verified_claims_count": len(report_data.get("verified_claims") or []),
                "synthesized_with_llm": False,
                "ordered_with_llm": ordered_with_llm,
                "verification_status": report_data.get("verification_status"),
            },
        )

        return {
            "final_report": final_report,
            "written_report_data": report_data,
            "verification_status": report_data.get("verification_status"),
            "verification_summary": report_data.get("verification_summary") or {},
            "reasoning_trace": [trace],
        }
