import asyncio
from functools import partial
import hashlib
import inspect
import os
import re
from pathlib import Path
from typing import Any, Callable, Optional
from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START, StateGraph

from agents.agent0_scout.node import ScoutAgent
from core.agent_decisions import decide_for_role
from core.agent_executor import (
    AgentTaskAdapter,
    AgentTaskExecutor,
    InvalidTaskDependencyError,
    compute_commit_id,
)
from core.agent_protocol import (
    AgentResult,
    AgentTask,
    compact_result_summary,
    make_agent_message,
    normalize_decision_dict,
    resolve_terminal_task_status,
)
from core.citation_audit import citation_location, get_citation_audit, write_with_citation_audit
from core.comparison_plan import (
    compare_documents, comparison_schedule, get_comparison_budget, incomplete_comparison, review_comparison,
    run_coro_sync,
)
import json
from typing import Literal
from core.model_gateway import ProviderConfigurationError, ProviderPolicyError
from core.schemas import map_evidence_to_legacy_fact_check_label
from core.tool_registry import (
    ToolExecutionError,
    ToolNotFoundError,
    ToolPermissionDeniedError,
    ToolRegistry,
    tool_registry,
)
from utils.llm_client import llm_client
from core.config import RunConfig, agent_inference_mode, get_run_settings, settings, use_run_config
from core.coordination import (
    decide_handoff,
    evaluate_agent_handoff,
    fact_check_accepted,
    next_handoff_budgets,
)
from core.evidence_store import EvidenceStore
from core.figure_qa import (
    add_figure_evidence, add_vision_equation_evidence, attach_answer_figures, check_visual_answer,
    draft_visual_answer, figure_context, write_visual_answer,
)
from core.handoff_inputs import prepare_handoff_input
from core.provider_router import is_gemini_permitted
from core.research_dag import (
    build_dag_task_summaries,
    build_research_dag_plan,
    execute_document_fanout_dag,
    execute_retrieval_dag,
    mark_dag_stage_status,
    merge_parallel_branch_results,
    pending_dag_investigation_queries,
    replan_research_dag_for_gaps,
    sync_dag_manifest_from_retrieval,
)
from core.research_tasks import ResearchTask, TaskStatus
from core.task_scheduler import (
    GLOBAL_PROCESS_CONCURRENCY_LIMITER,
    MAX_PER_RUN_CONCURRENT_TASKS,
    ParallelPolicy,
    TaskOutcome,
    TaskPolicy,
    TaskScheduler,
    get_default_concurrency_limiter,
    is_task_cancelled,
    raise_if_task_cancelled,
    resolve_parallel_policy,
    run_in_thread_cancellable,
)
from core.schemas import RouterPlanOutput, VerificationResult, canonical_claim_id
from core.state import AgentState
from core.supervisor import supervisor_planner
from core.supervisor_hub import route_from_supervisor_hub, supervisor_hub_step
from modes.registry import get_active_agents, get_agent_runners, normalize_mode, resolve_agent_modes
from utils.language import detect_corpus_language, localized_status_message, resolve_language_bundle
from utils.logger import logger


_TERMINAL_TASK_STATUS_MAP: dict[str, TaskStatus] = {
    "COMPLETED": TaskStatus.COMPLETED,
    "FAILED": TaskStatus.FAILED,
    "SKIPPED": TaskStatus.SKIPPED,
    "CANCELLED": TaskStatus.CANCELLED,
}


def _collect_run_task_statuses(state: AgentState) -> dict[str, TaskStatus]:
    """
    Reconstruct known terminal task statuses across the current research run from Blackboard state
    (`research_dag`, `reasoning_trace`, `agent_messages`, `last_result`) so out-of-batch
    `AgentTask.dependencies` are verified against real execution history rather than silently dropped.
    Uses `resolve_terminal_task_status` so explicit terminal statuses (including Scout `blocked -> SKIPPED`)
    are distinguished cleanly from unknown/pending dependencies.
    """
    statuses: dict[str, TaskStatus] = {}

    schema = state.get("document_schema")
    if isinstance(schema, dict):
        dag = schema.get("research_dag")
        if isinstance(dag, dict):
            for node in dag.get("nodes") or []:
                if not isinstance(node, dict):
                    continue
                nid = str(node.get("id") or "").strip()
                resolved = resolve_terminal_task_status(node.get("status"))
                if nid and resolved is not None:
                    statuses[nid] = _TERMINAL_TASK_STATUS_MAP[resolved]

    for ev in state.get("reasoning_trace") or []:
        if not isinstance(ev, dict):
            continue
        for t in ev.get("tasks") or []:
            if not isinstance(t, dict):
                continue
            tid = str(t.get("id") or "").strip()
            resolved = resolve_terminal_task_status(t.get("status"))
            if tid and resolved is not None:
                statuses[tid] = _TERMINAL_TASK_STATUS_MAP[resolved]
        if ev.get("action") == "supervisor_parallel_batch_completed" and ev.get("batch_id"):
            bid = str(ev["batch_id"]).strip()
            if bid:
                statuses[bid] = TaskStatus.COMPLETED if int(ev.get("completed_tasks") or 0) > 0 else TaskStatus.FAILED

    for msg in state.get("agent_messages") or []:
        if not isinstance(msg, dict):
            continue
        tid = str(msg.get("task_id") or "").strip()
        if not tid:
            continue
        summary = msg.get("summary") if isinstance(msg.get("summary"), dict) else {}
        explicit_msg_status = resolve_terminal_task_status(summary.get("status") or msg.get("status"))
        if explicit_msg_status is not None:
            statuses[tid] = _TERMINAL_TASK_STATUS_MAP[explicit_msg_status]
            continue
        kind = str(msg.get("kind") or "").strip().lower()
        mtype = str(msg.get("message_type") or "").strip().lower()
        if kind in {"result_reported", "parallel_task_completed"} or mtype == "task_completed":
            statuses[tid] = TaskStatus.COMPLETED
        elif kind == "parallel_task_skipped" or mtype == "task_skipped":
            statuses[tid] = TaskStatus.SKIPPED
        elif kind == "parallel_task_failed" or mtype == "task_failed":
            statuses[tid] = TaskStatus.FAILED

    last_res = state.get("last_result")
    if isinstance(last_res, dict):
        resolved_lr = resolve_terminal_task_status(last_res.get("status"))
        if resolved_lr is not None:
            mapped = _TERMINAL_TASK_STATUS_MAP[resolved_lr]
            for key in ("task_id", "batch_id"):
                tid = str(last_res.get(key) or "").strip()
                if tid:
                    statuses[tid] = mapped

    return statuses


# ===================== NODE FUNCTIONS =====================

# ===================== STANDARDIZED TEMPLATES (AGENT.md Section 11) =====================

TEMPLATE_NO_DOCUMENT_SELECTED = (
    "Câu hỏi này cần được trả lời dựa trên nội dung tài liệu, nhưng hiện tại chưa có tài liệu "
    "phù hợp được chọn. Vui lòng tải lên hoặc chọn tài liệu để tôi kiểm tra."
)

TEMPLATE_UNSUPPORTED_CAPABILITY = (
    "Tôi chưa có công cụ hoặc dữ liệu cần thiết để thực hiện chính xác yêu cầu này. "
    "Tôi có thể hỗ trợ giải thích lý thuyết hoặc hướng dẫn quy trình thực hiện."
)

TEMPLATE_SAFETY_RESTRICTED = (
    "Tôi không thể hỗ trợ yêu cầu này vì vi phạm nguyên tắc an toàn và bảo mật hệ thống."
)

TEMPLATE_WEB_RESEARCH_DISABLED = (
    "Yêu cầu này cần tìm kiếm nghiên cứu hoặc thông tin bên ngoài, nhưng chế độ tìm kiếm ngoài "
    "(auto-scout) hiện chưa được bật. Vui lòng bật auto-scout hoặc tải tài liệu PDF liên quan lên hệ thống."
)


# ===================== NODE FUNCTIONS =====================


def direct_assistant_node(state: AgentState) -> dict[str, Any]:
    """
    Handles GENERAL_QA and TASK_ASSISTED_RESPONSE directly without Scout or RAG Retrieval.
    Respects ModelGateway policies via llm_client.generate().
    """
    query = (state.get("query") or "").strip()
    primary_intent = state.get("primary_intent", "GENERAL_QA")
    system_prompt = (
        "Bạn là Trợ lý Nghiên cứu AI và Kỹ sư Phần mềm chuyên nghiệp. "
        "Trả lời trực tiếp, rõ ràng, chính xác, tuân thủ nghiêm ngặt văn phong khoa học. "
        "Nếu người dùng yêu cầu dịch thuật văn bản kỹ thuật, hãy dịch chuẩn xác sang tiếng Việt học thuật, "
        "dịch đúng các thuật ngữ chuyên ngành (ví dụ: Large Language Models = mô hình ngôn ngữ lớn, "
        "factual hallucinations = ảo giác sự thật, knowledge obsolescence = tri thức lạc hậu/lỗi thời, "
        "Retrieval-Augmented Generation = Tạo sinh tăng cường truy xuất, external knowledge store = kho tri thức ngoài). "
        "Nếu là câu hỏi kiến thức chung hoặc viết mã nguồn, hãy giải thích khúc chiết và cung cấp code hoàn chỉnh. "
        "Không giả vờ trích dẫn tài liệu nội bộ khi trả lời kiến thức chung."
    )
    try:
        active_mode = state.get("mode") or state.get("execution_mode") or getattr(get_run_settings(), "EXECUTION_MODE", "gpu_finetune")
        answer = llm_client.generate(
            prompt=query,
            system_instruction=system_prompt,
            temperature=0.2,
            max_tokens=512,
            json_mode=False,
            mode=active_mode,
            agent="direct_assistant",
        )
        answer = (answer or "").strip()
        if answer.startswith("{") and answer.endswith("}"):
            try:
                parsed_ans = json.loads(answer)
                if isinstance(parsed_ans, dict) and "answer" in parsed_ans:
                    answer = str(parsed_ans["answer"]).strip()
            except Exception:
                pass
        if not answer:
            raise RuntimeError("Empty response from direct assistant LLM.")
    except (ProviderPolicyError, ProviderConfigurationError) as exc:
        err_msg = f"Không thể tạo câu trả lời trực tiếp do lỗi cấu hình/chính sách mô hình: {exc}"
        trace = {
            "node": "DirectAssistant",
            "stage": "Error",
            "action": "direct_assistant_policy_or_config_error",
            "error": str(exc),
        }
        return {
            "answer": err_msg,
            "final_report": err_msg,
            "processing_status": "LLM_FAILED",
            "evidence_status": "NOT_APPLICABLE",
            "fact_check_label": "not_enough_info",
            "error_stage": "direct_assistant",
            "error_code": type(exc).__name__,
            "error_message": str(exc),
            "confidence": "low",
            "reasoning_trace": [trace],
        }
    except Exception as exc:
        err_msg = f"Không thể xử lý yêu cầu trực tiếp lúc này do lỗi mô hình: {exc}"
        trace = {
            "node": "DirectAssistant",
            "stage": "Error",
            "action": "direct_assistant_llm_failed",
            "error": str(exc),
        }
        return {
            "answer": err_msg,
            "final_report": err_msg,
            "processing_status": "LLM_FAILED",
            "evidence_status": "NOT_APPLICABLE",
            "fact_check_label": "not_enough_info",
            "error_stage": "direct_assistant",
            "error_code": "LLM_FAILED",
            "error_message": str(exc),
            "confidence": "low",
            "reasoning_trace": [trace],
        }

    trace = {
        "node": "DirectAssistant",
        "stage": "Response",
        "action": f"Trả lời trực tiếp ({primary_intent}) không qua Scout/RAG",
        "primary_intent": primary_intent,
    }
    return {
        "answer": answer,
        "final_report": answer,
        "processing_status": "SUCCESS",
        "evidence_status": "NOT_APPLICABLE",
        "fact_check_label": "not_enough_info",
        "confidence": "low",
        "reasoning_trace": [trace],
    }


def _run_task_execution(state: AgentState, active_registry: ToolRegistry) -> dict[str, Any]:
    """Executes TASK_EXECUTION strictly through ToolRegistry + PermissionGuard."""
    tool_req = state.get("tool_request") or {}
    tool_name = (
        str(tool_req.get("name") or "").strip().lower()
        if isinstance(tool_req, dict)
        else ""
    )
    if not tool_name:
        sub = str(state.get("sub_intent") or "").strip().lower()
        tool_name = "" if sub in ("", "tool_operation") else sub

    payload = tool_req.get("payload") if isinstance(tool_req, dict) else {}
    granted_level = (
        tool_req.get("granted_level", "L0") if isinstance(tool_req, dict) else "L0"
    )
    approved_raw = (
        tool_req.get("approved_tools") if isinstance(tool_req, dict) else None
    )
    approved_tools = set(approved_raw) if approved_raw else set()

    try:
        result = active_registry.execute(
            name=tool_name,
            payload=payload or {},
            granted_level=granted_level,
            approved_tools=approved_tools,
        )
    except ToolNotFoundError as exc:
        trace = {
            "node": "TaskExecution",
            "stage": "ToolCheck",
            "action": "tool_not_found",
            "tool": tool_name,
            "error": str(exc),
        }
        return {
            "primary_intent": "UNSUPPORTED_CAPABILITY",
            "answer": TEMPLATE_UNSUPPORTED_CAPABILITY,
            "final_report": TEMPLATE_UNSUPPORTED_CAPABILITY,
            "processing_status": "TOOL_FAILED",
            "evidence_status": "NOT_APPLICABLE",
            "fact_check_label": "support",
            "error_stage": "task_execution",
            "error_code": exc.error_code,
            "error_message": str(exc),
            "confidence": "low",
            "reasoning_trace": [trace],
        }
    except ToolPermissionDeniedError as exc:
        msg = f"Không đủ quyền hoặc chưa có phê duyệt để thực thi công cụ '{tool_name}': {exc}"
        trace = {
            "node": "TaskExecution",
            "stage": "PermissionGuard",
            "action": "tool_permission_denied",
            "tool": tool_name,
            "error": str(exc),
        }
        return {
            "answer": msg,
            "final_report": msg,
            "processing_status": "TOOL_FAILED",
            "evidence_status": "NOT_APPLICABLE",
            "fact_check_label": "support",
            "error_stage": "task_execution",
            "error_code": exc.error_code,
            "error_message": str(exc),
            "confidence": "low",
            "reasoning_trace": [trace],
        }
    except ToolExecutionError as exc:
        msg = f"Công cụ '{tool_name}' gặp lỗi khi thực thi: {exc}"
        trace = {
            "node": "TaskExecution",
            "stage": "Error",
            "action": "tool_execution_failed",
            "tool": tool_name,
            "error": str(exc),
        }
        return {
            "answer": msg,
            "final_report": msg,
            "processing_status": "TOOL_FAILED",
            "evidence_status": "NOT_APPLICABLE",
            "fact_check_label": "not_enough_info",
            "error_stage": "task_execution",
            "error_code": exc.error_code,
            "error_message": str(exc),
            "confidence": "low",
            "reasoning_trace": [trace],
        }

    output_str = str(result.get("output", ""))
    trace = {
        "node": "TaskExecution",
        "stage": "Action",
        "action": f"Thực thi công cụ '{tool_name}' thành công",
        "tool": tool_name,
    }
    return {
        "tool_result": result,
        "answer": output_str,
        "final_report": output_str,
        "processing_status": "SUCCESS",
        "evidence_status": "NOT_APPLICABLE",
        "fact_check_label": map_evidence_to_legacy_fact_check_label("NOT_APPLICABLE"),
        "confidence": "high",
        "reasoning_trace": [trace],
    }


def template_response_node(state: AgentState) -> dict[str, Any]:
    """
    Produces standardized, honest responses (AGENT.md Section 11) for:
      - NO_DOCUMENT_SELECTED
      - CLARIFICATION_REQUIRED
      - SAFETY_RESTRICTED
      - UNSUPPORTED_CAPABILITY
      - WEB_RESEARCH with auto_scout disabled
      - Scout REJECT / CLARIFY / no_relevant_papers / download_failed
    """
    primary_intent = state.get("primary_intent", "GENERAL_QA")
    input_status = state.get("input_status", "OK")
    scout_decision = str(state.get("scout_decision") or "").strip().lower()
    scout_message = state.get("scout_message")

    processing_status: str = "SUCCESS"
    query_resolution = state.get("query_resolution", "CLEAR")
    error_stage: Optional[str] = None
    error_code: Optional[str] = None

    if scout_decision in ("reject", "clarify", "no_relevant_papers", "download_failed"):
        msg = scout_message or TEMPLATE_UNSUPPORTED_CAPABILITY
        if scout_decision == "clarify":
            query_resolution = "CLARIFICATION_REQUIRED"
        elif scout_decision == "download_failed":
            processing_status = "RETRIEVAL_FAILED"
            error_stage = "scout"
            error_code = "SCOUT_DOWNLOAD_FAILED"
        reason = f"scout_{scout_decision}"
    elif primary_intent == "SAFETY_RESTRICTED":
        msg = TEMPLATE_SAFETY_RESTRICTED
        reason = "safety_restricted"
    elif primary_intent == "CLARIFICATION_REQUIRED":
        query_resolution = "CLARIFICATION_REQUIRED"
        msg = (
            "Câu hỏi của bạn hiện còn ngắn hoặc có nhiều cách hiểu khác nhau. "
            "Vui lòng làm rõ một trong các hướng sau để tôi trả lời chính xác:\n"
            "1. Bạn muốn hỏi về nội dung của một tài liệu PDF cụ thể?\n"
            "2. Bạn muốn giải thích kiến thức chung hay hướng dẫn kỹ thuật?\n"
            "3. Bạn muốn tìm kiếm nghiên cứu học thuật mới về chủ đề cụ thể nào?"
        )
        reason = "clarification_required"
    elif input_status == "NO_DOCUMENT_SELECTED":
        msg = TEMPLATE_NO_DOCUMENT_SELECTED
        reason = "no_document_selected"
    elif primary_intent == "WEB_RESEARCH" and not state.get("needs_scout", False):
        msg = TEMPLATE_WEB_RESEARCH_DISABLED
        reason = "web_research_scout_disabled"
    else:
        msg = TEMPLATE_UNSUPPORTED_CAPABILITY
        reason = "unsupported_capability"

    trace = {
        "node": "TemplateResponse",
        "stage": "Response",
        "action": reason,
        "primary_intent": primary_intent,
        "input_status": input_status,
        "query_resolution": query_resolution,
    }
    return {
        "answer": msg,
        "final_report": msg,
        "query_resolution": query_resolution,
        "processing_status": processing_status,
        "evidence_status": "NOT_APPLICABLE",
        "fact_check_label": map_evidence_to_legacy_fact_check_label("NOT_APPLICABLE"),
        "error_stage": error_stage,
        "error_code": error_code,
        "confidence": "high",
        "reasoning_trace": [trace],
    }



def orchestrator_router_node(
    state: AgentState,
    *,
    planner_llm_fn: Optional[Callable[[str], Any]] = None,
    execution_mode: Optional[str] = None,
) -> dict[str, Any]:
    """
    Agentic Supervisor Router Node (L3-L4):
    Phân tích query, phân loại intent + độ phức tạp (LOW/MEDIUM/HIGH),
    tách sub_queries đa bước (kết hợp LLM DAG Planner khi chế độ cho phép)
    và dựng kế hoạch ResearchPlan DAG đã kiểm chứng.
    """
    query = state.get("query", "")
    retry_count = state.get("retry_count", 0)
    evidence_gaps = state.get("evidence_gaps") or []
    chat_history = state.get("chat_history") or []

    coref = supervisor_planner.resolve_conversational_query(
        query,
        chat_history,
        existing_resolved=state.get("resolved_query") or state.get("query_with_context"),
    )
    resolved_query = coref["resolved_query"] or query
    inherited_entities = list(
        dict.fromkeys([*(state.get("inherited_entities") or []), *(coref.get("inherited_entities") or [])])
    )[:8]

    pdf_path = state.get("pdf_path")
    pdf_paths = state.get("pdf_paths")
    auto_scout = bool(state.get("auto_scout", False))
    tool_req = state.get("tool_request") or {}
    requested_tool = tool_req.get("name") if isinstance(tool_req, dict) else None

    base_plan = supervisor_planner.plan_query(
        query=resolved_query,
        evidence_gaps=evidence_gaps,
        retry_count=retry_count,
        pdf_path=pdf_path,
        pdf_paths=pdf_paths,
        auto_scout=auto_scout,
        requested_tool=requested_tool,
    )

    # Non-RAG intents or missing-input gates exit Tier 1 immediately without DAG/LLM overhead
    if (
        base_plan.primary_intent in (
            "GENERAL_QA",
            "TASK_ASSISTED_RESPONSE",
            "TASK_EXECUTION",
            "CLARIFICATION_REQUIRED",
            "SAFETY_RESTRICTED",
            "UNSUPPORTED_CAPABILITY",
        )
        or base_plan.input_status == "NO_DOCUMENT_SELECTED"
        or (base_plan.primary_intent == "WEB_RESEARCH" and not base_plan.needs_scout)
    ):
        trace = {
            "node": "SupervisorPlanner",
            "stage": "Thought",
            "action": (
                f"Phân loại ý định: '{base_plan.primary_intent}' ({base_plan.sub_intent or base_plan.intent}) • "
                f"Trạng thái đầu vào: {base_plan.input_status} • Độ phức tạp: {base_plan.complexity}"
            ),
            "primary_intent": base_plan.primary_intent,
            "sub_intent": base_plan.sub_intent,
            "intent": base_plan.intent,
            "input_status": base_plan.input_status,
            "query_resolution": base_plan.query_resolution,
            "needs_scout": base_plan.needs_scout,
            "needs_retrieval": base_plan.needs_retrieval,
            "complexity": base_plan.complexity,
            "sub_queries": base_plan.sub_queries,
            "required_entities": base_plan.required_entities,
            "alpha": base_plan.alpha,
            "top_k": base_plan.top_k,
            "retry_count": retry_count,
        }
        return {
            "primary_intent": base_plan.primary_intent,
            "sub_intent": base_plan.sub_intent,
            "input_status": base_plan.input_status,
            "query_resolution": base_plan.query_resolution,
            "processing_status": "RUNNING",
            "needs_scout": base_plan.needs_scout,
            "needs_retrieval": base_plan.needs_retrieval,
            "intent": base_plan.intent,
            "complexity": base_plan.complexity,
            "sub_queries": base_plan.sub_queries,
            "required_entities": base_plan.required_entities,
            "is_numeric_query": base_plan.is_numeric_query,
            "is_comparative_query": base_plan.is_comparative_query,
            "alpha": base_plan.alpha,
            "top_k": base_plan.top_k,
            "retry_count": retry_count,
            "reasoning_trace": [trace],
        }
    if inherited_entities:
        base_plan.required_entities = list(dict.fromkeys([*base_plan.required_entities, *inherited_entities]))[:8]
        if coref.get("is_followup") and query.strip() and query.strip() not in base_plan.sub_queries:
            base_plan.sub_queries = list(dict.fromkeys([resolved_query, query.strip(), *base_plan.sub_queries]))[:4]
    plan = base_plan
    planning_source = "deterministic"

    custom_llm_fn = planner_llm_fn or state.get("planner_llm_fn")
    if callable(custom_llm_fn):
        refined = supervisor_planner.plan_query_with_llm(
            query=resolved_query,
            evidence_gaps=evidence_gaps,
            retry_count=retry_count,
            llm_fn=custom_llm_fn,
        )
        if refined is not base_plan and refined.reasoning.startswith("LLM-Refined"):
            plan = refined
            planning_source = "llm_refined"
    else:
        run_settings = get_run_settings()
        active_mode = (
            execution_mode
            or run_settings.get_inference_mode("retrieval")
            or run_settings.EXECUTION_MODE
            or "cpu_min"
        )
        should_refine_gemini = (
            retry_count == 0
            and base_plan.complexity in {"MEDIUM", "HIGH"}
            and is_gemini_permitted(active_mode, role="planner")
            and bool(getattr(run_settings, "GEMINI_API_KEY", ""))
        )
        if should_refine_gemini:
            from utils.llm_client import llm_client

            def _planner_llm(prompt: str) -> Any:
                with agent_inference_mode("gemini"):
                    return llm_client.generate_json(prompt, temperature=0.0, agent="retrieval")

            refined = supervisor_planner.plan_query_with_llm(
                query=resolved_query,
                evidence_gaps=evidence_gaps,
                retry_count=retry_count,
                llm_fn=_planner_llm,
            )
            if refined.reasoning.startswith("LLM-Refined"):
                plan = refined
                planning_source = "llm_refined"

        # Single-Planner consolidation: when Gemini didn't refine and Kaggle router tool is available
        # in gpu_finetune/hybrid mode, Supervisor invokes `/api/router` ONLY for HIGH-complexity queries
        # (multi-hop / multi-document comparison / synthesis) so simple/medium single-doc queries stay fast.
        if (
            planning_source == "deterministic"
            and retry_count == 0
            and base_plan.complexity == "HIGH"
            and active_mode in {"gpu_finetune", "hybrid"}
            and bool(getattr(run_settings, "REMOTE_INFERENCE_URL", ""))
        ):
            try:
                from utils.llm_client import llm_client

                router_res = llm_client.call_kaggle_specialist(
                    endpoint="api/router",
                    payload={"query": resolved_query, "adapter": "router", "max_new_tokens": 160},
                    adapter="router",
                    timeout=25.0,
                    allow_generate_fallback=False,
                )
                if isinstance(router_res, dict) and router_res:
                    lora_plan = RouterPlanOutput.from_dict(router_res, default_query=resolved_query)
                    merged_subs = list(dict.fromkeys([*lora_plan.sub_queries, *plan.sub_queries]))[:4]
                    if merged_subs:
                        plan.sub_queries = merged_subs
                    plan.alpha = lora_plan.alpha
                    plan.top_k = lora_plan.top_k
                    if lora_plan.intent:
                        plan.intent = lora_plan.intent
                    planning_source = "kaggle_router_tool"
            except Exception as exc:
                logger.warning("[Supervisor Planner] Kaggle /api/router tool fallback to deterministic plan: %s", exc)

    dag_round_index = int(state.get("dag_round_index") or 0)
    dag = build_research_dag_plan(
        plan,
        evidence_gaps=evidence_gaps,
        round_index=dag_round_index,
    )
    dag_manifest = dag.to_manifest()
    existing_schema = dict(state.get("document_schema") or {})
    existing_schema["research_dag"] = dag_manifest
    existing_schema["planner_source"] = planning_source
    req_fig_flag = getattr(plan, "requires_figure_inspection", None)
    if req_fig_flag is not None:
        existing_schema["planner_requires_figure"] = req_fig_flag

    logger.info(
        f"[Supervisor Planner] Query='{query[:70]}' | Intent={plan.intent} | "
        f"Complexity={plan.complexity} | SubQueries={len(plan.sub_queries)} | "
        f"Source={planning_source} | DAGTasks={dag_manifest['total_tasks']} | Retry={retry_count}"
    )

    intent_labels = {
        "FACTOID": "Tra cứu số liệu / Thực thể",
        "results": "Tra cứu số liệu / Thực thể",
        "COMPARISON": "So sánh đối chiếu đa tài liệu",
        "compare": "So sánh đối chiếu đa tài liệu",
        "SYNTHESIS": "Tổng quan & Phân tích chuyên sâu",
        "summarize": "Tóm tắt & Tổng quan tài liệu",
        "methodology": "Phân tích phương pháp & Kiến trúc",
        "limitation": "Đánh giá hạn chế & Thách thức",
        "academic_research": "Nghiên cứu khoa học chuyên sâu",
        "OUT_OF_DOMAIN": "Kiểm tra phạm vi dữ liệu",
    }
    intent_desc = intent_labels.get(plan.intent, plan.intent)
    trace = {
        "node": "SupervisorPlanner",
        "stage": "Thought",
        "action": f"Phân tích mục tiêu: Ý định '{intent_desc}' • Độ phức tạp '{plan.complexity}' • Tự động phân rã {len(plan.sub_queries)} sub-queries",
        "intent": plan.intent,
        "complexity": plan.complexity,
        "planning_source": planning_source,
        "sub_queries": plan.sub_queries,
        "required_entities": plan.required_entities,
        "alpha": plan.alpha,
        "top_k": plan.top_k,
        "dag_task_count": dag_manifest["total_tasks"],
        "retry_count": retry_count,
    }
    lang_bundle = resolve_language_bundle(
        query,
        explicit_answer_language=state.get("answer_language"),
        units_or_docs=state.get("source_units") or state.get("retrieved_docs"),
        existing_source_language=state.get("source_language"),
    )
    doc_scope = list(state.get("document_scope") or [])
    if not doc_scope:
        raw_paths = list(dict.fromkeys(state.get("pdf_paths") or ([state["pdf_path"]] if state.get("pdf_path") else [])))
        for rp in raw_paths:
            if isinstance(rp, str) and rp.strip():
                doc_scope.append({"path": rp.strip()})

    unique_pdfs = list(dict.fromkeys([p for p in (pdf_paths or ([pdf_path] if pdf_path else [])) if p]))
    use_hub_dag = (
        plan.complexity == "HIGH"
        or bool(plan.is_comparative_query)
        or len(unique_pdfs) >= 2
    )
    existing_schema["orchestration_route"] = "hub_dag" if use_hub_dag else "fast_path"
    return {
        "primary_intent": plan.primary_intent,
        "sub_intent": plan.sub_intent,
        "input_status": plan.input_status,
        "query_resolution": plan.query_resolution,
        "processing_status": "RUNNING",
        "needs_scout": plan.needs_scout,
        "needs_retrieval": plan.needs_retrieval,
        "query_language": lang_bundle["query_language"],
        "answer_language": lang_bundle["answer_language"],
        "source_language": lang_bundle["source_language"],
        "resolved_query": resolved_query,
        "query_with_context": coref["query_with_context"],
        "inherited_entities": inherited_entities,
        "document_scope": doc_scope,
        "intent": plan.intent,
        "complexity": plan.complexity,
        "sub_queries": plan.sub_queries,
        "required_entities": plan.required_entities,
        "is_numeric_query": plan.is_numeric_query,
        "is_comparative_query": plan.is_comparative_query,
        "alpha": plan.alpha,
        "top_k": plan.top_k,
        "retry_count": retry_count,
        "dag_round_index": dag_round_index,
        "handoff_budgets": dict(state.get("handoff_budgets") or {}),
        "draft_revision_needed": bool(state.get("draft_revision_needed", False)),
        "document_schema": existing_schema,
        "reasoning_trace": [trace],
    }


def _get_fallback_agents():
    global _agents
    if not _agents:
        _agents.update({"scout": ScoutAgent(), **get_active_agents()})
    return _agents


def scout_node(state: AgentState) -> dict[str, Any]:
    """Standalone node runner for Scout Agent (for unit testing and direct invocation)."""
    return _get_fallback_agents()["scout"].run(state)


def retrieval_node(state: AgentState) -> dict[str, Any]:
    """Standalone node runner for Retrieval Agent (for unit testing and direct invocation)."""
    return _get_fallback_agents()["retrieval"].run(state)


def reader_node(state: AgentState) -> dict[str, Any]:
    """Standalone node runner for Reader Agent (for unit testing and direct invocation)."""
    return _get_fallback_agents()["reader"].run(state)


def summarizer_node(state: AgentState) -> dict[str, Any]:
    """Standalone node runner for Summarizer Agent (for unit testing and direct invocation)."""
    return _get_fallback_agents()["summarizer"].run(state)


def fact_checker_node(state: AgentState) -> dict[str, Any]:
    """Standalone node runner for Fact Checker Agent (for unit testing and direct invocation)."""
    return _get_fallback_agents()["fact_checker"].run(state)


def retry_loop_node(state: AgentState) -> dict[str, Any]:
    """
    Node trung gian xử lý vòng lặp tự sửa lỗi (Two-Tier Self-Correction):
    1. Tăng retry_count += 1 và gọi `supervisor_planner.plan_query()` để điều chỉnh chiến lược (top_k, alpha, sub_queries).
    2. Reset toàn bộ Attempt State (giữ Request State & Cumulative Retry Context: seen_chunks, retry_count, reasoning_trace).
    """
    from core.state import build_attempt_reset_state

    current_retry = int(state.get("retry_count", 0) or 0) + 1
    query = state.get("query", "")
    gaps = state.get("evidence_gaps") or []
    raw_critic = state.get("critic_feedback")
    critic_fb = raw_critic if isinstance(raw_critic, dict) else {}

    missing_points = [
        str(g.get("missing_aspect") or g.get("suggested_query") or "")
        for g in gaps
        if isinstance(g, dict)
    ] + list(critic_fb.get("missing_key_points") or [])
    unsupported = list(critic_fb.get("unsupported_claims") or [])

    plan = supervisor_planner.plan_query(
        query=query,
        evidence_gaps=gaps,
        retry_count=current_retry,
        pdf_path=state.get("pdf_path"),
        pdf_paths=state.get("pdf_paths"),
        auto_scout=bool(state.get("auto_scout", False)),
    )
    gap_requeries = supervisor_planner.build_gap_requeries(
        original_query=query,
        missing_points=missing_points,
        unsupported_claims=unsupported,
    )
    final_sub_queries = list(dict.fromkeys([q for q in (gap_requeries + list(plan.sub_queries)) if q]))[:5]

    prev_top_k = int(state.get("top_k") or 0)
    new_top_k = min(12, max(plan.top_k, prev_top_k + 2))
    prev_alpha = float(state.get("alpha") if state.get("alpha") is not None else plan.alpha)
    new_alpha = 0.30 if prev_alpha >= 0.50 else 0.70

    logger.warning(
        f"[Orchestrator Self-Correction] Kích hoạt vòng tìm kiếm bổ sung {current_retry}/{settings.MAX_ORCHESTRATOR_RETRY} "
        f"với top_k={new_top_k}, alpha={new_alpha}, sub_queries={final_sub_queries}"
    )

    max_loops = state.get("max_reflection_loops") or state.get("max_iterations") or settings.MAX_ORCHESTRATOR_RETRY
    trace = {
        "node": "Orchestrator_SelfCorrection",
        "stage": "Reflection",
        "action": (
            f"Kích hoạt vòng tự sửa sai ({current_retry}/{max_loops}): "
            f"Planner điều chỉnh top_k={new_top_k}, alpha={new_alpha}, truy hồi bù khuyết cho {len(missing_points)} điểm thiếu"
        ),
        "new_retry_count": current_retry,
        "new_sub_queries": final_sub_queries,
        "new_top_k": new_top_k,
        "new_alpha": new_alpha,
    }
    reset_state = build_attempt_reset_state()
    return {
        **reset_state,
        "retry_count": current_retry,
        "sub_queries": final_sub_queries,
        "top_k": new_top_k,
        "alpha": new_alpha,
        "retrieval_strategy": f"gap_driven_retry_r{current_retry}",
        "reasoning_trace": [trace],
    }



def escalation_node(state: AgentState) -> dict[str, Any]:
    """
    Escalation Node (Lối thoát an toàn):
    Khi vượt quá số vòng retry nhưng vẫn còn mệnh đề chưa kiểm chứng,
    chuyển sang Writer với cờ confidence='low' hoặc xuất báo cáo có cảnh báo rõ ràng.
    """
    return _write_escalated_report(state, _get_fallback_agents()["writer"].run)


def apply_publication_gate(
    state: AgentState,
    *,
    is_escalation: bool = False,
) -> tuple[AgentState, dict[str, Any]]:
    """
    Hard Publication Gate enforced on ALL terminal publication paths (`writer_node`, `_writer_node`,
    `_write_escalated_report`, and `escalate_or_finalize`).
    Physically filters `verified_claims` down to ONLY `VerificationResult.verified_claim_ids`
    (excluding rejected and unverified claims) so Writer literally cannot publish unverified claims
    as verified regardless of prompt phrasing.
    """
    vr = VerificationResult.from_state(dict(state))
    policy = str(state.get("publication_policy") or "strict").strip().lower()
    if policy not in {"strict", "partial_verified"}:
        policy = "strict"

    allowed_ids = set(vr.verified_claim_ids) - set(vr.rejected_claim_ids)
    raw_verified = list(state.get("verified_claims") or [])
    filtered_verified: list[Any] = []
    blocked_claim_ids: list[str] = []
    unverified_pool: list[Any] = []

    for idx, clm in enumerate(raw_verified):
        cid = canonical_claim_id(clm, fallback_index=idx)
        if cid in allowed_ids:
            filtered_verified.append(clm)
        else:
            blocked_claim_ids.append(cid)
            unverified_pool.append(clm)

    for idx, clm in enumerate(state.get("claims") or []):
        cid = canonical_claim_id(clm, fallback_index=idx)
        if cid not in allowed_ids:
            if cid not in blocked_claim_ids:
                blocked_claim_ids.append(cid)
            unverified_pool.append(clm)

    doc_schema = dict(state.get("document_schema") or {}) if isinstance(state.get("document_schema"), dict) else {}
    dag_meta = doc_schema.get("research_dag") if isinstance(doc_schema.get("research_dag"), dict) else {}

    budget_exhausted = bool(vr.budget_exhausted or state.get("budget_exhausted") or dag_meta.get("budget_exhausted"))
    verification_incomplete = bool(
        (not vr.verification_complete)
        or state.get("verification_incomplete")
        or dag_meta.get("verification_incomplete")
    )
    research_completed = bool(
        (not verification_incomplete)
        and (not budget_exhausted)
        and (not is_escalation)
        and str(state.get("answer_status") or "").strip().upper() not in {"INSUFFICIENT_EVIDENCE", "REFUSED_BY_POLICY", "COMPARISON_INCOMPLETE"}
    )

    gated: dict[str, Any] = dict(state)
    gated["verified_claims"] = filtered_verified
    gated["unverified_claims"] = unverified_pool
    gated["budget_exhausted"] = budget_exhausted
    gated["verification_incomplete"] = verification_incomplete
    gated["research_completed"] = research_completed

    # Strict gate: when verification is incomplete AND zero verified claims exist alongside unverified claims
    # or budget exhaustion, physically prevent any unverified draft from passing as a verified report.
    blocked_unverified_draft = False
    if verification_incomplete:
        gated["confidence"] = "low"
        if not filtered_verified and (vr.unverified_claim_ids or budget_exhausted):
            blocked_unverified_draft = True
            if not str(gated.get("answer_status") or "").strip():
                gated["answer_status"] = "INSUFFICIENT_EVIDENCE"
            if policy == "strict":
                gated["answer"] = ""

    gate_audit = {
        "node": "PublicationGate",
        "action": "publication_gate_applied",
        "policy": policy,
        "is_escalation": is_escalation,
        "allowed_claim_ids": [canonical_claim_id(c, idx) for idx, c in enumerate(filtered_verified)],
        "blocked_claim_ids": blocked_claim_ids,
        "blocked_unverified_draft": blocked_unverified_draft,
        "verification_complete": vr.verification_complete,
        "verification_incomplete": verification_incomplete,
        "budget_exhausted": budget_exhausted,
        "research_completed": research_completed,
        "reason": vr.reason,
    }
    doc_schema["verification_result"] = vr.to_dict()
    doc_schema["publication_gate"] = gate_audit
    gated["document_schema"] = doc_schema
    return gated, gate_audit  # type: ignore[return-value]


def _write_escalated_report(
    state: AgentState, write: Callable[[AgentState], dict[str, Any]]
) -> dict[str, Any]:
    logger.warning("[Escalation] Bằng chứng chưa đủ sau khi thẩm định. Chuyển sang Writer với độ tin cậy thấp.")
    gated_state, gate_audit = apply_publication_gate(state, is_escalation=True)
    state_copy = gated_state.copy()
    state_copy["confidence"] = "low"

    def write_or_warn(writer_state: AgentState) -> dict[str, Any]:
        try:
            return write(writer_state)
        except Exception:
            lang = writer_state.get("answer_language") or "vi"
            answer = (
                "Unable to compile a source-audited report."
                if lang == "en"
                else "Chưa thể xuất báo cáo đã đối chiếu với nguồn."
            )
            return {
                "final_report": answer,
                "reasoning_trace": [{"node": "EscalationNode", "action": "escalate_with_warning"}],
            }

    result = write_with_citation_audit(state_copy, write_or_warn)
    result["confidence"] = "low"
    result["budget_exhausted"] = bool(gate_audit["budget_exhausted"])
    result["verification_incomplete"] = bool(gate_audit["verification_incomplete"])
    result["research_completed"] = False
    result["document_schema"] = {
        **(gated_state.get("document_schema") or {}),
        **(result.get("document_schema") or {}),
    }
    banner = localized_status_message(
        "LOW_CONFIDENCE_BANNER",
        language=str(state.get("answer_language") or ""),
        query=str(state.get("query") or ""),
    )
    result["final_report"] = f"{banner}\n\n" + (result.get("final_report") or "")
    result["reasoning_trace"].append(gate_audit)
    result["reasoning_trace"].append({
        "node": "EscalationNode", "action": "unresolved_review", "retry_count": state.get("retry_count", 0),
    })
    return result


def writer_node(state: AgentState) -> dict[str, Any]:
    gated_state, gate_audit = apply_publication_gate(state, is_escalation=False)
    res = write_with_citation_audit(gated_state, _get_fallback_agents()["writer"].run)
    if "confidence" not in res:
        res["confidence"] = (
            "high"
            if (gated_state.get("verified_claims") and not gate_audit["verification_incomplete"])
            else "low"
        )
    elif gate_audit["verification_incomplete"]:
        res["confidence"] = "low"
    res["budget_exhausted"] = bool(gate_audit["budget_exhausted"])
    res["verification_incomplete"] = bool(gate_audit["verification_incomplete"])
    res["research_completed"] = bool(gate_audit["research_completed"])
    res["document_schema"] = {
        **(gated_state.get("document_schema") or {}),
        **(res.get("document_schema") or {}),
    }
    res["reasoning_trace"] = [*(res.get("reasoning_trace") or []), gate_audit]
    return res


# ===================== UNIFIED CONDITIONAL DISPATCH =====================

def _handoff_for(state: AgentState, role: str, key: str) -> dict[str, Any] | None:
    trace = state.get("reasoning_trace") or []
    if trace:
        last = trace[-1]
        if last.get("action") == "agent_handoff" and last.get(key) == role:
            return last
    return None


_HUB_SPECIALIST_RETURN_NODES: tuple[str, ...] = (
    "scout_node",
    "retrieval_node",
    "parallel_dispatch_node",
    "reader_node",
    "summarizer_node",
    "fact_checker_node",
    "writer_node",
)

_HUB_RETURN_TO_SUPERVISOR_NODES: frozenset[str] = frozenset({
    "orchestrator_router",
    *_HUB_SPECIALIST_RETURN_NODES,
    "comparison_review_node",
})


def dispatch_next_node(
    completed_node: str | None,
    state: AgentState,
    *,
    comparison_plan: bool = False,
    supervisor_mode: str | None = None,
) -> str:
    """
    Single unified dispatch policy shared by fresh LangGraph runs, retry loops, and checkpoint resume.
    Routes every completed node across all 6 specialist roles + Supervisor consistently in both
    `pipeline` and `hub` orchestration modes.
    """
    node = (completed_node or "").strip()
    effective_sup_mode = str(supervisor_mode or state.get("supervisor_mode") or "pipeline").strip().lower()
    if effective_sup_mode == "hub":
        if not node:
            return "orchestrator_router"
        if node == "supervisor_node":
            return route_from_supervisor_hub(state)
        if node in {"escalation_node", END, "__end__"}:
            return END
        if node in _HUB_RETURN_TO_SUPERVISOR_NODES:
            return "supervisor_node"
        return "orchestrator_router"

    if not node:
        return "orchestrator_router"
    if node == "orchestrator_router":
        request = _handoff_for(state, "supervisor", "sender")
        return f"{request['recipient']}_node" if request else "scout_node"
    if node == "scout_node":
        trace = state.get("reasoning_trace") or []
        if trace and trace[-1].get("action") in {
            "discovery_clarify", "discovery_rejected", "discovery_failed", "download_failed", "waiting_for_document",
        }:
            return END
        request = _handoff_for(state, "scout", "sender")
        return f"{request['recipient']}_node" if request else "retrieval_node"
    if node == "retrieval_node":
        request = _handoff_for(state, "retrieval", "sender")
        if request:
            return f"{request['recipient']}_node"
        if comparison_plan:
            schedule = comparison_schedule(state.get("reasoning_trace") or [])
            if schedule is not None:
                return "comparison_review_node" if schedule["status"] == "COMPLETED" else END
        return "reader_node"
    if node == "reader_node":
        if comparison_plan:
            schedule = comparison_schedule(state.get("reasoning_trace") or [])
            if schedule is not None:
                return "comparison_review_node" if schedule["status"] == "COMPLETED" else END
        request = _handoff_for(state, "reader", "sender")
        return f"{request['recipient']}_node" if request else "summarizer_node"
    if node == "summarizer_node":
        request = _handoff_for(state, "summarizer", "sender")
        return f"{request['recipient']}_node" if request else "fact_checker_node"
    if node == "fact_checker_node":
        request = _handoff_for(state, "fact_checker", "sender")
        if request:
            return f"{request['recipient']}_node"
        if figure_context(state).get("explicit") and not state.get("rejected_claims"):
            return "writer_node"
        return "writer_node" if fact_check_accepted(state) else "escalation_node"
    if node == "comparison_review_node":
        trace = state.get("reasoning_trace") or []
        last = trace[-1] if trace else {}
        if last.get("action") != "agent_handoff":
            return END
        return "comparison_review_node" if last.get("recipient") == "summarizer" else f"{last['recipient']}_node"
    if node == "writer_node":
        request = _handoff_for(state, "writer", "sender")
        return f"{request['recipient']}_node" if request else END
    if node in {"escalation_node", END, "__end__"}:
        return END
    return "orchestrator_router"


def route_after_router(state: AgentState) -> str:
    return dispatch_next_node("orchestrator_router", state)


def route_after_scout(state: AgentState) -> str:
    return dispatch_next_node("scout_node", state)


def route_after_retrieval(state: AgentState) -> str:
    return dispatch_next_node("retrieval_node", state)


def route_after_reader(state: AgentState) -> str:
    return dispatch_next_node("reader_node", state)


def route_after_summarizer(state: AgentState) -> str:
    if (
        str(state.get("supervisor_mode") or "").strip().lower() == "hub"
        or _handoff_for(state, "summarizer", "sender")
    ):
        return dispatch_next_node("summarizer_node", state)
    return fastpath_route_after_summarizer(state)


def route_after_fact_check(state: AgentState) -> str:
    if (
        str(state.get("supervisor_mode") or "").strip().lower() == "hub"
        or _handoff_for(state, "fact_checker", "sender")
    ):
        return dispatch_next_node("fact_checker_node", state)
    return fastpath_route_after_fact_check(state)


def route_after_writer(state: AgentState) -> str:
    return dispatch_next_node("writer_node", state)


def resolve_next_node_after_checkpoint(
    completed_node: str | None,
    state: AgentState,
    *,
    comparison_plan: bool = False,
    supervisor_mode: str | None = None,
) -> str:
    """Resolve the exact successor node to execute when resuming after `completed_node`."""
    return dispatch_next_node(
        completed_node,
        state,
        comparison_plan=comparison_plan,
        supervisor_mode=supervisor_mode,
    )


def route_after_orchestrator(
    state: AgentState,
) -> Literal[
    "direct_assistant_node",
    "task_execution_node",
    "template_response_node",
    "scout_node",
    "retrieval_node",
]:
    """
    Primary Intent Router Gate (before Scout & Retrieval):
    Ensures RAG is a capability, never a mandatory default for general or task queries.
    """
    primary_intent = state.get("primary_intent", "DOCUMENT_QA")
    input_status = state.get("input_status", "OK")
    needs_scout = bool(state.get("needs_scout", False))
    needs_retrieval = bool(state.get("needs_retrieval", False))

    if primary_intent in ("SAFETY_RESTRICTED", "CLARIFICATION_REQUIRED", "UNSUPPORTED_CAPABILITY"):
        return "template_response_node"

    if input_status == "NO_DOCUMENT_SELECTED":
        return "template_response_node"

    if primary_intent in ("GENERAL_QA", "TASK_ASSISTED_RESPONSE"):
        return "direct_assistant_node"

    if primary_intent == "TASK_EXECUTION":
        return "task_execution_node"

    if needs_scout:
        return "scout_node"

    if needs_retrieval:
        return "retrieval_node"

    return "template_response_node"


def fastpath_route_after_scout(
    state: AgentState,
) -> Literal["retrieval_node", "template_response_node"]:
    """Routes Scout REJECT / CLARIFY / failure decisions directly to TemplateResponse instead of Retrieval."""
    decision = str(state.get("scout_decision") or "").strip().lower()
    if decision in ("reject", "clarify", "no_relevant_papers", "download_failed"):
        return "template_response_node"
    return "retrieval_node"


def fastpath_route_after_summarizer(
    state: AgentState,
) -> Literal["fact_checker_node", "retry_loop_node", "escalation_node"]:
    """
    Inner Critic Gate (Fail-Closed):
    - Nếu Critic thất bại (`VERIFICATION_FAILED` hoặc `critic_action == 'verification_failed'`)
      -> Chuyển thẳng sang `escalation_node` (KHÔNG tự duyệt và KHÔNG đi tiếp như kết quả đã xác minh).
    - Nếu Critic yêu cầu thêm ngữ cảnh (`request_more_context`) và còn ngân sách retry
      -> Quay về `retry_loop_node` -> `retrieval_node`.
    - Ngược lại -> Sang `fact_checker_node`.
    """
    processing_status = state.get("processing_status", "RUNNING")
    critic_action = state.get("critic_action", "approve")
    retry_count = state.get("retry_count", 0)
    no_new_evidence = state.get("no_new_evidence", False)
    max_loops = state.get("max_reflection_loops") or state.get("max_iterations") or settings.MAX_ORCHESTRATOR_RETRY

    if processing_status in ("VERIFICATION_FAILED", "EXTRACTION_FAILED", "PARSING_FAILED", "LLM_FAILED", "RETRIEVAL_FAILED") or critic_action == "verification_failed":
        logger.warning(
            f"[Routing] Unrecoverable/Verification failure ({processing_status}, {critic_action}) -> EscalationNode."
        )
        return "escalation_node"

    if (
        critic_action == "request_more_context"
        and retry_count < max_loops
        and not no_new_evidence
    ):
        logger.info(f"[Routing] Inner Critic yêu cầu 'request_more_context' (vòng {retry_count+1}/{max_loops}) -> Quay về Retrieval lấy thêm tài liệu.")
        return "retry_loop_node"

    return "fact_checker_node"


def fastpath_route_after_fact_check(state: AgentState) -> Literal["writer_node", "retry_loop_node", "escalation_node"]:
    """
    Outer Fact-Checker Gate:
    - Nếu support -> Sang Writer Agent
    - Nếu contradict / not_enough_info:
        + Nếu retry_count >= max_loops hoặc no_new_evidence -> Sang Escalation Node
        + Ngược lại -> Sang retry_loop_node -> Retrieval Agent
    """
    label = state.get("fact_check_label", "not_enough_info")
    retry_count = state.get("retry_count", 0)
    no_new_evidence = state.get("no_new_evidence", False)
    max_loops = state.get("max_reflection_loops") or state.get("max_iterations") or settings.MAX_ORCHESTRATOR_RETRY

    processing_status = str(state.get("processing_status") or "").upper()
    evidence_status = str(state.get("evidence_status") or "").upper()
    verified_claims = state.get("verified_claims") or []

    if processing_status in ("EXTRACTION_FAILED", "PARSING_FAILED", "LLM_FAILED", "RETRIEVAL_FAILED"):
        logger.warning(f"[Routing] Non-retrievable error ({processing_status}) -> EscalationNode.")
        return "escalation_node"

    if processing_status == "VERIFICATION_FAILED" or evidence_status == "CONFLICTING_EVIDENCE" or label == "contradict":
        if retry_count >= max_loops or no_new_evidence:
            logger.warning(
                f"[Routing] Verification failed/conflicting ({processing_status}, {evidence_status}) -> Escalation."
            )
            return "escalation_node"
        logger.info(
            f"[Routing] Verification failed/conflicting ({processing_status}, {evidence_status}, retry {retry_count}/{max_loops}) -> retry_loop_node."
        )
        return "retry_loop_node"

    if label in ["support", "supported"] or evidence_status == "FOUND":
        logger.info("[Routing] Fact-check: SUPPORT/FOUND -> Tiến hành viết báo cáo cuối cùng.")
        return "writer_node"

    # If substantial verified claims already exist and we have PARTIAL evidence from the target document:
    # proceed directly to WriterNode to synthesize what was verified and report disclaimers,
    # rather than triggering an expensive, hallucinatory re-query loop!
    if evidence_status == "PARTIAL" and len(verified_claims) >= 1:
        logger.info(f"[Routing] Fact-check: PARTIAL với {len(verified_claims)} mệnh đề đã xác minh -> Chuyển sang WriterNode.")
        return "writer_node"

    if state.get("is_out_of_domain"):
        logger.info("[Routing] Out-of-Domain: Không lặp tìm kiếm nội bộ vô nghĩa -> Chuyển thẳng sang WriterNode.")
        return "writer_node"

    if retry_count >= max_loops or no_new_evidence:
        logger.warning(
            f"[Routing] Dừng lặp (retry={retry_count}/{max_loops}, no_new_evidence={no_new_evidence}) -> Chuyển sang Escalation/Writer."
        )
        return "escalation_node"

    logger.info(f"[Routing] Fact-check: {label} (retry {retry_count}/{max_loops}) -> Quay lại Retrieval.")
    return "retry_loop_node"




def _is_hub_dag_active(state: AgentState) -> bool:
    schema = state.get("document_schema")
    if isinstance(schema, dict) and schema.get("orchestration_route") == "hub_dag":
        return True
    if isinstance(schema, dict) and schema.get("orchestration_route") == "fast_path":
        return False
    pdfs = [p for p in (state.get("pdf_paths") or ([state.get("pdf_path")] if state.get("pdf_path") else [])) if p]
    return str(state.get("complexity") or "").upper() == "HIGH" or bool(state.get("is_comparative_query")) or len(set(pdfs)) >= 2


_agents: dict[str, Any] = {}


def build_research_rag_graph(
    mode: Optional[str] = None,
    agent_overrides: Optional[dict[str, Any]] = None,
    registry: Optional[ToolRegistry] = None,
    *,
    run_config: RunConfig | None = None,
    auto_scout: Optional[bool] = None,
    allow_scout_handoff: Optional[bool] = None,
    parallel_retrieval: bool | None = False,
    parallel_policy: ParallelPolicy | str | None = None,
    comparison_plan: bool = False,
    planner_llm_fn: Optional[Callable[[str], Any]] = None,
    arbiter_llm_fn: Optional[Callable[[str], Any]] = None,
    start_at_node: Optional[str] = None,
    enable_reader_handoff: bool = True,
    supervisor_mode: Optional[str] = None,
    disabled_agent_handoffs: Optional[list[str]] = None,
):
    """Build a run-local team supporting both `hub` (default Hub-and-Spoke) and `pipeline` (legacy baseline) modes."""
    resolved_par_policy = resolve_parallel_policy(parallel_retrieval, parallel_policy)
    effective_parallel_enabled = resolved_par_policy != ParallelPolicy.DISABLED
    run_config = run_config or RunConfig.capture()
    effective_supervisor_mode = str(
        supervisor_mode
        if supervisor_mode is not None
        else (getattr(run_config, "SUPERVISOR_MODE", "hub") or "hub")
    ).strip().lower()
    hub_mode = effective_supervisor_mode != "pipeline"
    graph_disabled_handoffs = [
        str(r).strip().lower()
        for r in (disabled_agent_handoffs or [])
        if isinstance(r, str) and r.strip()
    ]
    if agent_overrides:
        effective_supervisor_mode = "pipeline"
        hub_mode = False
    effective_auto_scout = bool(auto_scout) if auto_scout is not None else False
    active_registry = registry if registry is not None else tool_registry
    with use_run_config(run_config):
        run_agents = get_agent_runners(mode)
        if agent_overrides:
            for k, v in agent_overrides.items():
                if k in ("direct_assistant", "scout"):
                    continue
                run_agents[k] = v.run if hasattr(v, "run") else v
        reader_mode = normalize_mode(mode or run_config.get_agent_mode("reader") or run_config.EXECUTION_MODE)
        if agent_overrides and "scout" in agent_overrides:
            scout = agent_overrides["scout"]
        else:
            scout = ScoutAgent(auto_scout=effective_auto_scout)
        scout_mode = normalize_mode(mode or run_config.EXECUTION_MODE)

        _DOC_SCOPED_QUERY_RE = re.compile(
            r"(?:"
            r"\b(?:in\s+(?:this|the)\s+(?:paper|document|article|study|pdf|report)|"
            r"according\s+to\s+(?:this|the)\s+(?:paper|document|table|figure)|"
            r"the\s+authors?\s+(?:report|state|claim|show))\b|"
            r"(?:trong\s+(?:bài\s+báo|tài\s+liệu|nghiên\s+cứu|báo\s+cáo)|"
            r"(?:bài\s+báo|tài\s+liệu|nghiên\s+cứu)\s+(?:này|trên|được\s+cung\s+cấp)|"
            r"nhóm\s+tác\s+giả\s+(?:báo\s+cáo|trình\s+bày|nêu|đề\s+cập))"
            r")",
            re.IGNORECASE,
        )

        def _effective_scout_handoff_allowed(state_like: dict[str, Any]) -> bool:
            if allow_scout_handoff is not None:
                return bool(allow_scout_handoff)
            if state_like.get("allow_scout_handoff") is not None:
                return bool(state_like.get("allow_scout_handoff"))
            if not effective_auto_scout:
                return False
            # When the user explicitly scopes the question to the attached paper/document
            # (e.g. "Trong bài báo X, nhóm tác giả báo cáo..." or "In this paper..."),
            # keep evidence strictly scoped to the attached PDF(s) rather than fetching other papers.
            attached = state_like.get("pdf_paths") or ([state_like.get("pdf_path")] if state_like.get("pdf_path") else [])
            if any(isinstance(p, str) and p.strip() and os.path.isfile(p) for p in attached):
                q_str = str(state_like.get("query") or "")
                if _DOC_SCOPED_QUERY_RE.search(q_str):
                    return False
            return True
        agent_modes = resolve_agent_modes(run_config, mode)
        pilot_enabled = effective_parallel_enabled and agent_modes["retrieval"] == "cpu_min"
        is_cpu_min_team = set(agent_modes.values()) == {"cpu_min"}
        comparison_enabled = bool(comparison_plan)
    if comparison_enabled:
        from modes.cpu_min.reader import read_comparison_document

    def _read_comparison_generic(query: str, path: str, ranking: list[dict[str, Any]]) -> dict[str, Any]:
        from core.citation_audit import evidence_quote
        from core.state import compute_context_hash
        ranked_locs = {citation_location(chunk) for chunk in ranking if citation_location(chunk)}
        ranked_ids = {chunk.get("id") for chunk in ranking if chunk.get("id")}
        result = run_agents["reader"]({
            "query": query, "pdf_path": path, "pdf_paths": [path], "retrieved_docs": ranking,
        })
        units = []
        for unit in result.get("source_units") or []:
            location = citation_location(unit)
            text = evidence_quote(unit)
            if not location or not text.strip() or location not in ranked_locs:
                continue
            if unit.get("id") not in ranked_ids and not str(unit.get("id") or "").startswith("table_"):
                continue
            unit_hash = unit.get("context_hash") or compute_context_hash(text, *location)
            units.append({**unit, "context_hash": unit_hash, "source_path": path})
        if not units:
            raise ValueError("Reader returned no traceable evidence from the selected document.")
        return {**result, "source_units": units}

    def _accepts_kwarg(fn: Callable[..., Any], kwarg: str) -> bool:
        try:
            params = inspect.signature(fn).parameters
            return kwarg in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        except (TypeError, ValueError):
            return False

    def run_comparison_step(role, inputs, plan, previous):
        use_cpu_min_reader = is_cpu_min_team and _accepts_kwarg(run_agents["reader"], "allow_pdf_fallback")
        reader = (
            partial(read_comparison_document, run_agents["reader"], inputs.get("query", ""))
            if use_cpu_min_reader
            else partial(_read_comparison_generic, inputs.get("query", ""))
        )
        top_k = max(len(plan.paths), min(int(inputs.get("top_k") or 8), 10))
        if role == "retrieval":
            if is_cpu_min_team and _accepts_kwarg(run_agents[role], "comparison"):
                update = run_agents[role](inputs, comparison=plan, comparison_reader=reader)
            else:
                per_doc_k = max(2, min(top_k, 8))

                def rank_single_doc(path: str) -> list[dict[str, Any]]:
                    res = run_agents["retrieval"]({
                        **inputs,
                        "pdf_path": path,
                        "pdf_paths": [path],
                        "top_k": per_doc_k,
                    })
                    return list(res.get("retrieved_docs") or [])

                update = run_coro_sync(compare_documents(
                    plan, rank_single_doc, reader, top_k,
                    retry_count=inputs.get("retry_count", 0), read_only=False,
                ))
        else:
            source_by_path = dict(zip(plan.paths, previous["required_sources"], strict=True))

            def reuse_ranking(path):
                return [chunk for chunk in inputs.get("retrieved_docs") or [] if chunk.get("doc_id") == source_by_path[path]]

            update = run_coro_sync(compare_documents(
                plan, reuse_ranking, reader, top_k,
                retry_count=inputs.get("retry_count", 0), read_only=True,
            ))
        if comparison_schedule(update["reasoning_trace"])["status"] == "COMPLETED":
            budget = get_comparison_budget()
            if budget:
                budget.remaining()
            update = add_figure_evidence(inputs, update, reader_mode)
            update = add_vision_equation_evidence(inputs, update, reader_mode)
        return update

    def _path_identity(raw_path: str) -> tuple[str, str | None]:
        try:
            resolved = os.path.normcase(str(Path(raw_path).resolve()))
        except Exception:
            resolved = os.path.normcase(os.path.abspath(str(raw_path)))
        digest: str | None = None
        try:
            if os.path.isfile(raw_path):
                h = hashlib.sha256()
                with open(raw_path, "rb") as fh:
                    for block in iter(lambda: fh.read(65536), b""):
                        h.update(block)
                digest = h.hexdigest()
        except OSError:
            digest = None
        return resolved, digest

    def _active_task_for(state: AgentState, role: str) -> AgentTask | None:
        pending = state.get("pending_tasks") or []
        if pending and isinstance(pending[0], dict) and pending[0].get("role") == role:
            return AgentTask.from_dict(pending[0])
        return None

    def _attach_protocol_envelope(
        role: str,
        state: AgentState,
        update: dict[str, Any],
        task: AgentTask | None,
        *,
        explicit_decision: Any = None,
        batch_id: str | None = None,
        child_task_ids: tuple[str, ...] = (),
        summary_extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Wrap specialist update with mandatory `AgentDecision`, compact `AgentResult`, and blackboard message."""
        merged_for_decide = {
            **state,
            "allow_scout_handoff": _effective_scout_handoff_allowed(state),
            "enable_reader_handoff": False if (not enable_reader_handoff or state.get("enable_reader_handoff") is False) else True,
        }
        decision = (
            explicit_decision
            if explicit_decision is not None
            else decide_for_role(role, merged_for_decide, update, task.to_dict() if task else None)
        )
        round_idx = int(update.get("retry_count") if update.get("retry_count") is not None else (state.get("retry_count") or 0))
        dec_dict = normalize_decision_dict(
            role,
            decision,
            round_index=round_idx,
            task_id=task.task_id if task else None,
        )
        summary = compact_result_summary(role, state, update)
        if summary_extra:
            summary = {**summary, **summary_extra}
        raw_tools = update.get("tools_used")
        tools_used = tuple(str(t) for t in raw_tools if isinstance(t, str) and t.strip()) if isinstance(raw_tools, (list, tuple)) else ()
        parent_tid = task.parent_task_id if task else None
        corr_id = (task.correlation_id if task else None) or (task.task_id if task else None)
        active_run_id = str(state.get("run_id") or (task.run_id if task else "") or "").strip() or None
        result_obj = AgentResult(
            role=role,
            status=str(dec_dict.get("status") or "completed"),
            decision=dec_dict,
            task_id=task.task_id if task else None,
            parent_task_id=parent_tid,
            correlation_id=corr_id,
            run_id=active_run_id,
            batch_id=batch_id,
            child_task_ids=child_task_ids,
            summary=summary,
            tools_used=tools_used,
            round_index=round_idx,
        )
        msg_kind = "decision_proposed" if dec_dict.get("action") not in {"proceed", ""} else "result_reported"
        msg = make_agent_message(
            sender=role,
            recipient="supervisor" if hub_mode else str(dec_dict.get("target_agent") or "supervisor"),
            kind=msg_kind,
            action=str(dec_dict.get("action") or "proceed"),
            reason=str(dec_dict.get("reason") or ""),
            task_id=task.task_id if task else None,
            parent_task_id=parent_tid,
            correlation_id=corr_id,
            run_id=active_run_id,
            focus=(dec_dict.get("parameters") or {}).get("focus") if isinstance(dec_dict.get("parameters"), dict) else (),
            summary=summary,
            round_index=round_idx,
        )
        existing_msgs = list(update.get("agent_messages") or [])
        existing_msgs.append(msg)
        wrapped = {
            **update,
            "last_result": result_obj.to_dict(),
            "agent_messages": existing_msgs,
        }
        if role == "scout" and isinstance(wrapped.get("reasoning_trace"), list):
            state_run_id = str(state.get("run_id") or "").strip() or None
            stamped_trace: list[Any] = []
            for ev in wrapped["reasoning_trace"]:
                if isinstance(ev, dict):
                    ev_copy = dict(ev)
                    ev_copy.setdefault("round_index", round_idx)
                    if task and task.task_id:
                        ev_copy.setdefault("task_id", task.task_id)
                    if corr_id:
                        ev_copy.setdefault("correlation_id", corr_id)
                    if state_run_id:
                        ev_copy.setdefault("run_id", state_run_id)
                    stamped_trace.append(ev_copy)
                else:
                    stamped_trace.append(ev)
            wrapped["reasoning_trace"] = stamped_trace
        if hub_mode:
            wrapped["pending_tasks"] = []
        return wrapped

    def _run_scout(state: AgentState) -> dict[str, Any]:
        task = _active_task_for(state, "scout") if hub_mode else None
        request = (task.to_handoff_request() if task else None) or _handoff_for(state, "scout", "recipient")
        if not request:
            if state.get("primary_intent") == "MIXED_QA" and (state.get("pdf_path") or state.get("pdf_paths")):
                orig_pdf = state.get("pdf_path")
                orig_pdfs = list(state.get("pdf_paths") or ([orig_pdf] if orig_pdf else []))
                scout_input = dict(state)
                scout_input["pdf_path"] = None
                base_out = scout.run(scout_input)
                ext_docs = []
                for d in base_out.get("retrieved_docs") or []:
                    if isinstance(d, dict):
                        tagged = dict(d)
                        tagged.setdefault("source_type", "external_research")
                        ext_docs.append(tagged)
                merged_pdfs = list(orig_pdfs)
                scouted_pdf = base_out.get("pdf_path")
                if scouted_pdf and scouted_pdf not in merged_pdfs:
                    merged_pdfs.append(scouted_pdf)
                base_out["pdf_path"] = orig_pdf or (merged_pdfs[0] if merged_pdfs else None)
                base_out["pdf_paths"] = merged_pdfs
                if ext_docs:
                    base_out["retrieved_docs"] = ext_docs
            else:
                base_out = scout.run(state)
            return _attach_protocol_envelope("scout", state, base_out, task)
        existing_paths = list(dict.fromkeys(
            state.get("pdf_paths") or ([state["pdf_path"]] if state.get("pdf_path") else [])
        ))
        focus = [item for item in request.get("focus") or [] if isinstance(item, str) and item.strip()]
        discovery_query = focus[0] if focus else state.get("query", "")
        discovery_state = {**state, "query": discovery_query, "pdf_path": None, "pdf_paths": []}
        active_scout = scout if (scout.auto_scout or not _effective_scout_handoff_allowed(state)) else ScoutAgent(auto_scout=True)
        update = active_scout.run(discovery_state)
        receipt = {
            "action": "agent_handoff_received",
            "agent": "scout",
            "sender": request["sender"],
            "recipient": "scout",
            "reason": request["reason"],
            "signature": request.get("signature"),
            "retry_count": request.get("retry_count", int(state.get("retry_count") or 0)),
        }
        if request.get("decision_id"):
            receipt["decision_id"] = request["decision_id"]
        if request.get("task_id"):
            receipt["task_id"] = request["task_id"]
        candidate_paths = list(dict.fromkeys(
            p for p in (update.get("pdf_paths") or ([update["pdf_path"]] if update.get("pdf_path") else []))
            if isinstance(p, str) and p.strip()
        ))
        seen_resolved: set[str] = set()
        seen_hashes: set[str] = set()
        for existing in existing_paths:
            res_path, file_hash = _path_identity(existing)
            seen_resolved.add(res_path)
            if file_hash:
                seen_hashes.add(file_hash)
        truly_new_paths: list[str] = []
        for candidate in candidate_paths:
            res_path, file_hash = _path_identity(candidate)
            if res_path in seen_resolved or (file_hash and file_hash in seen_hashes):
                continue
            seen_resolved.add(res_path)
            if file_hash:
                seen_hashes.add(file_hash)
            truly_new_paths.append(candidate)

        merged_paths = [*existing_paths, *truly_new_paths]
        outcome_event = {
            "action": "handoff_outcome_recorded",
            "agent": "scout",
            "sender": request["sender"],
            "recipient": "scout",
            "signature": request.get("signature"),
            "decision_id": request.get("decision_id"),
            "task_id": request.get("task_id"),
            "outcome_status": "discovered_new_documents" if truly_new_paths else "no_new_documents",
            "new_documents_count": len(truly_new_paths),
        }
        trace = [
            receipt,
            *(update.get("reasoning_trace") or []),
            outcome_event,
        ]
        if truly_new_paths and merged_paths:
            out = {
                **update,
                "pdf_path": merged_paths[0],
                "pdf_paths": merged_paths,
                "no_new_evidence": False,
                "agent_decision": None,
                "reasoning_trace": trace,
            }
            return _attach_protocol_envelope("scout", state, out, task)
        if not existing_paths and update.get("answer_status"):
            out = {
                **update,
                "pdf_path": None,
                "pdf_paths": [],
                "no_new_evidence": True,
                "agent_decision": None,
                "reasoning_trace": [receipt, *(update.get("reasoning_trace") or [])],
            }
            return _attach_protocol_envelope("scout", state, out, task)
        # If discovery found no genuinely new PDF, preserve existing paths and mark no_new_evidence=True
        out = {
            "pdf_path": existing_paths[0] if existing_paths else None,
            "pdf_paths": existing_paths,
            "no_new_evidence": True,
            "agent_decision": None,
            "reasoning_trace": trace,
        }
        return _attach_protocol_envelope("scout", state, out, task)

    def run_specialist(role: str, state: AgentState, *, inline_handoff: bool | None = None) -> dict[str, Any]:
        use_inline_handoff = (not hub_mode) if inline_handoff is None else bool(inline_handoff)
        task = _active_task_for(state, role) if hub_mode else None
        if hub_mode and task is not None:
            committed_map = state.get("committed_task_commits")
            if isinstance(committed_map, dict):
                existing_commit = committed_map.get(task.task_id)
                if isinstance(existing_commit, dict) and existing_commit.get("commit_id"):
                    cached_out = dict(existing_commit.get("output") or {})
                    cached_res = existing_commit.get("agent_result")
                    cached_out["pending_tasks"] = []
                    cached_out["committed_task_commits"] = dict(committed_map)
                    if isinstance(cached_res, dict):
                        cached_out["last_result"] = dict(cached_res)
                    cached_out["reasoning_trace"] = [
                        {
                            "agent": role,
                            "action": "committed_task_skipped_on_resume",
                            "task_id": task.task_id,
                            "commit_id": existing_commit["commit_id"],
                        }
                    ]
                    return cached_out
        request = (task.to_handoff_request() if task else None) or _handoff_for(state, role, "recipient")
        inputs = prepare_handoff_input(state, request) if request else state
        if task is not None and isinstance(task.metadata, dict):
            t_doc = str(task.metadata.get("target_doc_id") or task.metadata.get("target_pdf") or "").strip()
            if t_doc:
                inputs = {**inputs, "pdf_path": t_doc, "pdf_paths": [t_doc]}
            t_query = str(task.metadata.get("target_query") or "").strip()
            if t_query:
                existing_subs = [
                    q.strip()
                    for q in (inputs.get("sub_queries") or [])
                    if isinstance(q, str) and q.strip()
                ]
                inputs = {
                    **inputs,
                    "query": t_query,
                    "sub_queries": list(dict.fromkeys([t_query, *existing_subs])),
                }
        if role == "reader" and (not enable_reader_handoff or state.get("enable_reader_handoff") is False):
            inputs = {**inputs, "enable_reader_handoff": False}
        existing_schema = dict(inputs.get("document_schema") or state.get("document_schema") or {})
        dag_manifest = existing_schema.get("research_dag") if isinstance(existing_schema.get("research_dag"), dict) else None
        current_dag_round = int(
            state.get("dag_round_index")
            if state.get("dag_round_index") is not None
            else (dag_manifest.get("round_index", 0) if isinstance(dag_manifest, dict) else 0)
        )
        is_targeted_proposal_task = bool(
            task is not None
            and isinstance(task.metadata, dict)
            and task.metadata.get("proposal_id")
            and (task.metadata.get("target_query") or task.metadata.get("target_doc_id") or task.metadata.get("target_pdf"))
        )
        gap_queries = (
            pending_dag_investigation_queries(dag_manifest)
            if role == "retrieval" and current_dag_round > 0 and not is_targeted_proposal_task
            else []
        )
        if gap_queries:
            merged_sub_queries = list(dict.fromkeys([
                *gap_queries,
                *(q.strip() for q in (inputs.get("sub_queries") or []) if isinstance(q, str) and q.strip()),
            ]))
            inputs = {**inputs, "sub_queries": merged_sub_queries}

        visual = figure_context(inputs).get("explicit", False)
        previous = comparison_schedule(state.get("reasoning_trace") or []) if comparison_enabled and role == "reader" else None
        comparison = (
            supervisor_planner.plan_document_comparison(inputs)
            if comparison_enabled and (role == "retrieval" or (previous and request)) else None
        )
        dag_trace: dict[str, Any] | None = None
        if visual and role == "summarizer":
            update = draft_visual_answer(inputs, mode=agent_modes["summarizer"])
        elif visual and role == "fact_checker":
            update = check_visual_answer(inputs)
        elif comparison is not None:
            update = run_comparison_step(role, inputs, comparison, previous)
        elif pilot_enabled and role == "retrieval" and _accepts_kwarg(run_agents[role], "parallel_search"):
            update = run_agents[role](inputs, parallel_search=True)
        elif (effective_parallel_enabled or bool(gap_queries)) and role == "retrieval" and not is_targeted_proposal_task:
            sub_queries = list(dict.fromkeys(
                q.strip() for q in (inputs.get("sub_queries") or [])
                if isinstance(q, str) and q.strip()
            ))
            selected_pdfs = list(dict.fromkeys(
                p for p in (inputs.get("pdf_paths") or ([inputs["pdf_path"]] if inputs.get("pdf_path") else []))
                if isinstance(p, str) and p.strip()
            ))
            if len(sub_queries) >= 2:
                def _run_branch(branch_query: str) -> dict[str, Any]:
                    branch_state = {
                        **inputs,
                        "query": branch_query,
                        "sub_queries": [branch_query],
                    }
                    return run_agents["retrieval"](branch_state)

                prev_seen = inputs.get("seen_chunks") or state.get("seen_chunks") or []
                try:
                    dag_update, dag_trace = execute_retrieval_dag(
                        sub_queries,
                        _run_branch,
                        top_k=int(inputs.get("top_k") or 10),
                        round_index=current_dag_round,
                        dag_manifest=dag_manifest,
                        previous_seen_chunks=prev_seen,
                    )
                except Exception as exc:
                    logger.warning(
                        f"[ResearchDAG] Parallel retrieval DAG fell back to single-pass retrieval: {exc}"
                    )
                    dag_update, dag_trace = {}, {
                        "agent": "task_scheduler",
                        "action": "research_dag_fallback",
                        "status": "fallback",
                        "reason": str(exc),
                    }
                if dag_trace.get("status") != "fallback" and dag_update:
                    update = {
                        **dag_update,
                        "reasoning_trace": [dag_trace],
                    }
                else:
                    fallback_update = run_agents[role](inputs)
                    fallback_trace = list(fallback_update.get("reasoning_trace") or [])
                    if dag_trace:
                        fallback_trace.insert(0, dag_trace)
                    update = {**fallback_update, "reasoning_trace": fallback_trace}
            elif effective_parallel_enabled and len(selected_pdfs) >= 2:
                def _run_doc_branch(doc_path: str) -> dict[str, Any]:
                    branch_state = {
                        **inputs,
                        "pdf_path": doc_path,
                        "pdf_paths": [doc_path],
                    }
                    return run_agents["retrieval"](branch_state)

                prev_seen = inputs.get("seen_chunks") or state.get("seen_chunks") or []
                try:
                    fanout_update, fanout_trace = execute_document_fanout_dag(
                        selected_pdfs,
                        _run_doc_branch,
                        top_k=int(inputs.get("top_k") or 10),
                        round_index=current_dag_round,
                        previous_seen_chunks=prev_seen,
                    )
                except Exception as exc:
                    logger.warning(
                        f"[ResearchDAG] Per-document fan-out fell back to single-pass retrieval: {exc}"
                    )
                    fanout_update, fanout_trace = {}, {
                        "agent": "task_scheduler",
                        "action": "document_fanout_fallback",
                        "status": "fallback",
                        "reason": str(exc),
                    }
                if fanout_trace.get("status") != "fallback" and fanout_update:
                    dag_trace = fanout_trace
                    update = {
                        **fanout_update,
                        "reasoning_trace": [fanout_trace],
                    }
                else:
                    fallback_update = run_agents[role](inputs)
                    fallback_trace = list(fallback_update.get("reasoning_trace") or [])
                    if fanout_trace:
                        fallback_trace.insert(0, fanout_trace)
                    update = {**fallback_update, "reasoning_trace": fallback_trace}
            else:
                update = run_agents[role](inputs)
        else:
            update = run_agents[role](inputs)

        if role == "retrieval":
            # Track cumulative seen_chunks & truthful evidence growth across retries for ALL retrieval modes
            prev_seen_list = list(state.get("seen_chunks") or [])
            new_docs = [d for d in (update.get("retrieved_docs") or []) if isinstance(d, dict)]
            prev_ids = {
                (d.get("id") or d.get("chunk_id") or (d.get("doc_id"), d.get("page_no"), str(d.get("text") or "")[:80]))
                for d in prev_seen_list
                if isinstance(d, dict)
            }
            fresh_docs = [
                d for d in new_docs
                if (d.get("id") or d.get("chunk_id") or (d.get("doc_id"), d.get("page_no"), str(d.get("text") or "")[:80])) not in prev_ids
            ]
            if "retrieved_docs" in update and "no_new_evidence" not in update:
                if "seen_chunks" not in update:
                    update = {**update, "seen_chunks": [*prev_seen_list, *fresh_docs]}
                if state.get("retry_count", 0) > 0 and prev_seen_list and not fresh_docs:
                    update = {**update, "no_new_evidence": True}
            is_strategy_switch = bool(
                (request and (request.get("sender") == "retrieval" or request.get("strategy_hint")))
                or (task and (task.metadata or {}).get("strategy_switched"))
            )
            if is_strategy_switch:
                missing_ents = list(
                    (request or {}).get("missing_entities")
                    or ((task.metadata or {}).get("missing_entities") if task else None)
                    or (request or {}).get("focus")
                    or (list(task.focus) if task else [])
                )
                switch_ev = {
                    "agent": "retrieval",
                    "action": "retrieval_strategy_switch_outcome",
                    "reason": str(
                        (request or {}).get("decision_reason")
                        or ((task.metadata or {}).get("decision_reason") if task else "")
                        or (request or {}).get("reason")
                        or (task.reason if task else "")
                        or "low_entity_coverage_switch_strategy"
                    ),
                    "strategy_hint": str(
                        (request or {}).get("strategy_hint")
                        or ((task.metadata or {}).get("strategy_hint") if task else "")
                        or ""
                    ),
                    "missing_entities": missing_ents,
                    "new_evidence_count": len(fresh_docs),
                    "new_evidence_ids": [
                        str(d.get("id") or d.get("chunk_id") or "")
                        for d in fresh_docs
                        if d.get("id") or d.get("chunk_id")
                    ][:8],
                    "total_retrieved_count": len(new_docs),
                    "retry_count": int(state.get("retry_count") or 0),
                }
                update = {
                    **update,
                    "reasoning_trace": [*(update.get("reasoning_trace") or []), switch_ev],
                }

        if role == "retrieval" and dag_manifest is not None:
            schema = dict(update.get("document_schema") or existing_schema)
            sync_event = dag_trace if (isinstance(dag_trace, dict) and dag_trace.get("action") == "research_dag_executed") else None
            if isinstance(dag_trace, dict) and dag_trace.get("action") == "document_fanout_dag_executed":
                schema["document_fanout"] = dag_trace
            schema["research_dag"] = sync_dag_manifest_from_retrieval(
                dag_manifest,
                sync_event,
                retrieved_count=len(update.get("retrieved_docs") or []),
                round_index=current_dag_round,
            )
            update = {**update, "document_schema": schema}

        if role == "reader" and comparison is None:
            update = add_figure_evidence(inputs, update, reader_mode)
            update = add_vision_equation_evidence(inputs, update, reader_mode)
        if role == "reader" and comparison is None and state.get("retry_count") and state.get("source_units"):
            # A corrective read supplements the evidence already gathered for this question.
            units = []
            seen = set()
            for unit in [*(update.get("source_units") or []), *state["source_units"]]:
                key = (unit.get("doc_id"), unit.get("page_no"), unit.get("id") or unit.get("text"))
                if key not in seen:
                    seen.add(key)
                    units.append(unit)
            update = {**update, "source_units": units}
        trace = [
            entry for entry in update.get("reasoning_trace") or []
            if entry.get("action") not in {"agent_handoff", "agent_handoff_received"}
        ]
        if request:
            receipt = {
                "action": "agent_handoff_received",
                "agent": role,
                "sender": request["sender"],
                "recipient": role,
                "reason": request["reason"],
                "signature": request.get("signature"),
                "retry_count": request.get("retry_count", int(state.get("retry_count") or 0)),
            }
            if request.get("decision_id"):
                receipt["decision_id"] = request["decision_id"]
            if request.get("task_id"):
                receipt["task_id"] = request["task_id"]
            trace.insert(0, receipt)
            outcome_status = "completed"
            if role == "retrieval":
                outcome_status = "no_new_evidence" if update.get("no_new_evidence") else "evidence_retrieved"
            elif role == "reader":
                outcome_status = "units_extracted" if update.get("source_units") else "no_units"
            elif role == "summarizer":
                outcome_status = "draft_revised" if (update.get("answer") or "").strip() else "draft_empty"
            elif role == "fact_checker":
                outcome_status = str(update.get("fact_check_label") or "evaluated")
            trace.append({
                "action": "handoff_outcome_recorded",
                "agent": role,
                "sender": request["sender"],
                "recipient": role,
                "signature": request["signature"],
                "decision_id": request.get("decision_id"),
                "task_id": request.get("task_id"),
                "outcome_status": outcome_status,
            })

        if role == "reader":
            schema = {
                **(state.get("document_schema") or {}),
                **(update.get("document_schema") or {}),
            }
            schema["evidence_store"] = EvidenceStore.from_state({**state, **update}).to_dict()
            src_lang = detect_corpus_language(
                update.get("source_units") or state.get("source_units") or state.get("retrieved_docs"),
                default=state.get("source_language") or "en",
            )
            update = {**update, "document_schema": schema, "source_language": src_lang}

        should_reset_draft = role == "summarizer" and (
            bool(state.get("draft_revision_needed"))
            or (request is not None and request.get("sender") in {"summarizer", "fact_checker", "writer"})
            or bool(state.get("verified_claims") or state.get("rejected_claims"))
        )
        if should_reset_draft:
            # Event-driven draft reset: clear stale verification/claims only when revising an earlier draft,
            # never falsely on a pre-draft reader->retrieval handoff.
            update = {
                "answer": "", "claims": [], "evidence_spans": [],
                "critic_action": "approve", "critic_feedback": {},
                "verified_claims": [], "rejected_claims": [], "evidence_gaps": [],
                "short_answer": None, "answer_status": None, "fact_check_label": "not_enough_info",
                "statistical_audit": None, "code_verification": None,
                "draft_revision_needed": False,
                **update,
            }
        elif role == "summarizer":
            update = {**update, "draft_revision_needed": False}

        if role == "summarizer":
            schema = dict(update.get("document_schema") or state.get("document_schema") or {})
            schema["evidence_store"] = EvidenceStore.from_state({**state, **update}).to_dict()
            if isinstance(schema.get("research_dag"), dict):
                has_answer = bool((update.get("answer") or state.get("answer") or "").strip())
                schema["research_dag"] = mark_dag_stage_status(
                    schema.get("research_dag"),
                    "synthesize",
                    TaskStatus.COMPLETED if has_answer else TaskStatus.FAILED,
                    round_index=current_dag_round,
                    metadata_update={"claims_count": len(update.get("claims") or [])},
                )
            update = {**update, "document_schema": schema}

        merged_disabled = list(dict.fromkeys([
            *graph_disabled_handoffs,
            *(str(r).strip().lower() for r in (state.get("disabled_agent_handoffs") or []) if isinstance(r, str) and r.strip()),
        ]))
        reviewed_snapshot = {
            **state,
            **update,
            "agent_decision": update.get("agent_decision"),
            "allow_scout_handoff": _effective_scout_handoff_allowed({**state, **update}),
            "enable_reader_handoff": False if (not enable_reader_handoff or state.get("enable_reader_handoff") is False) else True,
            "disabled_agent_handoffs": merged_disabled,
            "reasoning_trace": [*(state.get("reasoning_trace") or []), *trace],
        }

        if role == "fact_checker" and not visual:
            schema = dict(update.get("document_schema") or state.get("document_schema") or {})
            store = EvidenceStore.from_state(reviewed_snapshot)
            schema["evidence_store"] = store.to_dict()
            if isinstance(schema.get("research_dag"), dict):
                if fact_check_accepted(reviewed_snapshot):
                    verify_outcome = "PASSED"
                else:
                    label = str(reviewed_snapshot.get("fact_check_label") or "").lower()
                    rejected = reviewed_snapshot.get("rejected_claims") or []
                    has_contradiction = label in {"contradict", "contradicted", "refuted"} or any(
                        str(item.get("status", "")).lower() in {"contradict", "contradicted", "refuted"}
                        for item in rejected if isinstance(item, dict)
                    )
                    verify_outcome = "CONTRADICTED" if has_contradiction else "NEEDS_MORE_EVIDENCE"
                schema["research_dag"] = mark_dag_stage_status(
                    schema.get("research_dag"),
                    "verify",
                    TaskStatus.COMPLETED,
                    round_index=current_dag_round,
                    review_outcome=verify_outcome,
                    metadata_update={
                        "fact_check_label": reviewed_snapshot.get("fact_check_label"),
                        "verified_count": len(reviewed_snapshot.get("verified_claims") or []),
                        "rejected_count": len(reviewed_snapshot.get("rejected_claims") or []),
                    },
                )
            schema["verification_result"] = VerificationResult.from_state(reviewed_snapshot).to_dict()
            update["document_schema"] = schema

        # Every specialist computes its own mandatory `AgentDecision` via `decide_for_role`.
        role_decision = (
            decide_for_role(role, reviewed_snapshot, update, task.to_dict() if task else None)
            if not visual
            else None
        )

        if use_inline_handoff:
            should_evaluate_decision = not visual and (
                role in {"summarizer", "fact_checker"}
                or (role in {"reader", "retrieval"} and (update.get("agent_decision") is not None or (role_decision is not None and role_decision.action != "proceed")))
            )
            if should_evaluate_decision:
                reviewed_inline = {
                    **reviewed_snapshot,
                    "agent_decision": (
                        update.get("agent_decision")
                        if update.get("agent_decision") is not None
                        else (role_decision.to_dict() if role_decision is not None and role_decision.action != "proceed" else None)
                    ),
                }
                decision, audit_event = evaluate_agent_handoff(role, reviewed_inline)
                if audit_event is not None:
                    trace.append(audit_event)
                if role == "fact_checker":
                    schema = dict(update.get("document_schema") or state.get("document_schema") or {})
                    gaps = reviewed_inline.get("evidence_gaps") or []
                    if gaps and decision is not None and decision.recipient in {"retrieval", "scout", "reader"}:
                        replanned = replan_research_dag_for_gaps(schema.get("research_dag"), gaps)
                        schema["research_dag"] = replanned
                        update["dag_round_index"] = int(replanned.get("round_index", current_dag_round))
                        if replanned.get("budget_exhausted"):
                            update["budget_exhausted"] = True
                            update["verification_incomplete"] = True
                            update["research_completed"] = False
                            trace.append({
                                "agent": "task_scheduler",
                                "action": "research_dag_budget_exhausted",
                                "round_index": replanned["round_index"],
                                "replan_status": replanned.get("replan_status"),
                                "reasons": replanned.get("budget_exhaustion_reasons") or [],
                            })
                        elif replanned.get("added_gap_tasks", 0) > 0:
                            trace.append({
                                "agent": "task_scheduler",
                                "action": "research_dag_replanned",
                                "round_index": replanned["round_index"],
                                "added_gap_tasks": replanned["added_gap_tasks"],
                                "added_round_tasks": replanned.get("added_round_tasks", 0),
                                "total_tasks": replanned["total_tasks"],
                            })
                    schema["verification_result"] = VerificationResult.from_state({**reviewed_snapshot, "document_schema": schema}).to_dict()
                    update["document_schema"] = schema
                if decision is not None:
                    attempt = state.get("retry_count", 0) + 1
                    budget_cat = str((audit_event or {}).get("budget_category") or "revise")
                    updated_budgets = next_handoff_budgets(
                        state.get("handoff_budgets"),
                        budget_cat,
                        fallback_total=int(state.get("retry_count") or 0),
                    )
                    handoff_event = {
                        **decision.as_trace(),
                        "agent": role,
                        "retry_count": attempt,
                        "budget_category": budget_cat,
                    }
                    if audit_event and audit_event.get("decision_id"):
                        handoff_event["decision_id"] = audit_event["decision_id"]
                    trace.append(handoff_event)
                    update["retry_count"] = attempt
                    update["handoff_budgets"] = updated_budgets
                    if role in {"summarizer", "fact_checker", "writer"}:
                        update["draft_revision_needed"] = True

        update["agent_decision"] = None
        update["reasoning_trace"] = trace
        wrapped = _attach_protocol_envelope(role, state, update, task, explicit_decision=role_decision)
        if hub_mode and task is not None:
            lr = dict(wrapped.get("last_result") or {})
            cid = compute_commit_id(
                run_id=task.run_id or (str(state.get("run_id") or "").strip() or None),
                task_id=task.task_id,
                role=role,
                round_index=task.round_index,
                output_summary=lr.get("summary") if isinstance(lr.get("summary"), dict) else None,
            )
            lr["commit_id"] = cid
            wrapped["last_result"] = lr
            commit_store = dict(state.get("committed_task_commits") or {})
            commit_output = {
                k: v
                for k, v in wrapped.items()
                if k not in {"committed_task_commits", "agent_messages", "pending_tasks", "last_result", "reasoning_trace"}
            }
            commit_store[task.task_id] = {
                "commit_id": cid,
                "task_id": task.task_id,
                "role": role,
                "status": "COMPLETED",
                "round_index": task.round_index,
                "output": commit_output,
                "agent_result": lr,
            }
            wrapped["committed_task_commits"] = commit_store
        return wrapped

    def _mark_write_stage(state: AgentState, result: dict[str, Any]) -> dict[str, Any]:
        schema = dict(result.get("document_schema") or state.get("document_schema") or {})
        if isinstance(schema.get("research_dag"), dict):
            write_round = int(
                result.get("dag_round_index")
                if result.get("dag_round_index") is not None
                else (
                    state.get("dag_round_index")
                    if state.get("dag_round_index") is not None
                    else schema["research_dag"].get("round_index", 0)
                )
            )
            schema["research_dag"] = mark_dag_stage_status(
                schema.get("research_dag"),
                "write",
                TaskStatus.COMPLETED,
                round_index=write_round,
                metadata_update={"confidence": result.get("confidence")},
            )
            result = {**result, "document_schema": schema}
        return result

    def _writer_node(state: AgentState, *, inline_handoff: bool | None = None) -> dict[str, Any]:
        use_inline_handoff = (not hub_mode) if inline_handoff is None else bool(inline_handoff)
        task = _active_task_for(state, "writer") if hub_mode else None
        gated_state, gate_audit = apply_publication_gate(state, is_escalation=False)
        if agent_overrides and "writer" in agent_overrides:
            result = run_agents["writer"](state)
            if "confidence" not in result:
                result["confidence"] = "high" if state.get("verified_claims") else "low"
            return result
        writer = write_visual_answer if figure_context(gated_state).get("explicit") else run_agents["writer"]
        result = write_with_citation_audit(gated_state, writer)
        result["document_schema"] = {
            **(gated_state.get("document_schema") or {}),
            **(result.get("document_schema") or {}),
        }
        result["budget_exhausted"] = bool(gate_audit["budget_exhausted"])
        result["verification_incomplete"] = bool(gate_audit["verification_incomplete"])
        result["research_completed"] = bool(gate_audit["research_completed"])
        result["reasoning_trace"] = [*(result.get("reasoning_trace") or []), gate_audit]
        comparison = comparison_schedule(state.get("reasoning_trace") or []) if comparison_enabled else None
        if comparison:
            references = get_citation_audit(result["reasoning_trace"]).get("references", [])
            cited = {location[0] for ref in references if (location := citation_location(ref))}
            if not cited.issuperset(comparison["required_sources"]):
                inc = incomplete_comparison("missing_audited_source")
                return _attach_protocol_envelope("writer", state, inc, task)
        if state.get("critic_action") == "lower_confidence" or gate_audit["verification_incomplete"]:
            result["confidence"] = "low"
        else:
            result.setdefault("confidence", "high" if gated_state.get("verified_claims") else "low")

        writer_decision = decide_for_role("writer", state, result, task.to_dict() if task else None)
        if use_inline_handoff:
            raw_proposal = (
                result.get("agent_decision")
                if result.get("agent_decision") is not None
                else (writer_decision.to_dict() if writer_decision.action != "proceed" else None)
            )
            if raw_proposal is not None:
                w_trace = list(result.get("reasoning_trace") or [])
                reviewed_w = {
                    **state,
                    **result,
                    "agent_decision": raw_proposal,
                    "allow_scout_handoff": _effective_scout_handoff_allowed({**state, **result}),
                    "disabled_agent_handoffs": list(dict.fromkeys([
                        *graph_disabled_handoffs,
                        *(str(r).strip().lower() for r in (state.get("disabled_agent_handoffs") or []) if isinstance(r, str) and r.strip()),
                    ])),
                    "reasoning_trace": [*(state.get("reasoning_trace") or []), *w_trace],
                }
                w_decision, w_audit = evaluate_agent_handoff("writer", reviewed_w)
                if w_audit is not None:
                    w_trace.append(w_audit)
                if w_decision is not None:
                    attempt = state.get("retry_count", 0) + 1
                    w_cat = str((w_audit or {}).get("budget_category") or "verify")
                    w_budgets = next_handoff_budgets(
                        state.get("handoff_budgets"),
                        w_cat,
                        fallback_total=int(state.get("retry_count") or 0),
                    )
                    w_handoff = {
                        **w_decision.as_trace(),
                        "agent": "writer",
                        "retry_count": attempt,
                        "budget_category": w_cat,
                    }
                    if w_audit and w_audit.get("decision_id"):
                        w_handoff["decision_id"] = w_audit["decision_id"]
                    w_trace.append(w_handoff)
                    result = {
                        **result,
                        "retry_count": attempt,
                        "handoff_budgets": w_budgets,
                        "draft_revision_needed": True,
                        "agent_decision": None,
                        "reasoning_trace": w_trace,
                    }
                else:
                    result = {**result, "agent_decision": None, "reasoning_trace": w_trace}
            else:
                result = {**result, "agent_decision": None}
        else:
            result = {**result, "agent_decision": None}
        finalized = _mark_write_stage(state, attach_answer_figures(state, result))
        return _attach_protocol_envelope("writer", state, finalized, task, explicit_decision=writer_decision)

    def _escalation(state: AgentState) -> dict[str, Any]:
        is_verif_failed = (
            state.get("processing_status") == "VERIFICATION_FAILED"
            or state.get("critic_action") == "verification_failed"
        )
        if is_verif_failed:
            logger.warning(
                "[Escalation] VERIFICATION_FAILED — xuất cảnh báo CHƯA ĐƯỢC XÁC MINH (không gọi Writer như kết quả đã duyệt)."
            )
            err_detail = state.get("error_message") or "Bộ kiểm chứng gặp lỗi kỹ thuật hoặc đầu ra không hợp lệ."
            draft_answer = state.get("answer", "")
            unverified_report = (
                "# CẢNH BÁO: NỘI DUNG CHƯA ĐƯỢC XÁC MINH (VERIFICATION_FAILED)\n\n"
                "> **Cảnh báo kiểm chứng:** Hệ thống không thể hoàn tất bước kiểm chứng bằng chứng cho câu trả lời này. "
                "Nội dung bên dưới **chưa được xác minh** và không nên sử dụng như kết quả đã kiểm chứng.\n>\n"
                f"> **Chi tiết lỗi:** {err_detail}\n\n"
                f"{draft_answer}"
            )
            return {
                "confidence": "low",
                "processing_status": "VERIFICATION_FAILED",
                "error_stage": state.get("error_stage") or "summarizer_critic",
                "error_code": state.get("error_code") or "CRITIC_VERIFICATION_FAILED",
                "fact_check_label": "not_enough_info",
                "final_report": unverified_report,
                "pending_tasks": [],
                "reasoning_trace": [
                    {
                        "node": "EscalationNode",
                        "action": "escalate_verification_failed_unverified",
                        "processing_status": "VERIFICATION_FAILED",
                    }
                ],
            }
        out = _mark_write_stage(
            state,
            attach_answer_figures(state, _write_escalated_report(state, run_agents["writer"])),
        )
        if hub_mode:
            out = {**out, "pending_tasks": []}
        return out

    def _comparison_review(state: AgentState) -> dict[str, Any]:
        task = _active_task_for(state, "comparison_review") if hub_mode else None
        evidence = comparison_schedule(state.get("reasoning_trace") or [])
        out = run_coro_sync(
            review_comparison(
                state,
                evidence["required_sources"],
                lambda r, v: run_specialist(r, v, inline_handoff=True),
                lambda v: _writer_node(v, inline_handoff=True),
            )
        )
        if hub_mode:
            comp_dec = normalize_decision_dict(
                "comparison_review",
                None,
                round_index=int(out.get("retry_count") or state.get("retry_count") or 0),
                task_id=task.task_id if task else None,
            )
            comp_summary = compact_result_summary("comparison_review", state, out)
            comp_run_id = str(state.get("run_id") or (task.run_id if task else "") or "").strip() or None
            out = {
                **out,
                "pending_tasks": [],
                "last_result": AgentResult(
                    role="comparison_review",
                    status="completed",
                    decision=comp_dec,
                    task_id=task.task_id if task else None,
                    parent_task_id=task.parent_task_id if task else None,
                    correlation_id=task.correlation_id if task else None,
                    run_id=comp_run_id,
                    summary=comp_summary,
                    round_index=int(out.get("retry_count") or state.get("retry_count") or 0),
                ).to_dict(),
            }
        return out

    def _after_comparison_review(state: AgentState) -> str:
        return dispatch_next_node("comparison_review_node", state, comparison_plan=True)

    def _after_retrieval(state: AgentState) -> str:
        return dispatch_next_node("retrieval_node", state, comparison_plan=comparison_enabled)

    def _after_reader(state: AgentState) -> str:
        return dispatch_next_node("reader_node", state, comparison_plan=comparison_enabled)

    def _parallel_dispatch_node(state: AgentState) -> dict[str, Any]:
        """Execute a Supervisor-dispatched batch of `AgentTask`s across ANY authorized specialist role(s)
        via `AgentTaskAdapter` + `AgentTaskExecutor` + `TaskScheduler`, enforcing per-task `priority`,
        `depends_on_success` / `depends_on_terminal`, `deadline_seconds` / `deadline_at`, two-tier
        concurrency bounds, and idempotent commit reconciliation on resume."""
        pending_raw = [dict(t) for t in (state.get("pending_tasks") or []) if isinstance(t, dict)]
        if not pending_raw:
            return {"pending_tasks": []}
        raw_tasks = [AgentTask.from_dict(item) for item in pending_raw]
        ordered_preview = [
            task for _, task in sorted(
                enumerate(raw_tasks),
                key=lambda pair: (-int(pair[1].priority or 0), pair[0]),
            )
        ]
        batch_kind = str((ordered_preview[0].metadata or {}).get("batch_kind") or "sub_query")
        top_k = max(4, int(state.get("top_k") or 10))
        round_idx = int(state.get("retry_count") or 0)

        requested_conc = next(
            (
                (t.metadata or {}).get("max_concurrency")
                for t in ordered_preview
                if (t.metadata or {}).get("max_concurrency") is not None
            ),
            None,
        )
        if requested_conc is not None:
            try:
                max_conc = max(1, min(int(requested_conc), len(ordered_preview), MAX_PER_RUN_CONCURRENT_TASKS))
            except (TypeError, ValueError):
                max_conc = min(2, len(ordered_preview), MAX_PER_RUN_CONCURRENT_TASKS)
        else:
            max_conc = min(2, len(ordered_preview), MAX_PER_RUN_CONCURRENT_TASKS)

        all_explicit_deadlines = all(
            t.deadline_seconds is not None and float(t.deadline_seconds) > 0 for t in ordered_preview
        )
        timeout_values = [
            float(t.deadline_seconds) if (t.deadline_seconds is not None and float(t.deadline_seconds) > 0) else 75.0
            for t in ordered_preview
        ]
        if all_explicit_deadlines:
            run_timeout_s = max(1.0, min(150.0, sum(timeout_values) + 5.0))
        else:
            run_timeout_s = max(150.0, max(timeout_values) + 5.0)

        def _exec_retrieval_runner(branch_state: dict[str, Any]) -> dict[str, Any]:
            with use_run_config(run_config):
                if pilot_enabled and _accepts_kwarg(run_agents["retrieval"], "parallel_search"):
                    return run_agents["retrieval"](branch_state, parallel_search=True)
                return run_agents["retrieval"](branch_state)

        def _exec_reader_runner(branch_state: dict[str, Any]) -> dict[str, Any]:
            with use_run_config(run_config):
                scoped_in = branch_state
                if not enable_reader_handoff or branch_state.get("enable_reader_handoff") is False:
                    scoped_in = {**branch_state, "enable_reader_handoff": False}
                out = run_agents["reader"](scoped_in)
                if not comparison_enabled:
                    out = add_figure_evidence(scoped_in, out, reader_mode)
                    out = add_vision_equation_evidence(scoped_in, out, reader_mode)
                schema = {
                    **(scoped_in.get("document_schema") or {}),
                    **(out.get("document_schema") or {}),
                }
                schema["evidence_store"] = EvidenceStore.from_state({**scoped_in, **out}).to_dict()
                src_lang = detect_corpus_language(
                    out.get("source_units") or scoped_in.get("source_units") or scoped_in.get("retrieved_docs"),
                    default=scoped_in.get("source_language") or "en",
                )
                return {**out, "document_schema": schema, "source_language": src_lang}

        def _exec_summarizer_runner(branch_state: dict[str, Any]) -> dict[str, Any]:
            with use_run_config(run_config):
                out = run_agents["summarizer"](branch_state)
                out = {**out, "draft_revision_needed": False}
                schema = dict(out.get("document_schema") or branch_state.get("document_schema") or {})
                schema["evidence_store"] = EvidenceStore.from_state({**branch_state, **out}).to_dict()
                return {**out, "document_schema": schema}

        def _exec_fact_checker_runner(branch_state: dict[str, Any]) -> dict[str, Any]:
            with use_run_config(run_config):
                out = run_agents["fact_checker"](branch_state)
                snap = {**branch_state, **out}
                schema = dict(out.get("document_schema") or branch_state.get("document_schema") or {})
                schema["evidence_store"] = EvidenceStore.from_state(snap).to_dict()
                schema["verification_result"] = VerificationResult.from_state(snap).to_dict()
                return {**out, "document_schema": schema}

        def _exec_writer_runner(branch_state: dict[str, Any]) -> dict[str, Any]:
            with use_run_config(run_config):
                gated_state, gate_audit = apply_publication_gate(branch_state, is_escalation=False)
                writer_fn = write_visual_answer if figure_context(gated_state).get("explicit") else run_agents["writer"]
                out = write_with_citation_audit(gated_state, writer_fn)
                out["document_schema"] = {
                    **(gated_state.get("document_schema") or {}),
                    **(out.get("document_schema") or {}),
                }
                out["budget_exhausted"] = bool(gate_audit["budget_exhausted"])
                out["verification_incomplete"] = bool(gate_audit["verification_incomplete"])
                out["research_completed"] = bool(gate_audit["research_completed"])
                out["reasoning_trace"] = [*(out.get("reasoning_trace") or []), gate_audit]
                if branch_state.get("critic_action") == "lower_confidence" or gate_audit["verification_incomplete"]:
                    out["confidence"] = "low"
                else:
                    out.setdefault("confidence", "high" if gated_state.get("verified_claims") else "low")
                return _mark_write_stage(branch_state, attach_answer_figures(branch_state, out))

        def _exec_scout_runner(branch_state: dict[str, Any]) -> dict[str, Any]:
            with use_run_config(run_config):
                return scout.run(branch_state)

        executor_runners: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
            "scout": _exec_scout_runner,
            "retrieval": _exec_retrieval_runner,
            "reader": _exec_reader_runner,
            "summarizer": _exec_summarizer_runner,
            "fact_checker": _exec_fact_checker_runner,
            "writer": _exec_writer_runner,
        }

        executor = AgentTaskExecutor(
            executor_runners,
            max_concurrency=max_conc,
            run_timeout_seconds=run_timeout_s,
            concurrency_limiter=get_default_concurrency_limiter(),
        )
        exec_batch = executor.execute_tasks(
            raw_tasks,
            state,
            committed_commits=state.get("committed_task_commits"),
            external_task_statuses=_collect_run_task_statuses(state),
        )

        ordered_tasks = exec_batch.ordered_tasks or ordered_preview
        outcomes = exec_batch.outcomes
        skipped_committed_set = set(exec_batch.skipped_committed_ids)
        child_task_ids = [t.task_id for t in ordered_tasks]
        child_task_id_set = set(child_task_ids)

        existing_batch_id = next(
            (
                str((t.metadata or {}).get("batch_id") or "").strip()
                for t in ordered_tasks
                if (t.metadata or {}).get("batch_id")
            ),
            "",
        )
        if existing_batch_id and existing_batch_id not in child_task_id_set:
            batch_id = existing_batch_id
        else:
            batch_sig = hashlib.sha256(
                f"{batch_kind}|{round_idx}|{'|'.join(child_task_ids)}".encode("utf-8")
            ).hexdigest()[:8]
            batch_id = f"batch_{batch_kind}_r{round_idx}_{batch_sig}"

        batch_parent_id = next((t.parent_task_id for t in ordered_tasks if t.parent_task_id), None)
        batch_corr = next((t.correlation_id for t in ordered_tasks if t.correlation_id), None) or batch_id
        batch_run_id = next((t.run_id for t in ordered_tasks if t.run_id), None) or (
            str(state.get("run_id") or "").strip() or None
        )

        # Unified RRF merge + multi-branch provenance + pre-truncation seen_chunks & multi-role telemetry
        completed_ids: list[str] = []
        failed_ids: list[str] = []
        skipped_ids: list[str] = []
        cancelled_ids: list[str] = []
        branch_outputs: list[tuple[str, dict[str, Any]]] = []
        doc_path_by_branch: dict[str, str | None] = {}
        query_by_task: dict[str, str] = {}
        path_by_task: dict[str, str] = {}
        branch_messages: list[dict[str, Any]] = []
        branch_schedule_traces: list[dict[str, Any]] = []
        branch_tools_used: list[str] = ["agent_task_executor", "task_scheduler_parallel_batch"]
        branch_summaries: list[dict[str, Any]] = []
        has_retrieval_tasks = any(t.role == "retrieval" for t in ordered_tasks)

        for t in ordered_tasks:
            meta = t.metadata or {}
            t_pdf = str(meta.get("target_doc_id") or meta.get("target_pdf") or "").strip() or None
            t_query = str(meta.get("target_query") or "").strip()
            doc_path_by_branch[t.task_id] = t_pdf
            if t_query:
                query_by_task[t.task_id] = t_query
            if t_pdf:
                path_by_task[t.task_id] = t_pdf

            outcome = outcomes.get(t.task_id)
            commit_rec = exec_batch.committed_commits.get(t.task_id) or {}
            commit_id = commit_rec.get("commit_id")
            resolved_out = (
                outcome.output
                if (outcome is not None and isinstance(outcome.output, dict))
                else (commit_rec.get("output") if isinstance(commit_rec.get("output"), dict) else None)
            )
            if outcome and outcome.status == TaskStatus.COMPLETED and isinstance(resolved_out, dict):
                completed_ids.append(t.task_id)
                if t.role == "retrieval":
                    branch_outputs.append((t.task_id, resolved_out))
                for ev in resolved_out.get("reasoning_trace") or []:
                    if isinstance(ev, dict) and ev.get("action") == "retrieval_task_schedule":
                        branch_schedule_traces.append(ev)
                for tool_name in resolved_out.get("tools_used") or []:
                    if isinstance(tool_name, str) and tool_name.strip() and tool_name not in branch_tools_used:
                        branch_tools_used.append(tool_name)
                branch_docs = [d for d in (resolved_out.get("retrieved_docs") or []) if isinstance(d, dict)]
                branch_units = [u for u in (resolved_out.get("source_units") or []) if isinstance(u, dict)]
                branch_summaries.append({
                    "id": t.task_id,
                    "task_id": t.task_id,
                    "role": t.role,
                    "status": "COMPLETED",
                    "attempts": int(getattr(outcome, "attempts", 0) or (0 if t.task_id in skipped_committed_set else 1)),
                    "hits": len(branch_docs) if t.role == "retrieval" else len(branch_units),
                    "retrieved_count": len(branch_docs),
                    "source_units_count": len(branch_units),
                    "commit_id": commit_id,
                    "skipped_committed": t.task_id in skipped_committed_set,
                    "error": None,
                    "priority": t.priority,
                    "deadline_seconds": t.deadline_seconds,
                    "dependencies": list(t.dependencies),
                    "target_pdf": t_pdf,
                    "target_query": t_query or None,
                })
                branch_messages.append(make_agent_message(
                    sender=t.role,
                    recipient="supervisor",
                    kind="parallel_task_completed",
                    action="parallel_branch_done",
                    reason=t.reason,
                    task_id=t.task_id,
                    parent_task_id=t.parent_task_id or batch_id,
                    correlation_id=t.correlation_id or batch_corr,
                    run_id=t.run_id or (str(state.get("run_id") or "").strip() or None),
                    focus=t.focus,
                    summary={
                        "role": t.role,
                        "commit_id": commit_id,
                        "skipped_committed": t.task_id in skipped_committed_set,
                        "retrieved_count": len(branch_docs),
                        "source_units_count": len(branch_units),
                        "batch_kind": batch_kind,
                        "batch_id": batch_id,
                    },
                    round_index=round_idx,
                ))
            elif outcome and outcome.status == TaskStatus.SKIPPED:
                skipped_ids.append(t.task_id)
                blocked_by = list(getattr(outcome, "blocked_by", ()) or ())
                branch_summaries.append({
                    "id": t.task_id,
                    "task_id": t.task_id,
                    "role": t.role,
                    "status": str(TaskStatus.SKIPPED),
                    "attempts": int(getattr(outcome, "attempts", 0) or 0),
                    "hits": 0,
                    "retrieved_count": 0,
                    "error": "DependencyBlocked",
                    "blocked_by": blocked_by,
                    "priority": t.priority,
                    "deadline_seconds": t.deadline_seconds,
                    "dependencies": list(t.dependencies),
                    "target_pdf": t_pdf,
                    "target_query": t_query or None,
                })
                branch_messages.append(make_agent_message(
                    sender=t.role,
                    recipient="supervisor",
                    kind="parallel_task_skipped",
                    action="parallel_branch_skipped",
                    reason=f"blocked_by:{','.join(blocked_by)}" if blocked_by else "dependency_blocked",
                    task_id=t.task_id,
                    parent_task_id=t.parent_task_id or batch_id,
                    correlation_id=t.correlation_id or batch_corr,
                    run_id=t.run_id or (str(state.get("run_id") or "").strip() or None),
                    focus=t.focus,
                    summary={
                        "role": t.role,
                        "batch_kind": batch_kind,
                        "batch_id": batch_id,
                        "blocked_by": blocked_by,
                    },
                    round_index=round_idx,
                ))
            else:
                is_cancelled_out = bool(outcome is not None and outcome.status == TaskStatus.CANCELLED)
                if is_cancelled_out:
                    cancelled_ids.append(t.task_id)
                else:
                    failed_ids.append(t.task_id)
                err_name = (
                    type(outcome.error).__name__
                    if (outcome and outcome.error)
                    else ("TaskCancelled" if is_cancelled_out else "TaskFailed")
                )
                st_str = str(outcome.status) if outcome is not None else str(TaskStatus.FAILED)
                branch_summaries.append({
                    "id": t.task_id,
                    "task_id": t.task_id,
                    "role": t.role,
                    "status": st_str,
                    "attempts": int(getattr(outcome, "attempts", 0) or 0) if outcome is not None else 0,
                    "hits": 0,
                    "retrieved_count": 0,
                    "error": err_name,
                    "priority": t.priority,
                    "deadline_seconds": t.deadline_seconds,
                    "dependencies": list(t.dependencies),
                    "target_pdf": t_pdf,
                    "target_query": t_query or None,
                })
                branch_messages.append(make_agent_message(
                    sender=t.role,
                    recipient="supervisor",
                    kind="parallel_task_failed",
                    action="parallel_branch_cancelled" if is_cancelled_out else "parallel_branch_failed",
                    reason=str(getattr(outcome, "error", "cancelled" if is_cancelled_out else "failed"))[:180],
                    task_id=t.task_id,
                    parent_task_id=t.parent_task_id or batch_id,
                    correlation_id=t.correlation_id or batch_corr,
                    run_id=t.run_id or (str(state.get("run_id") or "").strip() or None),
                    focus=t.focus,
                    summary={"role": t.role, "batch_kind": batch_kind, "batch_id": batch_id, "error": err_name},
                    round_index=round_idx,
                ))

        prev_seen_list = list(state.get("seen_chunks") or [])
        if has_retrieval_tasks:
            effective_limit = max(top_k, len(ordered_tasks) * 2)
            merged_docs, merged_seen, no_new_ev = merge_parallel_branch_results(
                branch_outputs,
                top_k=effective_limit,
                guarantee_top_per_branch=True,
                previous_seen_chunks=prev_seen_list,
                round_index=round_idx,
                doc_path_by_branch=doc_path_by_branch,
            )
        else:
            merged_docs = list(exec_batch.merged_state_update.get("retrieved_docs") or state.get("retrieved_docs") or [])
            merged_seen = list(exec_batch.merged_state_update.get("seen_chunks") or prev_seen_list)
            no_new_ev = False

        envelope_role = exec_batch.terminal_role or ordered_tasks[-1].role or "retrieval"
        canonical_tasks = build_dag_task_summaries(
            outcomes,
            query_by_task=query_by_task or None,
            path_by_task=path_by_task or None,
        )

        batch_trace = {
            "agent": "task_scheduler",
            "action": "supervisor_parallel_batch_completed",
            "executor": "AgentTaskExecutor",
            "batch_id": batch_id,
            "batch_kind": batch_kind,
            "executed_roles": list(exec_batch.executed_roles),
            "terminal_role": envelope_role,
            "skipped_committed_ids": list(exec_batch.skipped_committed_ids),
            "total_tasks": len(ordered_tasks),
            "completed_tasks": len(completed_ids),
            "failed_tasks": len(failed_ids),
            "skipped_tasks": len(skipped_ids),
            "cancelled_tasks": len(cancelled_ids),
            "task_ids": child_task_ids,
            "child_task_ids": child_task_ids,
            "merged_docs_count": len(merged_docs),
            "round_index": round_idx,
        }
        canonical_dag_trace: dict[str, Any] = (
            {
                "agent": "task_scheduler",
                "action": "document_fanout_dag_executed",
                "batch_id": batch_id,
                "child_task_ids": child_task_ids,
                "status": "completed" if completed_ids else "failed",
                "round_index": round_idx,
                "document_count": len(ordered_tasks),
                "completed_documents": len(completed_ids),
                "failed_documents": len(failed_ids),
                "skipped_documents": len(skipped_ids),
                "merged_chunks": len(merged_docs),
                "tasks": canonical_tasks,
                "task_outcomes": {b["task_id"]: b["status"] for b in branch_summaries},
                "branches": branch_summaries,
            }
            if batch_kind == "document"
            else {
                "agent": "task_scheduler",
                "action": "research_dag_executed",
                "batch_id": batch_id,
                "child_task_ids": child_task_ids,
                "status": "completed" if completed_ids else "failed",
                "round_index": round_idx,
                "branch_count": len(ordered_tasks),
                "completed_branches": len(completed_ids),
                "failed_branches": len(failed_ids),
                "skipped_branches": len(skipped_ids),
                "merged_chunks": len(merged_docs),
                "tasks": canonical_tasks,
                "task_outcomes": {b["task_id"]: b["status"] for b in branch_summaries},
                "branches": branch_summaries,
            }
        )
        batch_no_new = bool(no_new_ev and prev_seen_list)
        batch_trace_entries: list[dict[str, Any]] = [*branch_schedule_traces, canonical_dag_trace, batch_trace]
        lead_task = ordered_tasks[0]
        lead_meta = lead_task.metadata or {}
        if lead_task.sender != "supervisor" and lead_meta.get("signature"):
            receipt_role = lead_task.role or envelope_role
            handoff_receipt = {
                "action": "agent_handoff_received",
                "agent": receipt_role,
                "sender": lead_task.sender,
                "recipient": receipt_role,
                "reason": lead_task.reason,
                "signature": lead_meta.get("signature"),
                "retry_count": lead_task.round_index,
                "task_id": batch_id,
            }
            if lead_meta.get("decision_id"):
                handoff_receipt["decision_id"] = lead_meta["decision_id"]
            if envelope_role == "retrieval":
                h_outcome_status = "no_new_evidence" if batch_no_new else "evidence_retrieved"
            elif envelope_role == "reader":
                h_outcome_status = (
                    "units_extracted"
                    if (exec_batch.merged_state_update.get("source_units") or [])
                    else "no_units"
                )
            else:
                h_outcome_status = "completed"
            handoff_outcome = {
                "action": "handoff_outcome_recorded",
                "agent": receipt_role,
                "sender": lead_task.sender,
                "recipient": receipt_role,
                "signature": lead_meta.get("signature"),
                "decision_id": lead_meta.get("decision_id"),
                "task_id": batch_id,
                "outcome_status": h_outcome_status,
            }
            batch_trace_entries = [handoff_receipt, *batch_trace_entries, handoff_outcome]

        batch_update: dict[str, Any] = {
            **exec_batch.merged_state_update,
            "committed_task_commits": dict(exec_batch.committed_commits),
            "tools_used": branch_tools_used,
            "agent_messages": branch_messages,
            "reasoning_trace": batch_trace_entries,
        }
        if has_retrieval_tasks:
            batch_update["retrieved_docs"] = merged_docs
            batch_update["seen_chunks"] = merged_seen
            batch_update["no_new_evidence"] = batch_no_new

        existing_schema = {
            **(state.get("document_schema") or {}),
            **(batch_update.get("document_schema") or {}),
        }
        if batch_kind == "document":
            existing_schema["document_fanout"] = canonical_dag_trace
        if has_retrieval_tasks and isinstance(existing_schema.get("research_dag"), dict):
            existing_schema["research_dag"] = sync_dag_manifest_from_retrieval(
                existing_schema["research_dag"],
                canonical_dag_trace if batch_kind != "document" else None,
                retrieved_count=len(merged_docs),
                round_index=int(state.get("dag_round_index") or 0),
            )
        existing_schema["evidence_store"] = EvidenceStore.from_state({**state, **batch_update}).to_dict()
        batch_update["document_schema"] = existing_schema

        if isinstance(exec_batch.terminal_output.get("agent_decision"), dict):
            batch_update["agent_decision"] = exec_batch.terminal_output["agent_decision"]

        batch_task = AgentTask(
            role=envelope_role,
            objective=f"Aggregate parallel {batch_kind} batch ({len(ordered_tasks)} tasks)",
            sender="supervisor",
            reason=f"parallel_{batch_kind}_batch",
            round_index=round_idx,
            task_id=batch_id,
            parent_task_id=batch_parent_id,
            correlation_id=batch_corr,
            run_id=batch_run_id,
            dependencies=tuple(child_task_ids),
            status="completed" if completed_ids else "failed",
            metadata={
                "parallel_batch": True,
                "is_aggregate_batch": True,
                "executor": "AgentTaskExecutor",
                "batch_id": batch_id,
                "batch_kind": batch_kind,
                "child_task_ids": child_task_ids,
            },
        )
        wrapped = _attach_protocol_envelope(
            envelope_role,
            state,
            batch_update,
            batch_task,
            batch_id=batch_id,
            child_task_ids=tuple(child_task_ids),
            summary_extra={
                "parallel_batch": True,
                "executor": "AgentTaskExecutor",
                "executed_roles": list(exec_batch.executed_roles),
                "terminal_role": envelope_role,
                "skipped_committed_count": len(exec_batch.skipped_committed_ids),
                "batch_id": batch_id,
                "batch_kind": batch_kind,
                "child_task_count": len(child_task_ids),
                "completed_tasks": len(completed_ids),
                "failed_tasks": len(failed_ids),
                "skipped_tasks": len(skipped_ids),
                "cancelled_tasks": len(cancelled_ids),
            },
        )
        wrapped["agent_decision"] = None
        return wrapped

    def _make_graph_node(
        fn: Callable[[AgentState], dict[str, Any]],
        *,
        inference_mode: str | None = None,
    ) -> RunnableLambda:
        """Bind `RunConfig` (and optional `agent_inference_mode`) for BOTH sync `.invoke()` and non-blocking async `.astream()`/`.ainvoke()`."""
        def _sync(state: AgentState) -> dict[str, Any]:
            with use_run_config(run_config):
                if inference_mode:
                    with agent_inference_mode(inference_mode):
                        return fn(state)
                return fn(state)

        async def _async(state: AgentState) -> dict[str, Any]:
            return await asyncio.to_thread(_sync, state)

        return RunnableLambda(_sync, afunc=_async)

    workflow = StateGraph(AgentState)

    # Bind the snapshot at the node boundary, supporting both sync `.invoke()` and non-blocking async `.astream()`.
    def _router_wrapper(state: AgentState) -> dict[str, Any]:
        out = orchestrator_router_node(
            state,
            planner_llm_fn=planner_llm_fn,
            execution_mode=mode,
        )
        out["supervisor_mode"] = "hub" if hub_mode else "pipeline"
        if graph_disabled_handoffs:
            out["disabled_agent_handoffs"] = list(dict.fromkeys([
                *graph_disabled_handoffs,
                *(str(r).strip().lower() for r in (state.get("disabled_agent_handoffs") or []) if isinstance(r, str) and r.strip()),
            ]))
        if hub_mode:
            out["last_result"] = {}
            out["pending_tasks"] = []
        return out

    workflow.add_node("orchestrator_router", _make_graph_node(_router_wrapper))
    workflow.add_node("scout_node", _make_graph_node(_run_scout, inference_mode=scout_mode))
    for role in ("retrieval", "reader", "summarizer", "fact_checker"):
        workflow.add_node(f"{role}_node", _make_graph_node(partial(run_specialist, role)))
    workflow.add_node("escalation_node", _make_graph_node(_escalation))
    workflow.add_node("writer_node", _make_graph_node(_writer_node))
    def _direct_assistant_node(state: AgentState) -> dict[str, Any]:
        if agent_overrides and "direct_assistant" in agent_overrides:
            ov = agent_overrides["direct_assistant"]
            return ov.run(state) if hasattr(ov, "run") else ov(state)
        return direct_assistant_node(state)

    def _task_execution_node(state: AgentState) -> dict[str, Any]:
        return _run_task_execution(state, active_registry)

    workflow.add_node("direct_assistant_node", _make_graph_node(_direct_assistant_node))
    workflow.add_node("task_execution_node", _make_graph_node(_task_execution_node))
    workflow.add_node("template_response_node", _make_graph_node(template_response_node))
    workflow.add_node("retry_loop_node", _make_graph_node(retry_loop_node))

    if comparison_enabled:
        workflow.add_node("comparison_review_node", _make_graph_node(_comparison_review))

    valid_entry_nodes = [
        "orchestrator_router",
        "direct_assistant_node",
        "task_execution_node",
        "template_response_node",
        "scout_node",
        "retrieval_node",
        "reader_node",
        "summarizer_node",
        "fact_checker_node",
        "retry_loop_node",
        "writer_node",
        "escalation_node",
    ]
    if comparison_enabled:
        valid_entry_nodes.append("comparison_review_node")
    if hub_mode:
        def _hub_wrapper(state: AgentState) -> dict[str, Any]:
            scoped = state
            if graph_disabled_handoffs:
                merged_dis = list(dict.fromkeys([
                    *graph_disabled_handoffs,
                    *(str(r).strip().lower() for r in (state.get("disabled_agent_handoffs") or []) if isinstance(r, str) and r.strip()),
                ]))
                scoped = {**state, "disabled_agent_handoffs": merged_dis}
            return supervisor_hub_step(
                scoped,
                comparison_plan=comparison_enabled,
                allow_scout_handoff=_effective_scout_handoff_allowed(scoped),
                parallel_retrieval=parallel_retrieval,
                parallel_policy=resolved_par_policy,
                arbiter_llm_fn=arbiter_llm_fn,
                execution_mode=mode,
            )

        workflow.add_node("supervisor_node", _make_graph_node(_hub_wrapper))
        workflow.add_node("parallel_dispatch_node", _make_graph_node(_parallel_dispatch_node))
        valid_entry_nodes.extend(["supervisor_node", "parallel_dispatch_node"])

    if start_at_node and start_at_node in valid_entry_nodes and start_at_node != "orchestrator_router":
        workflow.add_conditional_edges(
            START,
            lambda _state, _target=start_at_node: _target,
            valid_entry_nodes,
        )
    else:
        workflow.add_edge(START, "orchestrator_router")

    workflow.add_edge("direct_assistant_node", END)
    workflow.add_edge("task_execution_node", END)
    workflow.add_edge("template_response_node", END)
    workflow.add_edge("retry_loop_node", "retrieval_node")
    workflow.add_edge("escalation_node", END)

    def _route_tier1_orchestrator(state: AgentState) -> str:
        t1 = route_after_orchestrator(state)
        if t1 in ("direct_assistant_node", "task_execution_node", "template_response_node"):
            return t1
        if hub_mode and (_is_hub_dag_active(state) or comparison_enabled or bool(start_at_node)):
            return "supervisor_node"
        return t1

    orch_targets = {
        "direct_assistant_node": "direct_assistant_node",
        "task_execution_node": "task_execution_node",
        "template_response_node": "template_response_node",
        "scout_node": "scout_node",
        "retrieval_node": "retrieval_node",
    }
    if hub_mode:
        orch_targets["supervisor_node"] = "supervisor_node"
    workflow.add_conditional_edges("orchestrator_router", _route_tier1_orchestrator, orch_targets)

    if hub_mode:
        hub_targets = [
            "scout_node",
            "retrieval_node",
            "parallel_dispatch_node",
            "reader_node",
            "summarizer_node",
            "fact_checker_node",
            "writer_node",
            "escalation_node",
            END,
        ]
        if comparison_enabled:
            hub_targets.append("comparison_review_node")
        workflow.add_conditional_edges("supervisor_node", route_from_supervisor_hub, hub_targets)
        workflow.add_edge("parallel_dispatch_node", "supervisor_node")
        if comparison_enabled:
            workflow.add_edge("comparison_review_node", "supervisor_node")

        def _after_scout_unified(state: AgentState) -> str:
            if _is_hub_dag_active(state) or comparison_enabled or bool(start_at_node):
                return "supervisor_node"
            return fastpath_route_after_scout(state)

        def _after_retrieval_unified(state: AgentState) -> str:
            if _is_hub_dag_active(state) or comparison_enabled or bool(start_at_node):
                return "supervisor_node"
            return "reader_node"

        def _after_reader_unified(state: AgentState) -> str:
            if _is_hub_dag_active(state) or comparison_enabled or bool(start_at_node):
                return "supervisor_node"
            return "summarizer_node"

        def _after_summarizer_unified(state: AgentState) -> str:
            if _is_hub_dag_active(state) or comparison_enabled or bool(start_at_node):
                return "supervisor_node"
            return fastpath_route_after_summarizer(state)

        def _after_fact_check_unified(state: AgentState) -> str:
            if _is_hub_dag_active(state) or comparison_enabled or bool(start_at_node):
                return "supervisor_node"
            return fastpath_route_after_fact_check(state)

        def _after_writer_unified(state: AgentState) -> str:
            if _is_hub_dag_active(state) or comparison_enabled or bool(start_at_node):
                return "supervisor_node"
            return END

        workflow.add_conditional_edges("scout_node", _after_scout_unified, ["supervisor_node", "retrieval_node", "template_response_node"])
        workflow.add_conditional_edges("retrieval_node", _after_retrieval_unified, ["supervisor_node", "reader_node"])
        workflow.add_conditional_edges("reader_node", _after_reader_unified, ["supervisor_node", "summarizer_node"])
        workflow.add_conditional_edges("summarizer_node", _after_summarizer_unified, ["supervisor_node", "fact_checker_node", "retry_loop_node", "escalation_node"])
        workflow.add_conditional_edges("fact_checker_node", _after_fact_check_unified, ["supervisor_node", "writer_node", "retry_loop_node", "escalation_node"])
        workflow.add_conditional_edges("writer_node", _after_writer_unified, ["supervisor_node", END])
        return workflow.compile()

    # Pure Fast-Path / Pipeline Mode (including unit tests with agent_overrides)
    workflow.add_conditional_edges(
        "scout_node",
        fastpath_route_after_scout,
        {"retrieval_node": "retrieval_node", "template_response_node": "template_response_node"},
    )
    workflow.add_edge("retrieval_node", "reader_node")
    workflow.add_edge("reader_node", "summarizer_node")
    workflow.add_conditional_edges(
        "summarizer_node",
        fastpath_route_after_summarizer,
        {"fact_checker_node": "fact_checker_node", "retry_loop_node": "retry_loop_node", "escalation_node": "escalation_node"},
    )
    workflow.add_conditional_edges(
        "fact_checker_node",
        fastpath_route_after_fact_check,
        {"writer_node": "writer_node", "retry_loop_node": "retry_loop_node", "escalation_node": "escalation_node"},
    )
    workflow.add_edge("writer_node", END)
    return workflow.compile()


build_graph = build_research_rag_graph
