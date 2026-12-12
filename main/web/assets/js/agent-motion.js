/**
 * ResearchDesk — Agent Motion Studio & Live PDF Agent Overlay (Wave 25)
 *
 * 100% real-data driven orchestration visualizer:
 *  - compileRunToStoryboard(runData, sessionMeta): compiles real backend `reasoning_trace`,
 *    `evidence_spans`, `verified_claims`, `rejected_claims`, `figures`, and `citation_audit`
 *    into structured playback steps (ZERO hardcoded mock data).
 *  - AgentMotionStudio: S-curve Hub-and-Spoke stage with 7 dynamic GPU-accelerated Bézier
 *    multiplayer cursors (+ parallel retrieval sub-cursors), ResizeObserver SVG connectors &
 *    handoff arcs, Right Inspector Drawer, Playback controls, and Live polling sync.
 *  - PdfAgentOverlay: Gliding live Agent cursor directly over the continuous multi-page
 *    PDF.js viewer (`#pdfPagesStack`) with manual-scroll-respecting `smoothScrollTo` and
 *    exact Wave 21 highlight/bbox pointer landing.
 */

(function (globalScope) {
  "use strict";

  /* ==================== CONSTANTS & AGENT PALETTE ==================== */
  const AGENT_PROFILES = {
    supervisor: { key: "supervisor", label: "Supervisor", color: "#004ac6", homeStation: "hub" },
    scout: { key: "scout", label: "Scout", color: "#0284c7", homeStation: "1" },
    retrieval: { key: "retrieval", label: "Retrieval", color: "#0d9488", homeStation: "1" },
    reader: { key: "reader", label: "Reader", color: "#d97706", homeStation: "2" },
    summarizer: { key: "summarizer", label: "Summarizer", color: "#6a1edb", homeStation: "3" },
    fact_checker: { key: "fact_checker", label: "Fact-Checker", color: "#059669", homeStation: "4" },
    writer: { key: "writer", label: "Writer", color: "#2563eb", homeStation: "5" },
  };

  const SPEED_INTERVAL_MS = {
    "0.5": 2600,
    "1": 1550,
    "1.5": 1000,
    "2": 680,
  };

  const STAGE_LABELS = [
    { id: "scout", label: "1. Scout" },
    { id: "retrieval", label: "2. Retrieval" },
    { id: "reader", label: "3. Reader OCR" },
    { id: "fact_checker", label: "4. Fact-Checker" },
    { id: "writer", label: "5. Writer" },
  ];

  const IGNORED_TELEMETRY_ACTIONS = new Set([
    "provider_token_usage",
    "token_usage",
    "llm_usage",
    "worker_inference_telemetry",
    "worker_inference",
    "provider_inference",
    "heartbeat",
    "run_manifest",
    "run_outcome",
    "answer_figures",
  ]);

  /* ==================== UTILITY HELPERS ==================== */
  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function truncate(str, maxLen = 140) {
    const s = String(str ?? "").replace(/\s+/g, " ").trim();
    if (!s) return "";
    return s.length > maxLen ? s.slice(0, maxLen - 1) + "…" : s;
  }

  function buildPrecisionCursorSvg(color = "#1d3b8b", extraClass = "") {
    const cls = extraClass ? ` class="${extraClass}"` : "";
    return `<svg${cls} width="16" height="16" viewBox="0 0 18 18" fill="none" aria-hidden="true"><path d="M2.2 1.8L15.4 7.6C16.1 7.9 16.05 8.9 15.32 9.13L9.85 10.85L7.82 15.96C7.54 16.66 6.54 16.62 6.32 15.9L2.2 1.8Z" fill="${color}" stroke="#ffffff" stroke-width="1.5" stroke-linejoin="round"/></svg>`;
  }

  function cleanDocDisplayName(raw) {
    const s = String(raw || "").trim();
    if (!s) return "";
    return s.replace(/^doc_[a-f0-9]{6,12}_/i, "").replace(/\.pdf$/i, "") + ".pdf";
  }

  function docDedupeKey(raw) {
    return cleanDocDisplayName(raw).toLowerCase().replace(/\.pdf$/i, "").replace(/[^a-z0-9]+/g, "");
  }

  function stationDisplayLabel(stationKey) {
    const map = {
      "0": "Agent Điều Phối",
      hub: "Supervisor Hub",
      "1": "Agent 0 & 1",
      "2": "Agent 2",
      "3": "Agent 3",
      "4": "Agent 4",
      "5": "Agent 5",
    };
    return map[String(stationKey)] || `Agent ${stationKey}`;
  }

  function normalizeRoleKey(raw) {
    const s = String(raw || "").toLowerCase().trim();
    if (!s) return "";
    if (s.includes("supervisor") || s.includes("planner") || s.includes("gatekeeper") || s.includes("hub")) return "supervisor";
    if (s.includes("scout")) return "scout";
    if (s.includes("retriev") || s.includes("scheduler") || s.includes("dag") || s.includes("fts5") || s.includes("bm25")) return "retrieval";
    if (s.includes("reader") || s.includes("reading") || s.includes("figure") || s.includes("vision") || s.includes("equation") || s.includes("ocr")) return "reader";
    if (s.includes("summar") || s.includes("critic")) return "summarizer";
    if (s.includes("fact") || s.includes("check") || s.includes("nli") || s.includes("verif")) return "fact_checker";
    if (s.includes("writer") || s.includes("report") || s.includes("citation_audit") || s.includes("publication")) return "writer";
    return "";
  }

  function roleToStation(roleKey) {
    switch (roleKey) {
      case "supervisor": return "hub";
      case "scout": return "1";
      case "retrieval": return "1";
      case "reader": return "2";
      case "summarizer": return "3";
      case "fact_checker": return "4";
      case "writer": return "5";
      default: return "hub";
    }
  }

  function formatDurationLabel(event, prevEvent) {
    if (!event || typeof event !== "object") return "—";
    if (typeof event.duration_sec === "number" && Number.isFinite(event.duration_sec) && event.duration_sec > 0) {
      return event.duration_sec < 1
        ? `${Math.round(event.duration_sec * 1000)}ms`
        : `${event.duration_sec.toFixed(1)}s`;
    }
    if (typeof event.duration === "number" && Number.isFinite(event.duration) && event.duration > 0) {
      return event.duration < 1
        ? `${Math.round(event.duration * 1000)}ms`
        : `${event.duration.toFixed(1)}s`;
    }
    if (typeof event.duration === "string" && event.duration.trim()) {
      const parsed = parseFloat(event.duration);
      if (Number.isFinite(parsed) && parsed > 0) {
        return parsed < 1 ? `${Math.round(parsed * 1000)}ms` : `${parsed.toFixed(1)}s`;
      }
      return event.duration.trim();
    }
    if (event.timestamp && prevEvent && prevEvent.timestamp) {
      const diff = Number(event.timestamp) - Number(prevEvent.timestamp);
      if (Number.isFinite(diff) && diff > 0.01 && diff < 600) {
        return diff < 1 ? `${Math.round(diff * 1000)}ms` : `${diff.toFixed(1)}s`;
      }
    }
    return "—";
  }

  function humanizeReasonText(rawReason) {
    const s = String(rawReason || "").trim();
    if (!s) return "";
    const low = s.toLowerCase();
    const reasonMap = {
      parallel_sub_query_batch: "Truy hồi đa nhánh song song",
      single_fact_attached: "Tra cứu nhanh trên tài liệu đính kèm",
      revise_rejected_claims: "Hiệu chỉnh luận điểm chưa đạt NLI",
      revise_draft: "Hoàn thiện bản thảo trích dẫn",
      expand_retrieval: "Mở rộng truy hồi bổ sung chứng cứ",
      missing_attribute: "Bổ sung thuộc tính còn thiếu",
      evidence_gap: "Bổ sung khoảng trống bằng chứng",
      cpu_max_deterministic_nli: "Đối chiếu NLI đa tầng",
      initial_dispatch: "Khởi chạy luồng phân tích",
      supervisor_policy: "Định tuyến theo chiến lược điều phối",
      peer_negotiation: "Thương lượng trực tiếp P2P",
    };
    if (reasonMap[low]) return reasonMap[low];
    for (const [k, v] of Object.entries(reasonMap)) {
      if (low.includes(k)) return v;
    }
    return s.replace(/_/g, " ");
  }

  function humanizeActionTitle(rawAction, event) {
    const raw = String(rawAction || "").trim();
    const low = raw.toLowerCase();
    const map = {
      bypass_discovery: "Bỏ qua Auto-Scout (dùng tài liệu đã chọn trong kho)",
      research_dag_executed: "Thực thi DAG truy hồi đa nhánh song song",
      supervisor_parallel_batch_completed: "Hoàn tất lô tác vụ song song từ Supervisor",
      supervisor_hub_dispatched: "Trung tâm Điều phối phân bổ tác vụ cho Agent",
      supervisor_decision_evaluated: "Supervisor Gatekeeper thẩm định bước chuyển tiếp",
      figure_reading: "Đọc hiểu hình minh họa & tọa độ Figure trên PDF",
      vision_equation_reading: "Nhận diện công thức toán học (Vision Equation OCR)",
      summarized_figure_evidence: "Tổng hợp luận điểm từ bằng chứng hình ảnh",
      checked_figure_source_text: "Đối soát chéo chú thích Figure với văn bản gốc",
      reviewed_abstention: "Kiểm tra điều kiện từ chối khi thiếu chứng cứ",
      citation_audit: "Kiểm toán trích dẫn & ánh xạ nguồn PDF gốc",
      publication_gate_applied: "Áp dụng Cổng Xuất Bản (PublicationGate)",
      gpu_finetune_reader_completed: "Reader bóc tách cấu trúc PDF & bảng biểu hoàn tất",
      gpu_finetune_retrieval_completed: "Retrieval truy hồi đa tầng hoàn tất",
      gpu_finetune_summarization_completed: "Summarizer tổng hợp luận điểm hoàn tất",
      gpu_finetune_fact_check_completed: "Fact-Checker hoàn tất kiểm chứng NLI",
      gpu_finetune_report_written: "Writer biên soạn báo cáo học thuật hoàn tất",
      gemini_retrieval_completed: "Retrieval (Gemini) truy hồi ngữ nghĩa & từ khóa hoàn tất",
      gemini_reading_completed: "Reader (Gemini) đọc hiểu tài liệu PDF hoàn tất",
      gemini_summarization_completed: "Summarizer (Gemini) tổng hợp luận điểm hoàn tất",
      gemini_fact_check_completed: "Fact-Checker (Gemini) đối soát luận điểm hoàn tất",
      gemini_report_written: "Writer (Gemini) biên soạn báo cáo hoàn tất",
      cpu_min_agentic_retrieval_completed: "Retrieval truy hồi tài liệu hoàn tất",
      cpu_min_reading_completed: "Reader đọc hiểu văn bản & trang PDF hoàn tất",
      cpu_min_page_summary_completed: "Summarizer tổng hợp luận điểm hoàn tất",
      cpu_min_fact_check_completed: "Fact-Checker đối soát luận điểm hoàn tất",
      cpu_min_report_written: "Writer xuất báo cáo hoàn tất",
      cpu_max_agentic_retrieval_completed: "Retrieval truy hồi BM25 + FTS5 hoàn tất",
      cpu_max_reading_completed: "Reader bóc tách bố cục PDF hoàn tất",
      cpu_max_page_summary_completed: "Summarizer tổng hợp trích dẫn sâu hoàn tất",
      cpu_max_fact_check_completed: "Fact-Checker hoàn tất kiểm chứng NLI đa tầng",
      cpu_max_report_written: "Writer biên tập báo cáo học thuật hoàn tất",
      workflow_plan_selected: "Lập chiến lược điều phối động theo mục tiêu câu hỏi",
      answerability_gate_blocked: "Cổng P0 phát hiện lệch thuộc tính/đơn vị — chặn suy diễn sai",
      answerability_partial_gap: "Phát hiện thiếu một phần thực thể — giữ chứng cứ đã xác minh",
      peer_offer_sent: "Gửi đề nghị thương lượng ngang hàng (P2P)",
      peer_offer_accepted: "Agent tiếp nhận chấp thuận thương lượng P2P",
      peer_offer_rejected: "Từ chối P2P — chuyển về Supervisor Hub quyết định",
      peer_handoff_executed: "Thực thi chuyển giao ngang hàng P2P trực tiếp",
      peer_negotiation_escalated: "Leo thang thương lượng P2P về Supervisor Hub",
    };
    if (low === "supervisor_hub_dispatched") {
      const nextRaw = String(event?.next_role || event?.next_node || "").trim().toLowerCase();
      if (nextRaw === "__end__" || nextRaw === "end") {
        return "Supervisor Hub hoàn tất chu trình điều phối";
      }
      const nextRole = normalizeRoleKey(nextRaw);
      const nextLabel = nextRole && AGENT_PROFILES[nextRole] ? AGENT_PROFILES[nextRole].label : "";
      const rawReason = String(event?.reason || "").trim().toLowerCase();
      const reasonSuffix = rawReason && rawReason !== "normal_progression" && rawReason !== "workflow_completed"
        ? ` · ${humanizeReasonText(event.reason)}`
        : "";
      if (nextLabel) {
        return `Supervisor điều phối → ${nextLabel}${reasonSuffix}`;
      }
      return `Trung tâm Điều phối phân bổ tác vụ cho Agent${reasonSuffix}`;
    }
    if (map[low]) return map[low];
    if (low === "agent_handoff" || low === "peer_handoff_executed") {
      const from = (AGENT_PROFILES[normalizeRoleKey(event?.sender)] || { label: event?.sender || "Agent" }).label;
      const to = (AGENT_PROFILES[normalizeRoleKey(event?.recipient)] || { label: event?.recipient || "Agent" }).label;
      const reason = event?.reason ? `: ${humanizeReasonText(event.reason)}` : "";
      const prefix = low === "peer_handoff_executed" ? "P2P trực tiếp" : "Chuyển giao";
      return `${prefix} ${from} → ${to}${reason}`;
    }
    if (low === "agent_handoff_received") {
      const to = (AGENT_PROFILES[normalizeRoleKey(event?.recipient || event?.agent)] || { label: "Agent" }).label;
      return `${to} tiếp nhận yêu cầu bổ sung`;
    }
    if (low === "handoff_outcome_recorded") {
      const status = event?.outcome_status ? ` • ${humanizeReasonText(event.outcome_status)}` : "";
      return `Ghi nhận kết quả bàn giao${status}`;
    }
    // Strip ugly internal engine suffixes like (cpu_max_deterministic_nli)
    const cleaned = raw
      .replace(/\s*\((?:cpu_max_deterministic_nli|cpu_min_[a-z_]+|gpu_finetune_[a-z_]+)\)/gi, "")
      .replace(/_/g, " ")
      .replace(/\s+/g, " ")
      .trim();
    return cleaned || "Thực thi bước điều phối";
  }

  function extractHandoffKind(fromRole, toRole, reasonRaw) {
    const reason = String(reasonRaw || "").toLowerCase();
    if (reason.includes("revise_rejected") || (fromRole === "fact_checker" && toRole === "summarizer")) {
      return "revise_rejected_claims";
    }
    if (reason.includes("revise_draft") || (fromRole === "writer" && toRole === "summarizer")) {
      return "revise_draft";
    }
    if (toRole === "retrieval" || reason.includes("retriev") || reason.includes("evidence_gap") || reason.includes("missing")) {
      return "expand_retrieval";
    }
    if (fromRole && toRole && fromRole !== toRole) {
      return reason || `${fromRole}_to_${toRole}`;
    }
    return null;
  }

  function inferEngineLabel(event, servedModels, defaultMode) {
    if (!event || typeof event !== "object") return defaultMode || "—";
    if (event.served_model) return String(event.served_model);
    if (event.model) return String(event.model);
    const act = String(event.action || "");
    const paren = act.match(/\(([a-zA-Z0-9_.\-\/]+)\)/);
    if (paren && paren[1]) return paren[1];
    const ag = String(event.agent || "").toLowerCase();
    if (ag.includes("gpufinetune") || ag.includes("gpu_ft") || ag.includes("kaggle_fn")) return servedModels.reader || "gpu_finetune";
    if (ag.includes("gpumax") || ag.includes("gpu_max")) return servedModels.summarizer || "gpu_max";
    if (ag.includes("gemini")) return servedModels.summarizer || "gemini";
    if (ag.includes("cpumin") || ag.includes("cpu_min")) return "cpu_min";
    if (ag.includes("cpumax") || ag.includes("cpu_max")) return "cpu_max";
    const role = normalizeRoleKey(event.agent || event.node || act);
    if (role && servedModels[role]) return servedModels[role];
    return defaultMode || "—";
  }

  /* ==================== MOTION EVENT NORMALIZER & DOC-PAGE IDENTITY ==================== */
  function canonicalMotionDocKey(item) {
    if (!item) return "";
    if (typeof item === "string") {
      return item.trim().replace(/^.*[\\/]/, "").replace(/\.pdf$/i, "").toLowerCase();
    }
    if (typeof item !== "object") return "";
    const raw =
      item.catalog_id ||
      item.catalogId ||
      item.document_id ||
      item.documentId ||
      item.doc_id ||
      item.docId ||
      item.source_id ||
      item.source_path ||
      item.source_name ||
      item.document_name ||
      item.docName ||
      item.title ||
      "";
    return String(raw || "").trim().replace(/^.*[\\/]/, "").replace(/\.pdf$/i, "").toLowerCase();
  }

  function docPageKey(docRef, page) {
    const p = parseInt(page, 10);
    if (!Number.isSafeInteger(p) || p < 1) return "";
    const dk = canonicalMotionDocKey(docRef) || "unknown";
    return `${dk}:${p}`;
  }

  function formatDocPageLabel(docName, docId, page, { includeDocName = false } = {}) {
    const p = parseInt(page, 10);
    const pagePart = Number.isSafeInteger(p) && p >= 1 ? `Tr.${p}` : "";
    if (!includeDocName) return pagePart;
    const rawName = cleanDocDisplayName(docName || docId || "");
    if (!rawName) return pagePart;
    const shortName = rawName.length > 18 ? `${rawName.slice(0, 17).trim()}…` : rawName;
    return pagePart ? `${shortName} · ${pagePart}` : shortName;
  }

  function formatPublicationStatus(status) {
    const raw = String(status || "").trim();
    if (!raw) return "";
    const up = raw.toUpperCase();
    if (up === "ANSWERED" || up === "PUBLISHED") return "Đã xuất bản";
    if (up === "PARTIAL" || up === "PARTIAL_ANSWER" || up === "PARTIAL_EVIDENCE") return "Xuất bản một phần";
    if (up === "INSUFFICIENT_EVIDENCE" || up === "ABSTAINED" || up === "REFUSED" || up === "NOT_FOUND") return "Chưa đủ chứng cứ";
    if (up === "BLOCKED" || up === "BLOCKED_BY_GATE") return "Bị chặn xuất bản";
    if (up === "COMPLETED") return "Hoàn tất";
    return raw;
  }

  function collectClaimEvidenceSets(claims) {
    const evIds = new Set();
    const unitIds = new Set();
    for (const c of (Array.isArray(claims) ? claims : [])) {
      if (!c || typeof c !== "object") continue;
      for (const k of ["evidence_ids", "evidence_span_ids", "span_ids"]) {
        if (Array.isArray(c[k])) {
          c[k].forEach(v => { const s = String(v || "").trim(); if (s) evIds.add(s); });
        }
      }
      for (const k of ["source_unit_ids", "evidence_unit_ids", "unit_ids"]) {
        if (Array.isArray(c[k])) {
          c[k].forEach(v => { const s = String(v || "").trim(); if (s) unitIds.add(s); });
        }
      }
      const se = String(c.evidence_id || "").trim();
      if (se) evIds.add(se);
      const su = String(c.source_unit_id || c.unit_id || "").trim();
      if (su) unitIds.add(su);
    }
    return { evIds, unitIds };
  }

  function isRunVerificationPositive(sb) {
    if (!sb || typeof sb !== "object") return false;
    const vStatus = String(sb.verificationStatus || "").trim().toUpperCase();
    const aStatus = String(sb.answerStatus || "").trim().toUpperCase();
    if (["CONTRADICTED", "INSUFFICIENT_EVIDENCE", "VERIFICATION_FAILED", "PARTIAL_EVIDENCE"].includes(vStatus)) {
      return false;
    }
    if (["NOT_FOUND_IN_DOCUMENT", "OUT_OF_SCOPE", "INSUFFICIENT_EVIDENCE", "VERIFICATION_FAILED", "TIMED_OUT", "CLARIFICATION_NEEDED"].includes(aStatus)) {
      return false;
    }
    if (vStatus === "SUPPORTED") {
      return true;
    }
    const sup = Number(sb.supportCount || 0);
    const rej = Number(sb.rejectCount || 0);
    return sup > 0 && rej === 0;
  }

  const P2P_TRACE_ACTIONS = new Set([
    "peer_offer_sent",
    "peer_offer_accepted",
    "peer_offer_rejected",
    "peer_handoff_executed",
    "peer_negotiation_escalated",
  ]);

  function normalizeHandoff(raw, ctx = {}) {
    if (!raw || typeof raw !== "object") return null;
    const rawAction = String(raw.action || raw.event_type || raw.eventType || "").trim();
    const lowAction = rawAction.toLowerCase();
    const hasExplicitStatus = typeof raw.status === "string" && raw.status.trim().length > 0;
    const isP2PAction = P2P_TRACE_ACTIONS.has(lowAction) || lowAction === "peer_handoff";
    const isHandoffAction = isP2PAction || lowAction === "agent_handoff" || lowAction === "agent_handoff_received" || Boolean(ctx.allowNested);
    if (!isHandoffAction) return null;

    const statusMap = {
      peer_offer_sent: "offered",
      peer_offer_accepted: "accepted",
      peer_offer_rejected: "rejected",
      peer_handoff_executed: "executed",
      peer_negotiation_escalated: "escalated",
      agent_handoff: "executed",
      agent_handoff_received: "accepted",
    };
    const rawStatus = hasExplicitStatus
      ? raw.status.trim().toLowerCase()
      : (statusMap[lowAction] || (raw.executed === true || raw.shouldDrawArc === true || raw.should_draw_arc === true ? "executed" : ""));
    const status = ["offered", "accepted", "rejected", "executed", "escalated"].includes(rawStatus)
      ? rawStatus
      : (statusMap[lowAction] || "offered");

    // Do NOT fabricate sender/recipient when missing!
    const rawSender = raw.sender ?? raw.from ?? (ctx.allowAgentAsSender ? (raw.agent ?? raw.node) : null);
    const rawRecipient = raw.recipient ?? raw.to ?? raw.escalate_to ?? raw.target_agent ?? null;
    const sender = rawSender ? (normalizeRoleKey(rawSender) || String(rawSender).trim().toLowerCase()) : null;
    const recipient = rawRecipient ? (normalizeRoleKey(rawRecipient) || String(rawRecipient).trim().toLowerCase()) : null;

    // Respect explicit boolean `false` in BOTH camelCase and snake_case!
    let isP2P;
    if (typeof raw.isP2P === "boolean") isP2P = raw.isP2P;
    else if (typeof raw.is_p2p === "boolean") isP2P = raw.is_p2p;
    else if (typeof raw.peer_direct === "boolean") isP2P = raw.peer_direct;
    else isP2P = isP2PAction;

    const defaultDrawable = (status === "accepted" || status === "executed") && Boolean(sender && recipient);
    let shouldDrawArc;
    if (typeof raw.shouldDrawArc === "boolean") shouldDrawArc = raw.shouldDrawArc;
    else if (typeof raw.should_draw_arc === "boolean") shouldDrawArc = raw.should_draw_arc;
    else shouldDrawArc = defaultDrawable;

    // Offered / rejected / escalated NEVER draw success arc unless explicitly true
    if ((status === "offered" || status === "rejected" || status === "escalated") && typeof raw.shouldDrawArc !== "boolean" && typeof raw.should_draw_arc !== "boolean") {
      shouldDrawArc = false;
    }

    let executed;
    if (typeof raw.executed === "boolean") executed = raw.executed;
    else executed = status === "executed" || status === "accepted";

    const evRefs = [];
    const rawRefArr = Array.isArray(raw.evidenceRefs) ? raw.evidenceRefs : (Array.isArray(raw.evidence_refs) ? raw.evidence_refs : []);
    const rawIdArr = Array.isArray(raw.evidence_ids) ? raw.evidence_ids : [];
    if (rawIdArr.length) evRefs.push(...rawIdArr.map(String));
    if (rawRefArr.length) evRefs.push(...rawRefArr);

    const taskId = raw.taskId || raw.task_id ? String(raw.taskId || raw.task_id) : null;
    const offerId = raw.offerId || raw.offer_id ? String(raw.offerId || raw.offer_id) : null;
    const signature = raw.signature ? String(raw.signature) : null;
    const runId = ctx.runId || raw.run_id || raw.runId || "";
    const roundIdx = Number.isInteger(ctx.roundIndex) ? ctx.roundIndex : (Number.isInteger(raw.round_index) ? raw.round_index : 0);
    const dedupeKey = offerId
      ? `offer:${runId}:r${roundIdx}:${offerId}`
      : (signature
          ? `sig:${runId}:r${roundIdx}:${signature}`
          : `pair:${runId}:r${roundIdx}:${sender || "?"}->${recipient || "?"}`);
    const eventType = isP2P ? "peer_handoff" : "agent_handoff";

    return {
      eventType,
      event_type: eventType,
      action: lowAction || eventType,
      sender,
      recipient,
      from: sender,
      to: recipient,
      status,
      reason: String(raw.reason || raw.message || ""),
      taskId,
      task_id: taskId,
      offerId,
      offer_id: offerId,
      signature,
      dedupeKey,
      evidenceRefs: evRefs,
      evidence_refs: evRefs,
      isP2P,
      is_p2p: isP2P,
      executed,
      shouldDrawArc,
      should_draw_arc: shouldDrawArc,
    };
  }

  function normalizeP2PEvent(ev) {
    if (!ev || typeof ev !== "object") return null;
    const rawAction = String(ev.action || "").trim();
    const lowAction = rawAction.toLowerCase();
    if (!P2P_TRACE_ACTIONS.has(lowAction) && lowAction !== "agent_handoff" && lowAction !== "agent_handoff_received") {
      return null;
    }
    return normalizeHandoff(ev, { allowAgentAsSender: true });
  }

  function resolveEvidenceVerdictMapFromClaims(claimVerifications) {
    const map = new Map();
    if (!Array.isArray(claimVerifications)) return map;
    for (const cv of claimVerifications) {
      if (!cv || typeof cv !== "object") continue;
      const cid = String(cv.claim_id || cv.id || "").trim();
      const ctext = String(cv.claim_text || cv.claim || "").trim();
      const results = Array.isArray(cv.evidence_results) ? cv.evidence_results : [];
      for (const er of results) {
        if (!er || typeof er !== "object") continue;
        const rawV = String(er.verdict || cv.verdict || "").trim().toUpperCase();
        const verdict = (rawV === "CONTRADICT" || rawV === "REJECT" || rawV === "REJECTED")
          ? "CONTRADICT"
          : ((rawV === "SUPPORT" || rawV === "SUPPORTED" || rawV === "VERIFIED") ? "SUPPORT" : "NOT_ENOUGH_INFO");
        const rationale = String(er.rationale || cv.rationale || "").trim();
        const keys = [er.evidence_id, er.source_unit_id].filter(Boolean).map(k => String(k).trim());
        const detailRec = {
          claim_id: cid || null,
          claim_text: ctext || "",
          verdict,
          rationale,
        };
        for (const k of keys) {
          const cur = map.get(k);
          if (!cur) {
            map.set(k, {
              verdict,
              verificationState: verdict === "CONTRADICT" ? "rejected" : (verdict === "SUPPORT" ? "verified" : "retrieved"),
              claimIds: cid ? [cid] : [],
              rationale,
              claimText: ctext,
              claimResults: [detailRec],
            });
          } else {
            if (verdict === "CONTRADICT") {
              cur.verdict = "CONTRADICT";
              cur.verificationState = "rejected";
              if (rationale) cur.rationale = rationale;
            } else if (verdict === "SUPPORT" && cur.verdict !== "CONTRADICT") {
              cur.verdict = "SUPPORT";
              cur.verificationState = "verified";
              if (rationale && !cur.rationale) cur.rationale = rationale;
            }
            if (cid && !cur.claimIds.includes(cid)) cur.claimIds.push(cid);
            if (!Array.isArray(cur.claimResults)) cur.claimResults = [];
            const exists = cur.claimResults.some(
              r => r.claim_id === detailRec.claim_id && r.verdict === detailRec.verdict && r.rationale === detailRec.rationale
            );
            if (!exists) cur.claimResults.push(detailRec);
          }
        }
      }
    }
    return map;
  }

  function extractRealEvidencePool(runData, traces) {
    const pool = [];
    const seen = new Set();

    // Build evidence lookup maps FIRST using exact evidence_id, source_unit_id, and (docKey, page) — NEVER bare page across multi-PDF!
    const rawEvidence = runData?.evidence_spans || runData?.evidence || runData?.result?.evidence || [];
    const evidenceList = Array.isArray(rawEvidence) ? rawEvidence : [];
    const verifiedSets = collectClaimEvidenceSets(runData?.verified_claims || runData?.result?.verified_claims);
    const rejectedSets = collectClaimEvidenceSets(runData?.rejected_claims || runData?.result?.rejected_claims);
    const claimVerifications = [
      ...(Array.isArray(runData?.claim_verifications) ? runData.claim_verifications : []),
      ...(Array.isArray(runData?.result?.claim_verifications) ? runData.result.claim_verifications : []),
      ...(Array.isArray(runData?.live_progress?.claim_verifications) ? runData.live_progress.claim_verifications : []),
    ];
    for (const ev of (Array.isArray(traces) ? traces : [])) {
      if (Array.isArray(ev?.claim_verifications)) claimVerifications.push(...ev.claim_verifications);
      if (Array.isArray(ev?.live_pdf_snapshot?.claim_verifications)) claimVerifications.push(...ev.live_pdf_snapshot.claim_verifications);
    }
    const perClaimVerdictMap = resolveEvidenceVerdictMapFromClaims(claimVerifications);
    const citedEvIds = new Set();
    const citedDocPages = new Set();
    for (const ev of (Array.isArray(traces) ? traces : [])) {
      const refs = (ev && ev.action === "citation_audit")
        ? (ev.citation_audit?.references || ev.references || [])
        : [];
      for (const r of refs) {
        if (!r || typeof r !== "object") continue;
        if (r.evidence_id) citedEvIds.add(String(r.evidence_id).trim());
        const rp = parseInt(r.page ?? r.page_no ?? r.page_number, 10);
        const rdk = canonicalMotionDocKey(r);
        if (Number.isSafeInteger(rp) && rp >= 1 && rdk) {
          citedDocPages.add(`${rdk}:${rp}`);
        }
      }
    }

    const evidenceById = new Map();
    const evidenceByUnitId = new Map();
    const evidenceByDocPage = new Map();
    const distinctDocKeys = new Set();
    for (const sp of evidenceList) {
      if (!sp || typeof sp !== "object") continue;
      const spId = String(sp.id || sp.evidence_id || "").trim();
      const spUnitId = String(sp.source_unit_id || sp.unit_id || "").trim();
      const spDocKey = canonicalMotionDocKey(sp);
      if (spDocKey) distinctDocKeys.add(spDocKey);
      if (spId) evidenceById.set(spId, sp);
      if (spUnitId && !evidenceByUnitId.has(spUnitId)) evidenceByUnitId.set(spUnitId, sp);
      const spPage = parseInt(sp.page ?? sp.page_no ?? sp.page_number, 10);
      const spQuote = String(sp.quote || sp.text || sp.snippet || sp.excerpt || "").trim();
      if (Number.isSafeInteger(spPage) && spPage >= 1 && spQuote) {
        const dpKey = `${spDocKey || "unknown"}:${spPage}`;
        if (!evidenceByDocPage.has(dpKey)) evidenceByDocPage.set(dpKey, sp);
      }
    }
    const isSingleDocCorpus = distinctDocKeys.size <= 1;

    function resolveVerificationState(evId, unitId, docKey, page, item) {
      const explicit = String(item?.verification_state || "").trim().toLowerCase();
      if (["retrieved", "cited", "verified", "rejected"].includes(explicit)) return explicit;
      const perClaim = (evId && perClaimVerdictMap.get(evId)) || (unitId && perClaimVerdictMap.get(unitId)) || null;
      if (perClaim && (perClaim.verificationState === "rejected" || perClaim.verificationState === "verified")) {
        return perClaim.verificationState;
      }
      if ((evId && rejectedSets.evIds.has(evId)) || (unitId && rejectedSets.unitIds.has(unitId))) {
        return "rejected";
      }
      if ((evId && verifiedSets.evIds.has(evId)) || (unitId && verifiedSets.unitIds.has(unitId))) {
        return "verified";
      }
      if ((evId && citedEvIds.has(evId)) || (docKey && citedDocPages.has(`${docKey}:${page}`))) {
        return "cited";
      }
      return "retrieved";
    }

    function pushItem(item, { allowEmptyQuote = false } = {}) {
      if (!item || typeof item !== "object") return;
      const page = parseInt(item.page ?? item.page_no ?? item.page_number, 10);
      if (!Number.isSafeInteger(page) || page < 1) return;
      const itemEvId = String(item.evidence_id || item.id || "").trim();
      const itemUnitId = String(item.source_unit_id || item.unit_id || "").trim();
      const itemDocKey = canonicalMotionDocKey(item);
      let linkedSpan =
        (itemEvId && evidenceById.get(itemEvId)) ||
        (itemUnitId && evidenceByUnitId.get(itemUnitId)) ||
        null;
      if (!linkedSpan && !item.quote && !item.text && !item.caption) {
        if (itemDocKey) {
          linkedSpan = evidenceByDocPage.get(`${itemDocKey}:${page}`) || null;
        }
        if (!linkedSpan && isSingleDocCorpus) {
          const singleKey = Array.from(distinctDocKeys)[0] || "unknown";
          linkedSpan = evidenceByDocPage.get(`${singleKey}:${page}`) || evidenceByDocPage.get(`unknown:${page}`) || null;
        }
      }
      const docId = item.catalog_id || item.document_id || item.documentId || item.doc_id || linkedSpan?.catalog_id || linkedSpan?.document_id || linkedSpan?.doc_id || item.source_id || null;
      const docName = item.doc_name || item.source_name || item.document_name || item.title || item.source || linkedSpan?.doc_name || linkedSpan?.title || item.document_id || item.doc_id || linkedSpan?.document_id || linkedSpan?.doc_id || docId || null;
      const docKey = canonicalMotionDocKey({ catalog_id: docId, doc_id: docId, doc_name: docName });
      const rawQuote = String(
        item.quote || item.text || item.snippet || item.excerpt || item.caption ||
        linkedSpan?.quote || linkedSpan?.text || ""
      ).replace(/\s+/g, " ").trim();
      const isFigure = Boolean(item.figure_id || item.label || item.image_url);
      if (!rawQuote && !isFigure && !allowEmptyQuote) return;
      const bbox = item.normalized_bbox || item.visual_bbox || item.bbox || linkedSpan?.bbox || null;
      const resolvedUnitId = itemUnitId || String(linkedSpan?.source_unit_id || linkedSpan?.unit_id || "").trim();
      const resolvedEvId = itemEvId || String(linkedSpan?.id || linkedSpan?.evidence_id || "").trim();
      const idPart = resolvedEvId || resolvedUnitId;
      const key = idPart
        ? `${docKey || "unknown"}:${page}:id:${idPart}:${isFigure ? "fig" : "txt"}`
        : `${docKey || "unknown"}:${page}:${rawQuote.slice(0, 64)}:${rawQuote.length}:${Array.isArray(bbox) ? bbox.join(",") : ""}:${isFigure ? "fig" : "txt"}`;
      if (seen.has(key)) return;
      seen.add(key);
      const perClaimInfo = (resolvedEvId && perClaimVerdictMap.get(resolvedEvId)) || (resolvedUnitId && perClaimVerdictMap.get(resolvedUnitId)) || null;
      const rawUnitType = String(item.unit_type || linkedSpan?.unit_type || "").trim().toLowerCase();
      const unitType = rawUnitType || (isFigure ? "figure" : (resolvedUnitId.startsWith("vis_eq_") || rawQuote.includes("$$") ? "equation" : "text"));
      const extractionMethod = String(item.extraction_method || linkedSpan?.extraction_method || "").trim() || null;
      const itemRole = item.role || item.origin_role || linkedSpan?.role || linkedSpan?.origin_role || null;
      const explicitIsCited = typeof item.is_cited === "boolean"
        ? item.is_cited
        : (typeof linkedSpan?.is_cited === "boolean" ? linkedSpan.is_cited : ((resolvedEvId && citedEvIds.has(resolvedEvId)) || false));
      pool.push({
        evidenceId: resolvedEvId || null,
        sourceUnitId: resolvedUnitId || null,
        chunkId: String(item.chunk_id || linkedSpan?.chunk_id || "").trim() || null,
        page,
        docId: docId ? String(docId) : null,
        docKey: docKey || "unknown",
        docName: docName ? String(docName) : null,
        quote: rawQuote.slice(0, 320),
        bbox,
        normalizedBbox: Array.isArray(item.normalized_bbox) ? item.normalized_bbox : (Array.isArray(linkedSpan?.normalized_bbox) ? linkedSpan.normalized_bbox : null),
        visualBbox: Array.isArray(item.visual_bbox) ? item.visual_bbox : (Array.isArray(linkedSpan?.visual_bbox) ? linkedSpan.visual_bbox : null),
        regions: Array.isArray(item.regions) ? item.regions : (Array.isArray(linkedSpan?.regions) ? linkedSpan.regions : null),
        pdfjsRegion: (item.pdfjs_region && typeof item.pdfjs_region === "object") ? item.pdfjs_region : ((linkedSpan?.pdfjs_region && typeof linkedSpan.pdfjs_region === "object") ? linkedSpan.pdfjs_region : null),
        figureId: item.figure_id || linkedSpan?.figure_id || null,
        unitType,
        extractionMethod,
        role: itemRole ? String(itemRole) : null,
        originTaskId: item.origin_task_id || linkedSpan?.origin_task_id || null,
        originRole: item.origin_role || linkedSpan?.origin_role || null,
        isCited: explicitIsCited,
        label: item.label || item.figure_label || null,
        isFigure,
        isEquation: unitType === "equation" || resolvedUnitId.startsWith("vis_eq_") || rawQuote.includes("$$"),
        verificationState: resolveVerificationState(resolvedEvId, resolvedUnitId, docKey, page, item),
        verdict: item.verdict || perClaimInfo?.verdict || null,
        claimIds: Array.isArray(item.claim_ids) ? item.claim_ids : (perClaimInfo?.claimIds || []),
        claimResults: Array.isArray(perClaimInfo?.claimResults) ? perClaimInfo.claimResults.slice() : [],
        rationale: String(item.rationale || perClaimInfo?.rationale || "").trim() || null,
        raw: item,
      });
    }

    // 1. citation_audit references enriched with verbatim quotes via exact evidence_id / (docKey, page)
    for (const ev of traces) {
      if (!ev || typeof ev !== "object") continue;
      const auditRefs = (ev.action === "citation_audit")
        ? (ev.citation_audit?.references || ev.references || [])
        : [];
      if (Array.isArray(auditRefs) && auditRefs.length > 0) {
        auditRefs.forEach(r => pushItem(r));
      }
      if (ev.action === "answer_figures" && Array.isArray(ev.figures)) {
        ev.figures.forEach(f => pushItem(f, { allowEmptyQuote: true }));
      }
      if (ev.action === "figure_reading" && Array.isArray(ev.figures)) {
        ev.figures.forEach(f => pushItem(f, { allowEmptyQuote: true }));
      }
    }

    // 2. evidence_spans / evidence / figures directly on runData
    evidenceList.forEach(sp => pushItem(sp));

    const rawFigures = runData?.figures || runData?.result?.figures || [];
    if (Array.isArray(rawFigures)) rawFigures.forEach(f => pushItem(f, { allowEmptyQuote: true }));

    return pool;
  }

  const TASK_LIFECYCLE_TYPES = new Set([
    "task_created",
    "task_started",
    "task_retried",
    "task_completed",
    "task_failed",
    "task_timed_out",
    "task_cancelled",
    "task_skipped",
  ]);

  const RUN_LIFECYCLE_TYPES = new Set([
    "run_started",
    "run_completed",
    "run_failed",
    "run_cancelled",
  ]);

  const TASK_PHASE_RANK = {
    queued: 0,
    running: 1,
    waiting_retry: 2,
    completed: 3,
    timed_out: 3,
    failed: 3,
    cancelled: 3,
    skipped: 3,
  };

  const TERMINAL_TASK_PHASES = new Set([
    "completed",
    "timed_out",
    "failed",
    "cancelled",
    "skipped",
  ]);

  const NON_LOCATION_LIFECYCLE_TYPES = new Set([
    "task_created",
    "task_timed_out",
    "task_failed",
    "task_retried",
    "task_skipped",
    "task_cancelled",
    "run_started",
    "run_completed",
    "run_failed",
    "run_cancelled",
  ]);

  function taskRoundOf(ev) {
    return Number.isInteger(ev?.round_index) ? ev.round_index : 0;
  }

  function taskStateKey(ev) {
    return `${taskRoundOf(ev)}:${String(ev?.task_id || "")}`;
  }

  function taskRowKey(ev, att) {
    return `task:r${taskRoundOf(ev)}:${String(ev?.task_id || "")}:a${att}`;
  }

  function canAdvanceTaskRowPhase(currentPhase, nextPhase) {
    const curRank = TASK_PHASE_RANK[String(currentPhase || "").toLowerCase()];
    const nextRank = TASK_PHASE_RANK[String(nextPhase || "").toLowerCase()];
    if (curRank === undefined || nextRank === undefined) return true;
    return nextRank > curRank;
  }

  function resolveTaskTransitionTarget(ev) {
    if (!ev || typeof ev !== "object") return null;
    const evType = String(ev.event_type || "").toLowerCase();
    const rawAttempt = ev.attempt;
    let evAtt;
    if (Number.isInteger(rawAttempt)) {
      evAtt = rawAttempt;
    } else if (evType === "task_created" || evType === "task_skipped") {
      evAtt = 0;
    } else if (evType === "task_retried") {
      evAtt = 2;
    } else {
      evAtt = 1;
    }
    const willRetry = Boolean(ev.will_retry);
    if (evType === "task_created") return { attempt: 0, status: "queued" };
    if (evType === "task_started") return { attempt: Math.max(1, evAtt), status: "running" };
    if (evType === "task_retried") return { attempt: Math.max(2, evAtt), status: "running" };
    if (evType === "task_timed_out") return { attempt: Math.max(1, evAtt), status: willRetry ? "waiting_retry" : "timed_out" };
    if (evType === "task_failed") return { attempt: Math.max(1, evAtt), status: willRetry ? "waiting_retry" : "failed" };
    if (evType === "task_completed") return { attempt: Math.max(1, evAtt), status: "completed" };
    if (evType === "task_skipped") return { attempt: 0, status: "skipped" };
    if (evType === "task_cancelled") return { attempt: evAtt <= 0 ? 0 : evAtt, status: "cancelled" };
    return null;
  }

  function canTransitionTaskState(curState, targetAttempt, targetStatus) {
    if (!curState) return true;
    const curStatus = String(curState.status || "").toLowerCase();
    if (TERMINAL_TASK_PHASES.has(curStatus)) return false;
    const curAtt = Number.isInteger(curState.attempt) ? curState.attempt : 0;
    if (targetAttempt < curAtt) return false;
    if (targetAttempt === curAtt) {
      return (TASK_PHASE_RANK[targetStatus] ?? -1) > (TASK_PHASE_RANK[curStatus] ?? -1);
    }
    return true;
  }

  function sanitizeBox4(raw) {
    if (!Array.isArray(raw) || raw.length < 4) return null;
    const nums = raw.slice(0, 4).map(Number);
    if (!nums.every(Number.isFinite)) return null;
    if (!(nums[2] > nums[0] && nums[3] > nums[1])) return null;
    return nums;
  }

  function sanitizeRegions(rawRegions, fallbackPage) {
    if (!Array.isArray(rawRegions) || rawRegions.length === 0) return null;
    const out = [];
    for (const r of rawRegions) {
      if (!r || typeof r !== "object") continue;
      const nb = sanitizeBox4(r.normalized_bbox);
      const vb = sanitizeBox4(r.visual_bbox);
      const bb = sanitizeBox4(r.bbox);
      const pr = r.pdfjs_region && typeof r.pdfjs_region === "object" ? { ...r.pdfjs_region } : null;
      if (!nb && !vb && !bb && !pr) continue;
      const rp = parseInt(r.page ?? r.page_no ?? fallbackPage, 10);
      out.push({
        ...r,
        page: Number.isSafeInteger(rp) && rp >= 1 ? rp : fallbackPage,
        ...(nb ? { normalized_bbox: nb } : {}),
        ...(vb ? { visual_bbox: vb } : {}),
        ...(bb ? { bbox: bb } : {}),
        ...(pr ? { pdfjs_region: pr } : {}),
      });
    }
    return out.length > 0 ? out : null;
  }

  function sanitizePdfjsRegion(raw) {
    if (!raw || typeof raw !== "object") return null;
    const nb = sanitizeBox4(raw.normalized_bbox);
    const vb = sanitizeBox4(raw.visual_bbox);
    const bb = sanitizeBox4(raw.bbox);
    if (!nb && !vb && !bb) return null;
    return {
      ...raw,
      ...(nb ? { normalized_bbox: nb } : {}),
      ...(vb ? { visual_bbox: vb } : {}),
      ...(bb ? { bbox: bb } : {}),
    };
  }

  function isUsableEvidenceRef(ref) {
    if (!ref || typeof ref !== "object") return false;
    const p = parseInt(ref.page ?? ref.page_no, 10);
    if (!Number.isSafeInteger(p) || p < 1) return false;
    const hasEvId = Boolean(String(ref.evidence_id || ref.evidenceId || ref.id || "").trim());
    const hasUnitId = Boolean(String(ref.source_unit_id || ref.sourceUnitId || ref.unit_id || "").trim());
    const hasQuote = Boolean(String(ref.quote || ref.text || "").trim());
    const hasBbox = Boolean(
      sanitizeBox4(ref.bbox) ||
      sanitizeBox4(ref.normalized_bbox || ref.normalizedBbox) ||
      sanitizeBox4(ref.visual_bbox || ref.visualBbox) ||
      sanitizePdfjsRegion(ref.pdfjs_region || ref.pdfjsRegion) ||
      (Array.isArray(ref.regions) && ref.regions.length > 0) ||
      String(ref.figure_id || ref.figureId || "").trim()
    );
    return hasEvId || hasUnitId || hasQuote || hasBbox;
  }

  function normalizeEvidenceRef(raw, fromPool = null, eventCtx = null) {
    if (!raw || typeof raw !== "object") return null;
    const p = parseInt(raw.page ?? raw.page_no ?? fromPool?.page, 10);
    if (!Number.isSafeInteger(p) || p < 1) return null;
    const eid = String(raw.evidence_id || raw.evidenceId || raw.id || fromPool?.evidenceId || "").trim() || null;
    const uid = String(raw.source_unit_id || raw.sourceUnitId || raw.unit_id || fromPool?.sourceUnitId || "").trim() || null;
    const chunkId = String(raw.chunk_id || raw.chunkId || fromPool?.chunkId || "").trim() || null;
    const catalogId = raw.catalog_id || raw.catalogId || null;
    const docId = catalogId || raw.document_id || raw.documentId || raw.doc_id || raw.docId || fromPool?.docId || null;
    const docName = raw.doc_name || raw.docName || raw.source_name || raw.document_name || fromPool?.docName || null;
    const quote = String(raw.quote ?? raw.text ?? fromPool?.quote ?? "").trim();

    const rawUnitType = String(raw.unit_type || raw.unitType || fromPool?.unitType || "").trim().toLowerCase();
    const unitType = rawUnitType || (
      (raw.figure_id || raw.figureId || fromPool?.figureId || fromPool?.isFigure)
        ? "figure"
        : ((uid && uid.startsWith("vis_eq_")) || quote.includes("$$") ? "equation" : "text")
    );
    const extractionMethod = String(
      raw.extraction_method ?? raw.extractionMethod ?? fromPool?.extractionMethod ?? ""
    ).trim() || null;

    const rawOriginRole = raw.origin_role || raw.originRole || fromPool?.originRole || null;
    const rawRole = raw.role || rawOriginRole || fromPool?.role || null;
    const role = rawRole ? (normalizeRoleKey(rawRole) || String(rawRole).trim().toLowerCase()) : null;
    const originRole = rawOriginRole ? (normalizeRoleKey(rawOriginRole) || String(rawOriginRole).trim().toLowerCase()) : null;
    const originTaskId = String(raw.origin_task_id || raw.originTaskId || fromPool?.originTaskId || "").trim() || null;

    // Strictly preserve explicit boolean `false` across repeated normalizations!
    let isCited = null;
    if (typeof raw.is_cited === "boolean") isCited = raw.is_cited;
    else if (typeof raw.isCited === "boolean") isCited = raw.isCited;
    else if (typeof fromPool?.isCited === "boolean") isCited = fromPool.isCited;

    const bbox = sanitizeBox4(raw.bbox) || sanitizeBox4(fromPool?.bbox) || null;
    const normalizedBbox = sanitizeBox4(raw.normalized_bbox || raw.normalizedBbox) || sanitizeBox4(fromPool?.normalizedBbox) || null;
    const visualBbox = sanitizeBox4(raw.visual_bbox || raw.visualBbox) || sanitizeBox4(fromPool?.visualBbox) || null;
    const pdfjsRegion = sanitizePdfjsRegion(raw.pdfjs_region || raw.pdfjsRegion) || sanitizePdfjsRegion(fromPool?.pdfjsRegion) || null;
    const regions = sanitizeRegions(raw.regions, p) || sanitizeRegions(fromPool?.regions, p) || null;
    const figureId = String(raw.figure_id || raw.figureId || fromPool?.figureId || "").trim() || null;

    const vState = String(
      raw.verification_state || raw.verificationState || fromPool?.verificationState || "retrieved"
    ).trim().toLowerCase();
    const verdict = raw.verdict || fromPool?.verdict || null;
    const rationale = raw.rationale || fromPool?.rationale || null;
    const claimIds = Array.isArray(raw.claim_ids)
      ? raw.claim_ids.map(String)
      : (Array.isArray(raw.claimIds) ? raw.claimIds.map(String) : (Array.isArray(fromPool?.claimIds) ? fromPool.claimIds.slice() : []));

    const out = {
      evidence_id: eid,
      source_unit_id: uid,
      document_id: docId ? String(docId) : null,
      document_sha256: raw.document_sha256 || fromPool?.document_sha256 || null,
      doc_name: docName ? String(docName) : null,
      page: p,
      bbox,
      quote,
      unit_type: unitType,
      extraction_method: extractionMethod,
      role,
      origin_task_id: originTaskId,
      origin_role: originRole,
      is_cited: isCited,
      verification_state: vState,
      verdict,
      rationale,
    };
    if (catalogId) out.catalog_id = String(catalogId);
    if (chunkId) out.chunk_id = chunkId;
    if (regions) out.regions = regions;
    if (pdfjsRegion) out.pdfjs_region = pdfjsRegion;
    if (normalizedBbox) out.normalized_bbox = normalizedBbox;
    if (visualBbox) out.visual_bbox = visualBbox;
    if (figureId) out.figure_id = figureId;
    if (claimIds.length > 0) out.claim_ids = claimIds;
    if (raw.source_origin || raw.sourceOrigin) out.source_origin = String(raw.source_origin || raw.sourceOrigin);
    if (eventCtx && eventCtx.fallbackRole && !out.role) out.role = eventCtx.fallbackRole;
    return out;
  }

  function resolveTargetOwner(target, ev, { index = 0, runningTasks = [] } = {}) {
    const t = target && typeof target === "object" ? target : {};
    const eventObj = ev && typeof ev === "object" ? ev : {};
    const dispatched = Array.isArray(eventObj.dispatched_tasks) ? eventObj.dispatched_tasks : [];
    const running = Array.isArray(runningTasks) ? runningTasks : [];

    // 1. Explicit origin_task_id / task_id on target -> look up role in running_tasks or dispatched_tasks
    const explicitTaskId = String(t.origin_task_id || t.originTaskId || t.task_id || t.taskId || "").trim();
    if (explicitTaskId) {
      const hitTask =
        running.find(x => x && String(x.task_id || "") === explicitTaskId) ||
        dispatched.find(x => x && String(x.task_id || "") === explicitTaskId) ||
        null;
      if (hitTask && hitTask.role) {
        const nr = normalizeRoleKey(hitTask.role);
        if (nr) return { role: nr, taskId: explicitTaskId, source: "target_task_id" };
      }
    }

    // 2. Explicit origin_role or role directly on the target ref
    const explicitRole = normalizeRoleKey(t.origin_role || t.originRole || t.role || "");
    if (explicitRole && explicitRole !== "supervisor") {
      return { role: explicitRole, taskId: explicitTaskId || (eventObj.task_id ? String(eventObj.task_id) : null), source: "target_role" };
    }

    // 3. Executing event's own non-supervisor role (NEVER override a finished node's ref with predicted/queued dispatched_tasks!)
    const evRole = normalizeRoleKey(eventObj.role || eventObj.node || "");
    if (evRole && evRole !== "supervisor") {
      return { role: evRole, taskId: explicitTaskId || (eventObj.task_id ? String(eventObj.task_id) : null), source: "event_role" };
    }

    // 4. Explicit legacy contract adapter: ONLY for supervisor `parallel_dispatch` events that explicitly
    //    pair `dispatched_tasks[idx]` with `targets[idx]` and carry NO target-level role/task_id.
    const evType = String(eventObj.event_type || "").toLowerCase();
    const nextSrc = String(eventObj.next_activity_source || "").toLowerCase();
    if (
      evType === "parallel_dispatch" &&
      nextSrc !== "predicted" &&
      nextSrc !== "queued" &&
      dispatched[index] &&
      dispatched[index].status !== "queued" &&
      dispatched[index].role
    ) {
      const dr = normalizeRoleKey(dispatched[index].role);
      if (dr && dr !== "supervisor") {
        return {
          role: dr,
          taskId: dispatched[index].task_id ? String(dispatched[index].task_id) : null,
          source: "legacy_parallel_dispatch_index",
        };
      }
    }

    return { role: null, taskId: explicitTaskId || null, source: "unknown" };
  }

  function normalizeMotionEvents(runData, sessionMeta = {}) {
    if (!runData || typeof runData !== "object") return [];
    const runId = runData.id || runData.run_id || null;
    const rawTraces = Array.isArray(runData.reasoning_trace)
      ? runData.reasoning_trace.filter(e => e && typeof e === "object")
      : [];

    // Build unambiguous canonical doc alias map (stem/filename -> catalog_id) without collapsing duplicate filenames (D02!)
    const knownDocs = [
      ...(Array.isArray(sessionMeta?.documents) ? sessionMeta.documents : []),
      ...(Array.isArray(runData.documents) ? runData.documents : []),
      ...(Array.isArray(runData.live_progress?.documents) ? runData.live_progress.documents : []),
    ].filter(d => d && typeof d === "object");
    const normDocAliasToken = (v) => String(v || "").trim().replace(/^.*[\\/]/, "").replace(/\.pdf$/i, "").toLowerCase();
    const docById = new Map();
    const docAliasCounts = new Map();
    const docAliasTarget = new Map();
    const registerDocAlias = (alias, id, name) => {
      const tok = normDocAliasToken(alias);
      if (!tok || !id) return;
      const sid = String(id).trim();
      const prevIds = docAliasCounts.get(tok) || new Set();
      prevIds.add(sid);
      docAliasCounts.set(tok, prevIds);
      if (prevIds.size === 1) {
        docAliasTarget.set(tok, { id: sid, name: name ? String(name).trim() : sid });
      } else {
        docAliasTarget.delete(tok); // Ambiguous duplicate filename -> NEVER guess!
      }
    };
    for (const d of knownDocs) {
      const id = String(d.id || d.document_id || d.catalog_id || "").trim();
      const name = String(d.title || d.name || d.doc_name || id || "").trim();
      if (!id) continue;
      if (!docById.has(id.toLowerCase())) docById.set(id.toLowerCase(), { id, name });
      registerDocAlias(id, id, name);
      if (name) registerDocAlias(name, id, name);
    }
    // Also learn explicit (document_id -> catalog_id) mappings directly from citation_audit references
    for (const tr of rawTraces) {
      if (tr && tr.action === "citation_audit") {
        const auditRefs = tr.citation_audit?.references || tr.references || [];
        for (const r of (Array.isArray(auditRefs) ? auditRefs : [])) {
          if (r && r.catalog_id) {
            const cid = String(r.catalog_id).trim();
            const existing = docById.get(cid.toLowerCase());
            const cname = existing?.name || r.doc_name || r.document_id || cid;
            if (!existing) docById.set(cid.toLowerCase(), { id: cid, name: cname });
            if (r.document_id) registerDocAlias(r.document_id, cid, cname);
            if (r.doc_id) registerDocAlias(r.doc_id, cid, cname);
          }
        }
      }
    }
    const singleRunDocId = runData.document_id ? String(runData.document_id).trim() : null;
    const singleRunDocInfo = singleRunDocId
      ? (docById.get(singleRunDocId.toLowerCase()) || { id: singleRunDocId, name: singleRunDocId })
      : (docById.size === 1 ? Array.from(docById.values())[0] : null);
    const isUnambiguousSingleDocRun = Boolean(singleRunDocInfo && docById.size <= 1);

    function resolveCanonicalDocInfo(rawId, rawName, explicitCatalogId = null) {
      if (explicitCatalogId) {
        const cid = String(explicitCatalogId).trim();
        const hit = docById.get(cid.toLowerCase());
        return { document_id: cid, catalog_id: cid, doc_name: hit?.name || rawName || cid };
      }
      const rid = String(rawId || "").trim();
      const rname = String(rawName || "").trim();
      if (rid) {
        const byDirect = docById.get(rid.toLowerCase());
        if (byDirect) return { document_id: byDirect.id, catalog_id: byDirect.id, doc_name: rname || byDirect.name || byDirect.id };
        const byAlias = docAliasTarget.get(normDocAliasToken(rid));
        if (byAlias) return { document_id: byAlias.id, catalog_id: byAlias.id, doc_name: rname || byAlias.name || rid };
        // Explicit rawId was provided (e.g. `doc_b`) — NEVER overwrite it via doc_name lookup!
        if (isUnambiguousSingleDocRun && singleRunDocInfo && !/^doc_[a-z0-9_-]+$/i.test(rid)) {
          return {
            document_id: singleRunDocInfo.id,
            catalog_id: singleRunDocInfo.id,
            doc_name: rname || singleRunDocInfo.name || rid,
          };
        }
        return { document_id: rid, catalog_id: null, doc_name: rname || null };
      }
      if (rname) {
        const byNameAlias = docAliasTarget.get(normDocAliasToken(rname));
        if (byNameAlias) return { document_id: byNameAlias.id, catalog_id: byNameAlias.id, doc_name: byNameAlias.name || rname };
      }
      if (isUnambiguousSingleDocRun && singleRunDocInfo) {
        return {
          document_id: singleRunDocInfo.id,
          catalog_id: singleRunDocInfo.id,
          doc_name: rname || singleRunDocInfo.name || singleRunDocInfo.id,
        };
      }
      return {
        document_id: null,
        catalog_id: null,
        doc_name: rname || null,
      };
    }

    const evidencePool = extractRealEvidencePool(runData, rawTraces);
    const poolById = new Map();
    const poolByUnitId = new Map();
    for (const item of evidencePool) {
      if (item.evidenceId && !poolById.has(item.evidenceId)) poolById.set(item.evidenceId, item);
      if (item.sourceUnitId && !poolByUnitId.has(item.sourceUnitId)) poolByUnitId.set(item.sourceUnitId, item);
    }

    const outById = new Map();
    const lpMotion = Array.isArray(runData.live_progress?.motion_events) ? runData.live_progress.motion_events : [];
    const lpEvents = Array.isArray(runData.live_progress?.events) ? runData.live_progress.events : [];
    const explicitMotion = Array.isArray(runData.motion_events) ? runData.motion_events : [];
    const isLive = runData.status === "processing" || runData.status === "queued" || runData.status === "pending";

    const lpEventById = new Map();
    for (const le of lpEvents) {
      if (le && typeof le === "object" && le.event_id) {
        lpEventById.set(String(le.event_id), le);
      }
    }

    // Use canonical `motion_events` as the single primary stream (enriching matched event_id metadata from `events`),
    // deduplicating strictly by `event_id` and ordering deterministically by `sequence`.
    let sourceEvents = [];
    let isHistoricalTraceSource = false;
    let hasAnyExplicitSequence = false;
    let hasAnyTraceSnapshot = false;
    if (explicitMotion.length > 0) {
      sourceEvents = explicitMotion;
    } else if (lpMotion.length > 0) {
      sourceEvents = lpMotion;
    } else if ((isLive || rawTraces.length === 0) && lpEvents.length > 0) {
      sourceEvents = lpEvents;
    } else {
      isHistoricalTraceSource = true;
      // Extract nested `live_pdf_snapshot` into dedicated normalized candidate events prioritizing snapshot metadata
      // (event_id, sequence, round_index, task_id, attempt, accepted) when belonging to the same run!
      sourceEvents = rawTraces.map((traceEv) => {
        const snap = traceEv && traceEv.live_pdf_snapshot && typeof traceEv.live_pdf_snapshot === "object"
          ? traceEv.live_pdf_snapshot
          : null;
        if (!snap) return traceEv;
        if (snap.run_id && runId && String(snap.run_id) !== String(runId)) {
          return traceEv;
        }
        hasAnyTraceSnapshot = true;
        const outerDetail = traceEv.detail || traceEv.message || traceEv.reason || "";
        return {
          ...traceEv,
          ...snap,
          action: traceEv.action || snap.event_type || snap.node || "",
          detail: snap.detail || outerDetail || "",
          duration_sec: snap.duration_sec ?? traceEv.duration_sec,
          timestamp: snap.timestamp ?? traceEv.timestamp,
          _fromTraceSnapshot: true,
        };
      });
    }

    const evidencePagesSet = new Set(evidencePool.map(p => p.page).filter(p => Number.isSafeInteger(p) && p >= 1));

    sourceEvents.forEach((ev, idx) => {
      if (!ev || typeof ev !== "object") return;
      const linkedLp = ev.event_id ? lpEventById.get(String(ev.event_id)) : null;
      const mergedEv = linkedLp ? { ...linkedLp, ...ev } : ev;
      const rawAction = String(
        mergedEv.event_type ||
        mergedEv.action ||
        mergedEv.node ||
        (mergedEv.role && (mergedEv.event_id || mergedEv.sequence !== undefined) ? "node_completed" : "")
      ).trim();
      const lowAction = rawAction.toLowerCase();
      if (!rawAction || IGNORED_TELEMETRY_ACTIONS.has(lowAction)) return;
      if (Number.isInteger(mergedEv.sequence)) hasAnyExplicitSequence = true;
      const roundIdx = Number.isInteger(mergedEv.round_index)
        ? mergedEv.round_index
        : (Number.isInteger(mergedEv.retry_count) ? mergedEv.retry_count : 0);
      const p2p = normalizeP2PEvent(mergedEv) || (
        mergedEv.handoff && typeof mergedEv.handoff === "object"
          ? normalizeHandoff(mergedEv.handoff, { allowNested: true, runId: mergedEv.run_id || runId || "", roundIndex: roundIdx })
          : null
      );
      const role = p2p?.sender || normalizeRoleKey(mergedEv.role || mergedEv.agent || mergedEv.node || rawAction) || "supervisor";
      const seq = Number.isInteger(mergedEv.sequence) ? mergedEv.sequence : (Number.isInteger(mergedEv.step) ? mergedEv.step : idx + 1);
      const legacyPrefix = isHistoricalTraceSource ? "legacy_evt" : "evt";
      const eventId = String(mergedEv.event_id || `${legacyPrefix}_${String(seq).padStart(4, "0")}_${lowAction}`);
      if (outById.has(eventId)) return;

      const rawNextRole = mergedEv.next_role ? String(mergedEv.next_role).trim() : "";
      const nextRole = rawNextRole && rawNextRole.toLowerCase() !== "__end__" && rawNextRole.toLowerCase() !== "end"
        ? (normalizeRoleKey(rawNextRole) || rawNextRole.toLowerCase())
        : (rawNextRole ? rawNextRole.toLowerCase() : null);

      const inferredEventType = String(
        mergedEv.event_type ||
        (p2p?.isP2P ? "peer_handoff" : (p2p ? "agent_handoff" : (role === "fact_checker" ? "claim_verified" : "node_completed")))
      ).toLowerCase();

      const refs = [];
      const locationCandidates = [];
      const snapTargets = Array.isArray(mergedEv.evidence_refs) && mergedEv.evidence_refs.length
        ? mergedEv.evidence_refs
        : (Array.isArray(mergedEv.targets) && mergedEv.targets.length
            ? mergedEv.targets
            : (Array.isArray(mergedEv.live_pdf_snapshot?.targets) ? mergedEv.live_pdf_snapshot.targets : []));
      for (const t of snapTargets) {
        if (!t || typeof t !== "object") continue;
        const p = parseInt(t.page ?? t.page_no, 10);
        if (!Number.isSafeInteger(p) || p < 1) continue;
        if (isUsableEvidenceRef(t)) {
          const eid = String(t.evidence_id || t.evidenceId || t.id || "").trim() || null;
          const uid = String(t.source_unit_id || t.sourceUnitId || t.unit_id || "").trim() || null;
          const fromPool = (eid && poolById.get(eid)) || (uid && poolByUnitId.get(uid)) || null;
          const normRef = normalizeEvidenceRef(t, fromPool);
          if (normRef) {
            if (isHistoricalTraceSource) {
              const canon = resolveCanonicalDocInfo(normRef.document_id, normRef.doc_name, normRef.catalog_id);
              if (canon.document_id) normRef.document_id = canon.document_id;
              if (canon.catalog_id) normRef.catalog_id = canon.catalog_id;
              if (canon.doc_name) normRef.doc_name = canon.doc_name;
            }
            refs.push(normRef);
          }
        } else {
          const locDocId = isHistoricalTraceSource
            ? (resolveCanonicalDocInfo(t.document_id || t.doc_id, t.doc_name || t.source_name, t.catalog_id).document_id || t.catalog_id || t.document_id || t.doc_id || null)
            : (t.catalog_id || t.document_id || t.doc_id || null);
          const locDocName = t.doc_name || t.source_name || null;
          locationCandidates.push({
            document_id: locDocId,
            doc_name: locDocName,
            page: p,
          });
        }
      }
      // Historical trace-specific real payloads: `figure_reading` figures & `citation_audit` references!
      if (isHistoricalTraceSource && refs.length === 0 && lowAction === "figure_reading" && Array.isArray(mergedEv.figures)) {
        for (const fig of mergedEv.figures) {
          if (!fig || typeof fig !== "object") continue;
          const fp = parseInt(fig.page ?? fig.page_no, 10);
          if (!Number.isSafeInteger(fp) || fp < 1) continue;
          const canon = resolveCanonicalDocInfo(fig.document_id || fig.doc_id, fig.doc_name, fig.catalog_id);
          const normFig = normalizeEvidenceRef({
            evidence_id: fig.figure_id || `fig_p${fp}`,
            figure_id: fig.figure_id || null,
            document_id: canon.document_id,
            catalog_id: canon.catalog_id,
            doc_name: canon.doc_name,
            page: fp,
            quote: fig.caption || fig.label || `Hình minh họa trang ${fp}`,
            unit_type: "figure",
            extraction_method: fig.method || "vision",
            role: "reader",
            origin_role: "reader",
            is_cited: false,
            verification_state: "retrieved",
            bbox: fig.bbox || fig.visual_bbox || null,
          });
          if (normFig) refs.push(normFig);
        }
      }
      if (isHistoricalTraceSource && refs.length === 0 && lowAction === "citation_audit") {
        const auditRefs = mergedEv.citation_audit?.references || mergedEv.references || [];
        for (const ar of (Array.isArray(auditRefs) ? auditRefs : [])) {
          if (!ar || typeof ar !== "object") continue;
          const ap = parseInt(ar.page ?? ar.page_no, 10);
          if (!Number.isSafeInteger(ap) || ap < 1) continue;
          const eid = String(ar.evidence_id || ar.id || "").trim() || null;
          const fromPool = (eid && poolById.get(eid)) || null;
          const canon = resolveCanonicalDocInfo(ar.document_id || ar.doc_id || fromPool?.docId, ar.doc_name || fromPool?.docName, ar.catalog_id);
          const normAr = normalizeEvidenceRef({
            ...ar,
            evidence_id: eid || fromPool?.evidenceId || null,
            source_unit_id: ar.source_unit_id || fromPool?.sourceUnitId || null,
            document_id: canon.document_id,
            catalog_id: canon.catalog_id,
            doc_name: canon.doc_name,
            page: ap,
            quote: ar.quote || fromPool?.quote || "",
            bbox: ar.bbox || fromPool?.bbox || null,
            role: "writer",
            origin_role: fromPool?.originRole || "reader",
            is_cited: true,
          }, fromPool);
          if (normAr) refs.push(normAr);
        }
      }
      if (refs.length === 0) {
        const idList = [
          ...(Array.isArray(mergedEv.evidence_ids) ? mergedEv.evidence_ids : []),
          ...(Array.isArray(mergedEv.live_pdf_snapshot?.evidence_ids) ? mergedEv.live_pdf_snapshot.evidence_ids : []),
        ];
        for (const eid of idList) {
          const hit = poolById.get(String(eid));
          if (hit) {
            const normRef = normalizeEvidenceRef({
              evidence_id: hit.evidenceId,
              source_unit_id: hit.sourceUnitId,
              chunk_id: hit.chunkId,
              document_id: hit.docId,
              doc_name: hit.docName,
              page: hit.page,
              bbox: hit.bbox,
              normalized_bbox: hit.normalizedBbox,
              visual_bbox: hit.visualBbox,
              regions: hit.regions,
              pdfjs_region: hit.pdfjsRegion,
              figure_id: hit.figureId,
              quote: hit.quote,
              unit_type: hit.unitType,
              extraction_method: hit.extractionMethod,
              role: hit.role,
              origin_task_id: hit.originTaskId,
              origin_role: hit.originRole,
              is_cited: hit.isCited,
              verification_state: hit.verificationState,
              verdict: hit.verdict || null,
              rationale: hit.rationale || null,
              claim_ids: hit.claimIds || [],
            }, hit);
            if (normRef) refs.push(normRef);
          }
        }
      }
      if (refs.length === 0) {
        const unitList = [
          ...(Array.isArray(mergedEv.source_unit_ids) ? mergedEv.source_unit_ids : []),
          ...(Array.isArray(mergedEv.live_pdf_snapshot?.source_unit_ids) ? mergedEv.live_pdf_snapshot.source_unit_ids : []),
        ];
        for (const uid of unitList) {
          const hit = poolByUnitId.get(String(uid));
          if (hit) {
            const normRef = normalizeEvidenceRef({
              evidence_id: hit.evidenceId,
              source_unit_id: hit.sourceUnitId,
              chunk_id: hit.chunkId,
              document_id: hit.docId,
              doc_name: hit.docName,
              page: hit.page,
              bbox: hit.bbox,
              normalized_bbox: hit.normalizedBbox,
              visual_bbox: hit.visualBbox,
              regions: hit.regions,
              pdfjs_region: hit.pdfjsRegion,
              figure_id: hit.figureId,
              quote: hit.quote,
              unit_type: hit.unitType,
              extraction_method: hit.extractionMethod,
              role: hit.role,
              origin_task_id: hit.originTaskId,
              origin_role: hit.originRole,
              is_cited: hit.isCited,
              verification_state: hit.verificationState,
              verdict: hit.verdict || null,
              rationale: hit.rationale || null,
              claim_ids: hit.claimIds || [],
            }, hit);
            if (normRef) refs.push(normRef);
          }
        }
      }

      const rawDurMs = Number.isFinite(Number(mergedEv.duration_ms)) && mergedEv.duration_ms !== null
        ? Math.max(0, Math.round(Number(mergedEv.duration_ms)))
        : (Number.isFinite(Number(mergedEv.duration_sec)) && Number(mergedEv.duration_sec) > 0
            ? Math.round(Number(mergedEv.duration_sec) * 1000)
            : null);

      const inferredStatus = String(
        mergedEv.status ||
        (inferredEventType === "run_started" ? "running"
          : (inferredEventType === "run_completed" ? "completed"
            : (inferredEventType === "run_failed" ? "failed"
              : (inferredEventType === "run_cancelled" ? "cancelled"
                : (inferredEventType === "task_created" ? "queued"
                  : (inferredEventType === "task_started" ? "running"
                    : (inferredEventType === "task_retried" ? "retrying"
                      : (inferredEventType === "task_failed" ? "failed"
                        : (inferredEventType === "task_timed_out" ? "timed_out"
                          : (inferredEventType === "task_cancelled" ? "cancelled"
                            : (inferredEventType === "task_skipped" ? "skipped"
                              : (runData.status === "failed" ? "failed" : (runData.status === "cancelled" ? "cancelled" : "completed")))))))))))))
      ).toLowerCase();

      let resolvedAttempt = 1;
      if (Number.isInteger(mergedEv.attempt)) {
        resolvedAttempt = mergedEv.attempt;
      } else if (
        inferredEventType === "task_created" ||
        inferredEventType === "task_skipped" ||
        RUN_LIFECYCLE_TYPES.has(inferredEventType)
      ) {
        resolvedAttempt = 0;
      }

      const topPage = parseInt(mergedEv.page_no ?? mergedEv.page, 10);
      const existingLocPage = parseInt(mergedEv.location_ref?.page ?? mergedEv.location_ref?.page_no, 10);
      const coveredPages = Array.isArray(mergedEv.details?.pages_covered)
        ? mergedEv.details.pages_covered.map(p => parseInt(p, 10)).filter(p => Number.isSafeInteger(p) && p >= 1)
        : [];
      const rawPages = Array.isArray(mergedEv.pages) && mergedEv.pages.length > 0
        ? mergedEv.pages.map(p => parseInt(p, 10)).filter(p => Number.isSafeInteger(p) && p >= 1)
        : coveredPages;
      const evCanonDoc = isHistoricalTraceSource
        ? resolveCanonicalDocInfo(
            mergedEv.document_id || mergedEv.doc_id || locationCandidates[0]?.document_id,
            mergedEv.doc_name || mergedEv.source_name || locationCandidates[0]?.doc_name,
            mergedEv.catalog_id
          )
        : {
            document_id: mergedEv.catalog_id || mergedEv.document_id || mergedEv.doc_id || null,
            doc_name: mergedEv.doc_name || mergedEv.source_name || null,
          };
      let locationRef = null;
      if (!NON_LOCATION_LIFECYCLE_TYPES.has(inferredEventType) && refs.length === 0) {
        if (Number.isSafeInteger(topPage) && topPage >= 1) {
          locationRef = {
            document_id: evCanonDoc.document_id || mergedEv.catalog_id || mergedEv.document_id || mergedEv.doc_id || locationCandidates[0]?.document_id || null,
            doc_name: evCanonDoc.doc_name || mergedEv.doc_name || mergedEv.source_name || locationCandidates[0]?.doc_name || null,
            page: topPage,
          };
        } else if (locationCandidates.length > 0) {
          locationRef = {
            document_id: locationCandidates[0].document_id || evCanonDoc.document_id || null,
            doc_name: locationCandidates[0].doc_name || evCanonDoc.doc_name || null,
            page: locationCandidates[0].page,
          };
        } else if (rawPages.length > 0) {
          const preferredPage = rawPages.find(p => evidencePagesSet.has(p)) || rawPages[0];
          locationRef = {
            document_id: evCanonDoc.document_id || mergedEv.catalog_id || mergedEv.document_id || mergedEv.doc_id || null,
            doc_name: evCanonDoc.doc_name || mergedEv.doc_name || mergedEv.source_name || null,
            page: preferredPage,
          };
        } else if (Number.isSafeInteger(existingLocPage) && existingLocPage >= 1) {
          locationRef = {
            document_id: mergedEv.location_ref?.document_id || evCanonDoc.document_id || null,
            doc_name: mergedEv.location_ref?.doc_name || evCanonDoc.doc_name || null,
            page: existingLocPage,
          };
        }
      }

      const explicitPages = rawPages.length > 0
        ? rawPages
        : (refs.length > 0
            ? refs.map(r => r.page)
            : (Number.isSafeInteger(topPage) && topPage >= 1
                ? [topPage]
                : locationCandidates.map(c => c.page)));

      const nextActiveRoles = Array.isArray(mergedEv.next_active_roles) && mergedEv.next_active_roles.length > 0
        ? mergedEv.next_active_roles.slice()
        : (lowAction === "supervisor_hub_dispatched" && nextRole && nextRole !== "__end__" && nextRole !== "end" && AGENT_PROFILES[nextRole]
            ? [nextRole]
            : []);

      outById.set(eventId, {
        event_id: eventId,
        sequence: seq,
        run_id: mergedEv.run_id || runId,
        task_id: mergedEv.task_id ? String(mergedEv.task_id) : null,
        parent_task_id: mergedEv.parent_task_id ? String(mergedEv.parent_task_id) : null,
        role,
        next_role: nextRole,
        next_node: mergedEv.next_node ? String(mergedEv.next_node) : null,
        event_type: inferredEventType,
        action: rawAction,
        node: mergedEv.node ? String(mergedEv.node) : null,
        step: Number.isInteger(mergedEv.step) ? mergedEv.step : null,
        title: mergedEv.detail || humanizeActionTitle(rawAction, mergedEv),
        detail: mergedEv.detail ? String(mergedEv.detail) : "",
        status: inferredStatus,
        will_retry: Boolean(mergedEv.will_retry),
        accepted: typeof mergedEv.accepted === "boolean" ? mergedEv.accepted : null,
        activity_source: String(mergedEv.activity_source || (inferredStatus === "queued" ? "queued" : "actual")),
        next_activity_source: mergedEv.next_activity_source ? String(mergedEv.next_activity_source) : null,
        next_active_roles: nextActiveRoles,
        dispatched_tasks: Array.isArray(mergedEv.dispatched_tasks) ? mergedEv.dispatched_tasks.slice() : [],
        attempt: resolvedAttempt,
        document_id: refs[0]?.document_id || locationRef?.document_id || evCanonDoc.document_id || null,
        document_name: refs[0]?.doc_name || locationRef?.doc_name || evCanonDoc.doc_name || null,
        pages: explicitPages,
        evidence_refs: refs,
        location_ref: locationRef,
        has_direct_evidence: refs.length > 0,
        verified_evidence_ids: Array.isArray(mergedEv.verified_evidence_ids)
          ? mergedEv.verified_evidence_ids.map(String)
          : (Array.isArray(mergedEv.live_pdf_snapshot?.verified_evidence_ids) ? mergedEv.live_pdf_snapshot.verified_evidence_ids.map(String) : []),
        verified_unit_ids: Array.isArray(mergedEv.verified_unit_ids)
          ? mergedEv.verified_unit_ids.map(String)
          : (Array.isArray(mergedEv.live_pdf_snapshot?.verified_unit_ids) ? mergedEv.live_pdf_snapshot.verified_unit_ids.map(String) : []),
        rejected_evidence_ids: Array.isArray(mergedEv.rejected_evidence_ids)
          ? mergedEv.rejected_evidence_ids.map(String)
          : (Array.isArray(mergedEv.live_pdf_snapshot?.rejected_evidence_ids) ? mergedEv.live_pdf_snapshot.rejected_evidence_ids.map(String) : []),
        rejected_unit_ids: Array.isArray(mergedEv.rejected_unit_ids)
          ? mergedEv.rejected_unit_ids.map(String)
          : (Array.isArray(mergedEv.live_pdf_snapshot?.rejected_unit_ids) ? mergedEv.live_pdf_snapshot.rejected_unit_ids.map(String) : []),
        claim_verifications: Array.isArray(mergedEv.claim_verifications)
          ? mergedEv.claim_verifications
          : (Array.isArray(mergedEv.live_pdf_snapshot?.claim_verifications) ? mergedEv.live_pdf_snapshot.claim_verifications : []),
        stats: mergedEv.stats && typeof mergedEv.stats === "object" ? { ...mergedEv.stats } : null,
        started_at: mergedEv.started_at || null,
        finished_at: mergedEv.finished_at || null,
        duration_ms: rawDurMs,
        duration_sec: rawDurMs !== null ? Number((rawDurMs / 1000).toFixed(3)) : Number(mergedEv.duration_sec || 0),
        handoff: p2p,
        round_index: roundIdx,
        error: mergedEv.error ? String(mergedEv.error) : null,
        timestamp: mergedEv.timestamp || null,
        targets_total: Number.isInteger(mergedEv.targets_total) ? mergedEv.targets_total : null,
        targets_truncated: typeof mergedEv.targets_truncated === "boolean" ? mergedEv.targets_truncated : false,
        claim_verifications_total: Number.isInteger(mergedEv.claim_verifications_total) ? mergedEv.claim_verifications_total : null,
        claim_verifications_truncated: typeof mergedEv.claim_verifications_truncated === "boolean" ? mergedEv.claim_verifications_truncated : false,
        from_trace_snapshot: Boolean(mergedEv._fromTraceSnapshot),
        _orderHint: idx,
      });
    });

    const sorted = Array.from(outById.values()).sort((a, b) => (a.sequence - b.sequence) || (a._orderHint - b._orderHint));

    // For historical trace-only DB runs that predate PR 1 per-step snapshots, bind the run's REAL
    // `evidence_spans`, `verified_claims`, and `rejected_claims` onto the exact specialist step that produced them
    // (preserving A07 anti-leak: evidence enters at Reader/Retrieval as `retrieved` & `is_cited: false`,
    // NLI verdicts activate ONLY at the final Fact-Checker step, and citations activate ONLY at Writer/citation_audit!).
    if (isHistoricalTraceSource && !hasAnyTraceSnapshot && !hasAnyExplicitSequence && sorted.length > 0) {
      // 1. Dense monotonic sequences 1..N after filtering out ignored telemetry rows (prevents false history-gap warnings!)
      sorted.forEach((item, i) => {
        item.sequence = i + 1;
      });

      // 2. Attach real `evidence_spans` onto the earliest Reader completion step (or Retrieval step if none)
      const rawSpans = runData.evidence_spans || runData.evidence || runData.result?.evidence || [];
      if (Array.isArray(rawSpans) && rawSpans.length > 0) {
        const normalizedSpans = [];
        for (const sp of rawSpans) {
          if (!sp || typeof sp !== "object") continue;
          const p = parseInt(sp.page ?? sp.page_no ?? sp.page_number, 10);
          if (!Number.isSafeInteger(p) || p < 1) continue;
          const canon = resolveCanonicalDocInfo(sp.document_id || sp.doc_id, sp.doc_name || sp.source_name, sp.catalog_id);
          const ref = normalizeEvidenceRef({
            evidence_id: sp.id || sp.evidence_id || null,
            source_unit_id: sp.source_unit_id || sp.unit_id || null,
            chunk_id: sp.chunk_id || null,
            document_id: canon.document_id,
            catalog_id: canon.catalog_id,
            doc_name: canon.doc_name,
            page: p,
            quote: sp.quote || sp.text || "",
            bbox: sp.bbox || null,
            normalized_bbox: sp.normalized_bbox || null,
            visual_bbox: sp.visual_bbox || null,
            regions: sp.regions || null,
            pdfjs_region: sp.pdfjs_region || null,
            unit_type: sp.unit_type || "text",
            extraction_method: sp.extraction_method || "text_layer",
            role: "reader",
            origin_role: "reader",
            is_cited: false,
            verification_state: "retrieved",
          });
          if (ref) normalizedSpans.push(ref);
        }

        if (normalizedSpans.length > 0) {
          const readerTarget =
            sorted.find(e => e.role === "reader" && e.action !== "figure_reading" && e.evidence_refs.length === 0) ||
            sorted.find(e => e.role === "retrieval" && e.evidence_refs.length === 0) ||
            null;
          if (readerTarget) {
            readerTarget.evidence_refs = normalizedSpans.map(r => ({ ...r, role: readerTarget.role, origin_role: readerTarget.role }));
            readerTarget.has_direct_evidence = true;
            readerTarget.document_id = readerTarget.document_id || normalizedSpans[0].document_id;
            readerTarget.document_name = readerTarget.document_name || normalizedSpans[0].doc_name;
            if (!readerTarget.pages.length) {
              readerTarget.pages = Array.from(new Set(normalizedSpans.map(r => r.page)));
            }
            readerTarget.location_ref = null;
          }
          // Give Retrieval steps (both Round 0 and Round 1 re-retrieval) a truthful page location_ref
          // pointing to the matched document/page so camera scrolling & Retrieval cursor follow the real target page!
          const firstRef = normalizedSpans[0];
          for (const e of sorted) {
            if (e.role === "retrieval" && !e.location_ref && e.evidence_refs.length === 0) {
              e.location_ref = {
                document_id: firstRef.document_id,
                doc_name: firstRef.doc_name,
                page: firstRef.page,
              };
              e.document_id = e.document_id || firstRef.document_id;
              e.document_name = e.document_name || firstRef.doc_name;
              if (!e.pages.length) e.pages = [firstRef.page];
            }
          }
        }
      }

      // 3. Attach real `verified_claims` & `rejected_claims` ONLY onto the final Fact-Checker step (zero premature leak!)
      const rawVerified = Array.isArray(runData.verified_claims) ? runData.verified_claims : (Array.isArray(runData.result?.verified_claims) ? runData.result.verified_claims : []);
      const rawRejected = Array.isArray(runData.rejected_claims) ? runData.rejected_claims : (Array.isArray(runData.result?.rejected_claims) ? runData.result.rejected_claims : []);
      if (rawVerified.length > 0 || rawRejected.length > 0) {
        const fcSteps = sorted.filter(e => e.role === "fact_checker");
        const lastFc = fcSteps.length > 0 ? fcSteps[fcSteps.length - 1] : null;
        if (lastFc && lastFc.claim_verifications.length === 0) {
          const builtClaims = [];
          const toVerdictRec = (claimObj, defaultVerdict) => {
            if (!claimObj || typeof claimObj !== "object") return null;
            const rawStatus = String(claimObj.status || claimObj.verdict || defaultVerdict).trim().toUpperCase();
            const verdict = (rawStatus === "CONTRADICT" || rawStatus === "REJECT" || rawStatus === "REJECTED")
              ? "CONTRADICT"
              : ((rawStatus === "SUPPORT" || rawStatus === "SUPPORTED" || rawStatus === "VERIFIED") ? "SUPPORT" : "NOT_ENOUGH_INFO");
            const rationale = String(claimObj.rationale || claimObj.reason || "").trim();
            const evIds = [
              ...(Array.isArray(claimObj.evidence_ids) ? claimObj.evidence_ids : []),
              ...(Array.isArray(claimObj.evidence_span_ids) ? claimObj.evidence_span_ids : []),
              ...(claimObj.evidence_id ? [claimObj.evidence_id] : []),
            ].map(x => String(x || "").trim()).filter(Boolean);
            const unitIds = [
              ...(Array.isArray(claimObj.source_unit_ids) ? claimObj.source_unit_ids : []),
              ...(claimObj.source_unit_id ? [claimObj.source_unit_id] : []),
            ].map(x => String(x || "").trim()).filter(Boolean);
            const evResults = [];
            evIds.forEach(id => evResults.push({ evidence_id: id, verdict, rationale }));
            if (evResults.length === 0) {
              unitIds.forEach(uid => evResults.push({ source_unit_id: uid, verdict, rationale }));
            }
            if (evResults.length === 0) return null;
            return {
              claim_id: String(claimObj.claim_id || claimObj.id || "").trim() || null,
              claim_text: String(claimObj.claim_text || claimObj.claim || claimObj.text || "").trim(),
              verdict,
              rationale,
              evidence_results: evResults,
            };
          };
          for (const c of rawVerified) {
            const rec = toVerdictRec(c, "SUPPORT");
            if (rec) builtClaims.push(rec);
          }
          for (const c of rawRejected) {
            const rec = toVerdictRec(c, "CONTRADICT");
            if (rec) builtClaims.push(rec);
          }
          if (builtClaims.length > 0) {
            lastFc.claim_verifications = builtClaims;
            lastFc.event_type = "claim_verified";
          }
        }
      }
    }

    sorted.forEach(item => { delete item._orderHint; });
    return sorted;
  }

  function deriveMotionEventPresentation(ev) {
    const evType = String(ev?.event_type || ev?.action || "node_completed").toLowerCase();
    const tid = ev?.task_id ? String(ev.task_id) : "";
    const att = Number.isInteger(ev?.attempt) ? ev.attempt : 1;
    const willRetry = Boolean(ev?.will_retry);
    const roleKey = normalizeRoleKey(ev?.role || ev?.node || evType) || "supervisor";
    const roleLabel = (AGENT_PROFILES[roleKey] || AGENT_PROFILES.supervisor).label;
    const objNote = ev?.detail ? String(ev.detail).trim() : "";
    const isTaskLifecycle = TASK_LIFECYCLE_TYPES.has(evType);
    const isRunLifecycle = RUN_LIFECYCLE_TYPES.has(evType);
    const hasDirectEvidence = ev?.has_direct_evidence === true;

    if (evType === "task_created") {
      return {
        rowKey: tid ? taskRowKey(ev, 0) : `ev:${ev?.event_id}`,
        phase: "queued",
        attempt: 0,
        attemptLabel: "",
        statusLabel: "Đang chờ",
        detailText: objNote ? `Đang chờ • ${objNote}` : `${roleLabel}: Đang chờ`,
        isTaskLifecycle: true,
        isRunLifecycle: false,
        hasDirectEvidence,
      };
    }
    if (evType === "task_started") {
      const safeAtt = Math.max(1, att);
      const attemptLabel = `Lần ${safeAtt}`;
      return {
        rowKey: tid ? taskRowKey(ev, safeAtt) : `ev:${ev?.event_id}`,
        phase: "running",
        attempt: safeAtt,
        attemptLabel,
        statusLabel: "Đang chạy",
        detailText: `${attemptLabel} — Đang chạy${objNote ? ` • ${objNote}` : ""}`,
        isTaskLifecycle: true,
        isRunLifecycle: false,
        hasDirectEvidence,
      };
    }
    if (evType === "task_retried") {
      const safeAtt = Math.max(2, att);
      const attemptLabel = `Lần ${safeAtt}`;
      return {
        rowKey: tid ? taskRowKey(ev, safeAtt) : `ev:${ev?.event_id}`,
        phase: "running",
        attempt: safeAtt,
        attemptLabel,
        statusLabel: "Đang chạy",
        detailText: `${attemptLabel} — Đang chạy${objNote ? ` • ${objNote}` : ""}`,
        isTaskLifecycle: true,
        isRunLifecycle: false,
        hasDirectEvidence,
      };
    }
    if (evType === "task_timed_out") {
      const safeAtt = att >= 1 ? att : 1;
      const attemptLabel = att >= 1 ? `Lần ${att}` : "";
      if (willRetry) {
        return {
          rowKey: tid ? taskRowKey(ev, safeAtt) : `ev:${ev?.event_id}`,
          phase: "waiting_retry",
          attempt: att,
          attemptLabel,
          statusLabel: "Hết thời gian • Đang chờ thử lại",
          detailText: `${attemptLabel ? `${attemptLabel} — ` : ""}Hết thời gian. Task đang chờ thử lại`,
          isTaskLifecycle: true,
          isRunLifecycle: false,
          hasDirectEvidence,
        };
      }
      return {
        rowKey: tid ? taskRowKey(ev, safeAtt) : `ev:${ev?.event_id}`,
        phase: "timed_out",
        attempt: att,
        attemptLabel,
        statusLabel: "Hết thời gian",
        detailText: `${attemptLabel ? `${attemptLabel} — ` : ""}Hết thời gian`,
        isTaskLifecycle: true,
        isRunLifecycle: false,
        hasDirectEvidence,
      };
    }
    if (evType === "task_failed") {
      const safeAtt = att >= 1 ? att : 1;
      const attemptLabel = att >= 1 ? `Lần ${att}` : "";
      if (willRetry) {
        return {
          rowKey: tid ? taskRowKey(ev, safeAtt) : `ev:${ev?.event_id}`,
          phase: "waiting_retry",
          attempt: att,
          attemptLabel,
          statusLabel: "Lỗi • Đang chờ thử lại",
          detailText: `${attemptLabel ? `${attemptLabel} — ` : ""}Lỗi. Task đang chờ thử lại`,
          isTaskLifecycle: true,
          isRunLifecycle: false,
          hasDirectEvidence,
        };
      }
      return {
        rowKey: tid ? taskRowKey(ev, safeAtt) : `ev:${ev?.event_id}`,
        phase: "failed",
        attempt: att,
        attemptLabel,
        statusLabel: "Thất bại",
        detailText: `${attemptLabel ? `${attemptLabel} — ` : ""}Thất bại${ev?.error ? `: ${ev.error}` : ""}`,
        isTaskLifecycle: true,
        isRunLifecycle: false,
        hasDirectEvidence,
      };
    }
    if (evType === "task_completed") {
      const safeAtt = Math.max(1, att);
      const attemptLabel = `Lần ${safeAtt}`;
      return {
        rowKey: tid ? taskRowKey(ev, safeAtt) : `ev:${ev?.event_id}`,
        phase: "completed",
        attempt: safeAtt,
        attemptLabel,
        statusLabel: "Hoàn thành",
        detailText: `${attemptLabel} — Hoàn thành${objNote ? ` • ${objNote}` : ""}`,
        isTaskLifecycle: true,
        isRunLifecycle: false,
        hasDirectEvidence,
      };
    }
    if (evType === "task_skipped") {
      return {
        rowKey: tid ? taskRowKey(ev, 0) : `ev:${ev?.event_id}`,
        phase: "skipped",
        attempt: 0,
        attemptLabel: "",
        statusLabel: "Đã bỏ qua",
        detailText: objNote ? `Đã bỏ qua • ${objNote}` : "Đã bỏ qua",
        isTaskLifecycle: true,
        isRunLifecycle: false,
        hasDirectEvidence,
      };
    }
    if (evType === "task_cancelled") {
      if (att <= 0) {
        return {
          rowKey: tid ? taskRowKey(ev, 0) : `ev:${ev?.event_id}`,
          phase: "cancelled",
          attempt: 0,
          attemptLabel: "",
          statusLabel: "Đã hủy trước khi chạy",
          detailText: objNote ? `Đã hủy trước khi chạy • ${objNote}` : "Đã hủy trước khi chạy",
          isTaskLifecycle: true,
          isRunLifecycle: false,
          hasDirectEvidence,
        };
      }
      const attemptLabel = `Lần ${att}`;
      return {
        rowKey: tid ? taskRowKey(ev, att) : `ev:${ev?.event_id}`,
        phase: "cancelled",
        attempt: att,
        attemptLabel,
        statusLabel: "Đã hủy",
        detailText: `${attemptLabel} — Đã hủy`,
        isTaskLifecycle: true,
        isRunLifecycle: false,
        hasDirectEvidence,
      };
    }
    if (evType === "run_started") {
      return {
        rowKey: `run:${ev?.event_id}`,
        phase: "running",
        attempt: 0,
        attemptLabel: "",
        statusLabel: "Bắt đầu phiên nghiên cứu",
        detailText: ev?.title || objNote || "Bắt đầu phiên nghiên cứu",
        isTaskLifecycle: false,
        isRunLifecycle: true,
        hasDirectEvidence,
      };
    }
    if (evType === "run_completed") {
      return {
        rowKey: `run:${ev?.event_id}`,
        phase: "completed",
        attempt: 0,
        attemptLabel: "",
        statusLabel: "Hoàn tất",
        detailText: "Hoàn tất phiên nghiên cứu",
        isTaskLifecycle: false,
        isRunLifecycle: true,
        hasDirectEvidence,
      };
    }
    if (evType === "run_failed") {
      return {
        rowKey: `run:${ev?.event_id}`,
        phase: "failed",
        attempt: 0,
        attemptLabel: "",
        statusLabel: "Thất bại",
        detailText: ev?.error ? `Phiên nghiên cứu thất bại: ${ev.error}` : "Phiên nghiên cứu thất bại",
        isTaskLifecycle: false,
        isRunLifecycle: true,
        hasDirectEvidence,
      };
    }
    if (evType === "run_cancelled") {
      return {
        rowKey: `run:${ev?.event_id}`,
        phase: "cancelled",
        attempt: 0,
        attemptLabel: "",
        statusLabel: "Đã hủy",
        detailText: "Đã hủy phiên nghiên cứu",
        isTaskLifecycle: false,
        isRunLifecycle: true,
        hasDirectEvidence,
      };
    }

    const pages = Array.isArray(ev?.pages) ? ev.pages : [];
    const stats = ev?.stats || null;
    const refs = Array.isArray(ev?.evidence_refs) ? ev.evidence_refs : [];
    let detailText = ev?.title || objNote || `Hoàn tất bước ${ev?.node || roleLabel}`;
    if (Array.isArray(ev?.dispatched_tasks) && ev.dispatched_tasks.length > 1) {
      detailText = `Điều phối song song ${ev.dispatched_tasks.length} nhánh: ${ev.dispatched_tasks.map(t => t.target_doc || t.role).join(" + ")}`;
    } else if (roleKey === "retrieval") {
      detailText = `Truy hồi ${stats?.retrieved_count || refs.length} đoạn liên quan${pages.length ? ` tại Trang ${pages.slice(0, 4).join(", ")}` : ""}`;
    } else if (roleKey === "reader") {
      detailText = `Đọc & bóc tách ${stats?.source_units_count || refs.length} đơn vị cấu trúc${pages.length ? ` (Trang ${pages.slice(0, 4).join(", ")})` : ""}`;
    } else if (roleKey === "summarizer") {
      detailText = `Tổng hợp ${stats?.claims_count || 0} luận điểm ứng viên từ trích đoạn PDF`;
    } else if (roleKey === "fact_checker") {
      const gNote = stats?.gap_count > 0 ? ` • ↺ Yêu cầu truy hồi lại (${stats.gap_count} thiếu hụt)` : "";
      detailText = `Thẩm định NLI: ✓ ${stats?.support_count || 0} hỗ trợ / ✕ ${stats?.reject_count || 0} loại${gNote}`;
    } else if (roleKey === "supervisor") {
      const nextList = (ev?.next_active_roles || []).map(r => (AGENT_PROFILES[r]?.label || r)).join(" + ");
      detailText = nextList ? `Hub chuyển tiếp → ${nextList}` : "Supervisor Hub đánh giá tiến trình";
    }
    return {
      rowKey: `ev:${ev?.event_id}`,
      phase: ev?.status === "failed" ? "failed" : (ev?.status === "cancelled" ? "cancelled" : "completed"),
      attempt: att,
      attemptLabel: "",
      statusLabel: "Hoàn tất bước",
      detailText,
      isTaskLifecycle: false,
      isRunLifecycle: false,
      hasDirectEvidence,
    };
  }

  function resolveTargetedVerdictsFromEvent(ev) {
    const claimVers = Array.isArray(ev?.claim_verifications) ? ev.claim_verifications : [];
    const perClaimMap = resolveEvidenceVerdictMapFromClaims(claimVers);
    const verSet = new Set([
      ...(Array.isArray(ev?.verified_evidence_ids) ? ev.verified_evidence_ids : []),
      ...(Array.isArray(ev?.verified_unit_ids) ? ev.verified_unit_ids : []),
    ].map(v => String(v || "").trim()).filter(Boolean));
    const rejSet = new Set([
      ...(Array.isArray(ev?.rejected_evidence_ids) ? ev.rejected_evidence_ids : []),
      ...(Array.isArray(ev?.rejected_unit_ids) ? ev.rejected_unit_ids : []),
    ].map(v => String(v || "").trim()).filter(Boolean));
    const refs = Array.isArray(ev?.evidence_refs) ? ev.evidence_refs : [];
    for (const r of refs) {
      if (!r || typeof r !== "object") continue;
      const vs = String(r.verification_state || r.verificationState || "").trim().toLowerCase();
      const vd = String(r.verdict || "").trim().toUpperCase();
      const ids = [r.evidence_id, r.evidenceId, r.id, r.source_unit_id, r.sourceUnitId, r.unit_id]
        .map(v => String(v || "").trim())
        .filter(Boolean);
      if (ids.length === 0) continue;
      if (vs === "rejected" || vd === "REJECT" || vd === "REJECTED" || vd === "CONTRADICT" || vd === "CONTRADICTED" || vd === "REFUTE") {
        ids.forEach(id => rejSet.add(id));
      } else if (vs === "verified" || vd === "SUPPORT" || vd === "SUPPORTED" || vd === "VERIFIED") {
        ids.forEach(id => verSet.add(id));
      }
    }
    return {
      perClaimMap,
      verSet,
      rejSet,
      hasExplicitIds: perClaimMap.size > 0 || verSet.size > 0 || rejSet.size > 0,
    };
  }

  function hasOwnFactCheckerVerdictPayload(ev) {
    if (!ev || ev.role !== "fact_checker") return false;
    if (resolveTargetedVerdictsFromEvent(ev).hasExplicitIds) return true;
    const ownStats = ev.stats && typeof ev.stats === "object" ? ev.stats : null;
    if (ownStats && (Number(ownStats.support_count || 0) > 0 || Number(ownStats.reject_count || 0) > 0)) return true;
    return false;
  }

  function resolveWaitingRetryHeadline(motionState) {
    const wt = motionState?.waitingRetryTasks?.[0] || null;
    if (!wt) return null;
    const acc = motionState?.latestAcceptedEvent || null;
    if (
      acc &&
      acc.task_id === wt.task_id &&
      Number(acc.attempt) === Number(wt.attempt) &&
      taskRoundOf(acc) === Number(wt.round_index || 0) &&
      Boolean(acc.will_retry)
    ) {
      return deriveMotionEventPresentation(acc).detailText;
    }
    return deriveMotionEventPresentation({
      event_type: "task_timed_out",
      role: wt.role,
      attempt: wt.attempt,
      task_id: wt.task_id,
      round_index: wt.round_index,
      will_retry: true,
    }).detailText;
  }

  function resolveAcceptedEventHeadline(motionState, fallbackText = "Đang điều phối tác vụ...") {
    const acc = motionState?.latestAcceptedEvent || null;
    if (acc) {
      return deriveMotionEventPresentation(acc).detailText;
    }
    return fallbackText;
  }

  function reduceLiveMotionState(normalizedEvents, liveProgress = null, runStatus = "processing") {
    const events = Array.isArray(normalizedEvents) ? normalizedEvents : [];
    const rowsByKey = new Map();
    const runningByTask = new Map();
    const queuedByTask = new Map();
    const waitingRetryByTask = new Map();
    const taskStates = new Map();
    const completedRolesSet = new Set();
    const acceptedEventIds = new Set();
    const acceptedEvents = [];
    const rejectedDiagnostics = [];
    let latestEvidenceEvent = null;
    let latestAcceptedEvent = null;
    let terminalEvent = null;
    let sawNonSupervisor = false;

    for (const ev of events) {
      if (!ev || typeof ev !== "object") continue;
      const pres = deriveMotionEventPresentation(ev);
      const evType = String(ev.event_type || "").toLowerCase();
      const tid = ev.task_id ? String(ev.task_id) : "";
      const role = normalizeRoleKey(ev.role || ev.node) || "supervisor";
      if (role !== "supervisor") sawNonSupervisor = true;

      const roundIdx = taskRoundOf(ev);
      const tKey = tid ? taskStateKey(ev) : "";
      const backendRejected = ev.accepted === false;
      const backendAccepted = ev.accepted === true;
      const transitionTarget = (tid && pres.isTaskLifecycle) ? resolveTaskTransitionTarget(ev) : null;
      const prevTaskState = transitionTarget ? taskStates.get(tKey) : null;
      const localTransitionAccepted = transitionTarget
        ? canTransitionTaskState(prevTaskState, transitionTarget.attempt, transitionTarget.status)
        : true;
      const transitionAccepted = backendRejected
        ? false
        : (backendAccepted ? true : localTransitionAccepted);

      if ((evType === "task_started" || evType === "task_retried") && tid && transitionAccepted && !terminalEvent) {
        const queuedKey = taskRowKey(ev, 0);
        const queuedRow = rowsByKey.get(queuedKey);
        if (queuedRow && queuedRow.phase === "queued") {
          rowsByKey.delete(queuedKey);
        }
      }

      const existing = rowsByKey.get(pres.rowKey);
      if (existing) {
        if (!pres.isTaskLifecycle || canAdvanceTaskRowPhase(existing.phase, pres.phase)) {
          existing.event_id = ev.event_id;
          existing.last_sequence = ev.sequence;
          existing.event_type = evType;
          existing.status = ev.status;
          existing.phase = pres.phase;
          existing.attemptLabel = pres.attemptLabel;
          existing.statusLabel = pres.statusLabel;
          existing.detail = pres.detailText;
          existing.will_retry = Boolean(ev.will_retry);
          existing.finished_at = ev.finished_at || existing.finished_at;
          existing.duration_ms = ev.duration_ms ?? existing.duration_ms;
          existing.duration_sec = ev.duration_sec || existing.duration_sec;
          existing.error = ev.error || existing.error;
          if (Array.isArray(ev.pages) && ev.pages.length) existing.pages = ev.pages.slice();
          if (Array.isArray(ev.evidence_refs) && ev.evidence_refs.length) existing.evidence_refs = ev.evidence_refs.slice();
        }
      } else if (
        !pres.isTaskLifecycle ||
        !tid ||
        transitionAccepted ||
        (TERMINAL_TASK_PHASES.has(pres.phase) && pres.attempt >= 1)
      ) {
        rowsByKey.set(pres.rowKey, {
          rowKey: pres.rowKey,
          event_id: ev.event_id,
          sequence: ev.sequence,
          last_sequence: ev.sequence,
          task_id: tid || null,
          parent_task_id: ev.parent_task_id || null,
          role,
          attempt: pres.attempt,
          attemptLabel: pres.attemptLabel,
          event_type: evType,
          status: ev.status,
          phase: pres.phase,
          statusLabel: pres.statusLabel,
          detail: pres.detailText,
          will_retry: Boolean(ev.will_retry),
          round_index: roundIdx,
          pages: Array.isArray(ev.pages) ? ev.pages.slice() : [],
          evidence_refs: Array.isArray(ev.evidence_refs) ? ev.evidence_refs.slice() : [],
          started_at: ev.started_at || null,
          finished_at: ev.finished_at || null,
          duration_ms: ev.duration_ms ?? null,
          duration_sec: ev.duration_sec || 0,
          error: ev.error || null,
          isTaskLifecycle: pres.isTaskLifecycle,
          isRunLifecycle: pres.isRunLifecycle,
        });
      }

      let eventAccepted = false;
      if (RUN_LIFECYCLE_TYPES.has(evType)) {
        if (evType === "run_completed" || evType === "run_failed" || evType === "run_cancelled") {
          terminalEvent = ev;
          latestAcceptedEvent = ev;
          eventAccepted = true;
          runningByTask.clear();
          queuedByTask.clear();
          waitingRetryByTask.clear();
          taskStates.clear();
          if (evType === "run_completed") {
            completedRolesSet.add("supervisor");
            if (role && role !== "supervisor") completedRolesSet.add(role);
          }
        } else if (!terminalEvent) {
          latestAcceptedEvent = ev;
          eventAccepted = true;
        }
      } else if (tid && pres.isTaskLifecycle && transitionTarget) {
        if (transitionAccepted && !terminalEvent) {
          const { attempt: tAtt, status: tStatus } = transitionTarget;
          latestAcceptedEvent = ev;
          eventAccepted = true;
          taskStates.set(tKey, { attempt: tAtt, status: tStatus });
          queuedByTask.delete(tKey);
          runningByTask.delete(tKey);
          waitingRetryByTask.delete(tKey);
          if (tStatus === "queued") {
            queuedByTask.set(tKey, {
              task_id: tid,
              role,
              status: "queued",
              attempt: 0,
              round_index: roundIdx,
              document_id: ev.document_id || null,
            });
          } else if (tStatus === "running") {
            runningByTask.set(tKey, {
              task_id: tid,
              role,
              status: "running",
              attempt: tAtt,
              round_index: roundIdx,
              event_type: evType,
              document_id: ev.document_id || null,
            });
          } else if (tStatus === "waiting_retry") {
            waitingRetryByTask.set(tKey, {
              task_id: tid,
              role,
              status: "waiting_retry",
              attempt: tAtt,
              round_index: roundIdx,
              document_id: ev.document_id || null,
            });
          } else if (tStatus === "completed") {
            completedRolesSet.add(role);
          }
        }
      } else if (!pres.isTaskLifecycle && !pres.isRunLifecycle) {
        // Node-level coordination events (`agent_handoff`, `node_completed`, `parallel_dispatch`) are NOT retry attempts;
        // do NOT reject them on default `attempt=1` after a task retry succeeded on attempt >= 2!
        if (!terminalEvent && !backendRejected) {
          latestAcceptedEvent = ev;
          eventAccepted = true;
          if (ev.status === "completed") {
            completedRolesSet.add(role);
          }
        }
      } else if (!tid && !terminalEvent && !backendRejected) {
        latestAcceptedEvent = ev;
        eventAccepted = true;
      }

      if (eventAccepted) {
        acceptedEventIds.add(String(ev.event_id));
        acceptedEvents.push(ev);
        if (ev.has_direct_evidence) {
          latestEvidenceEvent = ev;
        }
      } else {
        const rejectReason = backendRejected
          ? "backend_rejected"
          : (terminalEvent ? "post_terminal" : (!transitionAccepted ? "stale_transition" : "ignored"));
        rejectedDiagnostics.push({
          event_id: String(ev.event_id || ""),
          sequence: ev.sequence ?? null,
          task_id: tid || null,
          role,
          attempt: pres.attempt,
          round_index: roundIdx,
          event_type: evType,
          reason: rejectReason,
        });
      }
    }

    // If the ring buffer (>80 events) evicted the last accepted direct-evidence event,
    // recover the backend-preserved `latest_accepted_evidence_event` instead of losing it or picking stale attempts.
    if (
      liveProgress &&
      liveProgress.latest_accepted_evidence_event &&
      typeof liveProgress.latest_accepted_evidence_event === "object" &&
      liveProgress.latest_accepted_evidence_event.accepted !== false
    ) {
      const preservedList = normalizeMotionEvents({
        id: liveProgress.run_id || null,
        status: runStatus || liveProgress.status || "processing",
        live_progress: { motion_events: [liveProgress.latest_accepted_evidence_event] },
      });
      const preservedEv = preservedList[0] || null;
      if (
        preservedEv &&
        preservedEv.has_direct_evidence &&
        (
          !latestEvidenceEvent ||
          Number(preservedEv.sequence || 0) > Number(latestEvidenceEvent.sequence || 0)
        )
      ) {
        latestEvidenceEvent = preservedEv;
        acceptedEventIds.add(String(preservedEv.event_id));
      }
    }

    if (sawNonSupervisor) {
      completedRolesSet.add("supervisor");
    }

    const lowStatus = String(runStatus || liveProgress?.status || "").toLowerCase();
    const isTerminalRun =
      lowStatus === "completed" ||
      lowStatus === "failed" ||
      lowStatus === "cancelled" ||
      Boolean(terminalEvent);

    let runningTasks = [];
    let queuedTasks = [];
    let waitingRetryTasks = [];

    if (!isTerminalRun) {
      const mapSnapshotTask = (t, status, defaultAttempt) => ({
        task_id: String(t.task_id || ""),
        role: normalizeRoleKey(t.role) || "supervisor",
        status,
        attempt: Number.isInteger(t.attempt) ? t.attempt : defaultAttempt,
        round_index: Number.isInteger(t.round_index) ? t.round_index : 0,
        event_type: t.event_type || null,
        document_id: t.document_id || null,
      });

      runningTasks = (liveProgress && Array.isArray(liveProgress.running_tasks))
        ? liveProgress.running_tasks.filter(Boolean).map(t => mapSnapshotTask(t, "running", 1))
        : Array.from(runningByTask.values());
      queuedTasks = (liveProgress && Array.isArray(liveProgress.queued_tasks))
        ? liveProgress.queued_tasks.filter(Boolean).map(t => mapSnapshotTask(t, "queued", 0))
        : Array.from(queuedByTask.values());
      waitingRetryTasks = (liveProgress && Array.isArray(liveProgress.retrying_tasks))
        ? liveProgress.retrying_tasks.filter(Boolean).map(t => mapSnapshotTask(t, "waiting_retry", 1))
        : Array.from(waitingRetryByTask.values());
    }

    runningTasks.forEach(rt => {
      if (rt.role) completedRolesSet.delete(rt.role);
    });
    waitingRetryTasks.forEach(wt => {
      if (wt.role) completedRolesSet.delete(wt.role);
    });

    let activeRoles = [];
    let activeSource = "idle";
    if (isTerminalRun) {
      activeRoles = [];
      activeSource = "actual";
    } else if (runningTasks.length > 0) {
      activeRoles = Array.from(new Set(runningTasks.map(t => normalizeRoleKey(t.role) || "supervisor")));
      activeSource = "actual";
    } else if (waitingRetryTasks.length > 0) {
      activeRoles = [];
      activeSource = "waiting_retry";
    } else {
      const nextRoles = Array.isArray(liveProgress?.next_active_roles) ? liveProgress.next_active_roles : [];
      const nextSrc = String(liveProgress?.next_activity_source || "").toLowerCase();
      if (nextRoles.length > 0 && (nextSrc === "queued" || nextSrc === "predicted")) {
        activeRoles = Array.from(new Set(nextRoles.map(r => normalizeRoleKey(r)).filter(Boolean)));
        activeSource = nextSrc;
      } else if (queuedTasks.length > 0) {
        activeRoles = Array.from(new Set(queuedTasks.map(t => normalizeRoleKey(t.role) || "supervisor")));
        activeSource = "queued";
      } else if (events.length === 1 && events[0]?.event_type === "run_started") {
        activeRoles = ["supervisor"];
        activeSource = "actual";
      }
    }

    return {
      timelineRows: Array.from(rowsByKey.values()),
      runningTasks,
      queuedTasks,
      waitingRetryTasks,
      activeRoles,
      activeSource,
      completedRoles: Array.from(completedRolesSet),
      acceptedEventIds,
      acceptedEvents,
      rejectedDiagnostics,
      latestEvidenceEvent,
      latestAcceptedEvent,
      terminalEvent,
      isTerminal: isTerminalRun,
    };
  }

  function isRunningHeaderText(quote) {
    const s = String(quote || "").trim();
    if (!s) return false;
    return /^(?:TẠ\s*P\s*CHÍ|TẠP\s+CHÍ|TCNCYH|JOURNAL\s+OF|ISSN|DOI:|Vol\.|Tập\s+\d|Published\s+as\s+a\s+conference\s+paper|Preprint\.?\s+Under\s+review|arXiv:\d|Proceedings\s+of\s+the\s+|IEEE\s+TRANSACTIONS\s+ON|©\s*\d{4}|Copyright\s+©)/i.test(s);
  }

  // Single canonical primary evidence target selector shared by Sidecar, Overlay, and Theatre!
  // Filters running headers (e.g. arXiv/Journal lines) before choosing the primary (document_id, page, ref).
  function selectPrimaryEvidenceTarget(ev) {
    if (!ev || typeof ev !== "object") return null;
    const rawRefs = Array.isArray(ev.evidence_refs)
      ? ev.evidence_refs.filter(r => r && typeof r === "object")
      : [];
    if (rawRefs.length === 0) return null;
    const nonHeader = rawRefs.filter(r => !isRunningHeaderText(r.quote || r.text));
    const pool = nonHeader.length > 0 ? nonHeader : rawRefs;
    const withDoc = pool.find(r => Boolean(
      r.catalog_id || r.document_id || r.docId || r.doc_id || r.doc_name || r.docName || r.document_name
    ));
    const pickedRef = withDoc || pool[0];
    if (!pickedRef) return null;
    const page = parseInt(pickedRef.page ?? pickedRef.page_no ?? pickedRef.page_number, 10);
    if (!Number.isSafeInteger(page) || page < 1) return null;
    const refOwnDocId = pickedRef.catalog_id || pickedRef.document_id || pickedRef.docId || pickedRef.doc_id || null;
    const refOwnDocName = pickedRef.doc_name || pickedRef.docName || pickedRef.document_name || null;
    const rawDocId = refOwnDocId || (!refOwnDocName ? (ev.document_id || null) : null);
    const rawDocName = refOwnDocName || (!refOwnDocId ? (ev.document_name || null) : null);
    const documentId = rawDocId ? String(rawDocId).trim() : null;
    const docName = rawDocName ? String(rawDocName).trim() : null;
    const docRef = documentId || docName || null;
    const orderedRefs = [pickedRef, ...pool.filter(r => r !== pickedRef)];
    return {
      target: pickedRef,
      documentId,
      docName,
      docRef,
      page,
      orderedRefs,
    };
  }

  function findLatestValidLocationSeq(events, acceptedIds = null, liveProgress = null) {
    let maxSeq = -1;
    const persistedSeq = liveProgress && typeof liveProgress === "object"
      ? liveProgress.latest_accepted_location_sequence
      : null;
    if (Number.isInteger(persistedSeq) && persistedSeq >= 0) {
      maxSeq = Math.max(maxSeq, persistedSeq);
    }
    for (const e of (Array.isArray(events) ? events : [])) {
      if (!e || typeof e !== "object") continue;
      if (acceptedIds && !acceptedIds.has(String(e.event_id))) continue;
      if (RUN_LIFECYCLE_TYPES.has(e.event_type) || e.role === "supervisor") continue;
      if (!e.has_direct_evidence && e.location_ref && e.location_ref.page) {
        maxSeq = Math.max(maxSeq, Number(e.sequence || 0));
      }
    }
    return maxSeq;
  }

  function pickLiveSidecarTarget(runData, lastAppliedCursor = null) {
    if (!runData || typeof runData !== "object") return null;
    const events = normalizeMotionEvents(runData);
    if (events.length === 0 && !runData.live_progress?.latest_accepted_evidence_event) return null;
    const motionState = reduceLiveMotionState(events, runData.live_progress || null, runData.status || "processing");
    const acceptedIds = motionState.acceptedEventIds;
    const latestValidLocationSeq = findLatestValidLocationSeq(events, acceptedIds, runData.live_progress || null);

    let lastId = null;
    let lastSeq = null;
    if (typeof lastAppliedCursor === "string") {
      lastId = lastAppliedCursor || null;
    } else if (lastAppliedCursor && typeof lastAppliedCursor === "object") {
      lastId = lastAppliedCursor.eventId ? String(lastAppliedCursor.eventId) : null;
      if (Number.isInteger(lastAppliedCursor.sequence)) lastSeq = lastAppliedCursor.sequence;
    }

    let startIdx = 0;
    if (lastId) {
      const hitIdx = events.findIndex(e => String(e.event_id) === lastId);
      if (hitIdx >= 0) {
        startIdx = hitIdx + 1;
      } else if (lastSeq !== null) {
        startIdx = events.findIndex(e => Number(e.sequence || 0) > lastSeq);
        if (startIdx < 0) startIdx = events.length;
      }
    }

    for (let i = events.length - 1; i >= startIdx; i--) {
      const ev = events[i];
      if (!ev || (acceptedIds && !acceptedIds.has(String(ev.event_id)))) {
        continue;
      }
      if (!ev.has_direct_evidence || !Array.isArray(ev.evidence_refs) || ev.evidence_refs.length === 0) {
        continue;
      }
      // Uniform newer-location rule: if an accepted location-only event has a strictly higher sequence,
      // do NOT jump back to this older evidence event!
      if (Number(ev.sequence || 0) < latestValidLocationSeq) {
        return null;
      }
      const sel = selectPrimaryEvidenceTarget(ev);
      if (!sel || !sel.docRef) continue;
      return {
        eventId: ev.event_id,
        sequence: ev.sequence,
        target: sel.target,
        documentId: sel.documentId,
        docName: sel.docName,
        docRef: sel.docRef,
        page: sel.page,
        orderedRefs: sel.orderedRefs,
      };
    }

    // If >80 events evicted the accepted evidence event from `motion_events`, recover backend's preserved
    // `latest_accepted_evidence_event` ONLY when it is strictly newer than `lastAppliedCursor` and NOT
    // superseded by a newer valid location!
    const preservedEv = motionState.latestEvidenceEvent;
    if (
      preservedEv &&
      preservedEv.accepted !== false &&
      preservedEv.has_direct_evidence &&
      Array.isArray(preservedEv.evidence_refs) &&
      preservedEv.evidence_refs.length > 0
    ) {
      const pId = String(preservedEv.event_id || "");
      const pSeq = Number(preservedEv.sequence || 0);
      const alreadyApplied = Boolean(
        (lastId && pId === lastId) ||
        (lastSeq !== null && pSeq <= lastSeq)
      );
      const supersededByNewerLocation = pSeq < latestValidLocationSeq;
      if (!alreadyApplied && !supersededByNewerLocation) {
        const sel = selectPrimaryEvidenceTarget(preservedEv);
        if (sel && sel.docRef) {
          return {
            eventId: preservedEv.event_id,
            sequence: preservedEv.sequence,
            target: sel.target,
            documentId: sel.documentId,
            docName: sel.docName,
            docRef: sel.docRef,
            page: sel.page,
            orderedRefs: sel.orderedRefs,
          };
        }
      }
    }
    return null;
  }

  /* ==================== UNIFIED LIVE SIDECAR SYNC CONTROLLER (COMMIT-ON-READY, RETRY, PREEMPT) ==================== */
  function createLiveSidecarSyncController(deps = {}) {
    const resolveDocument = typeof deps.resolveDocument === "function" ? deps.resolveDocument : (ref => (ref ? { id: String(ref) } : null));
    const getMountedDocId = typeof deps.getMountedDocId === "function" ? deps.getMountedDocId : (() => null);
    const getRenderJobId = typeof deps.getRenderJobId === "function" ? deps.getRenderJobId : (() => null);
    const isPageReady = typeof deps.isPageReady === "function" ? deps.isPageReady : (() => true);
    const openDocument = typeof deps.openDocument === "function" ? deps.openDocument : (async () => ({ ok: false }));
    const onOverlayUpdate = typeof deps.onOverlayUpdate === "function" ? deps.onOverlayUpdate : (() => {});

    const normId = (v) => String(v || "").trim().toLowerCase().replace(/\.pdf$/i, "");

    const ctrlState = {
      runId: null,
      navSeq: 0,
      userSwitchSeq: 0,
      committedCursor: null,
      userSupersededCursor: null,
      inFlight: null,
    };

    function createFlightCancelToken(checkCurrent) {
      let aborted = false;
      const listeners = new Set();
      return {
        get aborted() {
          return aborted || !checkCurrent();
        },
        get cancelled() {
          return aborted || !checkCurrent();
        },
        isCancelled() {
          return aborted || !checkCurrent();
        },
        onCancel(fn) {
          if (typeof fn !== "function") return () => {};
          if (aborted || !checkCurrent()) {
            try { fn(); } catch (_) {}
            return () => {};
          }
          listeners.add(fn);
          return () => listeners.delete(fn);
        },
        abort() {
          if (aborted) return;
          aborted = true;
          for (const fn of Array.from(listeners)) {
            try { fn(); } catch (_) {}
          }
          listeners.clear();
        },
      };
    }

    function abortInFlight() {
      const prev = ctrlState.inFlight;
      ctrlState.inFlight = null;
      if (prev && prev.cancelToken && typeof prev.cancelToken.abort === "function") {
        prev.cancelToken.abort();
      }
    }

    function reset(runId = null) {
      ctrlState.runId = runId || null;
      ctrlState.navSeq += 1;
      ctrlState.committedCursor = null;
      ctrlState.userSupersededCursor = null;
      abortInFlight();
    }

    function notifyUserDocSwitch(_docId = null) {
      ctrlState.userSwitchSeq += 1;
      ctrlState.navSeq += 1;
      if (ctrlState.inFlight && ctrlState.inFlight.eventId) {
        const prevSeq = Number(ctrlState.userSupersededCursor?.sequence ?? -1);
        const curSeq = Number(ctrlState.inFlight.sequence ?? 0);
        if (curSeq >= prevSeq) {
          ctrlState.userSupersededCursor = {
            eventId: ctrlState.inFlight.eventId,
            sequence: ctrlState.inFlight.sequence,
          };
        }
      }
      abortInFlight();
    }

    function effectiveCursor() {
      const a = ctrlState.committedCursor;
      const b = ctrlState.userSupersededCursor;
      if (!a) return b;
      if (!b) return a;
      return Number(b.sequence ?? -1) > Number(a.sequence ?? -1) ? b : a;
    }

    async function sync(runData, liveOpts = {}) {
      if (!runData || typeof runData !== "object") return { status: "noop" };
      const rid = runData.id || runData.run_id || null;
      if (rid && ctrlState.runId !== rid) {
        reset(rid);
      }

      const status = String(runData.status || "").toLowerCase();
      const awaitingFinalMotion = Boolean(liveOpts?.awaitingFinalMotion);
      const isTerminal = !awaitingFinalMotion && (status === "completed" || status === "failed" || status === "cancelled");
      if (isTerminal) {
        ctrlState.navSeq += 1;
        abortInFlight();
        onOverlayUpdate(runData, {
          ...liveOpts,
          renderJobId: getRenderJobId(),
        });
        return { status: "terminal" };
      }

      const picked = pickLiveSidecarTarget(runData, effectiveCursor());
      if (picked && picked.eventId) {
        const resolved = resolveDocument(picked.documentId || picked.docRef || picked.docName);
        const targetDocId = resolved?.id ? String(resolved.id) : (picked.documentId || picked.docRef || null);
        const targetPage = Math.max(1, parseInt(picked.page, 10) || 1);
        const enrichedPicked = {
          ...picked,
          documentId: targetDocId || picked.documentId || null,
          docRef: targetDocId || picked.docRef || null,
          page: targetPage,
        };

        // Deduplicate if the exact same target is already loading in-flight
        if (
          ctrlState.inFlight &&
          ctrlState.inFlight.kind === "evidence" &&
          ctrlState.inFlight.eventId === enrichedPicked.eventId &&
          normId(ctrlState.inFlight.docId) === normId(targetDocId) &&
          ctrlState.inFlight.page === targetPage
        ) {
          return await ctrlState.inFlight.promise;
        }

        // Preempt & cancel any older in-flight target (evidence or initial) immediately!
        const myNavSeq = ++ctrlState.navSeq;
        const myUserSeq = ctrlState.userSwitchSeq;
        abortInFlight();
        const isStillCurrent = () => myNavSeq === ctrlState.navSeq && myUserSeq === ctrlState.userSwitchSeq;
        const cancelToken = createFlightCancelToken(isStillCurrent);

        const flight = {
          kind: "evidence",
          navSeq: myNavSeq,
          userSwitchSeq: myUserSeq,
          eventId: enrichedPicked.eventId,
          sequence: enrichedPicked.sequence,
          docId: targetDocId,
          page: targetPage,
          cancelToken,
          promise: null,
        };

        const runAttempt = (async () => {
          try {
            const curDoc = getMountedDocId();
            const alreadyMounted = Boolean(targetDocId && curDoc && normId(curDoc) === normId(targetDocId));
            const alreadyReady = alreadyMounted && Boolean(isPageReady(targetDocId, targetPage));

            if (!alreadyReady && targetDocId) {
              let openRes = null;
              try {
                openRes = await openDocument(targetDocId, targetPage, enrichedPicked, cancelToken);
              } catch (_) {
                openRes = { ok: false };
              }
              if (!isStillCurrent() || cancelToken.isCancelled()) {
                return { status: "preempted" };
              }
              const openOk = openRes === true || (openRes && typeof openRes === "object" && openRes.ok === true);
              const mountedAfter = getMountedDocId();
              const docMatched = !targetDocId || (Boolean(mountedAfter) && normId(mountedAfter) === normId(targetDocId));
              const pageReadyAfter = Boolean(isPageReady(targetDocId, targetPage));
              if (!openOk || !docMatched || !pageReadyAfter) {
                // Load failed or wrong PDF mounted -> do NOT advance cursor and do NOT paint onto wrong PDF!
                return { status: "failed", docId: targetDocId, page: targetPage };
              }
            }

            if (!isStillCurrent() || cancelToken.isCancelled()) {
              return { status: "preempted" };
            }

            // Commit cursor ONLY after target PDF + page are verified ready & un-preempted!
            ctrlState.committedCursor = {
              eventId: enrichedPicked.eventId,
              sequence: enrichedPicked.sequence,
              docId: targetDocId,
              page: targetPage,
            };
            if (
              ctrlState.userSupersededCursor &&
              Number(enrichedPicked.sequence ?? 0) > Number(ctrlState.userSupersededCursor.sequence ?? -1)
            ) {
              ctrlState.userSupersededCursor = null;
            }
            onOverlayUpdate(runData, {
              ...liveOpts,
              syncedTarget: enrichedPicked,
              renderJobId: getRenderJobId(),
            });
            return { status: "committed", picked: enrichedPicked };
          } finally {
            if (ctrlState.inFlight === flight) {
              ctrlState.inFlight = null;
            }
          }
        })();

        flight.promise = runAttempt;
        ctrlState.inFlight = flight;
        return await runAttempt;
      }

      const normNow = normalizeMotionEvents(runData);
      const msNow = reduceLiveMotionState(normNow, runData.live_progress || null, runData.status || "processing");
      const latestValidLocationSeq = findLatestValidLocationSeq(normNow, msNow.acceptedEventIds, runData.live_progress || null);

      // No new direct-evidence target to switch to: if an older in-flight target has been superseded by
      // a newer valid location event (including backend-persisted sequence), preempt & cancel it immediately!
      // For initial default loads, compare strictly against the location baseline recorded when that flight began;
      // for evidence loads, continue comparing against the evidence event's sequence.
      let preemptedByLocation = false;
      if (ctrlState.inFlight) {
        const flightBaselineSeq = ctrlState.inFlight.kind === "initial"
          ? Number(ctrlState.inFlight.locationBaselineSeq ?? -1)
          : Number(ctrlState.inFlight.sequence || 0);
        if (latestValidLocationSeq > flightBaselineSeq) {
          ctrlState.navSeq += 1;
          abortInFlight();
          preemptedByLocation = true;
        }
      }

      // Optionally open initial default document if none mounted yet — tracked in `ctrlState.inFlight`
      // so consecutive early polls deduplicate onto the single load and retry cleanly if it fails!
      const mountedNow = getMountedDocId();
      if (!mountedNow && !preemptedByLocation && ctrlState.userSwitchSeq === 0) {
        const initRef = runData.live_progress?.documents?.[0]?.id || runData.document_ids?.[0] || null;
        if (initRef) {
          const resolvedInit = resolveDocument(initRef);
          const initDocId = resolvedInit?.id ? String(resolvedInit.id) : String(initRef);
          if (ctrlState.inFlight && ctrlState.inFlight.kind === "initial") {
            if (normId(ctrlState.inFlight.docId) === normId(initDocId)) {
              return await ctrlState.inFlight.promise;
            }
            ctrlState.navSeq += 1;
            abortInFlight();
          }
          if (!ctrlState.inFlight) {
            const myNavSeq = ++ctrlState.navSeq;
            const myUserSeq = ctrlState.userSwitchSeq;
            const isStillCurrent = () => myNavSeq === ctrlState.navSeq && myUserSeq === ctrlState.userSwitchSeq;
            const cancelToken = createFlightCancelToken(isStillCurrent);
            const initFlight = {
              kind: "initial",
              navSeq: myNavSeq,
              userSwitchSeq: myUserSeq,
              eventId: null,
              sequence: latestValidLocationSeq >= 0 ? latestValidLocationSeq : 0,
              locationBaselineSeq: latestValidLocationSeq,
              docId: initDocId,
              page: 1,
              cancelToken,
              promise: null,
            };
            const runInitAttempt = (async () => {
              try {
                let openRes = null;
                try {
                  openRes = await openDocument(initDocId, 1, null, cancelToken);
                } catch (_) {
                  openRes = { ok: false };
                }
                if (!isStillCurrent() || cancelToken.isCancelled()) {
                  return { status: "preempted" };
                }
                const openOk = openRes === true || (openRes && typeof openRes === "object" && openRes.ok === true);
                const mountedAfter = getMountedDocId();
                const docMatched = Boolean(mountedAfter) && normId(mountedAfter) === normId(initDocId);
                if (!openOk || !docMatched) {
                  return { status: "failed", docId: initDocId, page: 1 };
                }
                onOverlayUpdate(runData, {
                  ...liveOpts,
                  renderJobId: getRenderJobId(),
                });
                return { status: "initial_loaded", docId: initDocId, page: 1 };
              } finally {
                if (ctrlState.inFlight === initFlight) {
                  ctrlState.inFlight = null;
                }
              }
            })();
            initFlight.promise = runInitAttempt;
            ctrlState.inFlight = initFlight;
            return await runInitAttempt;
          }
        }
      }

      onOverlayUpdate(runData, {
        ...liveOpts,
        renderJobId: getRenderJobId(),
      });
      return { status: "idle" };
    }

    return {
      sync,
      reset,
      notifyUserDocSwitch,
      getDebugState: () => ({
        runId: ctrlState.runId,
        navSeq: ctrlState.navSeq,
        userSwitchSeq: ctrlState.userSwitchSeq,
        committedCursor: ctrlState.committedCursor ? { ...ctrlState.committedCursor } : null,
        hasInFlight: Boolean(ctrlState.inFlight),
        inFlightKind: ctrlState.inFlight?.kind || null,
        inFlightDocId: ctrlState.inFlight?.docId || null,
        inFlightLocationBaselineSeq: ctrlState.inFlight?.kind === "initial"
          ? (ctrlState.inFlight.locationBaselineSeq ?? -1)
          : null,
      }),
    };
  }

  function evaluateLivePollCompletion(runData, { graceCount = 0, maxGracePolls = 6 } = {}) {
    const runStatus = String(runData?.status || "").toLowerCase();
    const isTerminal = runStatus === "completed" || runStatus === "failed" || runStatus === "cancelled";
    const lp = runData?.live_progress;
    const hasMotionStream = Boolean(lp && typeof lp === "object");

    if (!isTerminal) {
      return {
        isTerminal: false,
        hasMotionStream,
        isConsistentTerminal: false,
        awaitingFinalMotion: false,
        timedOutAwaitingFinalMotion: false,
        shouldStopPolling: false,
      };
    }

    if (!hasMotionStream) {
      return {
        isTerminal: true,
        hasMotionStream: false,
        isConsistentTerminal: true,
        awaitingFinalMotion: false,
        timedOutAwaitingFinalMotion: false,
        shouldStopPolling: true,
      };
    }

    const lpStatus = String(lp.status || "").toLowerCase();
    const mEvents = Array.isArray(lp.motion_events) ? lp.motion_events : [];
    const expectedTerminalType = `run_${runStatus}`;
    const hasTerminalEvent = mEvents.length > 0
      ? mEvents.some(e => e && String(e.event_type || "").toLowerCase() === expectedTerminalType)
      : (lp.is_finalized === true);
    const isConsistentTerminal = lpStatus === runStatus && (lp.is_finalized === true || hasTerminalEvent) && hasTerminalEvent;

    if (isConsistentTerminal) {
      return {
        isTerminal: true,
        hasMotionStream: true,
        isConsistentTerminal: true,
        awaitingFinalMotion: false,
        timedOutAwaitingFinalMotion: false,
        shouldStopPolling: true,
      };
    }

    if (graceCount < maxGracePolls) {
      return {
        isTerminal: true,
        hasMotionStream: true,
        isConsistentTerminal: false,
        awaitingFinalMotion: true,
        timedOutAwaitingFinalMotion: false,
        shouldStopPolling: false,
      };
    }

    return {
      isTerminal: true,
      hasMotionStream: true,
      isConsistentTerminal: false,
      awaitingFinalMotion: false,
      timedOutAwaitingFinalMotion: true,
      shouldStopPolling: true,
    };
  }

  /* ==================== REAL STORYBOARD COMPILER (ZERO MOCK DATA) ==================== */
  function compileRunToStoryboard(runData, sessionMeta = {}) {
    if (!runData || typeof runData !== "object") {
      return {
        runId: null,
        status: "idle",
        query: "",
        mode: "",
        documents: [],
        subQueries: [],
        supportCount: 0,
        rejectCount: 0,
        citationCount: 0,
        figureCount: 0,
        totalTokens: 0,
        handoffCounts: { revise_rejected_claims: 0, revise_draft: 0, expand_retrieval: 0 },
        evidencePool: [],
        steps: [],
      };
    }

    const rawTraces = Array.isArray(runData.reasoning_trace)
      ? runData.reasoning_trace.filter(e => e && typeof e === "object")
      : [];

    // Aggregate real model metadata, manifest, token totals, citation audit, figures
    let runMode = String(runData.execution_mode || runData.mode || "").trim();
    let totalTokens = 0;
    const servedModels = {};
    let citationRefs = [];
    let hasCitationAudit = false;
    let figuresList = Array.isArray(runData.figures) ? runData.figures : (Array.isArray(runData?.result?.figures) ? runData.result.figures : []);
    let plannerSubQueries = [];
    let plannerIntent = "";
    let plannerComplexity = "";
    let answerStatus = String(runData.answer_status || "").trim();
    let verificationStatus = String(runData.verification_status || runData?.result?.verification_status || "").trim();
    const docNameMap = new Map();
    const docNameById = new Map();
    function addDocName(raw, idHint = null) {
      const cleaned = cleanDocDisplayName(raw);
      const key = docDedupeKey(raw);
      if (cleaned && key && !docNameMap.has(key)) {
        docNameMap.set(key, cleaned);
      }
      if (idHint && cleaned) {
        const normIdKey = canonicalMotionDocKey({ docId: idHint });
        if (normIdKey && !docNameById.has(normIdKey)) {
          docNameById.set(normIdKey, cleaned);
        }
      }
    }

    if (Array.isArray(sessionMeta?.documents)) {
      sessionMeta.documents.forEach(d => addDocName(d?.title || d?.name || d?.id, d?.id));
    }

    for (const ev of rawTraces) {
      const act = String(ev.action || "").trim();
      if (act === "run_manifest" && ev.configuration && typeof ev.configuration === "object") {
        if (!runMode && ev.configuration.mode_override) runMode = String(ev.configuration.mode_override);
        if (!runMode && ev.configuration.execution_mode) runMode = String(ev.configuration.execution_mode);
      } else if (act === "provider_token_usage") {
        const t = Number(ev.total_tokens || ((Number(ev.input_tokens) || 0) + (Number(ev.output_tokens) || 0)));
        if (Number.isFinite(t) && t > 0) totalTokens += t;
      } else if (act === "provider_inference" && (ev.served_model || ev.requested_model)) {
        const rk = normalizeRoleKey(ev.agent || ev.operation) || "summarizer";
        servedModels[rk] = String(ev.served_model || ev.requested_model);
      } else if (act === "worker_inference" && ev.model) {
        const rk = normalizeRoleKey(ev.component || ev.endpoint) || "reader";
        servedModels[rk] = String(ev.model);
      } else if (act === "citation_audit") {
        const refs = Array.isArray(ev.citation_audit?.references)
          ? ev.citation_audit.references
          : (Array.isArray(ev.references) ? ev.references : null);
        if (refs !== null) {
          hasCitationAudit = true;
          citationRefs = refs;
          citationRefs.forEach(r => addDocName(r && (r.source_name || r.document_name || r.document_id || r.doc_id), r && (r.catalog_id || r.document_id || r.doc_id)));
        }
      } else if ((act === "answer_figures" || act === "figure_reading") && Array.isArray(ev.figures) && ev.figures.length > 0) {
        if (figuresList.length === 0) figuresList = ev.figures;
      } else if (act === "run_outcome") {
        if (ev.answer_status) answerStatus = String(ev.answer_status);
        if (ev.verification_status) verificationStatus = String(ev.verification_status);
      }
      if (Array.isArray(ev.sub_queries) && ev.sub_queries.length > 0) {
        plannerSubQueries = ev.sub_queries.map(q => String(q).trim()).filter(Boolean);
      }
      if (ev.intent && !plannerIntent) plannerIntent = String(ev.intent);
      if (ev.complexity && !plannerComplexity) plannerComplexity = String(ev.complexity);
    }
    if (!hasCitationAudit && Array.isArray(runData.citation_audit?.references)) {
      hasCitationAudit = true;
      citationRefs = runData.citation_audit.references;
      citationRefs.forEach(r => addDocName(r && (r.source_name || r.document_name || r.document_id || r.doc_id), r && (r.catalog_id || r.document_id || r.doc_id)));
    }

    const evidencePool = extractRealEvidencePool(runData, rawTraces);
    evidencePool.forEach(item => addDocName(item.docName, item.docId));

    const verifiedClaims = Array.isArray(runData.verified_claims) ? runData.verified_claims : [];
    const rejectedClaims = Array.isArray(runData.rejected_claims) ? runData.rejected_claims : [];
    const supportCount = verifiedClaims.length;
    const rejectCount = rejectedClaims.length;
    const documents = Array.from(docNameMap.values());
    const citedPoolCount = evidencePool.filter(e => e && e.isCited).length;
    const runCitationCount = hasCitationAudit ? citationRefs.length : citedPoolCount;

    const steps = [];
    const handoffCounts = { revise_rejected_claims: 0, revise_draft: 0, expand_retrieval: 0 };
    let currentRound = 1;
    let prevIncludedTrace = null;

    // Build exact ID / unit / (docKey, page) indexes from evidencePool — NEVER round-robin!
    const poolById = new Map();
    const poolByUnitId = new Map();
    const distinctDocKeys = new Set();
    for (const item of evidencePool) {
      if (item.evidenceId && !poolById.has(item.evidenceId)) poolById.set(item.evidenceId, item);
      if (item.sourceUnitId && !poolByUnitId.has(item.sourceUnitId)) poolByUnitId.set(item.sourceUnitId, item);
      if (item.docKey && item.docKey !== "unknown") distinctDocKeys.add(item.docKey);
    }
    const isSingleDocRun = distinctDocKeys.size <= 1;
    const fcClaimSets = collectClaimEvidenceSets([...verifiedClaims, ...rejectedClaims]);

    function resolveDisplayDocName(docName, docId) {
      const cleanedExplicit = cleanDocDisplayName(docName);
      if (cleanedExplicit) return cleanedExplicit;
      const normId = canonicalMotionDocKey({ docId });
      if (normId && docNameById.has(normId)) return docNameById.get(normId);
      const cleanedId = cleanDocDisplayName(docId);
      if (cleanedId) return cleanedId;
      if (documents.length === 1) return documents[0];
      return null;
    }

    function normalizeTargetCandidate(t) {
      if (!t || typeof t !== "object") return null;
      const p = parseInt(t.page ?? t.page_no ?? t.page_number, 10);
      if (!Number.isSafeInteger(p) || p < 1) return null;
      const eid = String(t.evidence_id || t.id || "").trim();
      const uid = String(t.source_unit_id || t.unit_id || "").trim();
      const fromPool = (eid && poolById.get(eid)) || (uid && poolByUnitId.get(uid)) || null;
      const docId = t.catalog_id || t.document_id || t.documentId || t.doc_id || fromPool?.docId || null;
      const rawDocName = t.doc_name || t.source_name || t.document_name || fromPool?.docName || null;
      const docName = resolveDisplayDocName(rawDocName, docId);
      const quote = String(t.quote || t.text || t.caption || fromPool?.quote || "").replace(/\s+/g, " ").trim();
      const bbox = t.normalized_bbox || t.visual_bbox || t.bbox || fromPool?.bbox || null;
      const hasValidBbox = Array.isArray(bbox) && bbox.length >= 4;
      const isFig = Boolean(t.figure_id || t.label || t.image_url || fromPool?.isFigure);
      if (!quote && !isFig && !hasValidBbox && !eid && !uid) return null;
      return {
        evidenceId: eid || fromPool?.evidenceId || null,
        sourceUnitId: uid || fromPool?.sourceUnitId || null,
        page: p,
        docId: docId ? String(docId) : null,
        docKey: canonicalMotionDocKey({ catalog_id: docId, doc_id: docId, doc_name: docName }) || fromPool?.docKey || "unknown",
        docName: docName ? String(docName) : null,
        quote: quote.slice(0, 320),
        bbox: hasValidBbox ? bbox : null,
        isFigure: isFig,
        hasDirectEvidence: true,
        locationOnly: false,
        verificationState: t.verification_state || fromPool?.verificationState || "retrieved",
        raw: t,
      };
    }

    function resolveEvidenceForEvent(ev, roleKey) {
      if (!ev || typeof ev !== "object") return null;

      // 1. Explicit figure attached directly to THIS event
      if (Array.isArray(ev.figures) && ev.figures.length > 0) {
        const hit = normalizeTargetCandidate(ev.figures[0]);
        if (hit) return hit;
      }

      // 2. Explicit target attached directly to THIS event or its live_pdf_snapshot
      const directTargets = Array.isArray(ev.targets) && ev.targets.length
        ? ev.targets
        : (Array.isArray(ev.evidence_refs) && ev.evidence_refs.length
            ? ev.evidence_refs
            : (Array.isArray(ev.live_pdf_snapshot?.targets) ? ev.live_pdf_snapshot.targets : []));
      let firstLocationCandidate = null;
      if (directTargets.length > 0) {
        for (const t of directTargets) {
          const hit = normalizeTargetCandidate(t);
          if (hit) return hit;
          if (!firstLocationCandidate && t && typeof t === "object") {
            const tp = parseInt(t.page ?? t.page_no ?? t.page_number, 10);
            if (Number.isSafeInteger(tp) && tp >= 1) {
              firstLocationCandidate = {
                page: tp,
                docId: t.catalog_id || t.document_id || t.documentId || t.doc_id || null,
                docName: t.doc_name || t.source_name || t.document_name || null,
              };
            }
          }
        }
      }

      // 3. Explicit evidence_ids / source_unit_ids attached to THIS event
      const evIds = [
        ...(Array.isArray(ev.evidence_ids) ? ev.evidence_ids : []),
        ...(Array.isArray(ev.live_pdf_snapshot?.evidence_ids) ? ev.live_pdf_snapshot.evidence_ids : []),
        ...(ev.evidence_id ? [ev.evidence_id] : []),
      ];
      for (const eid of evIds) {
        const hit = poolById.get(String(eid).trim());
        if (hit) return { ...hit, hasDirectEvidence: true, locationOnly: false };
      }
      const unitIds = [
        ...(Array.isArray(ev.source_unit_ids) ? ev.source_unit_ids : []),
        ...(Array.isArray(ev.live_pdf_snapshot?.source_unit_ids) ? ev.live_pdf_snapshot.source_unit_ids : []),
        ...(ev.source_unit_id ? [ev.source_unit_id] : []),
      ];
      for (const uid of unitIds) {
        const hit = poolByUnitId.get(String(uid).trim());
        if (hit) return { ...hit, hasDirectEvidence: true, locationOnly: false };
      }

      // 4. Explicit page/location directly on THIS event (NEVER steal unrelated quotes/bboxes/figures from evidencePool!)
      const snapPages = Array.isArray(ev.live_pdf_snapshot?.pages) ? ev.live_pdf_snapshot.pages : [];
      const evPages = Array.isArray(ev.pages) ? ev.pages : [];
      const explicitPage = parseInt(
        ev.page_no ?? ev.page ?? ev.location_ref?.page ?? firstLocationCandidate?.page ?? evPages[0] ?? snapPages[0],
        10
      );
      if (Number.isSafeInteger(explicitPage) && explicitPage >= 1) {
        const locDocId = ev.catalog_id || ev.document_id || ev.doc_id
          || ev.location_ref?.document_id || firstLocationCandidate?.docId
          || ev.live_pdf_snapshot?.document_id || null;
        const locRawName = ev.doc_name || ev.document_name || ev.source_name
          || ev.location_ref?.doc_name || firstLocationCandidate?.docName || null;
        const locDocName = resolveDisplayDocName(locRawName, locDocId);
        const ownQuote = String(ev.quote || "").replace(/\s+/g, " ").trim();
        const ownBbox = Array.isArray(ev.bbox) && ev.bbox.length >= 4 ? ev.bbox : null;
        const hasOwnEvidence = Boolean(ownQuote || ownBbox);
        return {
          evidenceId: null,
          sourceUnitId: null,
          page: explicitPage,
          docId: locDocId ? String(locDocId) : null,
          docKey: canonicalMotionDocKey({ catalog_id: locDocId, doc_id: locDocId, doc_name: locDocName }) || "unknown",
          docName: locDocName,
          quote: ownQuote,
          bbox: ownBbox,
          isFigure: false,
          hasDirectEvidence: hasOwnEvidence,
          locationOnly: !hasOwnEvidence,
          verificationState: "retrieved",
          raw: ev,
        };
      }

      // 5. Fact-Checker's own per-event verdict IDs (NEVER leak end-of-run runData.verified_claims onto earlier rounds!)
      if (roleKey === "fact_checker") {
        const ownClaimVerifs = Array.isArray(ev.claim_verifications)
          ? ev.claim_verifications
          : (Array.isArray(ev.live_pdf_snapshot?.claim_verifications) ? ev.live_pdf_snapshot.claim_verifications : []);
        const ownClaimMap = resolveEvidenceVerdictMapFromClaims(ownClaimVerifs);
        const ownVerifiedClaims = Array.isArray(ev.verified_claims) ? ev.verified_claims : [];
        const ownRejectedClaims = Array.isArray(ev.rejected_claims) ? ev.rejected_claims : [];
        const ownClaimSets = collectClaimEvidenceSets([...ownVerifiedClaims, ...ownRejectedClaims]);
        const ownVerEvIds = [
          ...(Array.isArray(ev.verified_evidence_ids) ? ev.verified_evidence_ids : []),
          ...(Array.isArray(ev.live_pdf_snapshot?.verified_evidence_ids) ? ev.live_pdf_snapshot.verified_evidence_ids : []),
        ].map(v => String(v || "").trim()).filter(Boolean);
        const ownRejEvIds = [
          ...(Array.isArray(ev.rejected_evidence_ids) ? ev.rejected_evidence_ids : []),
          ...(Array.isArray(ev.live_pdf_snapshot?.rejected_evidence_ids) ? ev.live_pdf_snapshot.rejected_evidence_ids : []),
        ].map(v => String(v || "").trim()).filter(Boolean);
        const ownVerUnitIds = [
          ...(Array.isArray(ev.verified_unit_ids) ? ev.verified_unit_ids : []),
          ...(Array.isArray(ev.live_pdf_snapshot?.verified_unit_ids) ? ev.live_pdf_snapshot.verified_unit_ids : []),
        ].map(v => String(v || "").trim()).filter(Boolean);
        const ownRejUnitIds = [
          ...(Array.isArray(ev.rejected_unit_ids) ? ev.rejected_unit_ids : []),
          ...(Array.isArray(ev.live_pdf_snapshot?.rejected_unit_ids) ? ev.live_pdf_snapshot.rejected_unit_ids : []),
        ].map(v => String(v || "").trim()).filter(Boolean);

        const ownEvCandidates = [
          ...ownVerEvIds.map(id => ({ id, state: "verified" })),
          ...ownRejEvIds.map(id => ({ id, state: "rejected" })),
          ...Array.from(ownClaimMap.entries()).map(([id, info]) => ({ id, state: info?.verificationState || "retrieved" })),
          ...Array.from(ownClaimSets.evIds).map(id => ({ id, state: null })),
        ];
        for (const cand of ownEvCandidates) {
          const hit = poolById.get(cand.id) || poolByUnitId.get(cand.id);
          if (hit) {
            return {
              ...hit,
              hasDirectEvidence: true,
              locationOnly: false,
              verificationState: cand.state || hit.verificationState || "retrieved",
            };
          }
        }
        const ownUnitCandidates = [
          ...ownVerUnitIds.map(id => ({ id, state: "verified" })),
          ...ownRejUnitIds.map(id => ({ id, state: "rejected" })),
          ...Array.from(ownClaimSets.unitIds).map(id => ({ id, state: null })),
        ];
        for (const cand of ownUnitCandidates) {
          const hit = poolByUnitId.get(cand.id);
          if (hit) {
            return {
              ...hit,
              hasDirectEvidence: true,
              locationOnly: false,
              verificationState: cand.state || hit.verificationState || "retrieved",
            };
          }
        }
      }

      // 6. Writer / citation_audit's own references
      if (roleKey === "writer") {
        const ownRefs = Array.isArray(ev.citation_audit?.references)
          ? ev.citation_audit.references
          : (Array.isArray(ev.references) ? ev.references : citationRefs);
        for (const r of ownRefs) {
          const hit = normalizeTargetCandidate(r);
          if (hit) return hit;
        }
      }

      // No verified binding for this event -> return null (NEVER assign an unrelated document/page!)
      return null;
    }

    function resolveStepSources(ev, evHit) {
      const out = [];
      const seen = new Set();
      const pushSource = ({ page, docId = null, docName = null, quote = "", bbox = null, verificationState = "retrieved" }) => {
        const p = parseInt(page, 10);
        if (!Number.isSafeInteger(p) || p < 1) return;
        const cleanId = docId ? String(docId).trim() : null;
        const resolvedName = resolveDisplayDocName(docName, cleanId);
        const dKey = canonicalMotionDocKey({ docId: cleanId, docName: resolvedName }) || "_single";
        const dpKey = `${dKey}:${p}`;
        if (seen.has(dpKey)) return;
        seen.add(dpKey);
        const label = formatDocPageLabel(resolvedName, cleanId, p, { includeDocName: Boolean(resolvedName || cleanId) });
        out.push({
          label,
          page: p,
          docId: cleanId,
          docName: resolvedName,
          quote: String(quote || "").trim(),
          bbox: Array.isArray(bbox) && bbox.length >= 4 ? bbox : null,
          verificationState: verificationState || "retrieved",
        });
      };

      const targetLists = [
        ...(Array.isArray(ev?.evidence_refs) ? ev.evidence_refs : []),
        ...(Array.isArray(ev?.targets) ? ev.targets : []),
        ...(Array.isArray(ev?.live_pdf_snapshot?.targets) ? ev.live_pdf_snapshot.targets : []),
        ...(Array.isArray(ev?.citation_audit?.references) ? ev.citation_audit.references : []),
        ...(Array.isArray(ev?.references) ? ev.references : []),
      ];
      for (const t of targetLists) {
        if (!t || typeof t !== "object") continue;
        const eid = String(t.evidence_id || t.id || "").trim();
        const uid = String(t.source_unit_id || t.unit_id || "").trim();
        const fromPool = (eid && poolById.get(eid)) || (uid && poolByUnitId.get(uid)) || null;
        pushSource({
          page: t.page ?? t.page_no ?? t.page_number ?? fromPool?.page,
          docId: t.catalog_id || t.document_id || t.doc_id || fromPool?.docId || null,
          docName: t.doc_name || t.source_name || t.document_name || fromPool?.docName || null,
          quote: t.quote || t.text || fromPool?.quote || "",
          bbox: t.bbox || fromPool?.bbox || null,
          verificationState: t.verification_state || fromPool?.verificationState || "retrieved",
        });
      }

      const ownClaimsSets = collectClaimEvidenceSets([
        ...(Array.isArray(ev?.claims) ? ev.claims : []),
        ...(Array.isArray(ev?.verified_claims) ? ev.verified_claims : []),
        ...(Array.isArray(ev?.rejected_claims) ? ev.rejected_claims : []),
      ]);
      const ownClaimVerifs = Array.isArray(ev?.claim_verifications)
        ? ev.claim_verifications
        : (Array.isArray(ev?.live_pdf_snapshot?.claim_verifications) ? ev.live_pdf_snapshot.claim_verifications : []);
      const ownClaimMap = resolveEvidenceVerdictMapFromClaims(ownClaimVerifs);

      const evIds = [
        ...(Array.isArray(ev?.evidence_ids) ? ev.evidence_ids : []),
        ...(Array.isArray(ev?.live_pdf_snapshot?.evidence_ids) ? ev.live_pdf_snapshot.evidence_ids : []),
        ...(Array.isArray(ev?.verified_evidence_ids) ? ev.verified_evidence_ids : []),
        ...(Array.isArray(ev?.rejected_evidence_ids) ? ev.rejected_evidence_ids : []),
        ...(Array.isArray(ev?.live_pdf_snapshot?.verified_evidence_ids) ? ev.live_pdf_snapshot.verified_evidence_ids : []),
        ...(Array.isArray(ev?.live_pdf_snapshot?.rejected_evidence_ids) ? ev.live_pdf_snapshot.rejected_evidence_ids : []),
        ...Array.from(ownClaimsSets.evIds),
        ...Array.from(ownClaimMap.keys()),
        ...(ev?.evidence_id ? [ev.evidence_id] : []),
      ];
      for (const eid of evIds) {
        const cleanEid = String(eid || "").trim();
        if (!cleanEid) continue;
        const hit = poolById.get(cleanEid) || poolByUnitId.get(cleanEid);
        if (hit) pushSource(hit);
      }
      const unitIds = [
        ...(Array.isArray(ev?.source_unit_ids) ? ev.source_unit_ids : []),
        ...(Array.isArray(ev?.live_pdf_snapshot?.source_unit_ids) ? ev.live_pdf_snapshot.source_unit_ids : []),
        ...(Array.isArray(ev?.verified_unit_ids) ? ev.verified_unit_ids : []),
        ...(Array.isArray(ev?.rejected_unit_ids) ? ev.rejected_unit_ids : []),
        ...(Array.isArray(ev?.live_pdf_snapshot?.verified_unit_ids) ? ev.live_pdf_snapshot.verified_unit_ids : []),
        ...(Array.isArray(ev?.live_pdf_snapshot?.rejected_unit_ids) ? ev.live_pdf_snapshot.rejected_unit_ids : []),
        ...Array.from(ownClaimsSets.unitIds),
        ...(ev?.source_unit_id ? [ev.source_unit_id] : []),
      ];
      for (const uid of unitIds) {
        const cleanUid = String(uid || "").trim();
        if (!cleanUid) continue;
        const hit = poolByUnitId.get(cleanUid);
        if (hit) pushSource(hit);
      }

      if (ev?.location_ref?.page) {
        pushSource({
          page: ev.location_ref.page,
          docId: ev.location_ref.document_id || ev.document_id || null,
          docName: ev.location_ref.doc_name || ev.document_name || null,
        });
      }

      // Structured (doc, page) pairs already collected from targets/IDs/claims/location_ref -> NEVER invent cross-PDF chips from bare snapshot.pages!
      const hasStructuredPairSources = out.length > 0;
      if (evHit && evHit.page && (evHit.hasDirectEvidence || evHit.docId || evHit.docName || isSingleDocRun)) {
        pushSource(evHit);
      }

      if (!hasStructuredPairSources) {
        const pageList = [
          ...(Array.isArray(ev?.pages) ? ev.pages : []),
          ...(Array.isArray(ev?.live_pdf_snapshot?.pages) ? ev.live_pdf_snapshot.pages : []),
        ];
        if (pageList.length > 0) {
          // Only infer chips from bare `pages` when a SINGLE unambiguous document source is known!
          const candidateDocKeys = new Set();
          const addDocCandidate = (id, name) => {
            const k = canonicalMotionDocKey({ docId: id, docName: name });
            if (k) candidateDocKeys.add(k);
          };
          if (Array.isArray(ev?.document_ids)) ev.document_ids.forEach(d => addDocCandidate(d, null));
          if (Array.isArray(ev?.live_pdf_snapshot?.document_ids)) ev.live_pdf_snapshot.document_ids.forEach(d => addDocCandidate(d, null));
          if (Array.isArray(ev?.dispatched_tasks)) ev.dispatched_tasks.forEach(t => addDocCandidate(t?.document_id || t?.target_doc, t?.doc_name));
          if (Array.isArray(ev?.live_pdf_snapshot?.dispatched_tasks)) ev.live_pdf_snapshot.dispatched_tasks.forEach(t => addDocCandidate(t?.document_id || t?.target_doc, t?.doc_name));

          const explicitDocId = ev?.catalog_id || ev?.document_id || ev?.doc_id || ev?.live_pdf_snapshot?.document_id || null;
          const explicitDocName = ev?.doc_name || ev?.document_name || ev?.source_name || ev?.live_pdf_snapshot?.doc_name || null;
          addDocCandidate(explicitDocId, explicitDocName);

          const singleDocFallbackId = (!explicitDocId && !explicitDocName && isSingleDocRun)
            ? (Array.from(docNameById.keys())[0] || null)
            : null;
          const singleDocFallbackName = (!explicitDocId && !explicitDocName && isSingleDocRun)
            ? (docsSet.size === 1 ? Array.from(docsSet)[0] : null)
            : null;
          const uniqueDocId = explicitDocId || singleDocFallbackId;
          const uniqueDocName = explicitDocName || singleDocFallbackName;
          const hasUniqueSource = candidateDocKeys.size <= 1 && Boolean(uniqueDocId || uniqueDocName || isSingleDocRun);

          if (hasUniqueSource) {
            for (const pg of pageList) {
              pushSource({
                page: pg,
                docId: uniqueDocId,
                docName: uniqueDocName,
              });
            }
          }
        }
      }
      return out.slice(0, 6);
    }

    for (let i = 0; i < rawTraces.length; i++) {
      const ev = rawTraces[i];
      const rawAction = String(ev.action || "").trim();
      const lowAction = rawAction.toLowerCase();
      if (!rawAction || IGNORED_TELEMETRY_ACTIONS.has(lowAction)) continue;

      if (Number.isInteger(ev.round_index) && ev.round_index >= 0) {
        currentRound = ev.round_index + 1;
      }

      // 1. Supervisor Planner (Station 0)
      if (
        rawAction.includes("Phân tích mục tiêu") ||
        ev.stage === "Thought" ||
        String(ev.node || "").toLowerCase().includes("planner") ||
        String(ev.agent || "").toLowerCase().includes("planner")
      ) {
        const sq = Array.isArray(ev.sub_queries) ? ev.sub_queries.map(String) : plannerSubQueries;
        const detailsParts = [];
        if (ev.intent) detailsParts.push(`Ý định: ${ev.intent}`);
        if (ev.complexity) detailsParts.push(`Độ phức tạp: ${ev.complexity}`);
        if (sq.length > 0) detailsParts.push(`Sub-queries (${sq.length}): ${sq.join(" | ")}`);
        if (ev.alpha !== undefined || ev.top_k !== undefined) {
          detailsParts.push(`Hybrid alpha=${ev.alpha ?? "auto"}, top_k=${ev.top_k ?? "auto"}`);
        }

        steps.push({
          step: steps.length + 1,
          station: "0",
          agentKey: "supervisor",
          agentLabel: "Supervisor • Planner",
          action: rawAction,
          activitySource: "actual",
          title: truncate(rawAction, 96),
          duration: formatDurationLabel(ev, prevIncludedTrace),
          model: String(ev.planning_source || servedModels.supervisor || runMode || "SupervisorPlanner"),
          tools: sq.length > 0 ? `Phân rã ${sq.length} sub-queries` : "Query Analysis",
          excerpt: detailsParts.join("\n") || truncate(runData.question || rawAction, 220),
          roundIndex: currentRound,
          subQueries: sq,
          intent: ev.intent || plannerIntent,
          complexity: ev.complexity || plannerComplexity,
          pdfPage: null,
          pdfDocId: null,
          pdfDocName: null,
          evidenceId: null,
          quote: null,
          handoff: null,
          handoffKind: null,
          handoffFrom: null,
          handoffTo: null,
          handoffFromRole: null,
          handoffToRole: null,
          isP2P: false,
          dispatchTarget: null,
          parallelBranches: 1,
          supportCount: null,
          rejectCount: null,
        });
        prevIncludedTrace = ev;
        continue;
      }

      // 2. Normalized Agent Handoff & Peer-to-Peer Events (`agent_handoff` + `peer_*`)
      const normHandoff = normalizeP2PEvent(ev);
      if (normHandoff) {
        const fromRole = normHandoff.sender;
        const toRole = normHandoff.recipient;
        const hKind = extractHandoffKind(fromRole, toRole, ev.reason);
        const fromProfile = AGENT_PROFILES[fromRole] || AGENT_PROFILES.fact_checker;
        const toProfile = AGENT_PROFILES[toRole] || AGENT_PROFILES.retrieval;

        // Deduplicate paired peer_offer_accepted -> peer_handoff_executed -> agent_handoff(peer_direct) with same offer/signature
        const prevStep = steps[steps.length - 1];
        if (
          prevStep &&
          prevStep.handoff &&
          normHandoff.shouldDrawArc &&
          prevStep.handoff.shouldDrawArc &&
          prevStep.handoff.sender === fromRole &&
          prevStep.handoff.recipient === toRole &&
          (
            (normHandoff.offerId && prevStep.handoff.offerId === normHandoff.offerId) ||
            (normHandoff.signature && prevStep.handoff.signature === normHandoff.signature) ||
            (prevStep.isP2P && normHandoff.isP2P)
          )
        ) {
          if (lowAction === "peer_handoff_executed" || prevStep.handoff.status !== "executed") {
            prevStep.action = rawAction;
            prevStep.handoff = { ...prevStep.handoff, ...normHandoff, isP2P: prevStep.isP2P || normHandoff.isP2P };
            prevStep.isP2P = Boolean(prevStep.handoff.isP2P && prevStep.handoff.shouldDrawArc);
            prevStep.title = humanizeActionTitle(rawAction, ev);
          }
          continue;
        }

        if (normHandoff.shouldDrawArc && hKind && Object.prototype.hasOwnProperty.call(handoffCounts, hKind)) {
          handoffCounts[hKind] += 1;
        }
        const evHit = resolveEvidenceForEvent(ev, fromRole);
        const statusLabels = {
          offered: "Đề xuất P2P (chờ phản hồi)",
          accepted: "P2P đã chấp nhận",
          executed: normHandoff.isP2P ? "P2P đã thực thi" : "Chuyển giao trực tiếp",
          rejected: "P2P bị từ chối (chuyển về Supervisor)",
          escalated: "P2P leo thang về Supervisor Hub",
        };

        steps.push({
          step: steps.length + 1,
          station: normHandoff.shouldDrawArc ? roleToStation(toRole) : roleToStation(fromRole),
          agentKey: fromRole,
          agentLabel: normHandoff.shouldDrawArc
            ? `${fromProfile.label} ⇢ ${toProfile.label}`
            : `${fromProfile.label} • ${statusLabels[normHandoff.status] || "P2P"}`,
          action: rawAction,
          activitySource: "actual",
          title: humanizeActionTitle(rawAction, ev),
          duration: formatDurationLabel(ev, prevIncludedTrace),
          model: inferEngineLabel(ev, servedModels, runMode),
          tools: `${normHandoff.isP2P ? "P2P" : "Handoff"} (${normHandoff.status}): ${hKind || ev.reason || "coordination"}`,
          excerpt: [
            `Trạng thái: ${statusLabels[normHandoff.status] || normHandoff.status}`,
            ev.reason ? `Lý do: ${ev.reason}` : "",
            ev.focus ? `Trọng tâm: ${typeof ev.focus === "string" ? ev.focus : JSON.stringify(ev.focus)}` : "",
            ev.message ? String(ev.message) : "",
          ].filter(Boolean).join("\n") || `Trao đổi ${fromProfile.label} → ${toProfile.label}.`,
          roundIndex: currentRound,
          handoff: normHandoff,
          handoffKind: normHandoff.shouldDrawArc ? hKind : null,
          handoffFrom: normHandoff.shouldDrawArc ? roleToStation(fromRole) : null,
          handoffTo: normHandoff.shouldDrawArc ? roleToStation(toRole) : null,
          handoffFromRole: normHandoff.shouldDrawArc ? fromRole : null,
          handoffToRole: normHandoff.shouldDrawArc ? toRole : null,
          isP2P: Boolean(normHandoff.isP2P && normHandoff.shouldDrawArc),
          dispatchTarget: null,
          parallelBranches: 1,
          pdfPage: evHit?.page || null,
          pdfDocId: evHit?.docId || null,
          pdfDocName: evHit?.docName || null,
          evidenceId: evHit?.evidenceId || null,
          quote: evHit?.quote || null,
          evidenceBbox: evHit?.bbox || null,
          supportCount: fromRole === "fact_checker"
            ? ((ev.support_count !== null && ev.support_count !== undefined && ev.support_count !== "" && Number.isFinite(Number(ev.support_count)))
                ? Number(ev.support_count)
                : ((ev.stats?.support_count ?? ev.live_pdf_snapshot?.stats?.support_count) !== undefined
                    ? Number(ev.stats?.support_count ?? ev.live_pdf_snapshot?.stats?.support_count)
                    : null))
            : null,
          rejectCount: fromRole === "fact_checker"
            ? ((ev.reject_count !== null && ev.reject_count !== undefined && ev.reject_count !== "" && Number.isFinite(Number(ev.reject_count)))
                ? Number(ev.reject_count)
                : ((ev.stats?.reject_count ?? ev.live_pdf_snapshot?.stats?.reject_count) !== undefined
                    ? Number(ev.stats?.reject_count ?? ev.live_pdf_snapshot?.stats?.reject_count)
                    : null))
            : null,
        });
        prevIncludedTrace = ev;
        continue;
      }

      // Skip redundant handoff_received / outcome if immediately preceded by same handoff (keep timeline crisp)
      if (lowAction === "agent_handoff_received" || lowAction === "handoff_outcome_recorded") {
        const last = steps[steps.length - 1];
        if (last && last.handoffKind) {
          if (ev.outcome_status) {
            last.excerpt = `${last.excerpt}\nTrạng thái tiếp nhận: ${ev.outcome_status}`;
          }
          continue;
        }
      }

      // 3. Supervisor Hub Dispatch / Gatekeeper
      if (lowAction === "supervisor_hub_dispatched" || lowAction === "supervisor_decision_evaluated") {
        const rawNextNode = String(ev.next_node || ev.target_agent || "").trim().toLowerCase();
        const targetRole = normalizeRoleKey(ev.next_role || ev.target_agent || ev.next_node);
        const writerAlreadyRan = steps.some(s => s.station === "5" || s.agentKey === "writer");
        const isTerminalClose =
          rawNextNode === "__end__" ||
          rawNextNode === "end" ||
          rawNextNode === "finish" ||
          (!targetRole && writerAlreadyRan);
        // Do NOT append a redundant internal LangGraph `__end__` router step after Writer already finalized the report!
        if (isTerminalClose && writerAlreadyRan) {
          continue;
        }
        const targetStation = targetRole ? roleToStation(targetRole) : (isTerminalClose ? "5" : "1");
        const targetProfile = AGENT_PROFILES[targetRole] || null;
        const last = steps[steps.length - 1];
        // Deduplicate consecutive dispatches to the exact same station
        if (last && last.station === "hub" && last.dispatchTarget === targetStation) {
          continue;
        }
        const prevEvStep = [...steps].reverse().find(s => s.pdfPage);
        const reasonStr = humanizeReasonText(ev.reason || ev.proposed_action || ev.policy_source || "Điều phối bước tiếp theo");
        steps.push({
          step: steps.length + 1,
          station: "hub",
          agentKey: "supervisor",
          agentLabel: lowAction === "supervisor_decision_evaluated" ? "Supervisor • Gatekeeper" : "Supervisor • Hub",
          action: rawAction,
          activitySource: "actual",
          title: isTerminalClose
            ? "Hoàn tất điều phối phiên nghiên cứu"
            : (targetProfile
              ? `Điều phối → ${targetProfile.label}: ${truncate(reasonStr, 54)}`
              : humanizeActionTitle(rawAction, ev)),
          duration: formatDurationLabel(ev, prevIncludedTrace),
          model: String(ev.policy_source || "SupervisorHub"),
          tools: ev.next_node ? `Route → ${ev.next_node}` : `Vòng ${currentRound}`,
          excerpt: [
            targetProfile ? `Đích điều phối: ${targetProfile.label} (${stationDisplayLabel(targetStation)})` : "",
            ev.reason ? `Lý do: ${ev.reason}` : "",
            ev.proposed_action ? `Đề xuất: ${ev.proposed_action} (${ev.proposed_status || "approved"})` : "",
            ev.budget_category ? `Ngân sách: ${ev.budget_category}` : "",
          ].filter(Boolean).join("\n") || "Trung tâm Điều phối định tuyến trạng thái đồ thị.",
          roundIndex: currentRound,
          dispatchTarget: targetStation,
          dispatchRole: targetRole || null,
          keepCurrentPdfView: isTerminalClose || !prevEvStep,
          handoff: null,
          handoffKind: null,
          handoffFrom: null,
          handoffTo: null,
          handoffFromRole: null,
          handoffToRole: null,
          isP2P: false,
          parallelBranches: 1,
          pdfPage: isTerminalClose ? (prevEvStep?.pdfPage || null) : null,
          pdfDocId: isTerminalClose ? (prevEvStep?.pdfDocId || null) : null,
          pdfDocName: isTerminalClose ? (prevEvStep?.pdfDocName || null) : null,
          evidenceId: null,
          quote: null,
          supportCount: null,
          rejectCount: null,
        });
        prevIncludedTrace = ev;
        continue;
      }

      // 4. Scout / Retrieval / Parallel DAG (Station 1)
      const detectedRole =
        normalizeRoleKey(ev.agent) ||
        normalizeRoleKey(ev.node) ||
        normalizeRoleKey(rawAction) ||
        "supervisor";

      if (detectedRole === "scout" || detectedRole === "retrieval") {
        const branches = Math.max(
          1,
          Number(ev.branch_count || ev.total_tasks || ev.completed_branches || (Array.isArray(ev.child_task_ids) ? ev.child_task_ids.length : 0) || 1)
        );
        const evHit = resolveEvidenceForEvent(ev, detectedRole);
        const isParallel = branches > 1 || lowAction.includes("parallel") || lowAction.includes("dag");
        const detailText = typeof ev.details === "string"
          ? ev.details
          : (ev.details && typeof ev.details === "object" ? JSON.stringify(ev.details) : "");

        steps.push({
          step: steps.length + 1,
          station: "1",
          agentKey: detectedRole,
          agentLabel: detectedRole === "scout" ? "Scout" : (isParallel ? `Retrieval ×${branches}` : "Retrieval"),
          action: rawAction,
          activitySource: "actual",
          title: humanizeActionTitle(rawAction, ev),
          duration: formatDurationLabel(ev, prevIncludedTrace),
          model: inferEngineLabel(ev, servedModels, runMode),
          tools: detectedRole === "scout"
            ? (lowAction === "bypass_discovery" ? "Kho tài liệu cục bộ" : "ArXiv / CrossRef / OpenAlex Scout")
            : (isParallel ? `DAG Song song (${branches} nhánh) • BM25 + Dense + RRF` : "Hybrid Retrieval (BM25 + Dense + RRF)"),
          excerpt: [
            detailText,
            documents.length > 0 ? `Tài liệu: ${documents.slice(0, 3).join(", ")}` : "",
            evHit?.quote
              ? `Đoạn truy hồi (${formatDocPageLabel(evHit.docName, evHit.docId, evHit.page, { includeDocName: !isSingleDocRun })}): "${truncate(evHit.quote, 140)}"`
              : (detectedRole === "retrieval" ? "Đang xử lý evidence trong phạm vi tài liệu." : ""),
          ].filter(Boolean).join("\n") || humanizeActionTitle(rawAction, ev),
          roundIndex: currentRound,
          parallelBranches: isParallel ? Math.min(3, Math.max(2, branches)) : 1,
          subQueries: plannerSubQueries,
          pdfPage: evHit?.page || null,
          pdfDocId: evHit?.docId || null,
          pdfDocName: evHit?.docName || null,
          evidenceId: evHit?.evidenceId || null,
          quote: evHit?.quote || null,
          evidenceBbox: evHit?.bbox || null,
          verificationState: evHit?.verificationState || "retrieved",
          handoff: null,
          handoffKind: null,
          handoffFrom: null,
          handoffTo: null,
          handoffFromRole: null,
          handoffToRole: null,
          isP2P: false,
          dispatchTarget: null,
          supportCount: null,
          rejectCount: null,
        });
        prevIncludedTrace = ev;
        continue;
      }

      // 5. Reader & Vision / Figure / Equation OCR (Station 2)
      if (detectedRole === "reader") {
        const evFigures = Array.isArray(ev.figures) ? ev.figures : [];
        const evHit = resolveEvidenceForEvent(ev, "reader");
        const isEq = lowAction.includes("equation");
        const isFig = lowAction.includes("figure") || evFigures.length > 0;
        const detailText = typeof ev.details === "string" ? ev.details : "";
        const hasDirectEv = Boolean(
          evHit &&
          evHit.hasDirectEvidence !== false &&
          (evHit.quote || evHit.bbox || evHit.isFigure || evHit.evidenceId || evHit.sourceUnitId)
        );
        const isLocOnly = Boolean(evHit?.page && !hasDirectEv);
        const stepSources = resolveStepSources(ev, evHit);
        const readerLocLabel = evHit?.page
          ? formatDocPageLabel(evHit.docName, evHit.docId, evHit.page, { includeDocName: !isSingleDocRun || Boolean(evHit.docName) })
          : "";

        steps.push({
          step: steps.length + 1,
          station: "2",
          agentKey: "reader",
          agentLabel: isEq ? "Reader • Equation OCR" : (isFig ? "Reader • Figure Vision" : "Reader"),
          action: rawAction,
          activitySource: "actual",
          title: humanizeActionTitle(rawAction, ev),
          duration: formatDurationLabel(ev, prevIncludedTrace),
          model: inferEngineLabel(ev, servedModels, runMode),
          tools: isEq ? "Vision Equation OCR" : (isFig ? (evFigures.length > 0 ? `Figure Extraction (${evFigures.length})` : "Figure Vision") : "PyMuPDF Layout & Table Parser"),
          excerpt: [
            detailText,
            evHit?.page
              ? (isLocOnly ? `Mở trang ${readerLocLabel} (định vị trang, chưa có vùng trích đoạn).` : `Nguồn PDF đang đọc: ${readerLocLabel}`)
              : "Đang xử lý evidence từ tài liệu nguồn.",
            hasDirectEv && evHit?.quote ? `Trích đoạn: "${truncate(evHit.quote, 150)}"` : "",
          ].filter(Boolean).join("\n") || "Đọc hiểu văn bản, công thức và bảng biểu từ PDF gốc.",
          roundIndex: currentRound,
          isEquationOcr: isEq,
          isFigureReading: isFig,
          hasDirectEvidence: hasDirectEv,
          locationOnly: isLocOnly,
          sourceChips: stepSources,
          figureBox: (hasDirectEv && evHit?.isFigure && (isFig || evFigures.length > 0)) ? evHit.raw : null,
          pdfPage: evHit?.page || null,
          pdfDocId: evHit?.docId || null,
          pdfDocName: evHit?.docName || null,
          evidenceId: hasDirectEv ? (evHit?.evidenceId || null) : null,
          quote: hasDirectEv ? (evHit?.quote || null) : null,
          evidenceBbox: hasDirectEv ? (evHit?.bbox || null) : null,
          verificationState: hasDirectEv ? (evHit?.verificationState || "retrieved") : "retrieved",
          handoff: null,
          handoffKind: null,
          handoffFrom: null,
          handoffTo: null,
          handoffFromRole: null,
          handoffToRole: null,
          isP2P: false,
          dispatchTarget: null,
          parallelBranches: 1,
          supportCount: null,
          rejectCount: null,
        });
        prevIncludedTrace = ev;
        continue;
      }

      // 6. Summarizer & Inner Critic (Station 3)
      if (detectedRole === "summarizer") {
        const evDetailsObj = (ev.details && typeof ev.details === "object" && !Array.isArray(ev.details)) ? ev.details : null;
        const detailText = typeof ev.details === "string" ? ev.details : "";
        const snapStats = (ev.live_pdf_snapshot?.stats && typeof ev.live_pdf_snapshot.stats === "object")
          ? ev.live_pdf_snapshot.stats
          : ((ev.stats && typeof ev.stats === "object") ? ev.stats : null);
        const stepRound = Number.isInteger(ev.round_index) && ev.round_index >= 0
          ? ev.round_index + 1
          : (Number.isInteger(ev.live_pdf_snapshot?.round_index) && ev.live_pdf_snapshot.round_index >= 0
              ? ev.live_pdf_snapshot.round_index + 1
              : currentRound);
        const parseNonNegInt = (val) => {
          if (val === null || val === undefined || val === "") return null;
          const n = Number(val);
          return Number.isFinite(n) && n >= 0 ? Math.round(n) : null;
        };
        const approvedClaimsCount =
          parseNonNegInt(ev.approved_claims_count) ??
          parseNonNegInt(evDetailsObj?.approved_claims_count) ??
          parseNonNegInt(ev.claims_count) ??
          parseNonNegInt(evDetailsObj?.claims_count) ??
          parseNonNegInt(ev.candidate_claims_count) ??
          parseNonNegInt(evDetailsObj?.candidate_claims_count) ??
          (Array.isArray(ev.claims) ? ev.claims.length : null) ??
          parseNonNegInt(snapStats?.claims_count);
        const extractedClaimsCount =
          parseNonNegInt(ev.extracted_claims_count) ??
          parseNonNegInt(evDetailsObj?.extracted_claims_count);
        const stepClaimsCount = approvedClaimsCount !== null ? approvedClaimsCount : extractedClaimsCount;

        const evHit = resolveEvidenceForEvent(ev, "summarizer");
        const stepSources = resolveStepSources(ev, evHit);
        const rawStepPreview = (Array.isArray(ev.claims) && ev.claims[0])
          ? (typeof ev.claims[0] === "string" ? ev.claims[0] : (ev.claims[0].claim || ev.claims[0].text || ""))
          : (ev.claim_preview || evDetailsObj?.claim_preview || "");
        const claimPreview = rawStepPreview ? truncate(String(rawStepPreview), 140) : "";
        const hasDirectEv = Boolean(
          evHit &&
          evHit.hasDirectEvidence !== false &&
          (evHit.quote || evHit.bbox || evHit.evidenceId || evHit.sourceUnitId)
        );
        const claimsLine = stepClaimsCount !== null
          ? `Vòng ${stepRound}: Tổng hợp ${stepClaimsCount} luận điểm ứng viên${extractedClaimsCount !== null && extractedClaimsCount !== stepClaimsCount ? ` (lọc từ ${extractedClaimsCount})` : ""}.`
          : `Vòng ${stepRound}: Đang tổng hợp luận điểm từ chứng cứ của bước này.`;
        const sourcesLine = stepSources.length > 0
          ? `Nguồn PDF: ${stepSources.map(s => s.label).join(" • ")}`
          : "";

        steps.push({
          step: steps.length + 1,
          station: "3",
          agentKey: "summarizer",
          agentLabel: "Summarizer",
          action: rawAction,
          activitySource: "actual",
          title: humanizeActionTitle(rawAction, ev),
          duration: formatDurationLabel(ev, prevIncludedTrace),
          model: inferEngineLabel(ev, servedModels, runMode),
          tools: "Synthesis & Inner Critic",
          excerpt: [
            detailText,
            claimsLine,
            sourcesLine,
            claimPreview ? `Luận điểm bước này: "${claimPreview}"` : "",
          ].filter(Boolean).join("\n") || "Đúc kết luận điểm khoa học và tự phản biện Inner Critic.",
          roundIndex: stepRound,
          stepClaimsCount,
          extractedClaimsCount,
          sourceChips: stepSources,
          hasDirectEvidence: hasDirectEv,
          locationOnly: Boolean((evHit?.page || stepSources[0]?.page) && !hasDirectEv),
          pdfPage: evHit?.page || stepSources[0]?.page || null,
          pdfDocId: evHit?.docId || stepSources[0]?.docId || null,
          pdfDocName: evHit?.docName || stepSources[0]?.docName || null,
          evidenceId: hasDirectEv ? (evHit?.evidenceId || null) : null,
          quote: hasDirectEv ? (evHit?.quote || null) : null,
          evidenceBbox: hasDirectEv ? (evHit?.bbox || null) : null,
          verificationState: hasDirectEv ? (evHit?.verificationState || "retrieved") : "retrieved",
          handoff: null,
          handoffKind: null,
          handoffFrom: null,
          handoffTo: null,
          handoffFromRole: null,
          handoffToRole: null,
          isP2P: false,
          dispatchTarget: null,
          parallelBranches: 1,
          supportCount: null,
          rejectCount: null,
        });
        prevIncludedTrace = ev;
        continue;
      }

      // 7. Fact-Checker & NLI Verification (Station 4)
      if (detectedRole === "fact_checker") {
        const evDetailsObj = (ev.details && typeof ev.details === "object" && !Array.isArray(ev.details)) ? ev.details : null;
        const detailText = typeof ev.details === "string" ? ev.details : "";
        const evHit = resolveEvidenceForEvent(ev, "fact_checker");
        const stepSources = resolveStepSources(ev, evHit);
        const snapStats = (ev.live_pdf_snapshot?.stats && typeof ev.live_pdf_snapshot.stats === "object")
          ? ev.live_pdf_snapshot.stats
          : ((ev.stats && typeof ev.stats === "object") ? ev.stats : null);
        const stepRound = Number.isInteger(ev.round_index) && ev.round_index >= 0
          ? ev.round_index + 1
          : (Number.isInteger(ev.live_pdf_snapshot?.round_index) && ev.live_pdf_snapshot.round_index >= 0
              ? ev.live_pdf_snapshot.round_index + 1
              : currentRound);
        const parseNonNegInt = (val) => {
          if (val === null || val === undefined || val === "") return null;
          const n = Number(val);
          return Number.isFinite(n) && n >= 0 ? Math.round(n) : null;
        };
        const stepClaimVerifications = Array.isArray(ev.claim_verifications)
          ? ev.claim_verifications
          : (Array.isArray(ev.live_pdf_snapshot?.claim_verifications) ? ev.live_pdf_snapshot.claim_verifications : []);
        const stepClaimMap = resolveEvidenceVerdictMapFromClaims(stepClaimVerifications);
        const stepVerIds = [
          ...(Array.isArray(ev.verified_evidence_ids) ? ev.verified_evidence_ids : []),
          ...(Array.isArray(ev.verified_unit_ids) ? ev.verified_unit_ids : []),
          ...(Array.isArray(ev.live_pdf_snapshot?.verified_evidence_ids) ? ev.live_pdf_snapshot.verified_evidence_ids : []),
          ...(Array.isArray(ev.live_pdf_snapshot?.verified_unit_ids) ? ev.live_pdf_snapshot.verified_unit_ids : []),
        ].map(v => String(v || "").trim()).filter(Boolean);
        const stepRejIds = [
          ...(Array.isArray(ev.rejected_evidence_ids) ? ev.rejected_evidence_ids : []),
          ...(Array.isArray(ev.rejected_unit_ids) ? ev.rejected_unit_ids : []),
          ...(Array.isArray(ev.live_pdf_snapshot?.rejected_evidence_ids) ? ev.live_pdf_snapshot.rejected_evidence_ids : []),
          ...(Array.isArray(ev.live_pdf_snapshot?.rejected_unit_ids) ? ev.live_pdf_snapshot.rejected_unit_ids : []),
        ].map(v => String(v || "").trim()).filter(Boolean);

        // Strictly per-event / per-snapshot counts — NEVER leak end-of-run totals onto earlier rounds!
        let stepSupportCount =
          parseNonNegInt(ev.support_count) ??
          parseNonNegInt(evDetailsObj?.support_count) ??
          parseNonNegInt(evDetailsObj?.supported_count) ??
          parseNonNegInt(evDetailsObj?.verified_claims_count) ??
          parseNonNegInt(snapStats?.support_count) ??
          (Array.isArray(ev.verified_claims) ? ev.verified_claims.length : null);
        let stepRejectCount =
          parseNonNegInt(ev.reject_count) ??
          parseNonNegInt(evDetailsObj?.reject_count) ??
          parseNonNegInt(evDetailsObj?.rejected_count) ??
          parseNonNegInt(evDetailsObj?.rejected_claims_count) ??
          parseNonNegInt(snapStats?.reject_count) ??
          (Array.isArray(ev.rejected_claims) ? ev.rejected_claims.length : null);
        if (stepSupportCount === null && stepRejectCount === null && stepClaimVerifications.length > 0) {
          let supFromClaims = 0;
          let rejFromClaims = 0;
          for (const cv of stepClaimVerifications) {
            const rawV = String(cv?.verdict || "").trim().toUpperCase();
            if (rawV === "SUPPORT" || rawV === "SUPPORTED" || rawV === "VERIFIED") supFromClaims += 1;
            else if (rawV === "CONTRADICT" || rawV === "REJECT" || rawV === "REJECTED") rejFromClaims += 1;
          }
          stepSupportCount = supFromClaims;
          stepRejectCount = rejFromClaims;
        }
        const hasStepCounts = stepSupportCount !== null || stepRejectCount !== null;

        const hasDirectEv = Boolean(
          evHit &&
          evHit.hasDirectEvidence !== false &&
          (evHit.quote || evHit.bbox || evHit.evidenceId || evHit.sourceUnitId)
        );
        const stepVerSet = new Set(stepVerIds);
        const stepRejSet = new Set(stepRejIds);
        const hitEvId = String(evHit?.evidenceId || "").trim();
        const hitUnitId = String(evHit?.sourceUnitId || "").trim();
        const hitClaimVerdict = (hitEvId && stepClaimMap.get(hitEvId)) || (hitUnitId && stepClaimMap.get(hitUnitId)) || null;
        const rawOwnTargetState = String(evHit?.raw?.verification_state || "").trim().toLowerCase();
        let evHitState = "retrieved";
        if (hasDirectEv) {
          if (hitClaimVerdict?.verificationState) {
            evHitState = hitClaimVerdict.verificationState;
          } else if ((hitEvId && stepRejSet.has(hitEvId)) || (hitUnitId && stepRejSet.has(hitUnitId))) {
            evHitState = "rejected";
          } else if ((hitEvId && stepVerSet.has(hitEvId)) || (hitUnitId && stepVerSet.has(hitUnitId))) {
            evHitState = "verified";
          } else if (["verified", "rejected", "cited"].includes(rawOwnTargetState)) {
            evHitState = rawOwnTargetState;
          }
        }

        const verdictLine = hasStepCounts
          ? `Vòng ${stepRound}: Kết quả thẩm định thực tế: SUPPORT(${stepSupportCount ?? 0}) • REJECT(${stepRejectCount ?? 0})`
          : `Vòng ${stepRound}: Chưa có kết quả verdict NLI ở bước này.`;

        steps.push({
          step: steps.length + 1,
          station: "4",
          agentKey: "fact_checker",
          agentLabel: "Fact-Checker",
          action: rawAction,
          activitySource: "actual",
          title: humanizeActionTitle(rawAction, ev),
          duration: formatDurationLabel(ev, prevIncludedTrace),
          model: inferEngineLabel(ev, servedModels, runMode),
          tools: "Cross-NLI Verification",
          excerpt: [
            detailText,
            verdictLine,
            hasDirectEv && evHit?.quote
              ? `Đối chiếu ${formatDocPageLabel(evHit.docName, evHit.docId, evHit.page, { includeDocName: !isSingleDocRun })}: "${truncate(evHit.quote, 130)}"`
              : "Đang xử lý evidence cho bước thẩm định NLI.",
          ].filter(Boolean).join("\n"),
          roundIndex: stepRound,
          hasDirectEvidence: hasDirectEv,
          locationOnly: Boolean(evHit?.page && !hasDirectEv),
          sourceChips: stepSources,
          pdfPage: evHit?.page || null,
          pdfDocId: evHit?.docId || null,
          pdfDocName: evHit?.docName || null,
          evidenceId: hasDirectEv ? (evHit?.evidenceId || null) : null,
          quote: hasDirectEv ? (evHit?.quote || null) : null,
          evidenceBbox: hasDirectEv ? (evHit?.bbox || null) : null,
          verificationState: evHitState,
          verifiedEvidenceIds: stepVerIds,
          rejectedEvidenceIds: stepRejIds,
          claimVerifications: stepClaimVerifications,
          handoff: null,
          handoffKind: null,
          handoffFrom: null,
          handoffTo: null,
          handoffFromRole: null,
          handoffToRole: null,
          isP2P: false,
          dispatchTarget: null,
          parallelBranches: 1,
          supportCount: stepSupportCount,
          rejectCount: stepRejectCount,
        });
        prevIncludedTrace = ev;
        continue;
      }

      // 8. Writer, Citation Audit & PublicationGate (Station 5)
      if (detectedRole === "writer" || lowAction === "citation_audit" || lowAction === "publication_gate_applied" || lowAction === "run_outcome") {
        const stepAnswerStatus = String(ev.answer_status || answerStatus || "").trim();
        const stepPubLabel = formatPublicationStatus(stepAnswerStatus);
        // Avoid adding duplicate run_outcome right after publication_gate/writer
        if (lowAction === "run_outcome" && steps.length > 0 && steps[steps.length - 1].station === "5") {
          steps[steps.length - 1].answerStatus = stepAnswerStatus || steps[steps.length - 1].answerStatus;
          steps[steps.length - 1].publicationStatus = stepAnswerStatus || steps[steps.length - 1].publicationStatus;
          steps[steps.length - 1].publicationStatusLabel = stepPubLabel || steps[steps.length - 1].publicationStatusLabel;
          steps[steps.length - 1].verificationStatus = verificationStatus || steps[steps.length - 1].verificationStatus;
          continue;
        }
        const evHit = resolveEvidenceForEvent(ev, "writer");
        const stepSources = resolveStepSources(ev, evHit);
        const hasDirectEv = Boolean(
          evHit &&
          evHit.hasDirectEvidence !== false &&
          (evHit.quote || evHit.bbox || evHit.evidenceId || evHit.sourceUnitId)
        );
        const refPage = evHit?.page || null;
        const resolvedQuote = hasDirectEv ? (evHit?.quote || null) : null;
        const detailText = typeof ev.details === "string" ? ev.details : "";
        const ownAuditRefs = Array.isArray(ev.citation_audit?.references)
          ? ev.citation_audit.references
          : (Array.isArray(ev.references) ? ev.references : null);
        const stepCitationCount = lowAction === "citation_audit"
          ? (ownAuditRefs !== null ? ownAuditRefs.length : (hasCitationAudit ? citationRefs.length : 0))
          : runCitationCount;
        const gateInfo = lowAction === "publication_gate_applied"
          ? `Policy: ${ev.policy || "default"} • Allowed: ${(ev.allowed_claim_ids || []).length} • Blocked: ${(ev.blocked_claim_ids || []).length}`
          : "";
        const auditInfo = lowAction === "citation_audit"
          ? `Đã kiểm toán ${stepCitationCount} nguồn trích dẫn PDF hợp lệ.`
          : "";
        const pubLine = (lowAction !== "citation_audit" && stepAnswerStatus)
          ? `Trạng thái xuất bản: ${stepPubLabel || stepAnswerStatus}`
          : "";

        steps.push({
          step: steps.length + 1,
          station: "5",
          agentKey: "writer",
          agentLabel: lowAction === "publication_gate_applied" ? "Writer • Gate" : (lowAction === "citation_audit" ? "Writer • Audit" : "Writer"),
          action: rawAction,
          activitySource: "actual",
          title: humanizeActionTitle(rawAction, ev),
          duration: formatDurationLabel(ev, prevIncludedTrace),
          model: inferEngineLabel(ev, servedModels, runMode),
          tools: lowAction === "citation_audit" ? "Citation Audit" : (lowAction === "publication_gate_applied" ? "PublicationGate" : "Academic Report Writer"),
          excerpt: [
            detailText,
            auditInfo,
            gateInfo,
            pubLine,
          ].filter(Boolean).join("\n") || "Biên soạn báo cáo học thuật & gắn trích dẫn trang PDF gốc.",
          roundIndex: currentRound,
          answerStatus: stepAnswerStatus,
          publicationStatus: stepAnswerStatus,
          publicationStatusLabel: stepPubLabel,
          verificationStatus,
          citationCount: stepCitationCount,
          hasCitationAudit: lowAction === "citation_audit" || hasCitationAudit,
          hasDirectEvidence: hasDirectEv,
          locationOnly: Boolean(refPage && !hasDirectEv),
          sourceChips: stepSources,
          pdfPage: refPage,
          pdfDocId: evHit?.docId || null,
          pdfDocName: evHit?.docName || null,
          evidenceId: hasDirectEv ? (evHit?.evidenceId || null) : null,
          quote: resolvedQuote,
          evidenceBbox: hasDirectEv ? (evHit?.bbox || null) : null,
          verificationState: hasDirectEv ? (evHit?.verificationState || "cited") : "cited",
          handoff: null,
          handoffKind: null,
          handoffFrom: null,
          handoffTo: null,
          handoffFromRole: null,
          handoffToRole: null,
          isP2P: false,
          dispatchTarget: null,
          parallelBranches: 1,
          supportCount,
          rejectCount,
        });
        prevIncludedTrace = ev;
      }
    }

    // Collapse back-to-back identical (station, agentKey, title, roundIndex) rows to keep animation crisp
    const compacted = [];
    for (const s of steps) {
      const prev = compacted[compacted.length - 1];
      if (
        prev &&
        prev.station === s.station &&
        prev.agentKey === s.agentKey &&
        prev.title === s.title &&
        prev.roundIndex === s.roundIndex &&
        prev.stepClaimsCount === s.stepClaimsCount &&
        prev.supportCount === s.supportCount &&
        prev.rejectCount === s.rejectCount &&
        !s.handoffKind &&
        !s.handoff
      ) {
        continue;
      }
      s.step = compacted.length + 1;
      compacted.push(s);
    }

    // Fallback ONLY for legacy/minimal completed runs that have zero trace rows (strictly factual, no fake numbers!)
    if (compacted.length === 0 && (runData.question || runData.final_report || runData.status === "processing" || runData.status === "running")) {
      const q = String(runData.question || runData.query || "Truy vấn nghiên cứu").trim();
      compacted.push({
        step: 1,
        station: "0",
        agentKey: "supervisor",
        agentLabel: "Supervisor • Planner",
        action: "planner_intake",
        activitySource: "actual",
        title: "Supervisor: Phân tích câu hỏi & lập kế hoạch điều phối",
        duration: "—",
        model: runMode || "SupervisorPlanner",
        tools: "Query Intake",
        excerpt: q,
        roundIndex: 1,
        subQueries: plannerSubQueries,
        pdfPage: null,
        pdfDocId: null,
        pdfDocName: null,
        evidenceId: null,
        quote: null,
        handoff: null,
        handoffKind: null,
        handoffFrom: null,
        handoffTo: null,
        handoffFromRole: null,
        handoffToRole: null,
        isP2P: false,
        dispatchTarget: null,
        parallelBranches: 1,
        supportCount: null,
        rejectCount: null,
      });

      if (runData.status === "completed") {
        if (evidencePool.length > 0) {
          compacted.push({
            step: 2,
            station: "1",
            agentKey: "retrieval",
            agentLabel: "Retrieval",
            action: "retrieval_summary",
            activitySource: "actual",
            title: `Truy hồi ${evidencePool.length} đoạn chứng cứ từ tài liệu`,
            duration: "—",
            model: runMode || "Hybrid Retrieval",
            tools: "BM25 + Dense + RRF",
            excerpt: evidencePool[0]?.quote || documents.join(", ") || "Đã truy hồi chứng cứ nguồn.",
            roundIndex: 1,
            pdfPage: evidencePool[0]?.page || null,
            pdfDocId: evidencePool[0]?.docId || null,
            pdfDocName: evidencePool[0]?.docName || null,
            evidenceId: evidencePool[0]?.evidenceId || null,
            quote: evidencePool[0]?.quote || null,
            handoff: null,
            handoffKind: null,
            handoffFrom: null,
            handoffTo: null,
            handoffFromRole: null,
            handoffToRole: null,
            isP2P: false,
            dispatchTarget: null,
            parallelBranches: 1,
            supportCount: null,
            rejectCount: null,
          });
        }
        compacted.push({
          step: compacted.length + 1,
          station: "5",
          agentKey: "writer",
          agentLabel: "Writer",
          action: "report_completed",
          activitySource: "actual",
          title: "Hoàn tất báo cáo nghiên cứu",
          duration: "—",
          model: runMode || "Writer",
          tools: "Report Generation",
          excerpt: truncate(runData.final_report || "Báo cáo đã hoàn tất.", 200),
          roundIndex: 1,
          answerStatus: answerStatus || "COMPLETED",
          verificationStatus,
          citationCount: evidencePool.length,
          pdfPage: evidencePool[0]?.page || null,
          pdfDocId: evidencePool[0]?.docId || null,
          pdfDocName: evidencePool[0]?.docName || null,
          evidenceId: evidencePool[0]?.evidenceId || null,
          quote: evidencePool[0]?.quote || null,
          handoff: null,
          handoffKind: null,
          handoffFrom: null,
          handoffTo: null,
          handoffFromRole: null,
          handoffToRole: null,
          isP2P: false,
          dispatchTarget: null,
          parallelBranches: 1,
          supportCount,
          rejectCount,
        });
      }
    }

    // If run is LIVE ("processing" / "running"), append a clearly tagged `queued` or `predicted` indicator — never pretend predicted is active PDF reading!
    const isLive = runData.status === "processing" || runData.status === "running";
    if (isLive && compacted.length > 0) {
      const lp = runData.live_progress;
      const last = compacted[compacted.length - 1];
      let nextRole = null;
      let nextSource = "predicted";
      if (lp && Array.isArray(lp.next_active_roles) && lp.next_active_roles.length > 0) {
        nextRole = normalizeRoleKey(lp.next_active_roles[0]) || null;
        nextSource = String(lp.next_activity_source || "predicted");
      } else if (last.dispatchRole) {
        nextRole = last.dispatchRole;
        nextSource = "queued";
      } else if (last.handoffToRole) {
        nextRole = last.handoffToRole;
        nextSource = "queued";
      } else if (last.agentKey === "supervisor" && last.station === "0") {
        nextRole = "supervisor";
        nextSource = "actual";
      } else if (last.agentKey === "scout") nextRole = "retrieval";
      else if (last.agentKey === "retrieval") nextRole = "reader";
      else if (last.agentKey === "reader") nextRole = "summarizer";
      else if (last.agentKey === "summarizer") nextRole = "fact_checker";
      else if (last.agentKey === "fact_checker") nextRole = "writer";
      else nextRole = last.agentKey;

      const nextProfile = AGENT_PROFILES[nextRole] || AGENT_PROFILES.supervisor;
      const statusSuffix = nextSource === "queued" ? "Đã xếp hàng" : (nextSource === "actual" ? "Đang chạy" : "Dự kiến tiếp theo");
      compacted.push({
        step: compacted.length + 1,
        station: roleToStation(nextRole),
        agentKey: nextRole,
        agentLabel: `${nextProfile.label} • ${statusSuffix}`,
        action: nextSource === "predicted" ? "predicted_next_step" : "queued_next_step",
        activitySource: nextSource,
        title: nextSource === "predicted"
          ? `${nextProfile.label} (dự kiến bước tiếp theo)...`
          : `${nextProfile.label} đang chờ/thực thi...`,
        duration: nextSource === "predicted" ? "Dự kiến" : "Live",
        model: servedModels[nextRole] || runMode || "Đang suy luận",
        tools: nextSource === "predicted" ? "Predicted Next Step" : "Queued / Live Execution",
        excerpt: nextSource === "predicted"
          ? `Dự kiến chuyển sang ${nextProfile.label} sau khi bước hiện tại hoàn tất.`
          : `Đang chờ kết quả thời gian thực từ ${nextProfile.label}...`,
        roundIndex: currentRound,
        isLiveInProgress: true,
        pdfPage: null,
        pdfDocId: null,
        pdfDocName: null,
        evidenceId: null,
        quote: null,
        handoff: null,
        handoffKind: null,
        handoffFrom: null,
        handoffTo: null,
        handoffFromRole: null,
        handoffToRole: null,
        isP2P: false,
        dispatchTarget: null,
        parallelBranches: nextRole === "retrieval" && plannerSubQueries.length > 1 ? Math.min(3, plannerSubQueries.length) : 1,
        supportCount: null,
        rejectCount: null,
      });
    }

    const sbBase = {
      runId: runData.id || runData.run_id || null,
      status: runData.status || "completed",
      isLive,
      query: String(runData.question || runData.query || "").trim(),
      mode: runMode,
      documents,
      subQueries: plannerSubQueries,
      intent: plannerIntent,
      complexity: plannerComplexity,
      answerStatus,
      publicationStatus: answerStatus,
      publicationStatusLabel: formatPublicationStatus(answerStatus),
      verificationStatus,
      supportCount,
      rejectCount,
      hasCitationAudit,
      citationCount: runCitationCount,
      figureCount: figuresList.length,
      totalTokens,
      servedModels,
      handoffCounts,
      evidencePool,
      normalizedEvents: normalizeMotionEvents(runData, sessionMeta),
      steps: compacted,
    };
    sbBase.verificationPassed = isRunVerificationPositive(sbBase);
    return sbBase;
  }

  /* ==================== LIVE 5-STAGE RESOLVER (RESEARCH VIEW BAR) ==================== */
  function resolveLiveStageIndex(runData) {
    if (!runData || typeof runData !== "object") return { index: 0, role: "supervisor", text: "Supervisor Hub • Đang điều phối..." };
    if (runData.status === "completed") {
      return { index: 5, role: "writer", text: "Đã hoàn tất phân tích & kiểm chứng nguồn PDF" };
    }
    const traces = Array.isArray(runData.reasoning_trace) ? runData.reasoning_trace : [];
    let lastStageIdx = 0;
    let lastStageRole = "supervisor";
    let statusText = "Supervisor Hub • Đang điều phối & kiểm tra phạm vi tài liệu...";

    for (let i = traces.length - 1; i >= 0; i--) {
      const ev = traces[i];
      if (!ev || typeof ev !== "object") continue;
      const act = String(ev.action || "").toLowerCase();
      if (!act || IGNORED_TELEMETRY_ACTIONS.has(act)) continue;
      const role = normalizeRoleKey(ev.agent || ev.node || act);
      if (act === "agent_handoff" && ev.recipient) {
        const rec = normalizeRoleKey(ev.recipient);
        if (rec === "retrieval") { lastStageIdx = 1; lastStageRole = "retrieval"; statusText = "Đang quay lại Agent 1 • Retrieval để truy hồi bổ sung..."; break; }
        if (rec === "summarizer") { lastStageIdx = 3; lastStageRole = "summarizer"; statusText = "Đang phản hồi Agent 3 • Summarizer chỉnh sửa luận điểm..."; break; }
      }
      if (role === "writer" || act === "citation_audit" || act === "publication_gate_applied") {
        lastStageIdx = 4;
        lastStageRole = "writer";
        statusText = "Agent 5 • Writer đang biên soạn báo cáo & kiểm toán trích dẫn...";
        break;
      }
      if (role === "fact_checker") {
        lastStageIdx = 3;
        lastStageRole = "fact_checker";
        statusText = "Agent 4 • Fact-Checker đang thẩm định NLI từng luận điểm...";
        break;
      }
      if (role === "summarizer") {
        lastStageIdx = 3;
        lastStageRole = "summarizer";
        statusText = "Agent 3 • Summarizer đang tổng hợp luận điểm ứng viên...";
        break;
      }
      if (role === "reader") {
        lastStageIdx = 2;
        lastStageRole = "reader";
        statusText = act.includes("equation")
          ? "Agent 2 • Reader đang nhận diện công thức toán (Equation OCR)..."
          : (act.includes("figure") ? "Agent 2 • Reader đang phân tích hình minh họa (Figure Vision)..." : "Agent 2 • Reader đang đọc hiểu bảng biểu & văn bản PDF...");
        break;
      }
      if (role === "retrieval") {
        lastStageIdx = 1;
        lastStageRole = "retrieval";
        statusText = "Agent 1 • Retrieval đang truy hồi đoạn liên quan (BM25 + Dense + RRF)...";
        break;
      }
      if (role === "scout") {
        lastStageIdx = 0;
        lastStageRole = "scout";
        statusText = "Agent 0 • Scout đang tìm kiếm & tuyển chọn nguồn tài liệu...";
        break;
      }
      if (role === "supervisor") {
        lastStageIdx = 0;
        lastStageRole = "supervisor";
        statusText = "Supervisor Hub • Đang điều phối & phân rã truy vấn...";
        break;
      }
    }
    return { index: lastStageIdx, role: lastStageRole, text: statusText };
  }

  /* ==================== SMOOTH RAF SCROLL (USER V2, AUTO-CANCELS ON WHEEL/TOUCH) ==================== */
  function easeInOutCubic(t) {
    return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  }

  function smoothScrollTo(container, targetTop, durationMs = 760) {
    if (!container) return () => {};
    const startTop = container.scrollTop;
    const distance = targetTop - startTop;
    if (Math.abs(distance) < 2 || durationMs <= 0) {
      container.scrollTop = targetTop;
      return () => {};
    }

    let rafId = 0;
    let cancelled = false;
    const startTime = performance.now();

    function step(now) {
      if (cancelled) return;
      const elapsed = now - startTime;
      const progress = Math.min(1, elapsed / durationMs);
      container.scrollTop = startTop + distance * easeInOutCubic(progress);
      if (progress < 1) {
        rafId = requestAnimationFrame(step);
      }
    }

    rafId = requestAnimationFrame(step);
    return () => {
      cancelled = true;
      if (rafId) cancelAnimationFrame(rafId);
    };
  }

  /* ==================== AGENT MOTION STUDIO CONTROLLER ==================== */
  function createAgentMotionStudio(callbacks = {}) {
    const onJumpToPdfPage = typeof callbacks.onJumpToPdfPage === "function" ? callbacks.onJumpToPdfPage : () => {};
    const onRequestResearchView = typeof callbacks.onRequestResearchView === "function" ? callbacks.onRequestResearchView : () => {};
    const onStepSynced = typeof callbacks.onStepSynced === "function" ? callbacks.onStepSynced : () => {};

    const els = {
      root: document.getElementById("agentMotionView"),
      runSelect: document.getElementById("amsRunSelect"),
      statusPill: document.getElementById("amsStatusPill"),
      statusText: document.getElementById("amsStatusText"),
      toggleInspectorBtn: document.getElementById("amsToggleInspectorBtn"),
      inspector: document.getElementById("amsInspector"),
      queryPill: document.getElementById("amsQueryPill"),
      queryText: document.getElementById("amsQueryText"),
      kpiStrip: document.getElementById("amsKpiStrip"),
      emptyState: document.getElementById("amsEmptyState"),
      backToResearchBtn: document.getElementById("amsBackToResearchBtn"),
      stage: document.getElementById("amsStage"),
      svgLayer: document.getElementById("amsSvgLayer"),
      handoffPillsLayer: document.getElementById("amsHandoffPillsLayer"),
      cursorsLayer: document.getElementById("amsCursorsLayer"),
      playbackBar: document.getElementById("amsPlaybackBar"),
      playBtn: document.getElementById("amsPlayBtn"),
      playIcon: document.getElementById("amsPlayIcon"),
      prevBtn: document.getElementById("amsPrevBtn"),
      nextBtn: document.getElementById("amsNextBtn"),
      stepSlider: document.getElementById("amsStepSlider"),
      stepCounter: document.getElementById("amsStepCounter"),
      liveBtn: document.getElementById("amsLiveBtn"),
      hub: document.getElementById("amsHub"),
      hubRound: document.getElementById("amsHubRound"),
      detailAgentBadge: document.getElementById("amsDetailAgentBadge"),
      detailDuration: document.getElementById("amsDetailDuration"),
      detailTitle: document.getElementById("amsDetailTitle"),
      detailModel: document.getElementById("amsDetailModel"),
      detailTools: document.getElementById("amsDetailTools"),
      detailExcerpt: document.getElementById("amsDetailExcerpt"),
      jumpPdfBtn: document.getElementById("amsJumpPdfBtn"),
      jumpPdfLabel: document.getElementById("amsJumpPdfLabel"),
      timelineCount: document.getElementById("amsTimelineCount"),
      timelineList: document.getElementById("amsTimelineList"),
      navLiveDot: document.getElementById("motionNavLiveDot"),
      navStepBadge: document.getElementById("motionNavStepBadge"),
    };

    const stationEls = {
      "0": document.getElementById("amsStation0"),
      hub: document.getElementById("amsHub"),
      "1": document.getElementById("amsStation1"),
      "2": document.getElementById("amsStation2"),
      "3": document.getElementById("amsStation3"),
      "4": document.getElementById("amsStation4"),
      "5": document.getElementById("amsStation5"),
    };

    const state = {
      sessionRuns: [],
      sessionMeta: {},
      selectedRunId: null,
      storyboard: null,
      currentIndex: 0,
      isPlaying: false,
      followLive: true,
      speed: "1",
      isVisible: false,
      inspectorOpen: true,
      playTimer: null,
      particleRaf: 0,
      cursorNodes: new Map(),
      cursorPositions: new Map(),
      cursorAnimations: new Map(),
      cursorMicroTimers: [],
      arcGeometry: {},
      resizeObserver: null,
    };

    function createCursorElement(id, label, color) {
      const el = document.createElement("div");
      el.className = "ams-cursor";
      el.dataset.cursorId = id;
      el.style.color = color;
      el.innerHTML = `
        <div class="ams-cursor-pointer-wrap">
          <span class="ams-cursor-ripple" style="border-color:${color}"></span>
          ${buildPrecisionCursorSvg(color, "ams-cursor-svg")}
        </div>
        <div class="ams-cursor-tag-stack">
          <span class="ams-cursor-badge" style="background:${color}">${escapeHtml(label)}</span>
          <span class="ams-cursor-bubble"></span>
        </div>
      `;
      return el;
    }

    function ensureCursorsMounted() {
      if (!els.cursorsLayer || state.cursorNodes.size > 0) return;
      Object.values(AGENT_PROFILES).forEach((profile) => {
        const node = createCursorElement(profile.key, profile.label, profile.color);
        els.cursorsLayer.appendChild(node);
        state.cursorNodes.set(profile.key, node);
      });
      // 3 parallel retrieval burst sub-cursors (hidden unless parallelBranches > 1)
      for (let i = 1; i <= 3; i++) {
        const pid = `retrieval_p${i}`;
        const node = createCursorElement(pid, `Retrieval #${i}`, AGENT_PROFILES.retrieval.color);
        node.classList.add("is-hidden");
        els.cursorsLayer.appendChild(node);
        state.cursorNodes.set(pid, node);
      }
    }

    function getElementRelativeRect(el) {
      if (!el || !els.stage) return null;
      const stageRect = els.stage.getBoundingClientRect();
      if (stageRect.width < 10 || stageRect.height < 10) return null;
      const r = el.getBoundingClientRect();
      return {
        left: r.left - stageRect.left,
        top: r.top - stageRect.top,
        right: r.right - stageRect.left,
        bottom: r.bottom - stageRect.top,
        width: r.width,
        height: r.height,
        cx: r.left - stageRect.left + r.width / 2,
        cy: r.top - stageRect.top + r.height / 2,
      };
    }

    function getAnchorPoint(stationKey, offsetXFrac = 0.5, offsetYFrac = 0.5) {
      const r = getElementRelativeRect(stationEls[stationKey]);
      if (!r) return { x: 240, y: 160 };
      return {
        x: r.left + r.width * offsetXFrac,
        y: r.top + r.height * offsetYFrac,
      };
    }

    function setCursorPositionImmediate(cursorId, x, y) {
      const node = state.cursorNodes.get(cursorId);
      if (!node) return;
      state.cursorPositions.set(cursorId, { x, y });
      node.style.transform = `translate3d(${Math.round(x)}px, ${Math.round(y)}px, 0)`;
      if (els.stage) {
        const sw = els.stage.clientWidth || 860;
        node.classList.toggle("flip-left", x > sw - 220);
      }
    }

    function cancelCursorAnim(cursorId) {
      const rafId = state.cursorAnimations.get(cursorId);
      if (rafId) {
        cancelAnimationFrame(rafId);
        state.cursorAnimations.delete(cursorId);
      }
    }

    function animateCursorBezier(cursorId, targetX, targetY, { durationMs = 560, controlPoint = null, clickOnArrive = false } = {}) {
      const node = state.cursorNodes.get(cursorId);
      if (!node) return;
      cancelCursorAnim(cursorId);

      const start = state.cursorPositions.get(cursorId) || { x: targetX, y: targetY };
      const dx = targetX - start.x;
      const dy = targetY - start.y;
      const dist = Math.hypot(dx, dy);

      if (dist < 4 || durationMs <= 0) {
        setCursorPositionImmediate(cursorId, targetX, targetY);
        if (clickOnArrive) triggerCursorClick(node);
        return;
      }

      // Compute graceful perpendicular curve offset when no explicit control point is given
      let cx, cy;
      if (controlPoint) {
        cx = controlPoint.x;
        cy = controlPoint.y;
      } else {
        const midX = (start.x + targetX) / 2;
        const midY = (start.y + targetY) / 2;
        const arcLift = Math.min(68, dist * 0.24);
        const nx = -dy / dist;
        const ny = dx / dist;
        cx = midX + nx * arcLift;
        cy = midY + ny * arcLift - Math.min(22, dist * 0.08);
      }

      const startTime = performance.now();
      function frame(now) {
        const t = Math.min(1, (now - startTime) / durationMs);
        const u = easeInOutCubic(t);
        const inv = 1 - u;
        const x = inv * inv * start.x + 2 * inv * u * cx + u * u * targetX;
        const y = inv * inv * start.y + 2 * inv * u * cy + u * u * targetY;
        setCursorPositionImmediate(cursorId, x, y);
        if (t < 1) {
          state.cursorAnimations.set(cursorId, requestAnimationFrame(frame));
        } else {
          state.cursorAnimations.delete(cursorId);
          if (clickOnArrive) triggerCursorClick(node);
        }
      }
      state.cursorAnimations.set(cursorId, requestAnimationFrame(frame));
    }

    function triggerCursorClick(node) {
      if (!node) return;
      if (node._clickTimer) {
        clearTimeout(node._clickTimer);
        node._clickTimer = null;
      }
      node.classList.remove("is-clicking");
      void node.offsetWidth;
      node.classList.add("is-clicking");
      node._clickTimer = setTimeout(() => {
        node._clickTimer = null;
        node.classList.remove("is-clicking");
      }, 760);
    }

    function positionAllCursorsAtHome(immediate = false) {
      ensureCursorsMounted();
      // Park idle cursors neatly at outer bottom/top corners so they never cover station body text
      const homeAnchors = {
        supervisor: ["hub", 0.52, -0.08],
        scout: ["1", 0.08, -0.1],
        retrieval: ["1", 0.92, 0.96],
        reader: ["2", 0.9, 0.96],
        summarizer: ["3", 0.92, 0.96],
        fact_checker: ["4", 0.9, 0.96],
        writer: ["5", 0.08, 0.96],
      };
      Object.entries(homeAnchors).forEach(([key, [st, fx, fy]]) => {
        const pt = getAnchorPoint(st, fx, fy);
        if (immediate) {
          setCursorPositionImmediate(key, pt.x, pt.y);
        } else {
          animateCursorBezier(key, pt.x, pt.y, { durationMs: 420 });
        }
      });
    }

    /* ---------- Dynamic SVG Edges & Handoff Arcs (ResizeObserver driven) ---------- */
    function redrawSvgConnectors() {
      if (!els.svgLayer || !els.stage || els.stage.style.display === "none") return;
      const stageRect = els.stage.getBoundingClientRect();
      if (stageRect.width < 20 || stageRect.height < 20) return;

      const r0 = getElementRelativeRect(stationEls["0"]);
      const rh = getElementRelativeRect(stationEls.hub);
      const r1 = getElementRelativeRect(stationEls["1"]);
      const r2 = getElementRelativeRect(stationEls["2"]);
      const r3 = getElementRelativeRect(stationEls["3"]);
      const r4 = getElementRelativeRect(stationEls["4"]);
      const r5 = getElementRelativeRect(stationEls["5"]);
      if (!r0 || !rh || !r1 || !r2 || !r3 || !r4 || !r5) return;

      els.svgLayer.setAttribute("viewBox", `0 0 ${stageRect.width} ${stageRect.height}`);

      // Main S-curve flow path geometry
      const edges = [
        { id: "e_0_hub", from: "0", to: "hub", d: `M ${r0.right} ${r0.cy} L ${rh.left} ${rh.cy}` },
        { id: "e_hub_1", from: "hub", to: "1", d: `M ${rh.right} ${rh.cy} L ${r1.left} ${r1.cy}` },
        { id: "e_1_2", from: "1", to: "2", d: `M ${r1.right} ${r1.cy} L ${r2.left} ${r2.cy}` },
        {
          id: "e_2_3",
          from: "2",
          to: "3",
          d: `M ${r2.cx} ${r2.bottom} C ${r2.cx} ${(r2.bottom + r3.top) / 2}, ${r3.cx} ${(r2.bottom + r3.top) / 2}, ${r3.cx} ${r3.top}`,
        },
        { id: "e_3_4", from: "3", to: "4", d: `M ${r3.left} ${r3.cy} L ${r4.right} ${r4.cy}` },
        { id: "e_4_5", from: "4", to: "5", d: `M ${r4.left} ${r4.cy} L ${r5.right} ${r5.cy}` },
      ];

      // 3 Real Handoff Quadratic Bézier Arcs
      const gapMidY = (Math.max(r1.bottom, r2.bottom) + r3.top) / 2;
      const arc43 = {
        kind: "revise_rejected_claims",
        colorClass: "arc-amber",
        pillClass: "pill-amber",
        label: "Handoff: revise_rejected_claims",
        p0: { x: r4.cx + 18, y: r4.top },
        cp: { x: (r4.cx + r3.cx) / 2, y: gapMidY - 26 },
        p2: { x: r3.cx - 18, y: r3.top },
      };
      const arc53 = {
        kind: "revise_draft",
        colorClass: "arc-violet",
        pillClass: "pill-violet",
        label: "Handoff: revise_draft",
        p0: { x: r5.cx, y: r5.bottom },
        cp: { x: (r5.cx + r3.cx) / 2, y: Math.max(r5.bottom, r3.bottom) + 52 },
        p2: { x: r3.cx, y: r3.bottom },
      };
      const arc41 = {
        kind: "expand_retrieval",
        colorClass: "arc-teal",
        pillClass: "pill-teal",
        label: "Handoff: expand_retrieval",
        p0: { x: r4.cx - 14, y: r4.top },
        cp: { x: (r4.cx + r1.cx) / 2 - 22, y: gapMidY + 4 },
        p2: { x: r1.cx, y: r1.bottom },
      };

      state.arcGeometry = {
        revise_rejected_claims: arc43,
        revise_draft: arc53,
        expand_retrieval: arc41,
      };

      const sb = state.storyboard;
      const curStep = sb && sb.steps[state.currentIndex] ? sb.steps[state.currentIndex] : null;
      const visitedStations = new Set();
      if (sb) {
        for (let i = 0; i <= state.currentIndex && i < sb.steps.length; i++) {
          visitedStations.add(sb.steps[i].station);
        }
      }

      let svgHtml = `
        <defs>
          <marker id="amsArrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#94a3b8"/>
          </marker>
          <marker id="amsArrowBlue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#2563eb"/>
          </marker>
          <marker id="amsArrowAmber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#f59e0b"/>
          </marker>
          <marker id="amsArrowViolet" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#7c3aed"/>
          </marker>
          <marker id="amsArrowTeal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#0d9488"/>
          </marker>
        </defs>
      `;

      // Draw main S-curve edges
      edges.forEach((edge) => {
        const isActive = curStep && (curStep.station === edge.to || (curStep.station === "hub" && curStep.dispatchTarget === edge.to));
        const isTraversed = visitedStations.has(edge.from) && visitedStations.has(edge.to);
        const cls = isActive ? "ams-edge-base active" : (isTraversed ? "ams-edge-base traversed" : "ams-edge-base");
        const marker = isActive ? "url(#amsArrowBlue)" : "url(#amsArrow)";
        svgHtml += `<path class="${cls}" d="${edge.d}" marker-end="${marker}"/>`;
      });

      // If Hub is actively dispatching directly to a lower station (e.g. Hub -> Trạm 3/4/5), draw live dispatch ray!
      if (curStep && curStep.station === "hub" && curStep.dispatchTarget && !["1", "0", "hub"].includes(curStep.dispatchTarget)) {
        const tr = getElementRelativeRect(stationEls[curStep.dispatchTarget]);
        if (tr) {
          svgHtml += `<path class="ams-edge-base active" d="M ${rh.cx} ${rh.bottom} Q ${(rh.cx + tr.cx) / 2} ${gapMidY}, ${tr.cx} ${tr.top}" marker-end="url(#amsArrowBlue)"/>`;
        }
      }

      // Draw Handoff Arcs (show faint architecture guides for 4->3 & 5->3, plus teal 4->1 if it occurred in this run)
      const arcsToRender = [arc43, arc53];
      if (sb && sb.handoffCounts && sb.handoffCounts.expand_retrieval > 0) {
        arcsToRender.push(arc41);
      }

      let pillsHtml = "";
      arcsToRender.forEach((arc) => {
        const count = sb?.handoffCounts?.[arc.kind] || 0;
        const isActive = Boolean(curStep && curStep.handoffKind === arc.kind);
        const cls = `ams-handoff-arc ${arc.colorClass}${count > 0 ? " has-occurred" : ""}${isActive ? " active" : ""}`;
        const marker = arc.colorClass === "arc-amber"
          ? "url(#amsArrowAmber)"
          : (arc.colorClass === "arc-violet" ? "url(#amsArrowViolet)" : "url(#amsArrowTeal)");
        const d = `M ${arc.p0.x} ${arc.p0.y} Q ${arc.cp.x} ${arc.cp.y} ${arc.p2.x} ${arc.p2.y}`;
        svgHtml += `<path class="${cls}" d="${d}" marker-end="${marker}"/>`;

        // Floating pill ONLY for handoffs that actually occurred in this real run!
        if (count > 0) {
          const midX = 0.25 * arc.p0.x + 0.5 * arc.cp.x + 0.25 * arc.p2.x;
          const midY = 0.25 * arc.p0.y + 0.5 * arc.cp.y + 0.25 * arc.p2.y;
          pillsHtml += `
            <button type="button" class="ams-handoff-pill ${arc.pillClass}${isActive ? " active" : ""}"
              data-handoff-kind="${arc.kind}" style="left:${Math.round(midX)}px;top:${Math.round(midY)}px;"
              title="Bấm để nhảy tới bước Handoff thực tế (${count}×)">
              <span>↺ ${escapeHtml(arc.label)}${count > 1 ? ` ×${count}` : ""}</span>
            </button>
          `;
        }
      });

      // Active animated particle placeholder
      svgHtml += `<circle id="amsHandoffParticle" r="5" cx="-50" cy="-50" fill="#f59e0b" opacity="0"/>`;
      els.svgLayer.innerHTML = svgHtml;

      if (els.handoffPillsLayer) {
        els.handoffPillsLayer.innerHTML = pillsHtml;
        els.handoffPillsLayer.querySelectorAll(".ams-handoff-pill").forEach((btn) => {
          btn.addEventListener("click", () => {
            const kind = btn.dataset.handoffKind;
            if (!state.storyboard) return;
            const idx = state.storyboard.steps.findIndex(s => s.handoffKind === kind);
            if (idx >= 0) {
              stopPlayback();
              state.followLive = false;
              goToStep(idx);
            }
          });
        });
      }
    }

    function animateHandoffParticle(arc, colorHex) {
      if (state.particleRaf) cancelAnimationFrame(state.particleRaf);
      const circle = document.getElementById("amsHandoffParticle");
      if (!circle || !arc) return;
      circle.setAttribute("fill", colorHex);
      circle.setAttribute("opacity", "1");

      const startTime = performance.now();
      const duration = 900;
      function tick(now) {
        const rawT = ((now - startTime) % duration) / duration;
        const u = easeInOutCubic(rawT);
        const inv = 1 - u;
        const x = inv * inv * arc.p0.x + 2 * inv * u * arc.cp.x + u * u * arc.p2.x;
        const y = inv * inv * arc.p0.y + 2 * inv * u * arc.cp.y + u * u * arc.p2.y;
        circle.setAttribute("cx", String(x));
        circle.setAttribute("cy", String(y));
        const curStep = state.storyboard?.steps?.[state.currentIndex];
        if (curStep && curStep.handoffKind === arc.kind && state.isVisible) {
          state.particleRaf = requestAnimationFrame(tick);
        } else {
          circle.setAttribute("opacity", "0");
          state.particleRaf = 0;
        }
      }
      state.particleRaf = requestAnimationFrame(tick);
    }

    /* ---------- Populate Station Cards with 100% Real Data ---------- */
    function renderStationContents(sb, curStep) {
      if (!sb) return;
      // Trạm 0: Real Query & Sub-Queries
      const st0 = document.getElementById("amsSt0Body");
      if (st0) {
        const sqHtml = (sb.subQueries || []).slice(0, 3).map((q, idx) =>
          `<span class="ams-mini-pill${curStep?.station === "0" ? " highlight" : ""}" title="${escapeHtml(q)}">Q${idx + 1}: ${escapeHtml(truncate(q, 32))}</span>`
        ).join("");
        st0.innerHTML = `
          <div style="font-weight:500;color:#1b1b1e;line-height:1.35;">${escapeHtml(truncate(sb.query || "Truy vấn nghiên cứu", 78))}</div>
          <div class="ams-pill-group">
            ${sb.complexity ? `<span class="ams-mini-pill highlight">${escapeHtml(sb.complexity)}</span>` : ""}
            ${sqHtml || `<span class="ams-mini-pill">Direct Query</span>`}
          </div>
        `;
      }

      // Hub Round Badge
      if (els.hubRound) {
        els.hubRound.textContent = curStep?.roundIndex ? `Vòng ${curStep.roundIndex}` : "Hub";
      }

      // Trạm 1: Real Documents + Retrieval
      const st1 = document.getElementById("amsSt1Body");
      if (st1) {
        const docsHtml = (sb.documents || []).slice(0, 2).map(d =>
          `<span class="ams-mini-pill" title="${escapeHtml(d)}">PDF: ${escapeHtml(truncate(d, 26))}</span>`
        ).join("");
        const parBranches = curStep?.station === "1" && curStep?.parallelBranches > 1 ? curStep.parallelBranches : 0;
        st1.innerHTML = `
          <div class="ams-pill-group">${docsHtml || `<span class="ams-mini-pill">Tài liệu phiên</span>`}</div>
          <div class="ams-pill-group">
            <span class="ams-mini-pill${curStep?.station === "1" ? " highlight" : ""}">BM25</span>
            <span class="ams-mini-pill${curStep?.station === "1" ? " highlight" : ""}">Dense</span>
            <span class="ams-mini-pill${curStep?.station === "1" ? " highlight" : ""}">RRF</span>
            ${parBranches > 1 ? `<span class="ams-mini-pill support">×${parBranches} Song song</span>` : ""}
          </div>
        `;
      }

      // Trạm 2: Real Mini PDF Preview (shows actual active page / figure / OCR status!)
      const st2 = document.getElementById("amsSt2Body");
      if (st2) {
        const activePage = curStep?.pdfPage || sb.evidencePool?.[0]?.page || 1;
        const activeDoc = sb.documents?.[0] ? truncate(sb.documents[0], 22) : "PDF gốc";
        const ocrLabel = curStep?.isEquationOcr
          ? "Equation OCR active"
          : (sb.figureCount > 0 ? `${sb.figureCount} Figure trích xuất` : `Trang ${activePage} • Layout`);
        st2.innerHTML = `
          <div class="ams-mini-pdf">
            <div class="ams-mini-pdf-head">
              <span>${escapeHtml(activeDoc)}</span>
              <span>Trang ${activePage}</span>
            </div>
            <div class="ams-mini-pdf-cols">
              <div class="ams-mini-pdf-col">
                <span class="ams-mini-line" style="width:92%"></span>
                <span class="ams-mini-line" style="width:78%"></span>
                <span class="ams-mini-line" style="width:85%"></span>
              </div>
              <div class="ams-mini-pdf-col">
                <span class="ams-mini-line" style="width:86%"></span>
                <div class="ams-mini-ocr-box">${escapeHtml(ocrLabel)}</div>
              </div>
            </div>
          </div>
        `;
      }

      // Trạm 3: Summarizer & Inner Critic (per-step & per-round counts + source chips!)
      const st3 = document.getElementById("amsSt3Body");
      if (st3) {
        const sumModel = sb.servedModels?.summarizer || sb.mode || "Summarizer";
        const activeSumStep = curStep?.agentKey === "summarizer"
          ? curStep
          : ([...(sb.steps || [])].reverse().find(s => s && s.agentKey === "summarizer") || null);
        const stepClaims = activeSumStep && activeSumStep.stepClaimsCount !== null && activeSumStep.stepClaimsCount !== undefined
          ? activeSumStep.stepClaimsCount
          : null;
        const stepRound = activeSumStep?.roundIndex || curStep?.roundIndex || 1;
        const sumChipsHtml = (activeSumStep?.sourceChips || []).slice(0, 3).map(src =>
          `<span class="ams-mini-pill highlight" title="${escapeHtml(src.label)}">${escapeHtml(src.label)}</span>`
        ).join("");
        st3.innerHTML = `
          <div class="ams-pill-group">
            <span class="ams-mini-pill violet">${escapeHtml(truncate(sumModel, 26))}</span>
            ${stepClaims !== null ? `<span class="ams-mini-pill">${stepClaims} luận điểm • Vòng ${stepRound}</span>` : `<span class="ams-mini-pill">Vòng ${stepRound}</span>`}
          </div>
          ${sumChipsHtml ? `<div class="ams-pill-group">${sumChipsHtml}</div>` : ""}
          <div style="font-size:11px;color:#52525b;">
            ${sb.handoffCounts.revise_rejected_claims > 0
              ? `Nhận ${sb.handoffCounts.revise_rejected_claims} yêu cầu chỉnh sửa từ NLI`
              : "Tổng hợp luận điểm & tự phản biện Inner Critic"}
          </div>
        `;
      }

      // Trạm 4: Fact-Checker NLI (real SUPPORT / REJECT counts!)
      const st4 = document.getElementById("amsSt4Body");
      if (st4) {
        const fcModel = sb.servedModels?.fact_checker || "NLI Verifier";
        st4.innerHTML = `
          <div class="ams-pill-group">
            <span class="ams-mini-pill support">✓ SUPPORT (${sb.supportCount})</span>
            <span class="ams-mini-pill${sb.rejectCount > 0 ? " reject" : ""}">✕ REJECT (${sb.rejectCount})</span>
          </div>
          <div class="ams-pill-group">
            <span class="ams-mini-pill">${escapeHtml(truncate(fcModel, 28))}</span>
          </div>
        `;
      }

      // Trạm 5: Writer & PublicationGate (separate publication status & audited citation count)
      const st5 = document.getElementById("amsSt5Body");
      if (st5) {
        const rawVerdict = sb.answerStatus || (sb.isLive ? "ĐANG XỬ LÝ" : "COMPLETED");
        const verdictLabel = sb.publicationStatusLabel || formatPublicationStatus(rawVerdict) || rawVerdict;
        const verdictUp = rawVerdict.toUpperCase();
        const verdictCls = verdictUp.includes("INSUFFICIENT") || verdictUp.includes("NOT_FOUND") || verdictUp.includes("BLOCKED") || verdictUp.includes("REFUSED") ? "amber" : "support";
        st5.innerHTML = `
          <div class="ams-pill-group">
            <span class="ams-mini-pill ${verdictCls}">Xuất bản: ${escapeHtml(verdictLabel)}</span>
            <span class="ams-mini-pill highlight">Kiểm toán: ${sb.citationCount} nguồn</span>
          </div>
          <div style="font-size:11px;color:#52525b;">
            ${sb.totalTokens > 0 ? `Tổng token thực tế: ${sb.totalTokens.toLocaleString("vi-VN")}` : "Kiểm toán trích dẫn & xuất báo cáo"}
          </div>
        `;
      }
    }

    function renderKpiStrip(sb) {
      if (!els.kpiStrip) return;
      if (!sb || !sb.steps || sb.steps.length === 0) {
        els.kpiStrip.style.display = "none";
        els.kpiStrip.innerHTML = "";
        return;
      }
      const p2pCount = sb.steps.filter(s => Boolean(s.isP2P && s.handoff?.shouldDrawArc)).length;
      const nliTone = sb.verificationPassed ? "support" : (sb.rejectCount > 0 ? "reject" : "neutral");
      els.kpiStrip.style.display = "inline-flex";
      els.kpiStrip.innerHTML = `
        <span class="ams-kpi-chip"><b>${sb.steps.length}</b> bước</span>
        <span class="ams-kpi-chip tone-${nliTone}">NLI ✓${sb.supportCount}${sb.rejectCount ? ` / ✕${sb.rejectCount}` : ""}</span>
        <span class="ams-kpi-chip"><b>${sb.citationCount || 0}</b> trích dẫn</span>
        ${p2pCount > 0 ? `<span class="ams-kpi-chip tone-p2p"><b>${p2pCount}</b> P2P</span>` : ""}
        ${sb.totalTokens > 0 ? `<span class="ams-kpi-chip"><b>${sb.totalTokens.toLocaleString("vi-VN")}</b> tok</span>` : ""}
      `;
    }

    function hideNodePopover() {
      if (state.nodePopoverEl && state.nodePopoverEl.parentNode) {
        state.nodePopoverEl.remove();
      }
      state.nodePopoverEl = null;
    }

    function showFloatingNodeInspector(stKey, matchingIndices) {
      hideNodePopover();
      if (!els.stage || !state.storyboard || !stationEls[stKey]) return;
      const sb = state.storyboard;
      const steps = matchingIndices.map(i => sb.steps[i]).filter(Boolean);
      const latest = steps[steps.length - 1];
      if (!latest) return;
      const prof = AGENT_PROFILES[latest.agentKey] || AGENT_PROFILES.supervisor;
      const totalDurSec = steps.reduce((acc, s) => {
        const m = String(s.duration || "").match(/([\d.]+)/);
        return acc + (m ? parseFloat(m[1]) : 0);
      }, 0);
      const sup = sb.supportCount || 0;
      const rej = sb.rejectCount || 0;
      const totalClaims = sup + rej;
      const supPct = totalClaims > 0 ? Math.round((sup / totalClaims) * 100) : 0;
      const nliBarHtml = (stKey === "4" || stKey === "hub") && totalClaims > 0 ? `
        <div class="ams-pop-nli">
          <div class="ams-pop-nli-labels">
            <span class="sup">✓ Support ${sup}</span>
            <span class="rej">✕ Reject ${rej}</span>
          </div>
          <div class="ams-pop-nli-track">
            <span class="ams-pop-nli-fill" style="width:${supPct}%"></span>
          </div>
        </div>
      ` : "";
      const latestEv = [...steps].reverse().find(s => s.pdfPage);
      const evLine = latestEv
        ? `<div class="ams-pop-ev">Chứng cứ: <b>${escapeHtml(formatDocPageLabel(latestEv.pdfDocName, latestEv.pdfDocId, latestEv.pdfPage, { includeDocName: (sb.documents || []).length > 1 }))}</b></div>`
        : "";

      const pop = document.createElement("div");
      pop.className = "ams-node-popover";
      pop.innerHTML = `
        <div class="ams-pop-head">
          <span class="ams-pop-dot" style="background:${prof.color}"></span>
          <strong class="ams-pop-name">${escapeHtml(prof.label)}</strong>
          <button type="button" class="ams-pop-close" title="Đóng">×</button>
        </div>
        <div class="ams-pop-stats">
          <span><b>${steps.length}</b> tác vụ</span>
          <span><b>${totalDurSec > 0 ? `${totalDurSec.toFixed(1)}s` : "—"}</b></span>
          <span>${escapeHtml(truncate(latest.model || "Pipeline", 18))}</span>
        </div>
        ${nliBarHtml}
        ${evLine}
        <div class="ams-pop-desc">${escapeHtml(truncate(latest.title || "", 72))}</div>
        <div class="ams-pop-actions">
          <button type="button" class="ams-pop-btn" data-pop-action="trace">Xem Trace</button>
          ${latestEv ? `<button type="button" class="ams-pop-btn primary" data-pop-action="pdf">Mở PDF</button>` : ""}
        </div>
      `;
      els.stage.appendChild(pop);
      state.nodePopoverEl = pop;

      const r = getElementRelativeRect(stationEls[stKey]);
      const stageW = els.stage.clientWidth || 860;
      const stageH = els.stage.clientHeight || 480;
      if (r) {
        const popW = 248;
        const leftPx = Math.max(10, Math.min(stageW - popW - 10, r.cx - popW / 2));
        const preferTop = r.bottom + 10 + 185 < stageH ? r.bottom + 10 : Math.max(10, r.top - 185);
        pop.style.left = `${Math.round(leftPx)}px`;
        pop.style.top = `${Math.round(preferTop)}px`;
      }

      pop.querySelector(".ams-pop-close")?.addEventListener("click", (e) => {
        e.stopPropagation();
        hideNodePopover();
      });
      pop.querySelector('[data-pop-action="trace"]')?.addEventListener("click", (e) => {
        e.stopPropagation();
        if (els.inspector && !state.inspectorOpen) {
          state.inspectorOpen = true;
          els.inspector.classList.remove("collapsed");
          if (els.toggleInspectorBtn) els.toggleInspectorBtn.classList.add("active");
        }
        hideNodePopover();
      });
      pop.querySelector('[data-pop-action="pdf"]')?.addEventListener("click", (e) => {
        e.stopPropagation();
        if (latestEv) {
          onJumpToPdfPage({
            page: latestEv.pdfPage,
            docId: latestEv.pdfDocId || null,
            quote: latestEv.quote || null,
            figureBox: latestEv.figureBox || null,
            agentLabel: `${prof.label} • Đối chiếu`,
            color: prof.color,
          });
        }
        hideNodePopover();
      });
    }

    function renderTimelineList(sb) {
      if (!els.timelineList) return;
      renderKpiStrip(sb);
      if (!sb || sb.steps.length === 0) {
        els.timelineList.innerHTML = "";
        if (els.timelineCount) els.timelineCount.textContent = "0 bước";
        return;
      }
      if (els.timelineCount) els.timelineCount.textContent = `${sb.steps.length} bước`;
      els.timelineList.innerHTML = sb.steps.map((s, idx) => {
        const profile = AGENT_PROFILES[s.agentKey] || AGENT_PROFILES.supervisor;
        let handoffBadge = "";
        if (s.isP2P && s.handoff?.shouldDrawArc && s.handoffFromRole && s.handoffToRole) {
          handoffBadge = `<span class="ams-tl-handoff-tag p2p">⇢ ${escapeHtml(s.handoffFromRole)} → ${escapeHtml(s.handoffToRole)} [P2P]</span>`;
        } else if (s.handoff?.isP2P && s.handoff?.status && s.handoff.status !== "executed") {
          handoffBadge = `<span class="ams-tl-handoff-tag muted">P2P ${escapeHtml(s.handoff.status)}</span>`;
        } else if (s.handoffKind) {
          const cls = s.handoffKind === "revise_draft" ? " violet" : (s.handoffKind === "expand_retrieval" ? " teal" : "");
          handoffBadge = `<span class="ams-tl-handoff-tag${cls}">↺ ${escapeHtml(s.handoffKind)}</span>`;
        } else if (s.activitySource === "predicted") {
          handoffBadge = `<span class="ams-tl-handoff-tag predicted">Dự kiến tiếp theo</span>`;
        }
        return `
          <button type="button" class="ams-tl-item${idx === state.currentIndex ? " active" : ""}" data-step-idx="${idx}">
            <span class="ams-tl-num">${s.step}</span>
            <span class="ams-tl-content">
              <span class="ams-tl-row">
                <span class="ams-tl-agent" style="color:${profile.color}">${escapeHtml(s.agentLabel)}</span>
                <span class="ams-tl-dur">${escapeHtml(s.duration)}</span>
              </span>
              <span class="ams-tl-title">${escapeHtml(s.title)}</span>
              ${handoffBadge}
            </span>
          </button>
        `;
      }).join("");

      els.timelineList.querySelectorAll(".ams-tl-item").forEach((btn) => {
        btn.addEventListener("click", () => {
          const idx = parseInt(btn.dataset.stepIdx || "0", 10);
          stopPlayback();
          state.followLive = false;
          goToStep(idx);
        });
      });
    }

    function updateInspectorDetail(step) {
      if (!step) return;
      const profile = AGENT_PROFILES[step.agentKey] || AGENT_PROFILES.supervisor;
      if (els.detailAgentBadge) {
        els.detailAgentBadge.textContent = step.agentLabel;
        els.detailAgentBadge.style.background = profile.color;
      }
      if (els.detailDuration) els.detailDuration.textContent = step.duration || "—";
      if (els.detailTitle) els.detailTitle.textContent = step.title || "";
      if (els.detailModel) els.detailModel.textContent = step.model || "—";
      if (els.detailTools) els.detailTools.textContent = step.tools || stationDisplayLabel(step.station);
      if (els.detailExcerpt) els.detailExcerpt.textContent = step.excerpt || "Không có ghi chú bổ sung.";

      if (els.jumpPdfBtn && els.jumpPdfLabel) {
        if (step.pdfPage && Number.isSafeInteger(step.pdfPage)) {
          els.jumpPdfBtn.style.display = "inline-flex";
          els.jumpPdfLabel.textContent = `Đối chiếu Trang ${step.pdfPage} trên ResearchDesk`;
          els.jumpPdfBtn.onclick = () => {
            onJumpToPdfPage({
              page: step.pdfPage,
              docId: step.pdfDocId || null,
              quote: step.quote || null,
              figureBox: step.figureBox || null,
              agentLabel: `${profile.label} • Đối chiếu`,
              color: profile.color,
            });
          };
        } else {
          els.jumpPdfBtn.style.display = "none";
          els.jumpPdfBtn.onclick = null;
        }
      }
    }

    function updateNavBadges() {
      const sb = state.storyboard;
      const total = sb?.steps?.length || 0;
      const curNum = total > 0 ? Math.min(total, state.currentIndex + 1) : 0;

      if (els.navLiveDot) {
        els.navLiveDot.classList.toggle("is-live", Boolean(sb?.isLive));
        els.navLiveDot.classList.toggle("has-run", Boolean(!sb?.isLive && total > 0));
      }
      if (els.navStepBadge) {
        if (total > 0) {
          els.navStepBadge.textContent = sb.isLive ? `Live • ${curNum}/${total}` : `${curNum}/${total}`;
          els.navStepBadge.classList.add("visible");
        } else {
          els.navStepBadge.textContent = "";
          els.navStepBadge.classList.remove("visible");
        }
      }
      if (els.statusPill && els.statusText) {
        els.statusPill.classList.toggle("is-live", Boolean(sb?.isLive));
        els.statusPill.classList.toggle("is-replay", Boolean(!sb?.isLive && total > 0));
        if (!sb || total === 0) {
          els.statusText.textContent = "Sẵn sàng";
        } else if (sb.isLive) {
          els.statusText.textContent = `Live • Bước ${curNum}/${total}`;
        } else {
          els.statusText.textContent = `Replay • Bước ${curNum}/${total}`;
        }
      }
      if (els.liveBtn) {
        els.liveBtn.classList.toggle("active", Boolean(sb?.isLive && state.followLive));
      }
    }

    function clearCursorMicroTimers() {
      state.cursorMicroTimers.forEach(t => clearTimeout(t));
      state.cursorMicroTimers = [];
      if (els.stage) {
        els.stage.querySelectorAll(".is-cursor-hit").forEach(el => el.classList.remove("is-cursor-hit"));
        els.stage.querySelectorAll(".ams-mini-pdf.is-scanning").forEach(el => el.classList.remove("is-scanning"));
        els.stage.querySelectorAll(".ams-extract-pop").forEach(el => el.remove());
      }
    }

    function spawnStudioExtractPop(x, y, text, colorHex) {
      if (!els.cursorsLayer || !text) return;
      const chip = document.createElement("span");
      chip.className = "ams-extract-pop";
      chip.style.left = `${Math.round(x)}px`;
      chip.style.top = `${Math.round(Math.max(8, y - 16))}px`;
      chip.style.borderColor = colorHex;
      chip.style.color = colorHex;
      chip.textContent = text;
      els.cursorsLayer.appendChild(chip);
      const tid = setTimeout(() => {
        if (chip.parentNode) chip.remove();
      }, 1350);
      state.cursorMicroTimers.push(tid);
    }

    function hitPillWithCursor(el, colorHex, popText = "") {
      if (!el) return;
      el.classList.remove("is-cursor-hit");
      void el.offsetWidth;
      el.classList.add("is-cursor-hit");
      if (popText) {
        const r = getElementRelativeRect(el);
        if (r) spawnStudioExtractPop(r.cx, r.top, popText, colorHex);
      }
    }

    function buildConciseCursorBubble(step) {
      if (!step) return "";
      const st = step.station;
      if (st === "0") return step.subQueries?.length ? `Phân rã ${step.subQueries.length} ý` : "Phân tích truy vấn";
      if (st === "hub") return step.dispatchTarget ? `Điều phối → Trạm ${step.dispatchTarget}` : "Điều phối Hub";
      if (st === "1") return step.pdfPage ? `Truy hồi Tr.${step.pdfPage}` : (step.parallelBranches > 1 ? `Song song ×${step.parallelBranches}` : "Truy hồi BM25 + RRF");
      if (st === "2") return step.isEquationOcr ? "Quét Equation OCR" : (step.pdfPage ? `Trích xuất Tr.${step.pdfPage}` : "Đọc PDF & Vision");
      if (st === "3") return "Tổng hợp luận điểm";
      if (st === "4") {
        if (step.supportCount !== null && step.supportCount !== undefined) {
          return `NLI ✓${step.supportCount}${step.rejectCount ? ` / ✕${step.rejectCount}` : ""}`;
        }
        return "Thẩm định chéo NLI";
      }
      if (st === "5") return step.pdfPage ? `Kiểm toán Tr.${step.pdfPage}` : "Biên soạn & Kiểm toán";
      return truncate(step.title || "", 26);
    }

    function animateCursorsForStep(step) {
      if (!step) return;
      ensureCursorsMounted();
      clearCursorMicroTimers();

      // Determine which specialist roles have already participated up to this step (Figma multiplayer presence!)
      const participatedRoles = new Set();
      const sb = state.storyboard;
      if (sb && Array.isArray(sb.steps)) {
        for (let i = 0; i <= state.currentIndex && i < sb.steps.length; i++) {
          const rk = sb.steps[i]?.agentKey;
          if (rk && AGENT_PROFILES[rk]) participatedRoles.add(rk);
        }
      }

      const activeKey = AGENT_PROFILES[step.agentKey] ? step.agentKey : "supervisor";
      const activeProf = AGENT_PROFILES[activeKey] || AGENT_PROFILES.supervisor;

      // Park participated teammates subtly on outer rim of their own station; hide parallel sub-cursors cleanly
      const homeAnchors = {
        supervisor: ["hub", 0.5, -0.14],
        scout: ["1", 0.08, -0.12],
        retrieval: ["1", 0.94, 0.06],
        reader: ["2", 0.94, 0.06],
        summarizer: ["3", 0.94, 0.96],
        fact_checker: ["4", 0.94, 0.96],
        writer: ["5", 0.08, 0.96],
      };

      state.cursorNodes.forEach((node, key) => {
        if (key.startsWith("retrieval_p")) {
          const pRaf = state.cursorAnimations.get(key);
          if (pRaf) {
            cancelAnimationFrame(pRaf);
            state.cursorAnimations.delete(key);
          }
          node.classList.add("is-hidden");
          node.classList.remove("is-parallel", "is-active", "is-present", "is-clicking");
        } else if (key !== activeKey) {
          node.classList.remove("is-active", "is-clicking");
          const isPresent = participatedRoles.has(key);
          node.classList.toggle("is-present", isPresent);
          if (isPresent && homeAnchors[key]) {
            const [st, fx, fy] = homeAnchors[key];
            const pt = getAnchorPoint(st, fx, fy);
            if (!state.cursorPositions.has(key)) {
              setCursorPositionImmediate(key, pt.x, pt.y);
            } else {
              animateCursorBezier(key, pt.x, pt.y, { durationMs: 420 });
            }
          }
        }
      });

      const activeNode = state.cursorNodes.get(activeKey);
      if (activeNode) {
        activeNode.classList.remove("is-present", "is-hidden");
        activeNode.classList.add("is-active");
        const bubble = activeNode.querySelector(".ams-cursor-bubble");
        if (bubble) bubble.textContent = buildConciseCursorBubble(step);
      }

      // 1. Handoff trajectory: glide cursor right along the quadratic Bézier Handoff Arc!
      if (step.handoffKind && state.arcGeometry[step.handoffKind]) {
        const arc = state.arcGeometry[step.handoffKind];
        setCursorPositionImmediate(activeKey, arc.p0.x, arc.p0.y);
        animateCursorBezier(activeKey, arc.p2.x, arc.p2.y, {
          durationMs: 740,
          controlPoint: arc.cp,
          clickOnArrive: true,
        });
        const colorHex = arc.colorClass === "arc-amber" ? "#f59e0b" : (arc.colorClass === "arc-violet" ? "#7c3aed" : "#0d9488");
        animateHandoffParticle(arc, colorHex);

        // Recipient cursor rises to receive the baton!
        if (step.handoffToRole && state.cursorNodes.has(step.handoffToRole)) {
          const recNode = state.cursorNodes.get(step.handoffToRole);
          recNode.classList.remove("is-present", "is-hidden");
          recNode.classList.add("is-active");
          const recBubble = recNode.querySelector(".ams-cursor-bubble");
          if (recBubble) recBubble.textContent = "Tiếp nhận bàn giao";
          const recPt = getAnchorPoint(step.handoffTo, 0.36, 0.42);
          animateCursorBezier(step.handoffToRole, recPt.x, recPt.y, { durationMs: 620, clickOnArrive: false });
        }
        return;
      }

      // Stop any lingering handoff particle
      if (state.particleRaf) {
        cancelAnimationFrame(state.particleRaf);
        state.particleRaf = 0;
      }
      const pEl = document.getElementById("amsHandoffParticle");
      if (pEl) pEl.setAttribute("opacity", "0");

      // 2. Hub Dispatch: Supervisor flies to Hub, clicks dispatch, then points directly toward target station!
      if (step.station === "hub") {
        const hubPt = getAnchorPoint("hub", 0.56, 0.52);
        let aimX = hubPt.x;
        let aimY = hubPt.y;
        if (step.dispatchTarget && stationEls[step.dispatchTarget]) {
          const targetPt = getAnchorPoint(step.dispatchTarget, 0.5, 0.5);
          const dx = targetPt.x - hubPt.x;
          const dy = targetPt.y - hubPt.y;
          const dist = Math.hypot(dx, dy) || 1;
          aimX = hubPt.x + (dx / dist) * 44;
          aimY = hubPt.y + (dy / dist) * 44;
        }
        animateCursorBezier("supervisor", aimX, aimY, { durationMs: 480, clickOnArrive: true });
        return;
      }

      // 3. Parallel Retrieval Burst on Trạm 1: spawn multiple Retrieval cursors scanning pills simultaneously!
      if (step.station === "1" && step.agentKey === "retrieval" && step.parallelBranches > 1) {
        const st1El = stationEls["1"];
        const st1Pills = st1El ? Array.from(st1El.querySelectorAll(".ams-mini-pill")) : [];
        const mainTargetEl = st1Pills[0] || null;
        const mainRect = mainTargetEl ? getElementRelativeRect(mainTargetEl) : null;
        const mainPt = mainRect ? { x: mainRect.cx, y: mainRect.cy } : getAnchorPoint("1", 0.28, 0.55);
        animateCursorBezier("retrieval", mainPt.x, mainPt.y, { durationMs: 460, clickOnArrive: true });
        if (mainTargetEl) {
          state.cursorMicroTimers.push(setTimeout(() => hitPillWithCursor(mainTargetEl, activeProf.color, `+ ${step.parallelBranches} nhánh`), 480));
        }

        const fanTargets = [
          [0.36, 0.76],
          [0.62, 0.76],
          [0.84, 0.76],
        ];
        const count = Math.min(3, step.parallelBranches);
        for (let i = 1; i <= count; i++) {
          const pid = `retrieval_p${i}`;
          const pNode = state.cursorNodes.get(pid);
          if (!pNode) continue;
          pNode.classList.remove("is-hidden");
          pNode.classList.add("is-parallel");
          const pBubble = pNode.querySelector(".ams-cursor-bubble");
          const sq = state.storyboard?.subQueries?.[i - 1];
          if (pBubble) pBubble.textContent = sq ? truncate(sq, 22) : `Nhánh #${i}`;
          const startPt = getAnchorPoint("hub", 0.5, 0.5);
          if (!state.cursorPositions.has(pid)) {
            setCursorPositionImmediate(pid, startPt.x, startPt.y);
          }
          const pillEl = st1Pills[i] || null;
          const pRect = pillEl ? getElementRelativeRect(pillEl) : null;
          const [fx, fy] = fanTargets[i - 1];
          const pt = pRect ? { x: pRect.cx, y: pRect.cy } : getAnchorPoint("1", fx, fy);
          animateCursorBezier(pid, pt.x, pt.y, { durationMs: 500 + i * 95, clickOnArrive: true });
          if (pillEl) {
            state.cursorMicroTimers.push(setTimeout(() => hitPillWithCursor(pillEl, activeProf.color), 520 + i * 95));
          }
        }
        return;
      }

      // 4. Interactive Station Choreography: point, scan & click REAL elements inside the active station card!
      const stEl = stationEls[step.station];
      if (stEl) {
        // Station 2 (Reader & Vision): sweep across Mini-PDF & click OCR/Figure box with live scanbeam!
        if (step.station === "2") {
          const miniPdf = stEl.querySelector(".ams-mini-pdf");
          const ocrBox = stEl.querySelector(".ams-mini-ocr-box");
          const pdfRect = miniPdf ? getElementRelativeRect(miniPdf) : null;
          const ocrRect = ocrBox ? getElementRelativeRect(ocrBox) : null;
          if (pdfRect) {
            if (miniPdf) miniPdf.classList.add("is-scanning");
            animateCursorBezier(activeKey, pdfRect.left + 20, pdfRect.top + 26, { durationMs: 420, clickOnArrive: false });
            const destX = ocrRect ? ocrRect.cx : (pdfRect.right - 26);
            const destY = ocrRect ? ocrRect.cy : (pdfRect.bottom - 16);
            state.cursorMicroTimers.push(setTimeout(() => {
              if (!state.isVisible) return;
              animateCursorBezier(activeKey, destX, destY, { durationMs: 440, clickOnArrive: true });
            }, 440));
            state.cursorMicroTimers.push(setTimeout(() => {
              if (!state.isVisible) return;
              hitPillWithCursor(
                ocrBox || miniPdf,
                activeProf.color,
                step.pdfPage ? `+ Trích xuất Tr.${step.pdfPage}` : "+ Trích xuất PDF"
              );
            }, 900));
            return;
          }
        }

        // Stations 0, 1, 3, 4, 5: inspect & click real pills inside the station card!
        const pills = Array.from(stEl.querySelectorAll(".ams-mini-pill"));
        const primaryEl =
          (step.station === "4" && stEl.querySelector(".ams-mini-pill.support")) ||
          (step.station === "5" && stEl.querySelector(".ams-mini-pill.highlight")) ||
          pills[0] ||
          null;
        const secondaryEl =
          (step.station === "4" && stEl.querySelector(".ams-mini-pill.reject")) ||
          (pills.length > 1 ? pills[Math.min(pills.length - 1, 2)] : null);

        const r1 = primaryEl ? getElementRelativeRect(primaryEl) : null;
        if (r1) {
          const popByStation = {
            "0": "+ Phân rã truy vấn",
            "1": step.pdfPage ? `+ Truy hồi Tr.${step.pdfPage}` : "+ Truy hồi RRF",
            "3": "+ Tổng hợp luận điểm",
            "4": `✓ NLI (${sb?.supportCount || 0})`,
            "5": `✓ Kiểm toán (${sb?.citationCount || 0})`,
          };
          animateCursorBezier(activeKey, r1.cx, r1.cy, { durationMs: 460, clickOnArrive: true });
          state.cursorMicroTimers.push(setTimeout(() => {
            if (!state.isVisible) return;
            hitPillWithCursor(primaryEl, activeProf.color, popByStation[step.station] || "");
          }, 480));
          if (secondaryEl && secondaryEl !== primaryEl) {
            const r2 = getElementRelativeRect(secondaryEl);
            if (r2) {
              state.cursorMicroTimers.push(setTimeout(() => {
                if (!state.isVisible) return;
                animateCursorBezier(activeKey, r2.cx, r2.cy, { durationMs: 420, clickOnArrive: true });
                state.cursorMicroTimers.push(setTimeout(() => hitPillWithCursor(secondaryEl, activeProf.color), 440));
              }, 720));
            }
          }
          return;
        }
      }

      // Fallback anchor if station has no pills yet
      const pt = getAnchorPoint(step.station, 0.72, 0.72);
      animateCursorBezier(activeKey, pt.x, pt.y, { durationMs: 500, clickOnArrive: true });
    }

    function goToStep(index) {
      const sb = state.storyboard;
      if (!sb || sb.steps.length === 0) return;
      const clamped = Math.max(0, Math.min(index, sb.steps.length - 1));
      state.currentIndex = clamped;
      const step = sb.steps[clamped];

      // Update station active/visited states
      const visited = new Set();
      for (let i = 0; i < clamped; i++) visited.add(sb.steps[i].station);

      Object.entries(stationEls).forEach(([key, el]) => {
        if (!el) return;
        const isActive = step.station === key;
        el.classList.toggle("active", isActive);
        el.classList.toggle("visited", !isActive && visited.has(key));
        el.classList.toggle("is-handoff-target", Boolean(step.handoffKind && step.handoffTo === key));

        const stateEl = document.getElementById(`amsSt${key}State`);
        if (stateEl) {
          stateEl.textContent = isActive ? "Đang chạy" : (visited.has(key) ? "Hoàn tất" : "Chờ");
        }
      });

      renderStationContents(sb, step);
      updateInspectorDetail(step);

      // Sync slider & counter
      if (els.stepSlider) {
        els.stepSlider.max = String(Math.max(0, sb.steps.length - 1));
        els.stepSlider.value = String(clamped);
      }
      if (els.stepCounter) {
        els.stepCounter.textContent = `${clamped + 1} / ${sb.steps.length}`;
      }
      if (els.prevBtn) els.prevBtn.disabled = clamped <= 0;
      if (els.nextBtn) els.nextBtn.disabled = clamped >= sb.steps.length - 1;

      // Highlight & auto-scroll active timeline item
      if (els.timelineList) {
        els.timelineList.querySelectorAll(".ams-tl-item").forEach((item, idx) => {
          const isCur = idx === clamped;
          item.classList.toggle("active", isCur);
          if (isCur && state.isVisible) {
            try { item.scrollIntoView({ block: "nearest", behavior: "smooth" }); } catch (_) {}
          }
        });
      }

      updateNavBadges();

      if (state.isVisible) {
        redrawSvgConnectors();
        animateCursorsForStep(step);
      }
      onStepSynced(step, clamped, sb.steps.length);
    }

    function syncPlayButtonIcon() {
      if (!els.playIcon) return;
      els.playIcon.innerHTML = state.isPlaying
        ? `<rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/>`
        : `<polygon points="6 4 20 12 6 20 6 4"/>`;
    }

    function startPlayback() {
      if (!state.storyboard || state.storyboard.steps.length <= 1) return;
      stopPlayback();
      state.isPlaying = true;
      state.followLive = false;
      syncPlayButtonIcon();

      // If already at the final step, restart cleanly from Step 1
      if (state.currentIndex >= state.storyboard.steps.length - 1) {
        goToStep(0);
      }

      const intervalMs = SPEED_INTERVAL_MS[state.speed] || 1550;
      state.playTimer = setInterval(() => {
        if (!state.storyboard || !state.isVisible) return;
        if (state.currentIndex < state.storyboard.steps.length - 1) {
          goToStep(state.currentIndex + 1);
        } else {
          stopPlayback();
        }
      }, intervalMs);
    }

    function stopPlayback() {
      if (state.playTimer) {
        clearInterval(state.playTimer);
        state.playTimer = null;
      }
      state.isPlaying = false;
      syncPlayButtonIcon();
    }

    function showEmptyState() {
      stopPlayback();
      hideNodePopover();
      state.storyboard = null;
      state.currentIndex = 0;
      if (els.emptyState) els.emptyState.style.display = "flex";
      if (els.stage) els.stage.style.display = "none";
      if (els.playbackBar) els.playbackBar.style.display = "none";
      if (els.queryPill) els.queryPill.style.display = "none";
      if (els.timelineList) els.timelineList.innerHTML = "";
      if (els.timelineCount) els.timelineCount.textContent = "0 bước";
      if (els.detailAgentBadge) {
        els.detailAgentBadge.textContent = "CHỜ DỮ LIỆU";
        els.detailAgentBadge.style.background = "#004ac6";
      }
      if (els.detailDuration) els.detailDuration.textContent = "—";
      if (els.detailTitle) els.detailTitle.textContent = "Chọn một phiên nghiên cứu để xem chi tiết từng bước điều phối.";
      if (els.detailModel) els.detailModel.textContent = "—";
      if (els.detailTools) els.detailTools.textContent = "—";
      if (els.detailExcerpt) els.detailExcerpt.textContent = "Chưa có sự kiện thực thi.";
      if (els.jumpPdfBtn) els.jumpPdfBtn.style.display = "none";
      updateNavBadges();
    }

    function loadStoryboard(sb, { preserveIndex = false, jumpToLatest = false, autoPlay = false } = {}) {
      if (!sb || !sb.steps || sb.steps.length === 0) {
        showEmptyState();
        return;
      }

      const prevRunId = state.storyboard?.runId;
      const prevLen = state.storyboard?.steps?.length || 0;
      state.storyboard = sb;

      if (els.emptyState) els.emptyState.style.display = "none";
      if (els.stage) els.stage.style.display = "block";
      if (els.playbackBar) els.playbackBar.style.display = "flex";
      if (els.queryPill && els.queryText) {
        if (sb.query) {
          els.queryText.textContent = sb.query;
          els.queryPill.style.display = "inline-flex";
        } else {
          els.queryPill.style.display = "none";
        }
      }

      renderTimelineList(sb);

      let targetIdx = 0;
      if (jumpToLatest) {
        targetIdx = sb.steps.length - 1;
      } else if (preserveIndex && prevRunId && prevRunId === sb.runId) {
        if (state.followLive && sb.steps.length > prevLen) {
          targetIdx = sb.steps.length - 1;
        } else {
          targetIdx = Math.min(state.currentIndex, sb.steps.length - 1);
        }
      } else {
        targetIdx = sb.isLive ? sb.steps.length - 1 : 0;
      }

      if (state.isVisible && prevRunId !== sb.runId) {
        requestAnimationFrame(() => {
          redrawSvgConnectors();
          positionAllCursorsAtHome(true);
          goToStep(targetIdx);
          if (autoPlay && !sb.isLive) startPlayback();
        });
      } else {
        goToStep(targetIdx);
        if (autoPlay && state.isVisible && !sb.isLive) startPlayback();
      }
    }

    function populateRunSelector() {
      if (!els.runSelect) return;
      if (state.sessionRuns.length <= 1) {
        els.runSelect.style.display = "none";
        els.runSelect.innerHTML = "";
        return;
      }
      els.runSelect.style.display = "inline-block";
      els.runSelect.innerHTML = state.sessionRuns.map((r, idx) => {
        const q = truncate(r.question || r.query || `Lượt #${idx + 1}`, 34);
        const sel = r.id === state.selectedRunId ? " selected" : "";
        return `<option value="${escapeHtml(r.id)}"${sel}>Lượt ${idx + 1}: ${escapeHtml(q)}</option>`;
      }).join("");
    }

    /* ---------- Public Controller API ---------- */
    function setSessionRuns(runs = [], sessionMeta = {}, { selectRunId = null, autoPlay = false } = {}) {
      state.sessionRuns = Array.isArray(runs) ? runs.filter(Boolean) : [];
      state.sessionMeta = sessionMeta || {};
      if (state.sessionRuns.length === 0) {
        state.selectedRunId = null;
        populateRunSelector();
        showEmptyState();
        return;
      }
      const chosen = (selectRunId && state.sessionRuns.find(r => r.id === selectRunId))
        || state.sessionRuns[state.sessionRuns.length - 1];
      state.selectedRunId = chosen.id;
      populateRunSelector();
      state.followLive = Boolean(chosen.status === "processing" || chosen.status === "running");
      const sb = compileRunToStoryboard(chosen, state.sessionMeta);
      loadStoryboard(sb, { preserveIndex: false, jumpToLatest: sb.isLive, autoPlay });
    }

    function openRunReplay(runData, sessionMeta = {}, { autoPlay = true } = {}) {
      if (!runData) return;
      if (sessionMeta && Object.keys(sessionMeta).length > 0) {
        state.sessionMeta = sessionMeta;
      }
      if (runData.id) {
        const idx = state.sessionRuns.findIndex(r => r.id === runData.id);
        if (idx >= 0) state.sessionRuns[idx] = runData;
        else state.sessionRuns.push(runData);
        state.selectedRunId = runData.id;
        populateRunSelector();
      }
      stopPlayback();
      const sb = compileRunToStoryboard(runData, state.sessionMeta);
      state.followLive = sb.isLive;
      loadStoryboard(sb, { preserveIndex: false, jumpToLatest: sb.isLive, autoPlay: autoPlay && !sb.isLive });
    }

    function onLiveRunUpdate(runData, sessionMeta = {}, options = {}) {
      if (!runData) return;
      if (sessionMeta && Object.keys(sessionMeta).length > 0) {
        state.sessionMeta = { ...state.sessionMeta, ...sessionMeta };
      }
      const frame = options && options.frame && typeof options.frame === "object" ? options.frame : null;
      if (frame) {
        state.lastFrame = frame;
      }
      if (runData.id) {
        const idx = state.sessionRuns.findIndex(r => r.id === runData.id);
        if (idx >= 0) state.sessionRuns[idx] = runData;
        else state.sessionRuns.push(runData);
        if (!state.selectedRunId || state.selectedRunId === runData.id || state.followLive) {
          state.selectedRunId = runData.id;
        }
        populateRunSelector();
      }
      if (state.selectedRunId && runData.id && state.selectedRunId !== runData.id) {
        return;
      }
      const frameSig = frame
        ? `${frame.runId || runData.id || ""}:${frame.status || runData.status || ""}:${frame.lastSequence ?? 0}:${frame.events?.length ?? 0}:${frame.acceptedEvents?.length ?? 0}:${Boolean(options?.awaitingFinalMotion)}`
        : null;
      if (frameSig && state.lastCompiledFrameSig === frameSig && state.storyboard) {
        return;
      }
      state.lastCompiledFrameSig = frameSig;
      const sb = compileRunToStoryboard(runData, state.sessionMeta);
      loadStoryboard(sb, { preserveIndex: true, jumpToLatest: state.followLive });
    }

    function setVisible(visible, { autoPlayIfReplay = false } = {}) {
      state.isVisible = Boolean(visible);
      if (els.root) {
        els.root.setAttribute("aria-hidden", visible ? "false" : "true");
      }
      if (visible) {
        if (state.storyboard && state.storyboard.steps.length > 0) {
          requestAnimationFrame(() => {
            redrawSvgConnectors();
            if (state.cursorPositions.size === 0) {
              positionAllCursorsAtHome(true);
            }
            goToStep(state.currentIndex);
            if (autoPlayIfReplay && !state.storyboard.isLive && !state.isPlaying) {
              startPlayback();
            }
          });
        }
      } else {
        stopPlayback();
        hideNodePopover();
        clearCursorMicroTimers();
        state.cursorAnimations.forEach(rafId => cancelAnimationFrame(rafId));
        state.cursorAnimations.clear();
        if (state.particleRaf) {
          cancelAnimationFrame(state.particleRaf);
          state.particleRaf = 0;
        }
      }
    }

    function reset() {
      state.cursorAnimations.forEach(rafId => cancelAnimationFrame(rafId));
      state.cursorAnimations.clear();
      if (state.particleRaf) {
        cancelAnimationFrame(state.particleRaf);
        state.particleRaf = 0;
      }
      state.sessionRuns = [];
      state.sessionMeta = {};
      state.selectedRunId = null;
      populateRunSelector();
      showEmptyState();
    }

    /* ---------- Wire Studio DOM Events ---------- */
    if (els.playBtn) {
      els.playBtn.addEventListener("click", () => {
        if (state.isPlaying) stopPlayback();
        else startPlayback();
      });
    }
    if (els.prevBtn) {
      els.prevBtn.addEventListener("click", () => {
        stopPlayback();
        state.followLive = false;
        goToStep(state.currentIndex - 1);
      });
    }
    if (els.nextBtn) {
      els.nextBtn.addEventListener("click", () => {
        stopPlayback();
        state.followLive = false;
        goToStep(state.currentIndex + 1);
      });
    }
    if (els.stepSlider) {
      els.stepSlider.addEventListener("input", () => {
        stopPlayback();
        state.followLive = false;
        goToStep(parseInt(els.stepSlider.value, 10) || 0);
      });
    }
    if (els.liveBtn) {
      els.liveBtn.addEventListener("click", () => {
        stopPlayback();
        state.followLive = true;
        if (state.storyboard && state.storyboard.steps.length > 0) {
          goToStep(state.storyboard.steps.length - 1);
        }
      });
    }
    if (els.runSelect) {
      els.runSelect.addEventListener("change", () => {
        const id = els.runSelect.value;
        const found = state.sessionRuns.find(r => r.id === id);
        if (found) openRunReplay(found, state.sessionMeta, { autoPlay: false });
      });
    }
    if (els.toggleInspectorBtn && els.inspector) {
      els.toggleInspectorBtn.addEventListener("click", () => {
        state.inspectorOpen = !state.inspectorOpen;
        els.inspector.classList.toggle("collapsed", !state.inspectorOpen);
        els.toggleInspectorBtn.classList.toggle("active", state.inspectorOpen);
        setTimeout(() => {
          if (state.isVisible) {
            redrawSvgConnectors();
            if (state.storyboard?.steps?.[state.currentIndex]) {
              animateCursorsForStep(state.storyboard.steps[state.currentIndex]);
            }
          }
        }, 230);
      });
    }
    if (els.backToResearchBtn) {
      els.backToResearchBtn.addEventListener("click", () => onRequestResearchView());
    }

    document.querySelectorAll(".ams-speed-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.speed = String(btn.dataset.speed || "1");
        document.querySelectorAll(".ams-speed-btn").forEach(b => b.classList.toggle("active", b === btn));
        if (state.isPlaying) startPlayback();
      });
    });

    // Click any Station card -> seek straight to the latest step at that station (or cycle if already on it)!
    Object.entries(stationEls).forEach(([stKey, el]) => {
      if (!el) return;
      el.addEventListener("click", () => {
        if (!state.storyboard || state.storyboard.steps.length === 0) return;
        const matchingIndices = [];
        state.storyboard.steps.forEach((s, i) => {
          if (s.station === stKey) matchingIndices.push(i);
        });
        if (!matchingIndices.length) return;
        const curPos = matchingIndices.indexOf(state.currentIndex);
        const idx = curPos >= 0
          ? matchingIndices[(curPos + 1) % matchingIndices.length]
          : matchingIndices[matchingIndices.length - 1];
        stopPlayback();
        state.followLive = false;
        goToStep(idx);
        showFloatingNodeInspector(stKey, matchingIndices);
      });
    });

    // Keyboard shortcuts when Motion Studio is visible
    document.addEventListener("keydown", (e) => {
      if (!state.isVisible) return;
      const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : "";
      if (tag === "input" || tag === "textarea" || tag === "select") return;
      if (e.code === "Space") {
        e.preventDefault();
        if (state.isPlaying) stopPlayback();
        else startPlayback();
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        stopPlayback();
        state.followLive = false;
        goToStep(state.currentIndex - 1);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        stopPlayback();
        state.followLive = false;
        goToStep(state.currentIndex + 1);
      }
    });

    // Dynamic ResizeObserver so SVG connectors & cursor anchors NEVER misalign on resize!
    if (typeof ResizeObserver !== "undefined" && els.stage) {
      state.resizeObserver = new ResizeObserver(() => {
        if (!state.isVisible || !state.storyboard) return;
        redrawSvgConnectors();
        const curStep = state.storyboard.steps[state.currentIndex];
        if (curStep) animateCursorsForStep(curStep);
      });
      state.resizeObserver.observe(els.stage);
    }

    function syncToFrame(frame) {
      if (!frame || !state.storyboard || !Array.isArray(state.storyboard.steps) || state.storyboard.steps.length === 0) return;
      const steps = state.storyboard.steps;
      const curEv = frame.currentEvent || frame.latestAcceptedEvent || null;
      const totalV2 = Math.max(1, Number(frame.allEventCount || frame.stepCount || 1));
      const idxV2 = Math.max(0, Number(frame.playhead ?? frame.stepIndex ?? 0));

      let targetIdx = Math.min(steps.length - 1, Math.round((idxV2 / Math.max(1, totalV2 - 1)) * (steps.length - 1)));
      if (curEv && curEv.action) {
        const curRole = normalizeRoleKey(curEv.role || "");
        const curAct = String(curEv.action || "").toLowerCase();
        // Find the closest step index whose action/role matches `curEv` around the proportional position
        let bestIdx = -1;
        let bestDist = Infinity;
        for (let i = 0; i < steps.length; i++) {
          const st = steps[i];
          const sameAction = st.action && String(st.action).toLowerCase() === curAct;
          const sameRole = curRole && st.agentKey && normalizeRoleKey(st.agentKey) === curRole;
          if (sameAction && sameRole) {
            const d = Math.abs(i - targetIdx);
            if (d < bestDist) {
              bestDist = d;
              bestIdx = i;
            }
          }
        }
        if (bestIdx >= 0) targetIdx = bestIdx;
      }
      if (targetIdx !== state.currentIndex || !state.isVisible) {
        goToStep(targetIdx);
      }
    }

    return {
      setSessionRuns,
      openRunReplay,
      onLiveRunUpdate,
      setVisible,
      reset,
      goToStep,
      syncToFrame,
      startPlayback,
      stopPlayback,
      getState: () => ({
        isVisible: state.isVisible,
        currentIndex: state.currentIndex,
        stepCount: state.storyboard?.steps?.length || 0,
        runId: state.storyboard?.runId || null,
      }),
    };
  }

  /* ==================== LIVE PDF AGENT OVERLAY (USER V2 ON REAL #pdfPagesStack) ==================== */
  function createPdfAgentOverlay(callbacks = {}) {
    const toggleBtn = typeof document !== "undefined" ? document.getElementById("pdfAgentOverlayBtn") : null;
    const pdfjsContainer = typeof document !== "undefined" ? document.getElementById("pdfjsContainer") : null;
    const pagesStack = typeof document !== "undefined" ? document.getElementById("pdfPagesStack") : null;
    const liveBarEl = typeof document !== "undefined" ? document.getElementById("pdfLiveTheatreBar") : null;
    const liveBarDot = typeof document !== "undefined" ? document.getElementById("pltbAgentDot") : null;
    const liveBarName = typeof document !== "undefined" ? document.getElementById("pltbAgentName") : null;
    const liveBarAction = typeof document !== "undefined" ? document.getElementById("pltbActionText") : null;
    const liveBarPages = typeof document !== "undefined" ? document.getElementById("pltbPages") : null;
    const liveBarNli = typeof document !== "undefined" ? document.getElementById("pltbNliBadge") : null;
    const liveBarFollowBtn = typeof document !== "undefined" ? document.getElementById("pltbFollowBtn") : null;
    const liveBarCloseBtn = typeof document !== "undefined" ? document.getElementById("pltbCloseBtn") : null;

    const computeExactHighlightRects = typeof callbacks.computeExactHighlightRects === "function"
      ? callbacks.computeExactHighlightRects
      : null;
    const getPageSlot = typeof callbacks.getPageSlot === "function" ? callbacks.getPageSlot : null;
    const getPdfScale = typeof callbacks.getPdfScale === "function" ? callbacks.getPdfScale : () => 1.0;
    const defaultEnsurePageRendered = typeof callbacks.ensurePageRendered === "function" ? callbacks.ensurePageRendered : null;
    const getMountedDocId = typeof callbacks.getMountedDocId === "function" ? callbacks.getMountedDocId : null;
    const getMountedDocName = typeof callbacks.getMountedDocName === "function" ? callbacks.getMountedDocName : null;
    const getRenderJobId = typeof callbacks.getRenderJobId === "function" ? callbacks.getRenderJobId : null;

    const ROLE_TONE = {
      supervisor: "blue",
      scout: "cyan",
      retrieval: "teal",
      reader: "amber",
      summarizer: "violet",
      fact_checker: "green",
      writer: "blue",
    };

    const state = {
      enabled: typeof localStorage !== "undefined" ? localStorage.getItem("researchdesk_pdf_agent_overlay") !== "0" : true,
      userTookScrollControl: false,
      barDismissed: false,
      knownPages: [],
      cancelScroll: null,
      fadeTimer: null,
      sweepTimer: null,
      overlayClearTimer: null,
      patrolTimer: null,
      patrolPhase: 0,
      patrolRole: "retrieval",
      patrolPage: 1,
      patrolAction: "",
      paintToken: 0,
      lastEvidenceAnchor: null,
      cursorEl: null,
      secondaryCursorEl: null,
      scanBeamEl: null,
      currentPage: null,
      lastLiveSignature: "",
      liveRunId: null,
      appliedSteps: new Set(),
      paintedSteps: new Set(),
      renderedBoxes: [],
      isLiveRunning: false,
    };

    const normOverlayDocToken = (v) => String(v || "").trim().toLowerCase().replace(/\.pdf$/i, "");
    function targetMatchesOverlayMountedDoc(target, mountedDocId, mountedDocName) {
      if (!target || typeof target !== "object") return true;
      const tId = normOverlayDocToken(target.catalog_id || target.document_id || target.docId || target.doc_id);
      const tName = normOverlayDocToken(target.doc_name || target.docName || target.document_name);
      const mId = normOverlayDocToken(mountedDocId);
      const mName = normOverlayDocToken(mountedDocName);
      if (tId && mId) return tId === mId;
      if (tName && mName) return tName === mName;
      if (tId && mName && !mId) return tId === mName;
      if (tName && mId && !mName) return tName === mId;
      return true;
    }

    function syncFollowButton() {
      if (!liveBarFollowBtn) return;
      const following = !state.userTookScrollControl;
      liveBarFollowBtn.classList.toggle("active", following);
      liveBarFollowBtn.textContent = following ? "Theo dõi" : "Bám lại";
    }

    function hideLiveTheatreBar() {
      if (liveBarEl) liveBarEl.style.display = "none";
    }

    function updateLiveTheatreBar({ visible = true, roleKey = "supervisor", pageNo = null, actionText = "", pages = null, nliText = null, nliOk = true } = {}) {
      if (!liveBarEl) return;
      if (!visible || !state.enabled || state.barDismissed) {
        liveBarEl.style.display = "none";
        return;
      }
      liveBarEl.style.display = "flex";
      const prof = AGENT_PROFILES[roleKey] || AGENT_PROFILES.supervisor;
      if (liveBarDot) liveBarDot.style.background = prof.color;
      if (liveBarName) {
        liveBarName.textContent = pageNo ? `${prof.label} • Tr.${pageNo}` : prof.label;
        liveBarName.style.color = prof.color;
      }
      if (liveBarAction) {
        liveBarAction.textContent = truncate(actionText || `Đang xử lý Trang ${pageNo || 1}`, 56);
      }
      if (Array.isArray(pages) && pages.length > 0) {
        const uniq = Array.from(new Set(pages.map(p => parseInt(p, 10)).filter(n => Number.isSafeInteger(n) && n >= 1)));
        if (uniq.length > 0) state.knownPages = uniq.slice(0, 6);
      } else if (pageNo && !state.knownPages.includes(pageNo)) {
        state.knownPages = [...state.knownPages, pageNo].slice(0, 6);
      }
      if (liveBarPages) {
        const list = state.knownPages;
        liveBarPages.innerHTML = list.map(p => `
          <button type="button" class="pltb-page-chip${p === pageNo ? " is-active" : ""}" data-pltb-page="${p}" title="Cuộn tới Trang ${p}">Tr.${p}</button>
        `).join("");
        liveBarPages.querySelectorAll(".pltb-page-chip").forEach((btn) => {
          btn.addEventListener("click", (e) => {
            e.stopPropagation();
            const targetP = parseInt(btn.dataset.pltbPage, 10);
            if (!Number.isSafeInteger(targetP) || !pagesStack || !pdfjsContainer) return;
            const wEl = pagesStack.querySelector(`.pdf-page-wrapper[data-page="${targetP}"]`);
            if (wEl) {
              if (state.cancelScroll) state.cancelScroll();
              state.cancelScroll = smoothScrollTo(pdfjsContainer, Math.max(0, wEl.offsetTop - 12), 520);
            }
          });
        });
      }
      if (liveBarNli) {
        if (nliText) {
          liveBarNli.style.display = "inline-flex";
          liveBarNli.textContent = nliText;
          liveBarNli.classList.toggle("is-warn", !nliOk);
        } else {
          liveBarNli.style.display = "none";
        }
      }
      syncFollowButton();
    }

    if (liveBarFollowBtn) {
      liveBarFollowBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        state.userTookScrollControl = !state.userTookScrollControl;
        syncFollowButton();
        if (!state.userTookScrollControl && state.currentPage && pagesStack && pdfjsContainer) {
          const wEl = pagesStack.querySelector(`.pdf-page-wrapper[data-page="${state.currentPage}"]`);
          if (wEl) {
            if (state.cancelScroll) state.cancelScroll();
            state.cancelScroll = smoothScrollTo(pdfjsContainer, Math.max(0, wEl.offsetTop - 12), 520);
          }
        }
      });
    }
    if (liveBarCloseBtn) {
      liveBarCloseBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        state.barDismissed = true;
        hideLiveTheatreBar();
      });
    }

    function syncToggleButton() {
      if (!toggleBtn) return;
      toggleBtn.classList.toggle("active", state.enabled);
      toggleBtn.setAttribute("aria-pressed", state.enabled ? "true" : "false");
    }

    function cancelSweepTimer() {
      if (state.sweepTimer) {
        clearTimeout(state.sweepTimer);
        state.sweepTimer = null;
      }
    }

    function stopPatrol() {
      if (state.patrolTimer) {
        clearInterval(state.patrolTimer);
        state.patrolTimer = null;
      }
      if (state.scanBeamEl && state.scanBeamEl.parentNode) {
        state.scanBeamEl.remove();
      }
      state.scanBeamEl = null;
    }

    function clearLiveOverlays() {
      if (state.overlayClearTimer) {
        clearTimeout(state.overlayClearTimer);
        state.overlayClearTimer = null;
      }
      state.renderedBoxes = [];
      state.lastEvidenceAnchor = null;
      if (pagesStack) {
        pagesStack.querySelectorAll(".pdf-live-theatre-layer").forEach((el) => el.remove());
      }
    }

    function clearCursor({ keepOverlays = false } = {}) {
      state.paintToken += 1;
      cancelSweepTimer();
      stopPatrol();
      if (state.fadeTimer) {
        clearTimeout(state.fadeTimer);
        state.fadeTimer = null;
      }
      if (state.cursorEl && state.cursorEl.parentNode) {
        state.cursorEl.remove();
      }
      if (state.secondaryCursorEl && state.secondaryCursorEl.parentNode) {
        state.secondaryCursorEl.remove();
      }
      state.cursorEl = null;
      state.secondaryCursorEl = null;
      state.currentPage = null;
      if (!keepOverlays) {
        clearLiveOverlays();
      }
    }

    // Respect manual user scroll immediately (same philosophy as smoothMotion.ts!)
    function onManualScrollIntent() {
      if (state.cancelScroll) {
        state.cancelScroll();
        state.cancelScroll = null;
      }
      state.userTookScrollControl = true;
      syncFollowButton();
    }

    if (pdfjsContainer) {
      pdfjsContainer.addEventListener("wheel", onManualScrollIntent, { passive: true });
      pdfjsContainer.addEventListener("touchstart", onManualScrollIntent, { passive: true });
      pdfjsContainer.addEventListener("pointerdown", onManualScrollIntent, { passive: true });
    }

    if (toggleBtn) {
      syncToggleButton();
      toggleBtn.addEventListener("click", () => {
        state.enabled = !state.enabled;
        if (typeof localStorage !== "undefined") {
          localStorage.setItem("researchdesk_pdf_agent_overlay", state.enabled ? "1" : "0");
        }
        syncToggleButton();
        if (!state.enabled) clearCursor();
      });
    }

    function getOrCreateTheatreLayer(wrapper) {
      if (!wrapper) return null;
      let layer = wrapper.querySelector(".pdf-live-theatre-layer");
      if (!layer) {
        layer = document.createElement("div");
        layer.className = "pdf-live-theatre-layer";
        wrapper.appendChild(layer);
      }
      return layer;
    }

    function ensureScanBeamOnWrapper(wrapper, color, yPercent = 28) {
      if (!state.enabled || !wrapper) return;
      if (!state.scanBeamEl || state.scanBeamEl.parentNode !== wrapper) {
        if (state.scanBeamEl && state.scanBeamEl.parentNode) state.scanBeamEl.remove();
        const beam = document.createElement("div");
        beam.className = "pdf-live-scanbeam";
        wrapper.appendChild(beam);
        state.scanBeamEl = beam;
      }
      state.scanBeamEl.style.setProperty("--scan-color", color || "#004ac6");
      state.scanBeamEl.style.top = `${Math.max(6, Math.min(90, yPercent))}%`;
    }

    function buildCursorDom(isSecondary = false) {
      const el = document.createElement("div");
      el.className = isSecondary ? "pdf-agent-cursor is-secondary" : "pdf-agent-cursor";
      el.innerHTML = `
        <div class="pdf-agent-cursor-icon-wrap">
          <span class="pdf-agent-cursor-ping"></span>
          ${buildPrecisionCursorSvg("#1d3b8b", "rd-cursor-svg")}
        </div>
        <div class="pdf-agent-cursor-tags">
          <span class="pdf-agent-cursor-name"></span>
          <span class="pdf-agent-cursor-action"></span>
        </div>
      `;
      return el;
    }

    function renderCursorOnPage(pageNo, { xPx = null, yPx = null, xPercent = 48, yPercent = 34, agentLabel = "Agent", actionText = "", color = "#004ac6", autoHideMs = 0, autoScroll = true, secondary = false } = {}) {
      if (!state.enabled || !pagesStack) return;
      const p = Math.max(1, parseInt(pageNo, 10) || 1);
      const wrapper = pagesStack.querySelector(`.pdf-page-wrapper[data-page="${p}"]`);
      if (!wrapper) return;

      if (!secondary && state.fadeTimer) {
        clearTimeout(state.fadeTimer);
        state.fadeTimer = null;
      }

      const w = wrapper.clientWidth || parseFloat(wrapper.style.width) || 460;
      const h = wrapper.clientHeight || parseFloat(wrapper.style.height) || 640;
      const clampedX = Math.max(14, Math.min(w - 22, xPx !== null ? xPx : (w * xPercent) / 100));
      const clampedY = Math.max(14, Math.min(h - 38, yPx !== null ? yPx : (h * yPercent) / 100));
      const flipLeft = clampedX > w * 0.62;

      const prop = secondary ? "secondaryCursorEl" : "cursorEl";
      if (!state[prop] || state[prop].parentNode !== wrapper) {
        if (state[prop] && state[prop].parentNode) state[prop].remove();
        const el = buildCursorDom(secondary);
        el.style.transform = `translate3d(${Math.max(8, Math.round(clampedX - 24))}px, ${Math.max(8, Math.round(clampedY - 14))}px, 0)`;
        wrapper.appendChild(el);
        state[prop] = el;
        if (!secondary) state.currentPage = p;
        void el.offsetWidth;
      }

      const targetEl = state[prop];
      targetEl.style.color = color;
      targetEl.classList.toggle("is-flipped-left", flipLeft);
      const pathEl = targetEl.querySelector("path");
      const ping = targetEl.querySelector(".pdf-agent-cursor-ping");
      const nameEl = targetEl.querySelector(".pdf-agent-cursor-name");
      const actEl = targetEl.querySelector(".pdf-agent-cursor-action");
      if (pathEl) pathEl.setAttribute("fill", color);
      if (ping) ping.style.borderColor = color;
      if (nameEl) {
        nameEl.textContent = agentLabel;
        nameEl.style.backgroundColor = color;
      }
      if (actEl) {
        actEl.textContent = truncate(actionText || `Đang xử lý Trang ${p}`, 44);
        actEl.style.display = actionText ? "block" : "none";
      }

      targetEl.classList.remove("fading");
      targetEl.style.transform = `translate3d(${Math.round(clampedX)}px, ${Math.round(clampedY)}px, 0)`;

      if (!secondary && autoScroll && pdfjsContainer && !state.userTookScrollControl) {
        const targetTop = Math.max(0, wrapper.offsetTop + clampedY - pdfjsContainer.clientHeight * 0.36);
        if (state.cancelScroll) state.cancelScroll();
        state.cancelScroll = smoothScrollTo(pdfjsContainer, targetTop, 680);
      }

      if (!secondary && autoHideMs > 0) {
        state.fadeTimer = setTimeout(() => {
          if (state.cursorEl) state.cursorEl.classList.add("fading");
          state.fadeTimer = setTimeout(() => clearCursor({ keepOverlays: true }), 320);
        }, autoHideMs);
      }
    }

    function startLivePatrol() {
      // No point on the page is implied by a waiting event.
      stopPatrol();
    }
    async function paintEvidenceOnPdf(target, { roleKey = "reader", actionText = "", tagText = "", ensurePageRendered = null, autoScroll = true, renderJobId = null, onSuccess = null } = {}) {
      if (!state.enabled || !pagesStack || !target) return false;
      if (pdfjsContainer && pdfjsContainer.style.display === "none") return false;
      const myToken = ++state.paintToken;
      cancelSweepTimer();

      const totalPages = pagesStack.querySelectorAll(".pdf-page-wrapper").length || 1;
      const pageNo = Math.min(totalPages, Math.max(1, parseInt(target.page || target.page_no, 10) || 1));
      const wrapper = pagesStack.querySelector(`.pdf-page-wrapper[data-page="${pageNo}"]`);
      if (!wrapper) return false;
      const initialWrapPage = wrapper.dataset.page || "";

      // PRE-RENDER GUARD: verify mounted document ID + render generation BEFORE waiting for page render!
      const initialJobId = getRenderJobId ? getRenderJobId() : (renderJobId ?? null);
      const initialMountedDocId = (getMountedDocId ? getMountedDocId() : null) || wrapper.dataset.docId || pagesStack.dataset.docId || null;
      const initialMountedDocName = (getMountedDocName ? getMountedDocName() : null) || wrapper.dataset.docName || pagesStack.dataset.docName || null;
      if (!targetMatchesOverlayMountedDoc(target, initialMountedDocId, initialMountedDocName)) {
        return false;
      }

      const renderer = ensurePageRendered || defaultEnsurePageRendered;
      let slot = getPageSlot ? getPageSlot(pageNo) : null;
      if (slot && slot.docId && !targetMatchesOverlayMountedDoc(target, slot.docId, slot.docName || initialMountedDocName)) {
        return false;
      }
      if ((!slot || !slot.rendered) && typeof renderer === "function") {
        try {
          const renderedSlot = await renderer(pageNo);
          if (renderedSlot) slot = renderedSlot;
        } catch (_) {
          return false;
        }
      }
      // POST-RENDER GUARD: abort if superseded, unmounted, renderJobId changed, or mounted PDF/page no longer matches!
      if (myToken !== state.paintToken || !state.enabled || !wrapper.isConnected) return false;
      const afterJobId = getRenderJobId ? getRenderJobId() : (renderJobId ?? null);
      if (initialJobId !== null && afterJobId !== null && afterJobId !== initialJobId) return false;
      const afterMountedDocId = (getMountedDocId ? getMountedDocId() : null) || wrapper.dataset.docId || pagesStack.dataset.docId || null;
      const afterMountedDocName = (getMountedDocName ? getMountedDocName() : null) || wrapper.dataset.docName || pagesStack.dataset.docName || null;
      if (!targetMatchesOverlayMountedDoc(target, afterMountedDocId, afterMountedDocName)) return false;
      if (initialMountedDocId && afterMountedDocId && normOverlayDocToken(initialMountedDocId) !== normOverlayDocToken(afterMountedDocId)) {
        return false;
      }
      if (!slot && getPageSlot) slot = getPageSlot(pageNo);
      if (slot && slot.docId && !targetMatchesOverlayMountedDoc(target, slot.docId, slot.docName || afterMountedDocName)) {
        return false;
      }
      const slotPageNo = parseInt(slot?.page ?? slot?.pageNo ?? "", 10);
      if (Number.isSafeInteger(slotPageNo) && slotPageNo !== pageNo) return false;
      if (initialWrapPage && wrapper.dataset.page && wrapper.dataset.page !== initialWrapPage) return false;

      const prof = AGENT_PROFILES[roleKey] || AGENT_PROFILES.reader;
      const tone = ROLE_TONE[roleKey] || "blue";

      let match = { ribbons: [], figureRect: null, clusterBounds: null };
      if (computeExactHighlightRects && slot && slot.viewport) {
        const regions = Array.isArray(target.regions) ? target.regions : (
          Array.isArray(target.bbox) && target.bbox.length >= 4 ? [{ page: pageNo, bbox: target.bbox }] : []
        );
        match = computeExactHighlightRects({
          slot,
          pageNo,
          quote: target.quote || target.text || null,
          regions,
          figureBox: target.figureBox || target.figure_box || null,
          scale: getPdfScale ? getPdfScale() : (slot.viewport.scale || 1.0),
        });
      }

      const ribbons = Array.isArray(match.ribbons) ? match.ribbons : [];
      const figureRect = match.figureRect || null;
      const vpW = slot?.viewport?.width || wrapper.clientWidth || 480;
      const vpH = slot?.viewport?.height || wrapper.clientHeight || 660;
      let cursorX = null;
      let cursorY = null;

      // If this step yielded ZERO match (e.g. an empty figure/metadata step), preserve valid existing highlights
      // on the SAME page instead of wiping the PDF blank!
      const hasExistingSamePage = Boolean(
        state.lastEvidenceAnchor &&
        state.lastEvidenceAnchor.pageNo === pageNo &&
        state.renderedBoxes.length > 0 &&
        state.renderedBoxes.some(el => el && el.isConnected)
      );
      if (ribbons.length === 0 && !figureRect && hasExistingSamePage) {
        if (state.scanBeamEl && state.scanBeamEl.parentNode) {
          state.scanBeamEl.remove();
          state.scanBeamEl = null;
        }
        renderCursorOnPage(pageNo, {
          xPx: state.lastEvidenceAnchor.endX,
          yPx: state.lastEvidenceAnchor.endY,
          agentLabel: `${prof.label} · Tr.${pageNo}`,
          actionText: actionText || `Đọc chứng cứ Trang ${pageNo}`,
          color: prof.color,
          autoHideMs: 0,
          autoScroll: false,
        });
        if (typeof onSuccess === "function") onSuccess();
        return true;
      }

      // Always clear previous step's live overlays so layers NEVER stack into a muddy tint!
      clearLiveOverlays();
      const freshLayer = getOrCreateTheatreLayer(wrapper);

      let sweepStartX = null;
      let sweepStartY = null;

      if (freshLayer && (ribbons.length > 0 || figureRect)) {
        const groupEl = document.createElement("div");
        const vState = String(target.verificationState || target.verification_state || (roleKey === "writer" ? "cited" : "retrieved")).toLowerCase();
        groupEl.className = `pdf-live-extract-group tone-${tone} state-${vState}${vState === "verified" ? " is-verified" : ""}${vState === "rejected" ? " is-rejected is-warning" : ""}`;
        groupEl.dataset.page = String(pageNo);
        groupEl.dataset.role = roleKey;
        if (target.evidenceId || target.evidence_id) groupEl.dataset.evidenceId = String(target.evidenceId || target.evidence_id);
        if (target.sourceUnitId || target.source_unit_id) groupEl.dataset.sourceUnitId = String(target.sourceUnitId || target.source_unit_id);
        if (target.docId || target.catalog_id || target.document_id) {
          groupEl.dataset.docId = String(target.docId || target.catalog_id || target.document_id);
        }

        if (figureRect) {
          const box = document.createElement("div");
          box.className = "pdf-live-extract-ribbon is-figure";
          box.style.left = `${figureRect.left}px`;
          box.style.top = `${figureRect.top}px`;
          box.style.width = `${figureRect.width}px`;
          box.style.height = `${Math.min(figureRect.height, vpH * 0.45)}px`;
          groupEl.appendChild(box);
        }

        // Crisp Wave 21 line-level highlights (height <= 38px) — NEVER paint giant full-page chunk boxes!
        const lineRibbons = ribbons.filter(r => r.height <= 38 && (r.width * r.height) < (vpW * vpH * 0.14));
        const compactBlocks = ribbons.filter(r => r.height > 38 && r.height <= vpH * 0.30);

        if (lineRibbons.length > 0) {
          const maxRibs = 28;
          lineRibbons.slice(0, maxRibs).forEach((r, idx) => {
            const rib = document.createElement("div");
            rib.className = "pdf-live-extract-ribbon is-line";
            rib.style.left = `${r.left}px`;
            rib.style.top = `${r.top}px`;
            rib.style.width = `${r.width}px`;
            rib.style.height = `${r.height}px`;
            rib.style.animationDelay = `${Math.min(idx * 35, 360)}ms`;
            groupEl.appendChild(rib);
          });
          const firstLn = lineRibbons[0];
          const lastLn = lineRibbons[Math.min(lineRibbons.length - 1, maxRibs - 1)];
          sweepStartX = Math.max(12, firstLn.left);
          sweepStartY = Math.max(12, firstLn.top + firstLn.height * 0.52);
          cursorX = Math.min(vpW - 22, lastLn.left + lastLn.width + 2);
          cursorY = Math.min(vpH - 36, lastLn.top + lastLn.height * 0.55);
        } else if (compactBlocks.length > 0) {
          const b = compactBlocks[0];
          const rib = document.createElement("div");
          rib.className = "pdf-live-extract-ribbon is-block";
          rib.style.left = `${Math.max(10, b.left)}px`;
          rib.style.top = `${Math.max(10, b.top)}px`;
          rib.style.width = `${Math.min(b.width, vpW - b.left - 10)}px`;
          rib.style.height = `${b.height}px`;
          groupEl.appendChild(rib);
          sweepStartX = Math.max(12, b.left);
          sweepStartY = Math.max(12, b.top + Math.min(b.height * 0.45, 22));
          cursorX = Math.min(vpW - 22, b.left + Math.min(b.width, vpW - b.left - 24));
          cursorY = Math.min(vpH - 36, b.top + Math.min(b.height * 0.45, 22));
        } else if (figureRect) {
          sweepStartX = Math.max(12, figureRect.left);
          sweepStartY = Math.max(12, figureRect.top + 14);
          cursorX = Math.min(vpW - 22, figureRect.left + figureRect.width);
          cursorY = Math.min(vpH - 36, figureRect.top + 14);
        }

        if (groupEl.children.length > 0) {
          freshLayer.appendChild(groupEl);
          state.renderedBoxes.push(groupEl);
          if (cursorX !== null && cursorY !== null) {
            state.lastEvidenceAnchor = {
              pageNo,
              startX: sweepStartX !== null ? sweepStartX : cursorX,
              startY: sweepStartY !== null ? sweepStartY : cursorY,
              endX: cursorX,
              endY: cursorY,
            };
          }
        }
      }

      // Remove live patrol scanbeam once concrete evidence is locked so PDF stays crisp & unobstructed
      if (state.scanBeamEl && state.scanBeamEl.parentNode) {
        state.scanBeamEl.remove();
        state.scanBeamEl = null;
      }

      // Sweep cursor cleanly from start of sentence to end of highlighted sentence (cancellable + token-guarded!)
      if (sweepStartX !== null && sweepStartY !== null && cursorX !== null && cursorY !== null) {
        renderCursorOnPage(pageNo, {
          xPx: sweepStartX,
          yPx: sweepStartY,
          agentLabel: `${prof.label} · Tr.${pageNo}`,
          actionText: actionText || `Đọc chứng cứ Trang ${pageNo}`,
          color: prof.color,
          autoHideMs: 0,
          autoScroll,
        });
        state.sweepTimer = setTimeout(() => {
          state.sweepTimer = null;
          if (myToken !== state.paintToken || state.currentPage !== pageNo || !state.enabled) return;
          renderCursorOnPage(pageNo, {
            xPx: cursorX,
            yPx: cursorY,
            agentLabel: `${prof.label} · Tr.${pageNo}`,
            actionText: actionText || `Đọc chứng cứ Trang ${pageNo}`,
            color: prof.color,
            autoHideMs: 0,
            autoScroll: false,
          });
        }, 120);
      } else {
        renderCursorOnPage(pageNo, {
          xPx: cursorX,
          yPx: cursorY,
          xPercent: 46,
          yPercent: 34,
          agentLabel: `${prof.label} · Tr.${pageNo}`,
          actionText: actionText || `Đọc chứng cứ Trang ${pageNo}`,
          color: prof.color,
          autoHideMs: 0,
          autoScroll,
        });
      }
      if (typeof onSuccess === "function") onSuccess();
      return true;
    }

    function markLiveOverlaysVerified(ok = true, badgeText = "", { verifiedIds = null, rejectedIds = null, perClaimMap = null } = {}) {
      const verSet = Array.isArray(verifiedIds) && verifiedIds.length ? new Set(verifiedIds.map(String)) : null;
      const rejSet = Array.isArray(rejectedIds) && rejectedIds.length ? new Set(rejectedIds.map(String)) : null;
      const claimMap = perClaimMap instanceof Map && perClaimMap.size > 0 ? perClaimMap : null;
      const hasTargetedIds = Boolean(verSet || rejSet || claimMap);
      // Never blanket-color open PDF passages when Fact-Checker only reported aggregate counts without passage IDs!
      if (!hasTargetedIds) return;

      state.renderedBoxes.forEach((groupEl) => {
        if (!groupEl || !groupEl.isConnected) return;
        const evId = groupEl.dataset.evidenceId || "";
        const unitId = groupEl.dataset.sourceUnitId || "";
        let itemState = null;
        const perClaimHit = claimMap && ((evId && claimMap.get(evId)) || (unitId && claimMap.get(unitId)));
        if (perClaimHit && (perClaimHit.verificationState === "verified" || perClaimHit.verificationState === "rejected")) {
          itemState = perClaimHit.verificationState;
        } else if (rejSet && ((evId && rejSet.has(evId)) || (unitId && rejSet.has(unitId)))) {
          itemState = "rejected";
        } else if (verSet && ((evId && verSet.has(evId)) || (unitId && verSet.has(unitId)))) {
          itemState = "verified";
        } else {
          return; // Leave unmatched clusters untouched!
        }
        groupEl.classList.remove("state-retrieved", "state-cited", "state-verified", "state-rejected");
        groupEl.classList.add(`state-${itemState}`);
        groupEl.classList.toggle("is-verified", itemState === "verified");
        groupEl.classList.toggle("is-rejected", itemState === "rejected");
        groupEl.classList.toggle("is-warning", itemState === "rejected");
        const tag = groupEl.querySelector(".pdf-live-extract-tag");
        if (tag && badgeText) {
          tag.textContent = badgeText;
        }
      });
    }

    function pointAtCitation({ pageNo, scrollTarget = null, agentLabel = "Reader • Trích dẫn", actionText = "", color = "#004ac6" } = {}) {
      if (!state.enabled || !pagesStack) return;
      state.paintToken += 1;
      cancelSweepTimer();
      stopPatrol();
      const p = Math.max(1, parseInt(pageNo, 10) || 1);
      const wrapper = pagesStack.querySelector(`.pdf-page-wrapper[data-page="${p}"]`);
      if (!wrapper) return;

      // Clear stale replay overlays and sync #pdfLiveTheatreBar if open so it never shows an outdated Supervisor step
      clearLiveOverlays();
      if (liveBarEl && liveBarEl.style.display !== "none") {
        updateLiveTheatreBar({
          visible: true,
          roleKey: "reader",
          pageNo: p,
          actionText: actionText || `Đối chiếu trích dẫn Trang ${p}`,
          pages: state.knownPages.includes(p) ? state.knownPages : [...state.knownPages, p],
        });
      }

      let xPx = null;
      let yPx = null;
      if (scrollTarget && wrapper.contains(scrollTarget)) {
        const wr = wrapper.getBoundingClientRect();
        const tr = scrollTarget.getBoundingClientRect();
        if (wr.width > 10 && tr.width > 2) {
          xPx = Math.max(10, tr.left - wr.left + Math.min(tr.width * 0.35, 80));
          yPx = Math.max(10, tr.top - wr.top + tr.height * 0.45);
        }
      }
      renderCursorOnPage(p, {
        xPx,
        yPx,
        xPercent: 46,
        yPercent: 42,
        agentLabel,
        actionText: actionText || `Đối chiếu Trang ${p}`,
        color,
        autoHideMs: 2400,
        autoScroll: false,
      });
    }

    function onLiveRunStart(runStub = null) {
      state.userTookScrollControl = false;
      state.barDismissed = false;
      state.knownPages = [];
      state.lastLiveSignature = "";
      state.appliedSteps.clear();
      state.paintedSteps.clear();
      state.liveRunId = runStub?.id || null;
      state.isLiveRunning = true;
      clearCursor({ keepOverlays: false });
      updateLiveTheatreBar({
        visible: true,
        roleKey: "supervisor",
        pageNo: null,
        actionText: "Supervisor: Đang phân tích câu hỏi & lập kế hoạch điều phối...",
        pages: [],
      });
    }

    function onLiveRunUpdate(runData, { ensurePageRendered, awaitingFinalMotion = false, timelineIncomplete = false, syncedTarget = null, renderJobId = null, frame = null } = {}) {
      if (!state.enabled || !runData || !pagesStack) return;
      const status = String(runData.status || "").toLowerCase();
      const isTerminal = !awaitingFinalMotion && (status === "completed" || status === "failed" || status === "cancelled");

      if (isTerminal) {
        state.isLiveRunning = false;
        stopPatrol();
        if (state.secondaryCursorEl && state.secondaryCursorEl.parentNode) {
          state.secondaryCursorEl.remove();
          state.secondaryCursorEl = null;
        }
        if (status === "completed") {
          const sb = compileRunToStoryboard(runData);
          const ok = isRunVerificationPositive(sb);
          const noClaimsVerified = sb.supportCount === 0 && sb.rejectCount === 0;
          if (sb.supportCount > 0 || sb.rejectCount > 0) {
            const verSets = collectClaimEvidenceSets(runData.verified_claims || []);
            const rejSets = collectClaimEvidenceSets(runData.rejected_claims || []);
            const verIds = [...verSets.evIds, ...verSets.unitIds];
            const rejIds = [...rejSets.evIds, ...rejSets.unitIds];
            if (verIds.length > 0 || rejIds.length > 0) {
              markLiveOverlaysVerified(
                ok,
                ok ? `✓ Đã xác minh (${sb.supportCount})` : `⚠ Cần đối chiếu (✕${sb.rejectCount})`,
                { verifiedIds: verIds, rejectedIds: rejIds }
              );
            }
          }
          const firstEv = sb.evidencePool?.[0];
          const evPages = (sb.evidencePool || []).map(e => e.page).filter(Boolean);
          const baseDoneLabel = ok
            ? `Hoàn tất xác minh (${sb.citationCount || 0} trích dẫn)`
            : (noClaimsVerified ? "Hoàn tất (chưa có kết quả xác minh NLI)" : "Cần đối chiếu thêm chứng cứ");
          const doneLabel = timelineIncomplete ? `${baseDoneLabel} • Timeline chưa đủ` : baseDoneLabel;
          updateLiveTheatreBar({
            visible: true,
            roleKey: "writer",
            pageNo: firstEv?.page || null,
            actionText: doneLabel,
            pages: evPages,
            nliText: (sb.supportCount > 0 || sb.rejectCount > 0)
              ? `✓${sb.supportCount}${sb.rejectCount ? ` / ✕${sb.rejectCount}` : ""}`
              : (sb.verificationStatus || null),
            nliOk: ok,
          });
          const mountedDocIdNow = getMountedDocId ? getMountedDocId() : (pagesStack.dataset.docId || null);
          const mountedDocNameNow = getMountedDocName ? getMountedDocName() : (pagesStack.dataset.docName || null);
          if (
            firstEv &&
            firstEv.page &&
            targetMatchesOverlayMountedDoc(firstEv, mountedDocIdNow, mountedDocNameNow) &&
            pagesStack.querySelector(`.pdf-page-wrapper[data-page="${firstEv.page}"]`)
          ) {
            if (state.renderedBoxes.length === 0) {
              paintEvidenceOnPdf(firstEv, {
                roleKey: "writer",
                actionText: ok ? `Đã xác minh trích dẫn Trang ${firstEv.page}` : `Trích dẫn nguồn Trang ${firstEv.page}`,
                tagText: `${ok ? "✓ " : ""}Writer • Tr.${firstEv.page}`,
                ensurePageRendered,
                autoScroll: false,
              }).then((painted) => {
                if (!painted || state.isLiveRunning) return;
                if (state.fadeTimer) clearTimeout(state.fadeTimer);
                state.fadeTimer = setTimeout(() => {
                  if (state.cursorEl) state.cursorEl.classList.add("fading");
                  state.fadeTimer = setTimeout(() => clearCursor({ keepOverlays: true }), 320);
                }, 2800);
              });
            } else {
              renderCursorOnPage(firstEv.page, {
                xPercent: 44,
                yPercent: 40,
                agentLabel: "Writer • Hoàn tất",
                actionText: ok ? `Đã xác minh trích dẫn Trang ${firstEv.page}` : `Trích dẫn nguồn Trang ${firstEv.page}`,
                color: ok ? "#059669" : "#1d4ed8",
                autoHideMs: 2800,
                autoScroll: false,
              });
            }
          } else {
            clearCursor({ keepOverlays: true });
          }
          // Fade live overlays and cursors gracefully after completion so manual PDF reading stays crystal clear
          if (state.overlayClearTimer) clearTimeout(state.overlayClearTimer);
          state.overlayClearTimer = setTimeout(() => {
            if (!state.isLiveRunning) {
              clearCursor({ keepOverlays: false });
              hideLiveTheatreBar();
            }
          }, 5500);
        } else {
          clearCursor({ keepOverlays: false });
          hideLiveTheatreBar();
        }
        return;
      }

      if (!pdfjsContainer || pdfjsContainer.style.display === "none") return;

      if (runData.id && state.liveRunId !== runData.id) {
        onLiveRunStart(runData);
      }
      state.isLiveRunning = true;

      // Priority 1: Unified MotionEvent pipeline + reducer (reuse shared session frame when provided!)
      const lp = runData.live_progress;
      const useFrame = Boolean(frame && (!frame.runId || !runData.id || frame.runId === runData.id) && Array.isArray(frame.events));
      const normalized = useFrame ? frame.events : normalizeMotionEvents(runData);
      if (normalized.length > 0 || (lp && lp.latest_accepted_evidence_event)) {
        const renderer = ensurePageRendered || defaultEnsurePageRendered;
        const motionState = (useFrame && frame.motionState)
          ? frame.motionState
          : reduceLiveMotionState(normalized, lp, awaitingFinalMotion ? "processing" : status);
        const acceptedIds = motionState.acceptedEventIds;
        const latestValidLocationSeq = findLatestValidLocationSeq(normalized, acceptedIds, lp);
        let latestPaintEv = null;
        for (const ev of normalized) {
          const stepKey = String(ev.event_id);
          if (acceptedIds && !acceptedIds.has(stepKey)) continue;
          const isTaskLC = TASK_LIFECYCLE_TYPES.has(ev.event_type);
          const isRunLC = RUN_LIFECYCLE_TYPES.has(ev.event_type);
          const fcHasVerdict = ev.role === "fact_checker" && !isRunLC && (
            (!isTaskLC || ev.event_type === "task_completed") &&
            hasOwnFactCheckerVerdictPayload(ev)
          );
          if (ev.has_direct_evidence || fcHasVerdict) {
            latestPaintEv = ev;
          }
        }

        // Uniform newer-location priority across BOTH in-buffer AND mid-run recovered evidence!
        if (latestPaintEv && Number(latestPaintEv.sequence || 0) < latestValidLocationSeq) {
          latestPaintEv = null;
        }

        // Priority 2 (Mid-run recovery): if viewer opened after valid evidence rolled out of the 80-event buffer,
        // recover reducer's `latestEvidenceEvent` for display unless a strictly newer valid location supersedes it!
        if (!latestPaintEv) {
          const recoveredEv = motionState.latestEvidenceEvent;
          if (
            recoveredEv &&
            recoveredEv.accepted !== false &&
            recoveredEv.has_direct_evidence &&
            Number(recoveredEv.sequence || 0) >= latestValidLocationSeq
          ) {
            latestPaintEv = recoveredEv;
          }
        }

        if (latestPaintEv) {
          const ev = latestPaintEv;
          const evKey = String(ev.event_id);
          const alreadyPainted = state.paintedSteps.has(evKey);
          const roleKey = normalizeRoleKey(ev.role || ev.node) || "retrieval";
          const roundIdx = Number(ev.round_index ?? lp?.round_index ?? 0);
          const roundTag = roundIdx > 0 ? ` (Vòng ${roundIdx + 1})` : "";
          const sharedSel = selectPrimaryEvidenceTarget(ev);
          const useSyncedRef = Boolean(
            syncedTarget &&
            String(syncedTarget.eventId || "") === evKey &&
            syncedTarget.target
          );
          const primaryTargetRaw = useSyncedRef ? syncedTarget.target : (sharedSel?.target || null);
          const primaryTarget = primaryTargetRaw
            ? {
                ...primaryTargetRaw,
                document_id: primaryTargetRaw.document_id || primaryTargetRaw.catalog_id || primaryTargetRaw.docId || (useSyncedRef ? syncedTarget.documentId : sharedSel?.documentId) || ev.document_id || null,
                doc_name: primaryTargetRaw.doc_name || primaryTargetRaw.docName || (useSyncedRef ? syncedTarget.docName : sharedSel?.docName) || ev.document_name || null,
                page: parseInt(primaryTargetRaw.page ?? primaryTargetRaw.page_no ?? (useSyncedRef ? syncedTarget.page : sharedSel?.page), 10) || 1,
              }
            : null;
          const orderedTargets = sharedSel?.orderedRefs || (primaryTarget ? [primaryTarget] : []);
          const ownStats = ev.stats && typeof ev.stats === "object" ? ev.stats : {};

          if (!alreadyPainted) {
            if (roleKey === "fact_checker") {
              const sup = Number(ownStats.support_count || 0);
              const rej = Number(ownStats.reject_count || 0);
              const ok = sup > 0 && rej === 0;
              const targeted = resolveTargetedVerdictsFromEvent(ev);
              if (targeted.hasExplicitIds) {
                markLiveOverlaysVerified(ok, `NLI: ✓${sup}${rej > 0 ? ` / ✕${rej}` : ""}${roundTag}`, {
                  verifiedIds: Array.from(targeted.verSet),
                  rejectedIds: Array.from(targeted.rejSet),
                  perClaimMap: targeted.perClaimMap,
                });
              }
              if (primaryTarget) {
                const t0 = primaryTarget;
                const t0Id = String(t0.evidence_id || t0.evidenceId || t0.id || "").trim();
                const t0Uid = String(t0.source_unit_id || t0.sourceUnitId || t0.unit_id || "").trim();
                const t0Claim = (t0Id && targeted.perClaimMap.get(t0Id)) || (t0Uid && targeted.perClaimMap.get(t0Uid)) || null;
                const t0State = t0Claim?.verificationState
                  || ((t0Id && targeted.rejSet.has(t0Id)) || (t0Uid && targeted.rejSet.has(t0Uid)) ? "rejected" : null)
                  || ((t0Id && targeted.verSet.has(t0Id)) || (t0Uid && targeted.verSet.has(t0Uid)) ? "verified" : null)
                  || (["verified", "rejected", "cited"].includes(String(t0.verification_state || "").toLowerCase()) ? String(t0.verification_state).toLowerCase() : "retrieved");
                paintEvidenceOnPdf({ ...t0, verification_state: t0State }, {
                  roleKey: "fact_checker",
                  actionText: `Thẩm định NLI (✓${sup}/✕${rej})${roundTag}`,
                  tagText: `A4 • NLI Tr.${t0.page || 1}`,
                  ensurePageRendered: renderer,
                  renderJobId,
                  autoScroll: true,
                  onSuccess: () => {
                    state.appliedSteps.add(evKey);
                    state.paintedSteps.add(evKey);
                  },
                });
              } else {
                state.appliedSteps.add(evKey);
                state.paintedSteps.add(evKey);
              }
            } else if (primaryTarget && roleKey !== "supervisor") {
              paintEvidenceOnPdf(primaryTarget, {
                roleKey,
                actionText: `${(AGENT_PROFILES[roleKey] || AGENT_PROFILES.retrieval).label} • Trang ${primaryTarget.page || 1}${roundTag}`,
                tagText: `${(AGENT_PROFILES[roleKey] || AGENT_PROFILES.retrieval).label} • Tr.${primaryTarget.page || 1}`,
                ensurePageRendered: renderer,
                renderJobId,
                autoScroll: true,
                onSuccess: () => {
                  state.appliedSteps.add(evKey);
                  state.paintedSteps.add(evKey);
                },
              });
              if (motionState.runningTasks.length > 1) {
                const secTask = motionState.runningTasks[1];
                const secRole = normalizeRoleKey(secTask.role) || roleKey;
                const secProf = AGENT_PROFILES[secRole] || AGENT_PROFILES.reader;
                const secRef = orderedTargets[1] || null;
                const secPage = (secRef && targetMatchesOverlayMountedDoc(secRef, getMountedDocId ? getMountedDocId() : null, getMountedDocName ? getMountedDocName() : null))
                  ? (secRef.page || primaryTarget.page || 1)
                  : (primaryTarget.page || 1);
                renderCursorOnPage(secPage, {
                  xPercent: 64,
                  yPercent: 58,
                  agentLabel: `${secProf.label} • Song song`,
                  actionText: `Xử lý nhánh #2 (Tr.${secPage})`,
                  color: secProf.color,
                  autoHideMs: 0,
                  autoScroll: false,
                  secondary: true,
                });
              }
            }
          }
        }

        if (motionState.runningTasks.length <= 1 && state.secondaryCursorEl && state.secondaryCursorEl.parentNode) {
          state.secondaryCursorEl.remove();
          state.secondaryCursorEl = null;
        }

        const roundIdx = Number(lp?.round_index || 0);
        const roundTag = roundIdx > 0 ? ` (Vòng ${roundIdx + 1})` : "";
        const realPages = Array.isArray(lp?.pages) ? lp.pages.filter(p => Number.isSafeInteger(Number(p)) && Number(p) >= 1) : [];
        const nextPage = realPages[0] || null;
        const sup = Number(lp?.stats?.support_count || 0);
        const rej = Number(lp?.stats?.reject_count || 0);
        const acceptedEv = motionState.latestAcceptedEvent || null;
        const primaryRole = motionState.activeRoles[0] || normalizeRoleKey(acceptedEv?.role) || "supervisor";
        const profLabel = (AGENT_PROFILES[primaryRole] || AGENT_PROFILES.supervisor).label;

        let statusPhrase = `${profLabel} đang xử lý${roundTag}...`;
        if (awaitingFinalMotion) {
          statusPhrase = "Đang đồng bộ sự kiện kết thúc...";
        } else if (motionState.waitingRetryTasks.length > 0) {
          statusPhrase = resolveWaitingRetryHeadline(motionState) || statusPhrase;
        } else if (motionState.activeSource === "predicted" && motionState.activeRoles.length > 0) {
          statusPhrase = `Dự kiến tiếp theo: ${profLabel}${roundTag}...`;
        } else if (motionState.activeSource === "idle" || motionState.activeRoles.length === 0) {
          statusPhrase = resolveAcceptedEventHeadline(motionState, "Đang điều phối tác vụ...");
        }

        updateLiveTheatreBar({
          visible: true,
          roleKey: primaryRole,
          pageNo: nextPage,
          actionText: statusPhrase,
          pages: realPages,
          nliText: (sup > 0 || rej > 0) ? `✓${sup}${rej > 0 ? ` / ✕${rej}` : ""}` : null,
          nliOk: sup > 0 && rej === 0,
        });

        const shouldPatrol =
          !awaitingFinalMotion &&
          motionState.waitingRetryTasks.length === 0 &&
          motionState.activeRoles.length > 0 &&
          motionState.activeSource !== "predicted" &&
          motionState.activeSource !== "idle" &&
          Boolean(nextPage);
        if (shouldPatrol) {
          startLivePatrol(primaryRole, nextPage, statusPhrase);
        } else {
          stopPatrol();
        }
        return;
      }

      // Priority 2: Fallback when live_progress is not yet populated
      const sb = compileRunToStoryboard(runData);
      const lastStep = sb.steps[sb.steps.length - 1];
      if (!lastStep) return;

      const sig = `${sb.runId}:${sb.steps.length}:${lastStep.agentKey}:${lastStep.pdfPage || 0}`;
      if (sig === state.lastLiveSignature) return;
      state.lastLiveSignature = sig;

      const evPages = (sb.evidencePool || []).map(e => e.page).filter(Boolean);
      const targetPage = lastStep.pdfPage || evPages[0] || null;
      updateLiveTheatreBar({
        visible: true,
        roleKey: lastStep.agentKey,
        pageNo: targetPage,
        actionText: truncate(lastStep.title, 48),
        pages: evPages,
      });
      if (lastStep.activitySource !== "predicted" && targetPage) {
        startLivePatrol(lastStep.agentKey, targetPage, truncate(lastStep.title, 44));
      } else {
        stopPatrol();
      }
    }

    async function playStep(step, { ensurePageRendered = null, resetBefore = false, allPages = null, nliText = null, nliOk = true } = {}) {
      if (!state.enabled || !pagesStack || !step) return;
      if (pdfjsContainer && pdfjsContainer.style.display === "none") return;
      stopPatrol();
      state.isLiveRunning = false;
      if (resetBefore) {
        state.barDismissed = false;
        state.userTookScrollControl = false;
        clearLiveOverlays();
      }
      const roleKey = AGENT_PROFILES[step.agentKey] ? step.agentKey : "supervisor";
      const prof = AGENT_PROFILES[roleKey] || AGENT_PROFILES.supervisor;
      const renderer = ensurePageRendered || defaultEnsurePageRendered;
      const hasRenderedEvidence = state.renderedBoxes.length > 0 && state.renderedBoxes.some(el => el && el.isConnected);
      const keepCurrentView = Boolean(
        step.keepCurrentPdfView && hasRenderedEvidence && !step.quote && !step.evidenceBbox && !step.figureBox
      );
      const targetPage = keepCurrentView
        ? (state.currentPage || Math.max(1, parseInt(step.pdfPage, 10) || 1))
        : Math.max(1, parseInt(step.pdfPage, 10) || (hasRenderedEvidence && roleKey === "supervisor" ? (state.currentPage || 1) : 1));
      const quote = step.quote || step.evidenceQuote || null;
      const bbox = step.evidenceBbox || null;
      const figureBox = step.figureBox || null;

      updateLiveTheatreBar({
        visible: true,
        roleKey,
        pageNo: targetPage,
        actionText: truncate(step.title || `${prof.label} • Trang ${targetPage}`, 52),
        pages: Array.isArray(allPages) && allPages.length ? allPages : [targetPage],
        nliText: nliText || (step.supportCount !== null && step.supportCount !== undefined
          ? `✓${step.supportCount}${step.rejectCount ? ` / ✕${step.rejectCount}` : ""}`
          : null),
        nliOk: nliOk && !(step.rejectCount > 0 && !step.supportCount),
      });

      if (keepCurrentView || (roleKey === "supervisor" && !step.pdfPage && !quote && !bbox && !figureBox && hasRenderedEvidence)) {
        // Keep current highlighted evidence intact instead of yanking PDF back to Page 1!
        return;
      }

      if (roleKey === "fact_checker") {
        const sup = Number(step.supportCount || 0);
        const rej = Number(step.rejectCount || 0);
        const stepVerIds = Array.isArray(step.verifiedEvidenceIds) ? step.verifiedEvidenceIds.slice() : [];
        const stepRejIds = Array.isArray(step.rejectedEvidenceIds) ? step.rejectedEvidenceIds.slice() : [];
        const claimMap = resolveEvidenceVerdictMapFromClaims(step.claimVerifications || []);
        if (step.evidenceId) {
          if (step.verificationState === "verified" && !stepVerIds.includes(String(step.evidenceId))) stepVerIds.push(String(step.evidenceId));
          if (step.verificationState === "rejected" && !stepRejIds.includes(String(step.evidenceId))) stepRejIds.push(String(step.evidenceId));
        }
        if (stepVerIds.length > 0 || stepRejIds.length > 0 || claimMap.size > 0) {
          const ok = (step.status !== "warning" && step.status !== "error" && sup > 0 && rej === 0);
          markLiveOverlaysVerified(ok, ok ? `✓ NLI Xác minh (Tr.${targetPage})` : `⚠ Cần bổ sung`, {
            verifiedIds: stepVerIds,
            rejectedIds: stepRejIds,
            perClaimMap: claimMap,
          });
        }
      }

      const hasRenderableEvidence = !step.locationOnly && Boolean(quote || bbox || figureBox);
      if (hasRenderableEvidence) {
        await paintEvidenceOnPdf(
          {
            page: targetPage,
            quote,
            bbox,
            figureBox,
            docId: step.pdfDocId || null,
            evidenceId: step.evidenceId || null,
            verificationState: step.verificationState || (roleKey === "writer" ? "cited" : "retrieved"),
            regions: bbox ? [{ page: targetPage, bbox }] : [],
          },
          {
            roleKey,
            actionText: truncate(step.title || `${prof.label} • Trang ${targetPage}`, 44),
            tagText: `${prof.label} • Tr.${targetPage}`,
            ensurePageRendered: renderer,
            autoScroll: !state.userTookScrollControl,
          }
        );
      } else {
        if (step.pdfPage && typeof renderer === "function") {
          try { await renderer(targetPage); } catch (_) {}
        }
        state.paintToken += 1;
        cancelSweepTimer();
        renderCursorOnPage(targetPage, {
          xPercent: 42,
          yPercent: 24,
          agentLabel: prof.label,
          actionText: truncate(step.title, 44),
          color: prof.color,
          autoHideMs: 0,
          autoScroll: !state.userTookScrollControl,
        });
      }
    }

    function onReplayComplete(runData = null, finalStep = null) {
      stopPatrol();
      state.isLiveRunning = false;
      if (!state.enabled) return;
      const sb = runData ? compileRunToStoryboard(runData) : null;
      const ok = sb ? isRunVerificationPositive(sb) : false;
      const evPages = (sb?.evidencePool || []).map(e => e.page).filter(Boolean);
      const firstEv = sb?.evidencePool?.find(e => e && e.quote) || sb?.evidencePool?.[0] || null;
      const pageNo = state.currentPage || finalStep?.pdfPage || firstEv?.page || evPages[0] || 1;
      const writerProf = AGENT_PROFILES.writer || AGENT_PROFILES.supervisor;
      updateLiveTheatreBar({
        visible: true,
        roleKey: "writer",
        pageNo,
        actionText: finalStep?.title || (ok ? "Hoàn tất diễn hoạt & đối chiếu trích dẫn" : "Hoàn tất diễn hoạt"),
        pages: evPages.length ? evPages : [pageNo],
        nliText: sb && (sb.supportCount > 0 || sb.rejectCount > 0)
          ? `✓${sb.supportCount}${sb.rejectCount ? ` / ✕${sb.rejectCount}` : ""}`
          : (sb?.verificationStatus || null),
        nliOk: ok,
      });
      const hasBoxes = state.renderedBoxes.length > 0 && state.renderedBoxes.some(el => el && el.isConnected);
      if (!hasBoxes && firstEv && firstEv.quote && pagesStack?.querySelector(`.pdf-page-wrapper[data-page="${firstEv.page || pageNo}"]`)) {
        const isEvVer = firstEv.verificationState === "verified";
        const isEvRej = firstEv.verificationState === "rejected";
        paintEvidenceOnPdf(firstEv, {
          roleKey: "writer",
          actionText: finalStep?.title || (isEvVer ? `Đã xác minh trích dẫn Trang ${firstEv.page || pageNo}` : `Trích dẫn nguồn Trang ${firstEv.page || pageNo}`),
          tagText: `${isEvVer ? "✓ " : (isEvRej ? "✕ " : "")}Writer · Tr.${firstEv.page || pageNo}`,
          autoScroll: false,
        });
      } else if (state.lastEvidenceAnchor && state.lastEvidenceAnchor.pageNo === pageNo) {
        // Ensure PDF cursor reflects Writer (never stranded as blue Supervisor after closing hub dispatch!)
        renderCursorOnPage(pageNo, {
          xPx: state.lastEvidenceAnchor.endX,
          yPx: state.lastEvidenceAnchor.endY,
          agentLabel: `${writerProf.label} · Tr.${pageNo}`,
          actionText: finalStep?.title || `Hoàn tất đối chiếu Trang ${pageNo}`,
          color: writerProf.color,
          autoHideMs: 0,
          autoScroll: false,
        });
      }
    }

    return {
      isEnabled: () => state.enabled,
      onLiveRunStart,
      onLiveRunUpdate,
      paintEvidenceOnPdf,
      playStep,
      onReplayComplete,
      markLiveOverlaysVerified,
      pointAtCitation,
      clearCursor,
      clearLiveOverlays,
      hideLiveTheatreBar,
    };
  }

  /* ==================== SAFE PROGRESSIVE REVEAL FOR LIVE KATEX/BOOKTABS ANSWERS ==================== */
  function animateLiveAnswerReveal(answerBodyEl) {
    if (!answerBodyEl) return;
    const blocks = Array.from(answerBodyEl.children).filter(el => el && el.nodeType === 1);
    if (blocks.length <= 1) return;

    const bar = document.createElement("div");
    bar.className = "writer-live-reveal-bar";
    bar.innerHTML = `
      <span class="writer-caret-pill">
        <span class="writer-caret-bar" aria-hidden="true"></span>
        <span>Writer đang trình bày báo cáo đã kiểm chứng...</span>
      </span>
      <button type="button" class="writer-skip-reveal-btn">Hiện toàn bộ</button>
    `;
    answerBodyEl.parentNode.insertBefore(bar, answerBodyEl);

    blocks.forEach(b => b.classList.add("answer-reveal-block"));

    let idx = 0;
    let finished = false;
    let timer = null;

    function finishAll() {
      if (finished) return;
      finished = true;
      if (timer) clearTimeout(timer);
      blocks.forEach(b => {
        b.classList.remove("answer-reveal-block", "revealed");
      });
      if (bar.parentNode) bar.remove();
    }

    const skipBtn = bar.querySelector(".writer-skip-reveal-btn");
    if (skipBtn) skipBtn.addEventListener("click", finishAll);

    function revealNext() {
      if (finished) return;
      if (idx >= blocks.length) {
        finishAll();
        return;
      }
      blocks[idx].classList.add("revealed");
      idx += 1;
      timer = setTimeout(revealNext, idx <= 2 ? 120 : 85);
    }
    requestAnimationFrame(revealNext);
  }

  /* ==================== 60FPS DOM-TREE CHARACTER TYPEWRITER (LATEX & KATEX SAFE!) ==================== */
  function createDomTypewriter(rootEl, options = {}) {
    const getSpeed = typeof options.getSpeed === "function" ? options.getSpeed : () => 1;
    const onCitationTyped = typeof options.onCitationTyped === "function" ? options.onCitationTyped : () => {};
    const onProgress = typeof options.onProgress === "function" ? options.onProgress : () => {};
    const onComplete = typeof options.onComplete === "function" ? options.onComplete : () => {};
    const baseCharsPerSec = Number(options.charsPerSecond) || 78;

    const ops = []; // { type: 'text', node, fullText, shown } | { type: 'element', el, citePage, citeQuote }
    const hiddenEls = [];

    function isAtomicElement(el) {
      if (!el || el.nodeType !== 1) return false;
      const cls = el.classList;
      const tag = el.tagName.toLowerCase();
      return (
        cls.contains("katex") ||
        cls.contains("katex-display") ||
        cls.contains("math-block") ||
        cls.contains("inline-citation-badge") ||
        cls.contains("citation-chip") ||
        cls.contains("pdf-cite-chip") ||
        cls.contains("inline-citation") ||
        cls.contains("citation-link") ||
        cls.contains("answer-figure-card") ||
        tag === "svg" ||
        tag === "img" ||
        tag === "hr" ||
        tag === "br" ||
        (tag === "button" && (el.dataset.page || el.getAttribute("data-page")))
      );
    }

    function safeJsonAttr(raw) {
      if (!raw) return null;
      try { return JSON.parse(raw); } catch (_) { return null; }
    }

    function extractCiteInfo(el) {
      if (!el || el.nodeType !== 1) return { page: null, quote: null, docId: null, regions: [], figureBox: null };
      const rawPage = el.dataset.page || el.getAttribute("data-page");
      let page = rawPage ? parseInt(rawPage, 10) : null;
      if (!page) {
        const m = (el.textContent || "").match(/Trang\s*(\d+)|p\.\s*(\d+)/i);
        if (m) page = parseInt(m[1] || m[2], 10);
      }
      const parsedRegions = safeJsonAttr(el.dataset.regions || el.getAttribute("data-regions"));
      const parsedFig = safeJsonAttr(el.dataset.figureBox || el.getAttribute("data-figure-box"));
      return {
        page: Number.isSafeInteger(page) && page >= 1 ? page : null,
        quote: el.dataset.quote || el.getAttribute("data-quote") || null,
        docId: el.dataset.doc || el.dataset.docId || el.getAttribute("data-doc") || el.getAttribute("data-doc-id") || null,
        regions: Array.isArray(parsedRegions) ? parsedRegions : [],
        figureBox: parsedFig && typeof parsedFig === "object" ? parsedFig : null,
      };
    }

    function walk(node) {
      if (!node) return;
      if (node.nodeType === 3) {
        const txt = node.nodeValue || "";
        if (txt.length > 0 && /\S/.test(txt)) {
          node.nodeValue = "";
          ops.push({ type: "text", node, fullText: txt, shown: 0 });
        }
        return;
      }
      if (node.nodeType !== 1) return;

      if (isAtomicElement(node)) {
        node.classList.add("tw-hidden");
        hiddenEls.push(node);
        const cite = extractCiteInfo(node);
        ops.push({
          type: "element",
          el: node,
          citePage: cite.page,
          citeQuote: cite.quote,
          citeDocId: cite.docId,
          citeRegions: cite.regions,
          citeFigureBox: cite.figureBox,
        });
        return;
      }

      // Hide block/row wrappers until their first child starts printing so empty bullets/rows never show early
      const tag = node.tagName.toLowerCase();
      if (node !== rootEl && ["p", "li", "h1", "h2", "h3", "h4", "blockquote", "tr", "pre", "table", "div"].includes(tag)) {
        node.classList.add("tw-hidden");
        hiddenEls.push(node);
        ops.push({ type: "showContainer", el: node });
      }

      const children = Array.from(node.childNodes);
      children.forEach(walk);
    }

    if (rootEl) walk(rootEl);

    const caret = document.createElement("span");
    caret.className = "theatre-typing-caret";
    caret.innerHTML = `<span class="theatre-caret-bar"></span><span class="theatre-caret-badge">Agent 5 • Writer</span>`;

    let opIdx = 0;
    let rafId = 0;
    let lastTs = 0;
    let charBudget = 0;
    let pauseUntil = 0;
    let paused = false;
    let done = false;

    function revealParents(el) {
      let cur = el;
      while (cur && cur !== rootEl) {
        if (cur.nodeType === 1 && cur.classList.contains("tw-hidden")) {
          cur.classList.remove("tw-hidden");
        }
        cur = cur.parentNode;
      }
    }

    function placeCaretAfter(node) {
      if (!node || !node.parentNode) return;
      try {
        if (node.nextSibling) node.parentNode.insertBefore(caret, node.nextSibling);
        else node.parentNode.appendChild(caret);
      } catch (_) {}
    }

    function finishImmediately() {
      if (done) return;
      done = true;
      if (rafId) cancelAnimationFrame(rafId);
      rafId = 0;
      for (const op of ops) {
        if (op.type === "text") {
          op.node.nodeValue = op.fullText;
          op.shown = op.fullText.length;
        } else if (op.type === "element" || op.type === "showContainer") {
          op.el.classList.remove("tw-hidden", "tw-reveal-pop");
        }
      }
      hiddenEls.forEach(el => el.classList.remove("tw-hidden"));
      if (caret.parentNode) caret.remove();
      onComplete();
    }

    function step(now) {
      if (done || paused) return;
      if (!lastTs) lastTs = now;
      const dt = Math.min(80, Math.max(0, now - lastTs));
      lastTs = now;

      if (now < pauseUntil) {
        rafId = requestAnimationFrame(step);
        return;
      }

      const speed = Math.max(0.4, Number(getSpeed()) || 1);
      charBudget += (dt / 1000) * baseCharsPerSec * speed;

      let stepsGuard = 0;
      while (opIdx < ops.length && charBudget >= 1 && stepsGuard < 48) {
        stepsGuard++;
        const op = ops[opIdx];

        if (op.type === "showContainer") {
          op.el.classList.remove("tw-hidden");
          opIdx++;
          continue;
        }

        if (op.type === "element") {
          revealParents(op.el);
          op.el.classList.remove("tw-hidden");
          op.el.classList.add("tw-reveal-pop");
          placeCaretAfter(op.el);
          charBudget -= 4;
          if (op.citePage) {
            onCitationTyped({
              page: op.citePage,
              quote: op.citeQuote,
              docId: op.citeDocId,
              regions: op.citeRegions || [],
              figureBox: op.citeFigureBox || null,
            });
          }
          onProgress(caret);
          opIdx++;
          pauseUntil = now + Math.round(90 / speed);
          break;
        }

        if (op.type === "text") {
          revealParents(op.node.parentNode);
          const remaining = op.fullText.length - op.shown;
          const take = Math.max(1, Math.min(remaining, Math.floor(charBudget)));
          const prevShown = op.shown;
          op.shown += take;
          op.node.nodeValue = op.fullText.slice(0, op.shown);
          charBudget -= take;
          placeCaretAfter(op.node);
          onProgress(caret);

          const newlyPrinted = op.fullText.slice(prevShown, op.shown);
          if (/[.!?…]\s*$/.test(newlyPrinted)) {
            pauseUntil = now + Math.round(135 / speed);
            if (op.shown >= op.fullText.length) opIdx++;
            break;
          } else if (/[,;:]\s*$/.test(newlyPrinted)) {
            pauseUntil = now + Math.round(55 / speed);
            if (op.shown >= op.fullText.length) opIdx++;
            break;
          }

          if (op.shown >= op.fullText.length) {
            opIdx++;
          }
        }
      }

      if (opIdx >= ops.length) {
        finishImmediately();
        return;
      }
      rafId = requestAnimationFrame(step);
    }

    return {
      start() {
        if (done) return;
        paused = false;
        lastTs = 0;
        if (ops.length === 0) {
          finishImmediately();
          return;
        }
        rafId = requestAnimationFrame(step);
      },
      pause() {
        paused = true;
        if (rafId) cancelAnimationFrame(rafId);
        rafId = 0;
      },
      resume() {
        if (done || !paused) return;
        paused = false;
        lastTs = 0;
        rafId = requestAnimationFrame(step);
      },
      skip: finishImmediately,
      destroy() {
        done = true;
        if (rafId) cancelAnimationFrame(rafId);
        rafId = 0;
        if (caret.parentNode) caret.remove();
      },
      isPaused: () => paused,
      isDone: () => done,
    };
  }

  /* ==================== TAB 3: DIỄN HOẠT PDF & BÁO CÁO (MULTI-CURSOR WAVE 21 PRECISION THEATRE) ==================== */
  function createAgentTheatre(callbacks = {}) {
    const loadPdfForRun = typeof callbacks.loadPdfForRun === "function" ? callbacks.loadPdfForRun : async () => null;
    const renderReportHtmlForRun = typeof callbacks.renderReportHtmlForRun === "function" ? callbacks.renderReportHtmlForRun : () => "";
    const resolveEvidenceTargetsForRun = typeof callbacks.resolveEvidenceTargetsForRun === "function" ? callbacks.resolveEvidenceTargetsForRun : () => [];
    const computeExactHighlightRects = typeof callbacks.computeExactHighlightRects === "function"
      ? callbacks.computeExactHighlightRects
      : () => ({ ribbons: [], figureRect: null, clusterBounds: null });
    const onRequestResearchView = typeof callbacks.onRequestResearchView === "function" ? callbacks.onRequestResearchView : () => {};

    const THEATRE_CURSORS = {
      scout: { label: "Agent 0 • Scout", short: "A0", color: "#9355df" },
      retrieval: { label: "Agent 1 • Retrieval", short: "A1", color: "#009886" },
      reader: { label: "Agent 2 • Reader", short: "A2", color: "#e87713" },
      summarizer: { label: "Agent 3 • Summarizer", short: "A3", color: "#c84c9c" },
      fact_checker: { label: "Agent 4 • Fact-Checker", short: "A4", color: "#169756" },
      writer: { label: "Agent 5 • Writer", short: "A5", color: "#4a69d9" },
    };
    const SUPERVISOR_HUB_META = { label: "Supervisor Hub", short: "Hub", color: "#315ff3" };

    function resolveTheatreRoleMeta(roleKey) {
      const norm = String(roleKey || "").trim().toLowerCase();
      if (norm === "supervisor") return SUPERVISOR_HUB_META;
      return THEATRE_CURSORS[norm] || SUPERVISOR_HUB_META;
    }

    const els = {
      root: document.getElementById("agentTheatreView"),
      runSelect: document.getElementById("theatreRunSelect"),
      emptyState: document.getElementById("theatreEmptyState"),
      splitBody: document.getElementById("theatreSplitBody"),
      backBtn: document.getElementById("theatreBackToResearchBtn"),
      replayBtn: document.getElementById("theatreReplayBtn"),
      pauseBtn: document.getElementById("theatrePauseBtn"),
      pauseLabel: document.getElementById("theatrePauseLabel"),
      skipBtn: document.getElementById("theatreSkipBtn"),
      pdfDocName: document.getElementById("theatrePdfDocName"),
      pdfDocSelect: document.getElementById("theatrePdfDocSelect"),
      pdfPageInd: document.getElementById("theatrePdfPageInd"),
      pdfPrevBtn: document.getElementById("theatrePdfPrevBtn"),
      pdfNextBtn: document.getElementById("theatrePdfNextBtn"),
      pdfZoomOutBtn: document.getElementById("theatrePdfZoomOutBtn"),
      pdfZoomInBtn: document.getElementById("theatrePdfZoomInBtn"),
      layoutDetailBtn: document.getElementById("theatreLayoutDetailBtn"),
      layoutOverviewBtn: document.getElementById("theatreLayoutOverviewBtn"),
      agentBar: document.getElementById("theatreAgentBar"),
      offscreenTop: document.getElementById("theatreOffscreenTop"),
      offscreenBottom: document.getElementById("theatreOffscreenBottom"),
      minimapTrack: document.getElementById("theatreMinimapTrack"),
      pdfScroll: document.getElementById("theatrePdfScroll"),
      pdfStack: document.getElementById("theatrePdfStack"),
      stageDot: document.getElementById("theatreStageDot"),
      stageStatusText: document.getElementById("theatreStageStatusText"),
      stagePageSync: document.getElementById("theatreStagePageSync"),
      stagePills: document.getElementById("theatreStagePills"),
      reportScroll: document.getElementById("theatreReportScroll"),
      manuscriptKicker: document.getElementById("theatreManuscriptKicker"),
      manuscriptTitle: document.getElementById("theatreManuscriptTitle"),
      manuscriptMeta: document.getElementById("theatreManuscriptMeta"),
      citeFilterBar: document.getElementById("theatreCiteFilterBar"),
      waitingBanner: document.getElementById("theatreWaitingBanner"),
      typewriterBody: document.getElementById("theatreTypewriterBody"),
    };

    const state = {
      isVisible: false,
      sessionRuns: [],
      sessionMeta: {},
      selectedRun: null,
      storyboard: null,
      evidenceTargets: [],
      speed: 1,
      paused: false,
      pdfDoc: null,
      mountedDocId: null,
      mountedDocName: "",
      pdfSwitchGen: 0,
      renderGenerationId: 0,
      renderTheatreSeq: 0,
      stageIdx: 0,
      stageText: "",
      lastBannerHeadline: "",
      availableDocs: [],
      citeFilter: "all",
      ingestedEventsById: new Map(), // Persistent buffer across hidden tab periods (deduped by event_id, sorted by sequence!)
      ingestedClaimVerifications: [],
      pdfScale: 1.0,
      pdfLayout: "detail", // "detail" (1-col readable) | "overview" (2-col multi-page bird's-eye grid!)
      followAgent: "auto", // "auto" | "scout" | "retrieval" | "reader" | "summarizer" | "fact_checker" | "writer"
      currentPage: 1,
      pageSlots: new Map(),
      pageObserver: null,
      pdfJobId: 0,
      pdfMountSeq: 0,
      pendingPdfMount: null,
      userScrolledPdf: false,
      userScrolledReport: false,
      cancelPdfScroll: null,
      cursorsLayer: null,
      cursorNodes: new Map(),
      cursorPos: new Map(),
      cursorAnchors: new Map(), // agentKey -> { pageNo, localX, localY } for zero-drift resync!
      cursorAnims: new Map(),
      agentPresence: new Map(), // agentKey -> { pageNo, status, active }
      highlightedPages: new Set(),
      activeExtractions: new Map(), // clusterKey -> { agentKey, target, tone, tagText, verified, verificationState, statusNote }
      renderedClusters: new Map(), // key -> { pageNo, docId, evidenceId, sourceUnitId, clusterBounds, ribbons, els[] }
      scrollSyncRaf: 0,
      timers: [],
      pendingPhaseTasks: [], // { timerId, fn, fireAt, remainingMs, gen } for real Pause/Resume across ALL phases!
      typewriter: null,
      hasStartedForRunId: null,
      choreoGen: 0,
      // Real-time live streaming state (Wave 30 + Lazy Mount)
      isLiveStreaming: false,
      liveRunId: null,
      pendingLiveRun: null,
      livePdfDocForRunId: null,
      livePdfPromise: null,
      liveAppliedSteps: new Set(),
      liveVisualAppliedSteps: new Set(),
      liveTaskStates: new Map(),
      liveLastStep: -1,
      livePatrolTimer: null,
      livePatrolPhase: 0,
      liveWaitingRole: null,
      liveWaitingPage: 1,
      liveWaitingAction: "",
      liveFeedItems: [],
      liveMotionState: null,
      liveRunStartedAt: 0,
    };

    function stopLivePatrol() {
      if (state.livePatrolTimer) {
        clearInterval(state.livePatrolTimer);
        state.livePatrolTimer = null;
      }
      state.liveWaitingRole = null;
    }

    function clearTimers() {
      state.timers.forEach(t => clearTimeout(t));
      state.timers = [];
      state.pendingPhaseTasks.forEach(task => {
        if (task.timerId) clearTimeout(task.timerId);
      });
      state.pendingPhaseTasks = [];
      stopLivePatrol();
    }

    function schedulePhaseTask(delayMs, fn, gen) {
      const safeDelay = Math.max(0, Math.round(delayMs));
      const task = {
        timerId: null,
        fn,
        gen,
        remainingMs: safeDelay,
        fireAt: performance.now() + safeDelay,
      };
      const launch = (ms) => {
        task.fireAt = performance.now() + ms;
        task.timerId = setTimeout(() => {
          task.timerId = null;
          state.pendingPhaseTasks = state.pendingPhaseTasks.filter(t => t !== task);
          if (!state.isVisible || state.paused || task.gen !== state.choreoGen) return;
          task.fn();
        }, ms);
      };
      state.pendingPhaseTasks.push(task);
      if (!state.paused) {
        launch(safeDelay);
      }
      return task;
    }

    function pauseTheatre() {
      if (state.paused) return;
      state.paused = true;
      const now = performance.now();
      state.pendingPhaseTasks.forEach(task => {
        if (task.timerId) {
          clearTimeout(task.timerId);
          task.timerId = null;
          task.remainingMs = Math.max(16, Math.round(task.fireAt - now));
        }
      });
      if (state.typewriter && !state.typewriter.isDone() && !state.typewriter.isPaused()) {
        state.typewriter.pause();
      }
      if (els.pauseLabel) els.pauseLabel.textContent = "Tiếp tục";
    }

    function resumeTheatre() {
      if (!state.paused) return;
      state.paused = false;
      const activeTasks = state.pendingPhaseTasks.slice();
      activeTasks.forEach(task => {
        if (task.gen !== state.choreoGen) return;
        const ms = Math.max(16, task.remainingMs || 16);
        task.fireAt = performance.now() + ms;
        task.timerId = setTimeout(() => {
          task.timerId = null;
          state.pendingPhaseTasks = state.pendingPhaseTasks.filter(t => t !== task);
          if (!state.isVisible || state.paused || task.gen !== state.choreoGen) return;
          task.fn();
        }, ms);
      });
      if (state.typewriter && !state.typewriter.isDone() && state.typewriter.isPaused()) {
        state.typewriter.resume();
      }
      if (els.pauseLabel) els.pauseLabel.textContent = "Tạm dừng";
    }

    function cancelAllCursorAnims() {
      state.cursorAnims.forEach(entry => {
        const rafId = typeof entry === "object" && entry !== null ? entry.rafId : entry;
        if (rafId) cancelAnimationFrame(rafId);
      });
      state.cursorAnims.clear();
    }

    function stopTheatre({ clearTypewriter = true } = {}) {
      state.choreoGen++;
      state.pdfMountSeq++;
      state.pendingPdfMount = null;
      clearTimers();
      cancelAllCursorAnims();
      if (state.cancelPdfScroll) {
        state.cancelPdfScroll();
        state.cancelPdfScroll = null;
      }
      if (clearTypewriter && state.typewriter) {
        state.typewriter.destroy();
        state.typewriter = null;
      }
      state.paused = false;
      if (els.pauseLabel) els.pauseLabel.textContent = "Tạm dừng";
    }

    function setStageRibbon(activeIdx, statusText, isComplete = false) {
      state.stageIdx = activeIdx;
      state.stageText = String(statusText || "");
      if (els.stageStatusText) els.stageStatusText.textContent = statusText;
      if (els.stageDot) {
        els.stageDot.classList.toggle("running", !isComplete);
        els.stageDot.classList.toggle("done", isComplete);
      }
      if (els.stagePills) {
        els.stagePills.querySelectorAll(".theatre-stage-pill").forEach((pill, idx) => {
          pill.classList.toggle("is-active", !isComplete && idx === activeIdx);
          pill.classList.toggle("is-done", isComplete || idx < activeIdx);
        });
      }
    }

    function updatePageIndicator(pageNo) {
      const total = state.pdfDoc ? state.pdfDoc.numPages : 1;
      const p = Math.min(total, Math.max(1, pageNo || 1));
      state.currentPage = p;
      if (els.pdfPageInd) {
        if (callbacks.isV2?.()) els.pdfPageInd.innerHTML = `<b>${Number(p)}</b> / ${Number(total)}`;
        else els.pdfPageInd.textContent = `Trang ${p} / ${total}`;
      }
      if (els.stagePageSync) els.stagePageSync.textContent = `PDF Trang ${p}/${total}`;
    }

    /* ---------- Shared Multiplayer Cursor Layer over #theatrePdfStack ---------- */
    function ensureTheatreCursorsLayer() {
      if (!els.pdfStack) return null;
      if (state.cursorsLayer && state.cursorsLayer.parentNode === els.pdfStack) {
        return state.cursorsLayer;
      }
      const layer = document.createElement("div");
      layer.className = "theatre-cursors-layer";
      els.pdfStack.appendChild(layer);
      state.cursorsLayer = layer;
      state.cursorNodes.clear();
      state.cursorPos.clear();

      Object.entries(THEATRE_CURSORS).forEach(([key, meta]) => {
        const el = document.createElement("div");
        el.className = "theatre-agent-cursor is-hidden";
        el.dataset.agent = key;
        el.style.color = meta.color;
        el.innerHTML = `
          <div class="pdf-agent-cursor-icon-wrap">
            <span class="pdf-agent-cursor-ping" style="border-color:${meta.color}"></span>
            ${buildPrecisionCursorSvg(meta.color, "rd-cursor-svg")}
          </div>
          <div class="pdf-agent-cursor-tags">
            <span class="pdf-agent-cursor-name" style="background:${meta.color}">${escapeHtml(meta.label)}</span>
            <span class="pdf-agent-cursor-action"></span>
          </div>
        `;
        layer.appendChild(el);
        state.cursorNodes.set(key, el);
      });
      return layer;
    }

    function hideAllTheatreCursors() {
      cancelAllCursorAnims();
      state.cursorAnchors.clear();
      state.agentPresence.clear();
      state.cursorNodes.forEach(el => {
        el.classList.add("is-hidden");
        el.classList.remove("is-active", "is-copilot", "is-sweeping");
      });
      refreshSpatialAwareness();
    }

    /* ---------- Spatial Awareness: Agent Bar, Minimap Rail & Off-Screen Edge Pills ---------- */
    function renderMinimapStructure() {
      if (!els.minimapTrack || !state.pdfDoc) return;
      const numPages = state.pdfDoc.numPages || 1;
      const frag = document.createDocumentFragment();
      for (let p = 1; p <= numPages; p++) {
        const cell = document.createElement("button");
        cell.type = "button";
        cell.className = "theatre-mm-page";
        cell.dataset.mmPage = String(p);
        cell.title = `Nhảy tới Trang ${p}`;
        cell.innerHTML = `<span class="theatre-mm-num">${p}</span><span class="theatre-mm-dots"></span>`;
        cell.addEventListener("click", () => {
          state.followAgent = "auto";
          state.userScrolledPdf = false;
          syncAgentBarFollowState();
          ensureTheatrePageRendered(p, state.pdfJobId);
          scrollPdfToTarget(p, 24, 520);
        });
        frag.appendChild(cell);
      }
      els.minimapTrack.innerHTML = "";
      els.minimapTrack.appendChild(frag);
      refreshSpatialAwareness();
    }

    function syncAgentBarFollowState() {
      if (!els.agentBar) return;
      els.agentBar.querySelectorAll(".theatre-agent-chip").forEach((chip) => {
        const key = chip.dataset.followAgent || "auto";
        chip.classList.toggle("active", state.followAgent === key);
      });
    }

    function updateAgentPresence(agentKey, pageNo, status = "", active = true) {
      if (!THEATRE_CURSORS[agentKey] || !pageNo) return;
      state.agentPresence.set(agentKey, { pageNo, status, active });
      refreshSpatialAwareness();
    }

    function shouldCameraFollow(agentKey, isLeadAuto = false) {
      if (state.followAgent !== "auto") {
        return state.followAgent === agentKey;
      }
      if (state.userScrolledPdf) return false;
      return Boolean(isLeadAuto);
    }

    function markActivePdfPage(pageNo) {
      state.pageSlots.forEach((slot, p) => {
        if (slot && slot.wrapper) {
          slot.wrapper.classList.toggle("is-active-page", p === pageNo);
        }
      });
    }

    function demoteActiveCursorsToCopilot(exceptAgentKey = null) {
      state.cursorNodes.forEach((el, key) => {
        if (!el || key === exceptAgentKey) return;
        if (!el.classList.contains("is-hidden")) {
          el.classList.remove("is-active", "is-sweeping");
          el.classList.add("is-copilot");
        }
      });
    }

    function setFollowAgent(agentKey = "auto") {
      state.followAgent = agentKey || "auto";
      state.userScrolledPdf = false;
      syncAgentBarFollowState();
      if (agentKey !== "auto") {
        const pres = state.agentPresence.get(agentKey);
        const anchor = state.cursorAnchors.get(agentKey);
        const targetPage = anchor?.pageNo || pres?.pageNo;
        if (targetPage && state.pdfDoc) {
          ensureTheatrePageRendered(targetPage, state.pdfJobId);
          scrollPdfToTarget(targetPage, anchor?.localY || 40, 580);
        }
      }
      refreshSpatialAwareness();
    }

    function refreshSpatialAwareness() {
      // 1. Update Live Agent Presence Bar chips
      if (els.agentBar) {
        Object.keys(THEATRE_CURSORS).forEach((key) => {
          const pres = state.agentPresence.get(key);
          const chip = els.agentBar.querySelector(`.theatre-agent-chip[data-follow-agent="${key}"]`);
          const pageBadge = els.agentBar.querySelector(`[data-agent-page="${key}"]`);
          if (chip) chip.classList.toggle("is-working", Boolean(pres && pres.active));
          if (pageBadge) pageBadge.textContent = pres && pres.pageNo ? `Tr.${pres.pageNo}` : "—";
        });
        syncAgentBarFollowState();
      }

      if (!els.pdfScroll || !state.pdfDoc) return;
      const viewTop = els.pdfScroll.scrollTop;
      const viewBottom = viewTop + els.pdfScroll.clientHeight;

      // Determine visible pages in viewport right now
      const visiblePages = new Set();
      state.pageSlots.forEach((slot, pNo) => {
        const top = slot.wrapper.offsetTop;
        const bottom = top + slot.wrapper.offsetHeight;
        if (bottom > viewTop + 20 && top < viewBottom - 20) {
          visiblePages.add(pNo);
        }
      });

      // 2. Update Vertical Minimap Rail pins & viewport highlight
      if (els.minimapTrack) {
        const agentsByPage = new Map();
        state.agentPresence.forEach((pres, key) => {
          if (!pres || !pres.pageNo || !pres.active) return;
          if (!agentsByPage.has(pres.pageNo)) agentsByPage.set(pres.pageNo, []);
          agentsByPage.get(pres.pageNo).push(key);
        });

        els.minimapTrack.querySelectorAll(".theatre-mm-page").forEach((cell) => {
          const pNo = parseInt(cell.dataset.mmPage || "1", 10);
          cell.classList.toggle("in-view", visiblePages.has(pNo));
          cell.classList.toggle("has-highlight", state.highlightedPages.has(pNo));
          const dotsWrap = cell.querySelector(".theatre-mm-dots");
          if (dotsWrap) {
            const list = agentsByPage.get(pNo) || [];
            dotsWrap.innerHTML = list.map((k) => {
              const meta = THEATRE_CURSORS[k];
              return `<span class="theatre-mm-pin" style="background:${meta.color}" title="${escapeHtml(meta.label)} đang ở Trang ${pNo}">${meta.short}</span>`;
            }).join("");
          }
        });
      }

      // 3. Update Top / Bottom Off-Screen Agent Edge Indicators
      if (els.offscreenTop && els.offscreenBottom) {
        const above = [];
        const below = [];
        state.agentPresence.forEach((pres, key) => {
          if (!pres || !pres.active || !pres.pageNo) return;
          if (visiblePages.has(pres.pageNo)) return;
          const slot = state.pageSlots.get(pres.pageNo);
          if (!slot) return;
          const meta = THEATRE_CURSORS[key];
          const item = { key, meta, pageNo: pres.pageNo, status: pres.status };
          if (slot.wrapper.offsetTop + slot.wrapper.offsetHeight <= viewTop + 24) above.push(item);
          else if (slot.wrapper.offsetTop >= viewBottom - 24) below.push(item);
        });

        const renderTray = (container, list, arrow) => {
          container.innerHTML = list.slice(0, 4).map((it) => `
            <button type="button" class="theatre-offscreen-pill" data-jump-agent="${it.key}" style="background:${it.meta.color}" title="Bấm để chuyển camera tới ${escapeHtml(it.meta.label)} tại Trang ${it.pageNo}">
              <span>${arrow} ${it.meta.short} • Trang ${it.pageNo}</span>
            </button>
          `).join("");
          container.querySelectorAll(".theatre-offscreen-pill").forEach((btn) => {
            btn.addEventListener("click", () => {
              setFollowAgent(btn.dataset.jumpAgent || "auto");
            });
          });
        };

        renderTray(els.offscreenTop, above, "↑");
        renderTray(els.offscreenBottom, below, "↓");
      }
    }

    function pageLocalToStackCoords(pageNo, localX, localY) {
      const slot = state.pageSlots.get(pageNo);
      if (!slot || !slot.wrapper) return { x: localX, y: localY, pageRight: 520 };
      const x = slot.wrapper.offsetLeft + localX;
      const y = slot.wrapper.offsetTop + localY;
      const pageRight = slot.wrapper.offsetLeft + (slot.wrapper.clientWidth || parseFloat(slot.wrapper.style.width) || 480);
      return { x, y, pageRight };
    }

    // Exact SVG needle-tip hotspot inside buildPrecisionCursorSvg (16x16 viewBox 0..18, path apex at M2.2 1.8)
    const CURSOR_TIP_OFFSET_X = 2;
    const CURSOR_TIP_OFFSET_Y = 2;

    function setTheatreCursorPos(agentKey, x, y, pageRight = 560) {
      const node = state.cursorNodes.get(agentKey);
      if (!node) return;
      state.cursorPos.set(agentKey, { x, y });
      node.style.transform = `translate3d(${Math.round(x - CURSOR_TIP_OFFSET_X)}px, ${Math.round(y - CURSOR_TIP_OFFSET_Y)}px, 0)`;
      const flipThreshold = state.pdfLayout === "overview" ? 105 : 148;
      node.classList.toggle("flip-left", x > pageRight - flipThreshold);
    }

    // Keep every cursor tip anchored strictly at its exact target border (<= 1px error);
    // avoid label overlap ONLY by flipping / offsetting the tag bubble, NEVER moving the anchor tip (Section 08 / D05)!
    function rebalancePageCursors(targetPageNo = null) {
      const byPage = new Map();
      state.cursorAnchors.forEach((anchor, agentKey) => {
        if (state.cursorAnims.has(agentKey)) return;
        const pres = state.agentPresence.get(agentKey);
        if (!pres || !pres.active) return;
        if (targetPageNo !== null && anchor.pageNo !== targetPageNo) return;
        if (!byPage.has(anchor.pageNo)) byPage.set(anchor.pageNo, []);
        byPage.get(anchor.pageNo).push({ agentKey, anchor });
      });

      const ROLE_PRIORITY = { writer: 0, fact_checker: 1, summarizer: 2, reader: 3, retrieval: 4, scout: 5 };
      byPage.forEach((items, pNo) => {
        const slot = state.pageSlots.get(pNo);
        const vpW = slot?.viewport?.width || 480;
        items.sort((a, b) => {
          const aActive = state.cursorNodes.get(a.agentKey)?.classList.contains("is-active") ? 0 : 1;
          const bActive = state.cursorNodes.get(b.agentKey)?.classList.contains("is-active") ? 0 : 1;
          if (aActive !== bActive) return aActive - bActive;
          return (ROLE_PRIORITY[a.agentKey] ?? 9) - (ROLE_PRIORITY[b.agentKey] ?? 9);
        });

        const placedTagRects = [];
        for (const item of items) {
          // Pointer tip ALWAYS stays pinned at the exact target border coordinate!
          const pt = pageLocalToStackCoords(pNo, item.anchor.localX, item.anchor.localY);
          setTheatreCursorPos(item.agentKey, pt.x, pt.y, pt.pageRight);

          const node = state.cursorNodes.get(item.agentKey);
          if (!node) continue;
          const tagEl = node.querySelector(".pdf-agent-cursor-tags, .pdf-agent-cursor-tag, .theatre-cursor-tag, .ams-cursor-tag-stack");
          if (!tagEl) continue;

          const rectNow = typeof tagEl.getBoundingClientRect === "function" ? tagEl.getBoundingClientRect() : null;
          const estW = Math.max(118, Math.round(rectNow?.width || 148));
          const estH = Math.max(32, Math.round(rectNow?.height || 42));
          const baseFlipLeft = item.anchor.localX + estW + 18 > vpW;

          // Candidate tag placements (side flip + vertical tag-only offset; pointer tip NEVER moves!)
          const candidates = [
            { flipLeft: baseFlipLeft, dy: 0 },
            { flipLeft: baseFlipLeft, dy: -(estH + 8) },
            { flipLeft: baseFlipLeft, dy: estH + 8 },
            { flipLeft: !baseFlipLeft, dy: 0 },
            { flipLeft: !baseFlipLeft, dy: -(estH + 8) },
            { flipLeft: !baseFlipLeft, dy: estH + 8 },
            { flipLeft: baseFlipLeft, dy: -(estH * 2 + 14) },
            { flipLeft: baseFlipLeft, dy: estH * 2 + 14 },
          ];
          let chosen = candidates[0];
          for (const cand of candidates) {
            const left = cand.flipLeft ? (pt.x - estW - 14) : (pt.x + 14);
            const top = pt.y + 8 + cand.dy;
            const rect = { left, top, right: left + estW, bottom: top + estH };
            const overlaps = placedTagRects.some(
              p => !(rect.right < p.left - 4 || rect.left > p.right + 4 || rect.bottom < p.top - 4 || rect.top > p.bottom + 4)
            );
            if (!overlaps) {
              chosen = cand;
              break;
            }
          }
          const finalLeft = chosen.flipLeft ? (pt.x - estW - 14) : (pt.x + 14);
          const finalTop = pt.y + 8 + chosen.dy;
          placedTagRects.push({ left: finalLeft, top: finalTop, right: finalLeft + estW, bottom: finalTop + estH });
          node.classList.toggle("flip-left", chosen.flipLeft);
          node.style.setProperty("--tag-offset-y", `${Math.round(chosen.dy)}px`);
          if (tagEl.style) {
            tagEl.style.transform = chosen.dy ? `translateY(${Math.round(chosen.dy)}px)` : "";
          }
        }
      });
    }

    function resyncAllTheatreCursors() {
      state.cursorAnchors.forEach((anchor, agentKey) => {
        if (state.cursorAnims.has(agentKey)) return; // active animation recomputes target every frame
        const node = state.cursorNodes.get(agentKey);
        const pres = state.agentPresence.get(agentKey);
        if (node && pres && pres.active) {
          node.classList.remove("is-hidden");
          if (!node.classList.contains("is-active") && !node.classList.contains("is-copilot")) {
            node.classList.add("is-active");
          }
          const actEl = node.querySelector(".pdf-agent-cursor-action");
          if (actEl) {
            actEl.textContent = pres.status || "";
            actEl.style.display = pres.status ? "block" : "none";
          }
        }
        const pt = pageLocalToStackCoords(anchor.pageNo, anchor.localX, anchor.localY);
        setTheatreCursorPos(agentKey, pt.x, pt.y, pt.pageRight);
      });
      rebalancePageCursors(null);
    }

    function staticProjection() {
      if (!callbacks.isV2?.()) return false;
      if (document.getElementById("rdMotionWorkspace")?.dataset.reduced === "true") return true;
      const frame = callbacks.session?.getFrame();
      return !callbacks.getPlayback?.()?.getState()?.isPlaying && !(frame?.isFollowingLive && frame?.isLive);
    }

    function moveTheatreCursor(agentKey, pageNo, localX, localY, {
      actionText = "",
      durationMs = 540,
      roleMode = "active", // "active" | "copilot" | "sweeping"
      arcSide = 1,
      straight = false,
      onArrive = null,
      onCancel = null,
    } = {}) {
      ensureTheatreCursorsLayer();
      const node = state.cursorNodes.get(agentKey);
      if (!node) return;
      if (callbacks.isV2?.() && globalScope.ResearchDeskMotionArt) {
        const theme = globalScope.ResearchDeskMotionArt.roleTheme(agentKey);
        node.style.color = theme.color;
        const svgPath = node.querySelector(".rd-cursor-svg path");
        if (svgPath) svgPath.setAttribute("fill", theme.color);
        const ping = node.querySelector(".pdf-agent-cursor-ping");
        if (ping) ping.style.borderColor = theme.color;
        const label = node.querySelector(".pdf-agent-cursor-name");
        if (label) {
          label.textContent = theme.label;
          label.style.background = theme.color;
        }
      }
      const prevAnim = state.cursorAnims.get(agentKey);
      if (prevAnim) {
        const prevRaf = typeof prevAnim === "object" && prevAnim !== null ? prevAnim.rafId : prevAnim;
        if (prevRaf) cancelAnimationFrame(prevRaf);
        state.cursorAnims.delete(agentKey);
        if (typeof prevAnim === "object" && prevAnim !== null && typeof prevAnim.onCancel === "function") {
          try { prevAnim.onCancel(); } catch (_) {}
        }
      }

      state.cursorAnchors.set(agentKey, { pageNo, localX, localY });
      updateAgentPresence(agentKey, pageNo, actionText, true);
      const initialTarget = pageLocalToStackCoords(pageNo, localX, localY);
      const actEl = node.querySelector(".pdf-agent-cursor-action");
      if (actEl) {
        actEl.textContent = actionText;
        actEl.style.display = actionText ? "block" : "none";
      }

      node.classList.remove("is-hidden", "is-active", "is-copilot", "is-sweeping");
      if (roleMode === "copilot") node.classList.add("is-copilot");
      else if (roleMode === "sweeping") node.classList.add("is-active", "is-sweeping");
      else node.classList.add("is-active");

      const currentPos = state.cursorPos.get(agentKey);
      const start = currentPos || {
        x: Math.max(12, initialTarget.x + (arcSide >= 0 ? -84 : 84)),
        y: Math.max(12, initialTarget.y - 36),
      };
      const initDist = Math.hypot(initialTarget.x - start.x, initialTarget.y - start.y);
      const effDur = staticProjection() ? 0 : Math.max(120, Math.round(durationMs / Math.max(0.6, state.speed)));

      if (initDist < 3 || effDur <= 120) {
        setTheatreCursorPos(agentKey, initialTarget.x, initialTarget.y, initialTarget.pageRight);
        if (typeof onArrive === "function") onArrive();
        return;
      }

      const startTime = performance.now();
      const gen = state.choreoGen;
      function frame(now) {
        if (gen !== state.choreoGen) return;
        // Recompute live page-local destination every frame so lazy-rendered pages above NEVER drift the cursor!
        const liveTarget = pageLocalToStackCoords(pageNo, localX, localY);
        const dx = liveTarget.x - start.x;
        const dy = liveTarget.y - start.y;
        const dist = Math.hypot(dx, dy) || 1;

        let cx = (start.x + liveTarget.x) / 2;
        let cy = (start.y + liveTarget.y) / 2;
        if (!straight) {
          const arcMag = Math.min(68, Math.max(16, dist * 0.2)) * (arcSide >= 0 ? 1 : -1);
          cx += (-dy / dist) * arcMag;
          cy += (dx / dist) * arcMag;
        }

        const t = Math.min(1, (now - startTime) / effDur);
        const u = straight ? t : easeInOutCubic(t);
        const inv = 1 - u;
        const x = inv * inv * start.x + 2 * inv * u * cx + u * u * liveTarget.x;
        const y = inv * inv * start.y + 2 * inv * u * cy + u * u * liveTarget.y;
        setTheatreCursorPos(agentKey, x, y, liveTarget.pageRight);
        if (t < 1) {
          state.cursorAnims.set(agentKey, { rafId: requestAnimationFrame(frame), onCancel });
        } else {
          state.cursorAnims.delete(agentKey);
          rebalancePageCursors(pageNo);
          if (typeof onArrive === "function") onArrive();
        }
      }
      state.cursorAnims.set(agentKey, { rafId: requestAnimationFrame(frame), onCancel });
    }

    // Dynamic rAF scroll: recalculates target offsetTop every frame so lazy page resizes NEVER overshoot/undershoot!
    function scrollPdfToTarget(pageNo, localY, durationMs = 680) {
      if (!els.pdfScroll || state.userScrolledPdf) return Promise.resolve();
      const slot = state.pageSlots.get(pageNo);
      if (!slot) return Promise.resolve();
      const container = els.pdfScroll;

      // In Overview (Toàn cảnh) grid mode, skip redundant micro-scroll if the target page is ALREADY cleanly visible!
      if (state.pdfLayout === "overview") {
        const pageTop = slot.wrapper.offsetTop;
        const pageBottom = pageTop + slot.wrapper.offsetHeight;
        const viewTop = container.scrollTop;
        const viewBottom = viewTop + container.clientHeight;
        if (pageTop >= viewTop + 12 && pageBottom <= viewBottom - 12) {
          return Promise.resolve();
        }
      }

      if (state.cancelPdfScroll) {
        state.cancelPdfScroll();
        state.cancelPdfScroll = null;
      }

      const startTop = container.scrollTop;
      const anchorOffset = state.pdfLayout === "overview" ? 28 : Math.max(0, localY);
      const viewportRatio = state.pdfLayout === "overview" ? 0.16 : 0.34;
      if (staticProjection()) {
        container.scrollTop = Math.max(0, slot.wrapper.offsetTop + anchorOffset - container.clientHeight * viewportRatio);
        return Promise.resolve();
      }
      const effDur = Math.max(180, Math.round(durationMs / Math.max(0.6, state.speed)));
      const startTime = performance.now();
      const gen = state.choreoGen;

      return new Promise((resolve) => {
        let rafId = 0;
        let cancelled = false;
        state.cancelPdfScroll = () => {
          cancelled = true;
          if (rafId) cancelAnimationFrame(rafId);
          resolve();
        };

        function step(now) {
          if (cancelled || gen !== state.choreoGen || state.userScrolledPdf) {
            resolve();
            return;
          }
          const maxScroll = Math.max(0, container.scrollHeight - container.clientHeight);
          const liveTarget = Math.min(
            maxScroll,
            Math.max(0, slot.wrapper.offsetTop + anchorOffset - container.clientHeight * viewportRatio)
          );
          const t = Math.min(1, (now - startTime) / effDur);
          container.scrollTop = startTop + (liveTarget - startTop) * easeInOutCubic(t);
          if (t < 1) {
            rafId = requestAnimationFrame(step);
          } else {
            container.scrollTop = liveTarget;
            state.cancelPdfScroll = null;
            resolve();
          }
        }
        rafId = requestAnimationFrame(step);
      });
    }

    async function ensureTheatrePageRendered(pageNo, jobId, preloadedPage = null) {
      if (!state.pdfDoc || jobId !== state.pdfJobId) return null;
      const slot = state.pageSlots.get(pageNo);
      if (!slot) return null;
      if (slot.rendered) return slot;
      if (slot.renderPromise) return slot.renderPromise;

      slot.renderPromise = (async () => {
        try {
          const page = preloadedPage || await state.pdfDoc.getPage(pageNo);
          if (jobId !== state.pdfJobId) return null;
          const viewport = page.getViewport({ scale: state.pdfScale });
          const dpr = Math.min(window.devicePixelRatio || 1, 2);
          slot.wrapper.style.width = `${viewport.width}px`;
          slot.wrapper.style.height = `${viewport.height}px`;
          slot.canvas.width = Math.floor(viewport.width * dpr);
          slot.canvas.height = Math.floor(viewport.height * dpr);
          slot.canvas.style.width = `${viewport.width}px`;
          slot.canvas.style.height = `${viewport.height}px`;

          const ctx = slot.canvas.getContext("2d");
          if (ctx) {
            ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
            await page.render({ canvasContext: ctx, viewport }).promise;
          }
          if (jobId !== state.pdfJobId) return null;
          slot.viewport = viewport;
          try {
            slot.textContent = await page.getTextContent();
          } catch (_) {
            slot.textContent = null;
          }
          slot.rendered = true;
          resyncAllTheatreCursors();
          return slot;
        } catch (_) {
          return null;
        } finally {
          slot.renderPromise = null;
        }
      })();
      return slot.renderPromise;
    }

    function clearExtractionFrames() {
      state.pageSlots.forEach(slot => {
        if (slot.extractLayer) slot.extractLayer.innerHTML = "";
      });
      state.renderedClusters.clear();
      state.highlightedPages.clear();
      state.activeExtractions.clear();
      refreshSpatialAwareness();
    }

    /* ---------- Exact Wave 21 Line-by-Line Highlighter Sweep (ZERO Wrong Boxes, Zero Scroll Yank!) ---------- */
    function paintAndSweepRibbonSlice({
      slot,
      pageNo,
      ribbonsSlice,
      extraRibbons = [],
      agentKey,
      tone,
      actionText,
      tagText,
      arcSide,
      gen,
      targetEls = null,
      getVerificationState = null,
    }) {
      const createdEls = Array.isArray(targetEls) ? targetEls : [];
      if (!slot || !slot.extractLayer || !ribbonsSlice || ribbonsSlice.length === 0) return createdEls;
      const color = (THEATRE_CURSORS[agentKey] || THEATRE_CURSORS.retrieval).color;

      if (tagText) {
        const firstR = ribbonsSlice[0];
        const tag = document.createElement("span");
        tag.className = "theatre-line-pill";
        tag.style.left = `${Math.max(4, Math.round(firstR.left))}px`;
        tag.style.top = `${Math.max(2, Math.round(firstR.top - 18))}px`;
        tag.style.background = color;
        tag.textContent = tagText;
        slot.extractLayer.appendChild(tag);
        createdEls.push(tag);
      }

      const paintRibbonAt = (r, delayMs = 0) => {
        const el = document.createElement("div");
        el.className = `theatre-hl-ribbon tone-${tone}`;
        const curVState = typeof getVerificationState === "function" ? String(getVerificationState() || "").toLowerCase() : "";
        if (curVState) {
          el.classList.add(`state-${curVState}`);
          if (curVState === "verified") el.classList.add("is-verified");
          if (curVState === "rejected") el.classList.add("is-rejected");
        }
        el.style.left = `${Math.round(r.left)}px`;
        el.style.top = `${Math.round(r.top)}px`;
        el.style.width = `${Math.round(r.width)}px`;
        el.style.height = `${Math.round(r.height)}px`;
        if (delayMs > 0) el.style.animationDelay = `${delayMs}ms`;
        slot.extractLayer.appendChild(el);
        createdEls.push(el);
      };

      let lineIdx = 0;
      let extrasPainted = false;
      const flushRemainingRibbons = () => {
        if (gen !== state.choreoGen || state.pageSlots.get(pageNo) !== slot || !slot.extractLayer) return;
        while (lineIdx < ribbonsSlice.length) {
          paintRibbonAt(ribbonsSlice[lineIdx], 0);
          lineIdx++;
        }
        if (!extrasPainted) {
          extrasPainted = true;
          extraRibbons.forEach((r, idx) => paintRibbonAt(r, idx * 25));
        }
      };

      const r0 = ribbonsSlice[0];
      moveTheatreCursor(agentKey, pageNo, r0.left, r0.top + r0.height * 0.52, {
        actionText,
        durationMs: 240,
        arcSide,
        onCancel: flushRemainingRibbons,
        onArrive: () => {
          if (gen !== state.choreoGen) return;
          const sweepNextLine = () => {
            if (gen !== state.choreoGen) return;
            if (lineIdx >= ribbonsSlice.length) {
              if (!extrasPainted) {
                extrasPainted = true;
                extraRibbons.forEach((r, idx) => paintRibbonAt(r, idx * 25));
              }
              return;
            }
            const ln = ribbonsSlice[lineIdx];
            paintRibbonAt(ln, 0);
            lineIdx++;
            const sweepMs = Math.min(230, Math.max(125, Math.round(ln.width * 0.62)));
            moveTheatreCursor(agentKey, pageNo, ln.left + ln.width, ln.top + ln.height * 0.52, {
              actionText,
              durationMs: sweepMs,
              straight: true,
              roleMode: "sweeping",
              onCancel: flushRemainingRibbons,
              onArrive: () => {
                if (lineIdx < ribbonsSlice.length) {
                  const nextLn = ribbonsSlice[lineIdx];
                  moveTheatreCursor(agentKey, pageNo, nextLn.left, nextLn.top + nextLn.height * 0.52, {
                    actionText,
                    durationMs: 85,
                    arcSide: -1,
                    onCancel: flushRemainingRibbons,
                    onArrive: sweepNextLine,
                  });
                } else {
                  sweepNextLine();
                }
              },
            });
          };
          sweepNextLine();
        },
      });
      return createdEls;
    }

    function normDocToken(val) {
      return String(val || "").trim().toLowerCase().replace(/\.pdf$/i, "");
    }

    function resolveTheatreDocRef(docRef = null, docName = null) {
      const rawId = String(docRef || "").trim();
      const rawName = String(docName || "").trim();
      const normId = normDocToken(rawId);
      const normName = normDocToken(rawName);
      const knownDocs = [
        ...(Array.isArray(state.sessionMeta?.documents) ? state.sessionMeta.documents : []),
        ...(Array.isArray(state.availableDocs) ? state.availableDocs : []),
      ].filter(Boolean);

      const findUniqueByName = (token) => {
        if (!token) return null;
        const matches = knownDocs.filter(d =>
          (d.title && normDocToken(d.title) === token) ||
          (d.name && normDocToken(d.name) === token)
        );
        if (matches.length === 0) return null;
        const uniqueIds = new Set(matches.map(d => normDocToken(d.id)).filter(Boolean));
        return uniqueIds.size === 1 ? matches[0] : null;
      };

      let matched = null;
      if (normId) {
        matched = knownDocs.find(d => normDocToken(d.id) === normId)
          || findUniqueByName(normId)
          || null;
      } else if (normName) {
        matched = knownDocs.find(d => normDocToken(d.id) === normName)
          || findUniqueByName(normName)
          || null;
      }

      const canonicalId = matched?.id ? String(matched.id).trim() : (rawId || null);
      const displayName = (matched?.title || matched?.name)
        ? String(matched.title || matched.name).trim()
        : (rawName || null);
      const queryRef = canonicalId || rawName || null;
      return {
        canonicalId,
        displayName,
        queryRef,
        hasRef: Boolean(canonicalId || displayName || queryRef),
      };
    }

    function targetDocMatchesMounted(ref, mId = state.mountedDocId, mName = state.mountedDocName, refName = null) {
      const resolved = resolveTheatreDocRef(ref, refName);
      if (!resolved.hasRef) return true;
      const mountedResolved = resolveTheatreDocRef(mId, mName);
      if (!mountedResolved.hasRef) return true;

      const targetId = normDocToken(resolved.canonicalId);
      const mountedId = normDocToken(mountedResolved.canonicalId);
      if (targetId && mountedId) {
        return targetId === mountedId;
      }

      const targetNames = Array.from(new Set([
        normDocToken(resolved.displayName),
        normDocToken(refName),
        targetId,
      ].filter(Boolean)));
      const mountedNames = Array.from(new Set([
        normDocToken(mountedResolved.displayName),
        normDocToken(mName),
        mountedId,
      ].filter(Boolean)));
      if (targetNames.length === 0 || mountedNames.length === 0) {
        return true;
      }
      return targetNames.some(c => mountedNames.includes(c));
    }

    function beginNavigationToken() {
      const switchGen = ++state.pdfSwitchGen;
      const renderGen = ++state.renderGenerationId;
      return {
        runId: state.selectedRun?.id || state.liveRunId || null,
        switchGen,
        renderGen,
        choreoGen: state.choreoGen,
      };
    }

    function isNavigationTokenValid(navToken) {
      if (!navToken) return true;
      const curRunId = state.selectedRun?.id || state.liveRunId || null;
      if (navToken.runId && curRunId && curRunId !== navToken.runId) return false;
      if (navToken.choreoGen !== state.choreoGen) return false;
      if (navToken.switchGen !== state.pdfSwitchGen) return false;
      if (navToken.renderGen !== state.renderGenerationId) return false;
      return true;
    }

    function createRenderContext(documentId = null, navToken = null, documentName = null) {
      return {
        runId: navToken?.runId || state.selectedRun?.id || state.liveRunId || null,
        documentId: documentId || (documentName ? null : (state.mountedDocId || null)),
        documentName: documentName || null,
        generationId: navToken ? navToken.renderGen : state.renderGenerationId,
        switchGen: navToken ? navToken.switchGen : state.pdfSwitchGen,
        choreoGen: navToken ? navToken.choreoGen : state.choreoGen,
      };
    }

    function isRenderContextValid(ctx) {
      if (!ctx) return false;
      const curRunId = state.selectedRun?.id || state.liveRunId || null;
      if (ctx.runId && curRunId && curRunId !== ctx.runId) return false;
      if (ctx.choreoGen !== state.choreoGen) return false;
      if (ctx.generationId !== state.renderGenerationId) return false;
      if (ctx.switchGen !== undefined && ctx.switchGen !== state.pdfSwitchGen) return false;
      if ((ctx.documentId || ctx.documentName) && (state.mountedDocId || state.mountedDocName)) {
        if (!targetDocMatchesMounted(ctx.documentId, state.mountedDocId, state.mountedDocName, ctx.documentName)) {
          return false;
        }
      }
      return true;
    }

    function isMountedPdfReady() {
      return Boolean(
        state.pdfDoc &&
        Number(state.pdfDoc.numPages || 0) > 0 &&
        state.pageSlots.size === state.pdfDoc.numPages
      );
    }

    async function ensureTheatreDocMounted(targetDocRef, { gen = state.choreoGen, navToken = null, docName = null } = {}) {
      const resolved = resolveTheatreDocRef(targetDocRef, docName);
      if (!resolved.hasRef) {
        if (state.pendingPdfMount) {
          const activeNav = navToken || beginNavigationToken();
          if (gen !== state.choreoGen || !isNavigationTokenValid(activeNav)) return false;
          state.pendingPdfMount.navToken = activeNav;
          const ok = await state.pendingPdfMount.promise;
          return Boolean(ok && gen === state.choreoGen && isNavigationTokenValid(activeNav) && isMountedPdfReady());
        }
        return true;
      }
      const activeNav = navToken || beginNavigationToken();
      if (gen !== state.choreoGen || !isNavigationTokenValid(activeNav)) {
        return false;
      }
      if (
        state.pendingPdfMount &&
        targetDocMatchesMounted(
          resolved.canonicalId,
          state.pendingPdfMount.docId,
          state.pendingPdfMount.docName,
          resolved.displayName
        )
      ) {
        state.pendingPdfMount.navToken = activeNav;
        const ok = await state.pendingPdfMount.promise;
        if (!ok || gen !== state.choreoGen || !isNavigationTokenValid(activeNav)) {
          return false;
        }
        return Boolean(
          isMountedPdfReady() &&
          targetDocMatchesMounted(resolved.canonicalId, state.mountedDocId, state.mountedDocName, resolved.displayName)
        );
      }
      if (
        isMountedPdfReady() &&
        (state.mountedDocId || state.mountedDocName) &&
        targetDocMatchesMounted(resolved.canonicalId, state.mountedDocId, state.mountedDocName, resolved.displayName)
      ) {
        return isNavigationTokenValid(activeNav);
      }
      if (typeof loadPdfForRun !== "function" || !state.selectedRun) {
        return false;
      }
      const switchCtx = createRenderContext(resolved.canonicalId, activeNav, resolved.displayName);
      try {
        const switched = await loadPdfForRun(state.selectedRun, state.sessionMeta, resolved.queryRef);
        if (gen !== state.choreoGen || !isNavigationTokenValid(activeNav)) {
          return false;
        }
        if (switched && switched.pdfDoc) {
          const switchedMatches = targetDocMatchesMounted(
            resolved.canonicalId,
            switched.docId,
            switched.docName,
            resolved.displayName
          );
          if (!switchedMatches) return false;
          if (
            state.pendingPdfMount &&
            !state.pendingPdfMount.forceRebuild &&
            state.pendingPdfMount.pdfDoc === switched.pdfDoc &&
            targetDocMatchesMounted(
              resolved.canonicalId,
              state.pendingPdfMount.docId,
              state.pendingPdfMount.docName,
              resolved.displayName
            )
          ) {
            state.pendingPdfMount.navToken = activeNav;
            const pendingOk = await state.pendingPdfMount.promise;
            if (!pendingOk || !isNavigationTokenValid(activeNav) || !isRenderContextValid(switchCtx)) return false;
            return isMountedPdfReady();
          }
          if (switched.docId !== state.mountedDocId || switched.pdfDoc !== state.pdfDoc || !isMountedPdfReady()) {
            const mountedOk = await mountTheatrePdf(
              switched.pdfDoc,
              switched.docName || resolved.displayName || resolved.queryRef,
              { docId: switched.docId || resolved.canonicalId || null, navToken: activeNav }
            );
            if (!mountedOk || !isNavigationTokenValid(activeNav) || !isRenderContextValid(switchCtx)) return false;
          }
          return isMountedPdfReady();
        }
        return false;
      } catch (_) {
        return false;
      }
    }

    // Locate the best REAL visual text line on a rendered PDF page for page-only steps (ZERO fake highlight box — D06!)
    function findBestTextAnchorOnPage(slot, { roleKey = "reader", isFigure = false, queryText = "" } = {}) {
      const vp = slot?.viewport;
      const vpW = vp?.width || 480;
      const vpH = vp?.height || 660;
      const fallback = {
        startX: Math.round(vpW * 0.18),
        startY: Math.round(vpH * 0.20),
        endX: Math.round(vpW * 0.62),
        endY: Math.round(vpH * 0.24),
        scrollY: Math.round(vpH * 0.16),
      };
      const tcItems = slot?.textContent?.items;
      if (!Array.isArray(tcItems) || tcItems.length === 0 || !vp || !Array.isArray(vp.transform)) {
        return fallback;
      }
      const [m0, m1, m2, m3, m4, m5] = vp.transform;
      const lines = [];
      for (const raw of tcItems) {
        const str = String(raw?.str || "").trim();
        if (!str || !Array.isArray(raw?.transform) || raw.transform.length < 6) continue;
        const [a, b, c, d, e, f] = raw.transform;
        const vx = m0 * e + m2 * f + m4;
        const vy = m1 * e + m3 * f + m5;
        const fh = Math.max(6, Math.hypot(m0 * c + m2 * d, m1 * c + m3 * d) || (Number(raw.height) || 10) * (vp.scale || 1));
        const w = Math.max(10, (Number(raw.width) || str.length * 4.5) * (vp.scale || 1));
        if (!Number.isFinite(vx) || !Number.isFinite(vy) || vy < 24 || vy > vpH - 22 || vx < 0 || vx > vpW - 8) continue;
        let line = lines.find(ln => Math.abs(ln.y - vy) <= Math.max(5, fh * 0.55) && Math.abs(vx - ln.right) <= vpW * 0.26);
        if (line) {
          line.left = Math.min(line.left, vx);
          line.right = Math.max(line.right, vx + w);
          line.fh = Math.max(line.fh, fh);
          line.text += " " + str;
        } else {
          lines.push({ left: vx, right: Math.min(vpW - 12, vx + w), y: vy, fh, text: str });
        }
      }
      if (lines.length === 0) return fallback;
      lines.sort((a, b) => a.y - b.y || a.left - b.left);

      let best = null;
      if (isFigure) {
        best = lines.find(ln => /\b(figure|fig\.|hình|table|bảng|algorithm)\s*\d+/i.test(ln.text)) || null;
        if (best) {
          // Point cleanly at the figure caption (and sweep gently along it)
          const yMid = Math.max(18, best.y - best.fh * 0.32);
          return {
            startX: Math.round(best.left),
            startY: Math.round(yMid),
            endX: Math.round(Math.min(best.right, best.left + vpW * 0.55)),
            endY: Math.round(yMid),
            scrollY: Math.max(12, Math.round(yMid - vpH * 0.22)),
          };
        }
      }

      if (roleKey === "scout") {
        // Point along the real document title or Abstract heading in the top half of Page 1
        const upper = lines.filter(ln => ln.y <= vpH * 0.48 && ln.text.length >= 6);
        best = upper.find(ln => /^abstract\b|^tóm tắt\b/i.test(ln.text))
          || upper.sort((a, b) => (b.fh - a.fh) || (a.y - b.y))[0]
          || lines[0];
      } else {
        // Match real lines containing significant keywords from the user's question / step detail
        const stop = new Set(["the", "and", "for", "with", "that", "this", "from", "are", "was", "của", "các", "cho", "với", "như", "nào", "trong", "trên", "khi", "cần", "bước", "những"]);
        const tokens = String(queryText || "")
          .toLowerCase()
          .split(/[^a-z0-9à-ỹ]+/i)
          .filter(t => t.length >= 3 && !stop.has(t));
        if (tokens.length > 0) {
          let topScore = 0;
          for (const ln of lines) {
            if (ln.text.length < 10) continue;
            const low = ln.text.toLowerCase();
            let sc = 0;
            for (const tok of tokens) {
              if (low.includes(tok)) sc += tok.length >= 5 ? 2 : 1;
            }
            if (sc > topScore) {
              topScore = sc;
              best = ln;
            }
          }
        }
        if (!best) {
          best = lines.find(ln => ln.text.length >= 24 && ln.y >= vpH * 0.10 && ln.y <= vpH * 0.72) || lines[0];
        }
      }

      const yMid = Math.max(16, best.y - best.fh * 0.32);
      const startX = Math.max(14, Math.round(best.left));
      const endX = Math.min(vpW - 18, Math.max(startX + 44, Math.round(best.right)));
      return {
        startX,
        startY: Math.round(yMid),
        endX,
        endY: Math.round(yMid),
        scrollY: Math.max(12, Math.round(yMid)),
      };
    }

    async function openLocationWithoutHighlight({
      docId = null,
      docName = null,
      page = null,
      roleKey = "reader",
      actionText = "",
      isFigure = false,
      queryText = "",
      autoScroll = true,
      navToken = null,
    } = {}) {
      const parsedPage = Number(page);
      if (!Number.isSafeInteger(parsedPage) || parsedPage < 1) return false;
      const activeNav = navToken || beginNavigationToken();
      const gen = activeNav.choreoGen;
      const resolved = resolveTheatreDocRef(docId, docName);
      if (resolved.hasRef) {
        const switched = await ensureTheatreDocMounted(resolved.canonicalId, {
          gen,
          navToken: activeNav,
          docName: resolved.displayName,
        });
        if (!switched || !isNavigationTokenValid(activeNav)) return false;
      } else if (state.pendingPdfMount) {
        state.pendingPdfMount.navToken = activeNav;
        const ok = await state.pendingPdfMount.promise;
        if (!ok || !isNavigationTokenValid(activeNav)) return false;
      }
      if (!isMountedPdfReady() || !isNavigationTokenValid(activeNav)) return false;
      const renderCtx = createRenderContext(resolved.canonicalId || state.mountedDocId, activeNav, resolved.displayName);
      if (parsedPage > state.pdfDoc.numPages) return false;
      const p = parsedPage;
      const slot = await ensureTheatrePageRendered(p, state.pdfJobId);
      if (!slot || !isRenderContextValid(renderCtx)) return false;
      updatePageIndicator(p);
      markActivePdfPage(p);
      const anchor = findBestTextAnchorOnPage(slot, { roleKey, isFigure, queryText });
      if (autoScroll && shouldCameraFollow(roleKey, true)) {
        scrollPdfToTarget(p, anchor.scrollY, 520);
      }
      // Show live specialist scanning cursor gliding along a REAL text/caption line WITHOUT drawing any fake box (D06)!
      if (THEATRE_CURSORS[roleKey]) {
        demoteActiveCursorsToCopilot(roleKey);
        const label = actionText || `${THEATRE_CURSORS[roleKey].short} · Trang ${p}`;
        moveTheatreCursor(roleKey, p, anchor.startX, anchor.startY, {
          actionText: label,
          durationMs: 320,
          arcSide: 1,
          roleMode: "active",
          onArrive: () => {
            if (gen !== state.choreoGen || staticProjection()) return;
            moveTheatreCursor(roleKey, p, anchor.endX, anchor.endY, {
              actionText: label,
              durationMs: 420,
              straight: true,
              roleMode: "sweeping",
            });
          },
        });
      }
      refreshSpatialAwareness();
      return true;
    }

    async function extractAndSweepTarget({
      agentKey = "retrieval",
      coAgentKey = null, // Optional concurrent 2nd agent sweeping lower half of same matched table/passage!
      coTone = "amber",
      coActionText = "",
      coTagText = "",
      target = null,
      tone = "teal",
      actionText = "",
      tagText = "",
      keepPrevious = true,
      autoScroll = true,
      waitForScroll = false,
      arcSide = 1,
      clusterKey = null,
      instant = false,
      showPointer = true,
      navToken = null,
      allowDocSwitch = true,
    } = {}) {
      if ((!state.pdfDoc && !state.pendingPdfMount) || !target) return null;
      const activeNav = navToken || beginNavigationToken();
      const gen = activeNav.choreoGen;
      const targetDocRef = String(target.docId || target.catalog_id || target.document_id || "").trim();
      const targetDocName = String(target.docName || target.doc_name || target.document_name || "").trim();
      const resolved = resolveTheatreDocRef(targetDocRef, targetDocName);
      if (resolved.hasRef) {
        if (!allowDocSwitch) {
          if (
            state.pendingPdfMount &&
            targetDocMatchesMounted(
              resolved.canonicalId,
              state.pendingPdfMount.docId,
              state.pendingPdfMount.docName,
              resolved.displayName
            )
          ) {
            state.pendingPdfMount.navToken = activeNav;
            const ok = await state.pendingPdfMount.promise;
            if (!ok || !isNavigationTokenValid(activeNav)) return null;
          }
          if (
            !isMountedPdfReady() ||
            !targetDocMatchesMounted(resolved.canonicalId, state.mountedDocId, state.mountedDocName, resolved.displayName)
          ) {
            return null;
          }
        } else {
          // Multi-document Theatre accuracy guard (Điểm 3): ALWAYS bind a fresh navToken
          // (`runId + switchGen + renderGen + choreoGen`) so a late PDF load can NEVER
          // overwrite or paint onto a newer target (even when the newer target is already mounted)!
          const switched = await ensureTheatreDocMounted(resolved.canonicalId, {
            gen,
            navToken: activeNav,
            docName: resolved.displayName,
          });
          if (!switched || !isNavigationTokenValid(activeNav)) return null;
        }
      } else if (state.pendingPdfMount) {
        state.pendingPdfMount.navToken = activeNav;
        const ok = await state.pendingPdfMount.promise;
        if (!ok || !isNavigationTokenValid(activeNav)) return null;
      }
      if (!isMountedPdfReady() || !isNavigationTokenValid(activeNav)) return null;
      const renderCtx = createRenderContext(resolved.canonicalId || state.mountedDocId, activeNav, resolved.displayName);
      const p = Number(target.page);
      if (!Number.isSafeInteger(p) || p < 1 || p > state.pdfDoc.numPages) {
        callbacks.onEvidenceUnlocated?.(target, p);
        return null;
      }
      const slot = await ensureTheatrePageRendered(p, state.pdfJobId);
      if (!slot || !isRenderContextValid(renderCtx)) return null;
      if (autoScroll) updatePageIndicator(p);

      // Exact Wave 21 line-level & bbox matcher from app.js!
      const match = computeExactHighlightRects({
        slot,
        pageNo: p,
        quote: target.quote || null,
        regions: target.regions || [],
        figureBox: target.figureBox || null,
        scale: state.pdfScale,
      });

      const vpW = slot.viewport?.width || 480;
      const vpH = slot.viewport?.height || 660;
      // Guard: ONLY highlight & sweep genuine per-line text ribbons (NEVER oversized full-page chunk boxes!)
      const rawRibbons = Array.isArray(match.ribbons) ? match.ribbons : [];
      const ribbons = rawRibbons.filter(r => r && r.height > 2 && r.height <= Math.max(48, vpH * 0.24));
      const figureRect = match.figureRect || null;
      const clusterBounds = (ribbons.length > 0 || figureRect) ? match.clusterBounds : null;

      if (!keepPrevious && slot.extractLayer) {
        slot.extractLayer.innerHTML = "";
        state.renderedClusters.forEach((rec, key) => {
          if (rec && rec.pageNo === p) {
            state.renderedClusters.delete(key);
            state.activeExtractions.delete(key);
          }
        });
      } else if (clusterBounds && slot.extractLayer) {
        // Deduplicate overlapping clusters on the SAME sentence so A1/A2/A3/A5 ribbons & pill tags NEVER stack muddily!
        const bNew = clusterBounds;
        const newArea = Math.max(1, bNew.width * bNew.height);
        for (const [oldKey, oldRec] of Array.from(state.renderedClusters.entries())) {
          if (!oldRec || oldRec.pageNo !== p || !oldRec.clusterBounds) continue;
          const bOld = oldRec.clusterBounds;
          const ix = Math.max(0, Math.min(bNew.left + bNew.width, bOld.left + bOld.width) - Math.max(bNew.left, bOld.left));
          const iy = Math.max(0, Math.min(bNew.top + bNew.height, bOld.top + bOld.height) - Math.max(bNew.top, bOld.top));
          const inter = ix * iy;
          const oldArea = Math.max(1, bOld.width * bOld.height);
          const overlapRatio = inter / Math.min(newArea, oldArea);
          const sameOrigin = Math.abs(bNew.top - bOld.top) <= 16 && Math.abs(bNew.left - bOld.left) <= 32;
          if (overlapRatio >= 0.55 || sameOrigin) {
            (oldRec.els || []).forEach(el => { if (el && el.parentNode) el.remove(); });
            state.renderedClusters.delete(oldKey);
            state.activeExtractions.delete(oldKey);
          }
        }
      }

      // CRITICAL ACCURACY GUARD: Never draw a fake extraction box or yank scroll when Wave 21 has zero match!
      if (!clusterBounds) {
        if (typeof callbacks.onEvidenceUnlocated === "function") {
          try { callbacks.onEvidenceUnlocated(target, p); } catch (_) {}
        }
        if (showPointer) {
          state.cursorNodes.get(agentKey)?.classList.add("is-hidden");
          state.cursorAnchors.delete(agentKey);
        }
        return null;
      }

      const scrollAnchorY = figureRect
        ? Math.max(8, figureRect.top - 18)
        : clusterBounds.top;
      if (autoScroll) {
        const scrollPromise = scrollPdfToTarget(p, scrollAnchorY, 560);
        if (waitForScroll) {
          await scrollPromise;
          if (!isRenderContextValid(renderCtx)) return null;
        }
      }

      const createdEls = [];
      const color = (THEATRE_CURSORS[agentKey] || THEATRE_CURSORS.retrieval).color;
      let cursorPlacedByFigure = false;

      if (figureRect && slot.extractLayer) {
        const frame = document.createElement("div");
        frame.className = `theatre-figure-frame tone-${tone}`;
        frame.style.left = `${Math.max(2, Math.round(figureRect.left - 3))}px`;
        frame.style.top = `${Math.max(2, Math.round(figureRect.top - 3))}px`;
        frame.style.width = `${Math.round(figureRect.width + 6)}px`;
        frame.style.height = `${Math.round(figureRect.height + 6)}px`;
        if (tagText) {
          const tag = document.createElement("span");
          tag.className = "theatre-extract-tag";
          tag.style.background = color;
          tag.textContent = tagText;
          frame.appendChild(tag);
        }
        slot.extractLayer.appendChild(frame);
        createdEls.push(frame);

        if (showPointer) {
          cursorPlacedByFigure = true;
          const figStartX = figureRect.left + 4;
          const figStartY = figureRect.top + 6;
          if (instant) {
            moveTheatreCursor(agentKey, p, figStartX, figStartY, {
              actionText,
              durationMs: 260,
              arcSide,
              roleMode: "active",
            });
          } else {
            moveTheatreCursor(agentKey, p, figStartX, figStartY, {
              actionText,
              durationMs: 320,
              arcSide,
              onArrive: () => {
                if (gen !== state.choreoGen) return;
                moveTheatreCursor(agentKey, p, figureRect.left + Math.min(figureRect.width - 10, 190), figureRect.top + Math.min(figureRect.height * 0.55, 86), {
                  actionText,
                  durationMs: 480,
                  straight: true,
                  roleMode: "sweeping",
                });
              },
            });
          }
        }
      }

      const vState = String(
        target.verificationState || target.verification_state || (agentKey === "writer" ? "cited" : "retrieved")
      ).toLowerCase();
      const record = {
        pageNo: p,
        agentKey,
        tagText: tagText || "",
        docId: target.docId || target.catalog_id || state.mountedDocId || null,
        evidenceId: target.evidenceId || target.evidence_id || null,
        sourceUnitId: target.sourceUnitId || target.source_unit_id || null,
        verificationState: vState,
        clusterBounds,
        ribbons,
        figureRect,
        els: createdEls,
        noteEl: null,
      };
      const getRecordVState = () => record.verificationState;

      // Pick a distinct real ribbon line per specialist role when landing on the same multi-line passage,
      // so Retrieval / Reader / Summarizer / Fact-Checker / Writer never stack on the exact same pixel!
      const pickInstantRibbonAnchor = (rList, role) => {
        if (!Array.isArray(rList) || rList.length === 0) return null;
        const n = rList.length;
        const idxByRole = {
          retrieval: 0,
          reader: Math.min(1, n - 1),
          summarizer: Math.min(Math.floor(n * 0.45), n - 1),
          fact_checker: Math.min(Math.max(1, Math.floor(n * 0.72)), n - 1),
          writer: n - 1,
        };
        const idx = idxByRole[role] ?? 0;
        const ln = rList[idx] || rList[0];
        const useLeftEdge = role === "retrieval" && n > 1;
        return {
          x: useLeftEdge ? ln.left : (ln.left + ln.width),
          y: ln.top + ln.height * 0.52,
        };
      };

      if (ribbons.length > 0 && slot.extractLayer) {
        if (instant || cursorPlacedByFigure || !showPointer) {
          if (tagText && !figureRect) {
            const firstR = ribbons[0];
            const tag = document.createElement("span");
            tag.className = "theatre-line-pill";
            tag.style.left = `${Math.max(4, Math.round(firstR.left))}px`;
            tag.style.top = `${Math.max(2, Math.round(firstR.top - 18))}px`;
            tag.style.background = color;
            tag.textContent = tagText;
            slot.extractLayer.appendChild(tag);
            createdEls.push(tag);
          }
          ribbons.forEach((r) => {
            const el = document.createElement("div");
            el.className = `theatre-hl-ribbon tone-${tone}`;
            el.style.left = `${Math.round(r.left)}px`;
            el.style.top = `${Math.round(r.top)}px`;
            el.style.width = `${Math.round(r.width)}px`;
            el.style.height = `${Math.round(r.height)}px`;
            slot.extractLayer.appendChild(el);
            createdEls.push(el);
          });
          if (showPointer && !cursorPlacedByFigure) {
            const anchorPt = pickInstantRibbonAnchor(ribbons, agentKey);
            if (anchorPt) {
              moveTheatreCursor(agentKey, p, anchorPt.x, anchorPt.y, {
                actionText,
                durationMs: 260,
                arcSide,
                roleMode: "active",
              });
            }
          }
        } else if (coAgentKey && ribbons.length >= 2) {
          const splitAt = Math.max(1, Math.min(2, Math.ceil(Math.min(ribbons.length, 4) / 2)));
          const topSlice = ribbons.slice(0, splitAt);
          const bottomSlice = ribbons.slice(splitAt, Math.min(ribbons.length, splitAt + 2));
          const remainder = ribbons.slice(splitAt + bottomSlice.length);

          paintAndSweepRibbonSlice({
            slot, pageNo: p, ribbonsSlice: topSlice, extraRibbons: [],
            agentKey, tone, actionText, tagText: figureRect ? "" : tagText, arcSide, gen,
            targetEls: createdEls, getVerificationState: getRecordVState,
          });
          const coDelay = Math.round(200 / Math.max(0.6, state.speed));
          const tid = setTimeout(() => {
            if (gen !== state.choreoGen || !state.isVisible) return;
            paintAndSweepRibbonSlice({
              slot, pageNo: p, ribbonsSlice: bottomSlice, extraRibbons: remainder,
              agentKey: coAgentKey, tone: coTone, actionText: coActionText, tagText: coTagText, arcSide: -arcSide, gen,
              targetEls: createdEls, getVerificationState: getRecordVState,
            });
          }, coDelay);
          state.timers.push(tid);
        } else {
          const sweepLines = ribbons.slice(0, 3);
          const remainder = ribbons.slice(3);
          paintAndSweepRibbonSlice({
            slot, pageNo: p, ribbonsSlice: sweepLines, extraRibbons: remainder,
            agentKey, tone, actionText, tagText: figureRect ? "" : tagText, arcSide, gen,
            targetEls: createdEls, getVerificationState: getRecordVState,
          });
        }
      }

      createdEls.forEach((el) => {
        if (el.classList.contains("theatre-hl-ribbon") || el.classList.contains("theatre-figure-frame")) {
          el.classList.add(`state-${vState}`);
          if (vState === "verified") el.classList.add("is-verified");
          if (vState === "rejected") el.classList.add("is-rejected");
        }
      });
      if (clusterKey) {
        state.renderedClusters.set(clusterKey, record);
        state.activeExtractions.set(clusterKey, {
          agentKey,
          target,
          tone,
          tagText,
          verified: vState === "verified",
          verificationState: vState,
          statusNote: "",
        });
      }
      state.highlightedPages.add(p);
      refreshSpatialAwareness();

      // PR 3: Trigger flying evidence transfer card ONLY after verified match while context is still valid!
      if (
        !instant &&
        isRenderContextValid(renderCtx) &&
        globalScope &&
        globalScope.ResearchDeskMotionWorkspace &&
        typeof globalScope.ResearchDeskMotionWorkspace.animateEvidenceTransfer === "function" &&
        createdEls[0] &&
        typeof createdEls[0].getBoundingClientRect === "function"
      ) {
        const destHost = document.getElementById("rdMotionInspectorBody");
        if (destHost && typeof destHost.getBoundingClientRect === "function") {
          const evId = target.evidenceId || target.sourceUnitId || clusterKey || `p${p}`;
          const destCard = destHost.querySelector(`[data-ev-key*="${String(evId).replace(/"/g, "")}"]`) || destHost;
          globalScope.ResearchDeskMotionWorkspace.animateEvidenceTransfer({
            sourceRect: createdEls[0].getBoundingClientRect(),
            targetRect: destCard.getBoundingClientRect(),
            label: target.quote || tagText || `Trang ${p}`,
            color,
            effectKey: `${state.selectedRun?.id || state.liveRunId || "run"}:${clusterKey || evId}`,
            session: callbacks.session || null,
            isScrubbing: false,
            durationMs: 240,
          });
        }
      }
      return record;
    }

    function attachMarginNoteToCluster(rec, verificationState, statusNote) {
      if (!rec || !rec.clusterBounds || !statusNote) return;
      const slot = state.pageSlots.get(rec.pageNo);
      if (!slot || !slot.extractLayer) return;
      if (rec.noteEl && rec.noteEl.parentNode) {
        rec.noteEl.remove();
        rec.noteEl = null;
      }
      if (verificationState !== "verified" && verificationState !== "rejected") return;
      const vpW = slot.viewport?.width || 480;
      const vpH = slot.viewport?.height || 660;
      const noteText = truncate(statusNote, 48);
      const estW = 158;
      const estH = 42;
      const cb = rec.clusterBounds;

      // Never cover the highlighted text/equation itself (e.g. right-column Focal Loss formula)!
      // Prefer: 1) cleanly above clusterBounds, 2) below clusterBounds, 3) opposite column margin if clear.
      const cbRight = cb.left + cb.width;
      const rightEdgeNoteLeft = vpW - (vpW > 320 ? 8 : 4) - estW;
      const overlapsRight = !(rightEdgeNoteLeft > cbRight + 6);
      let topPx = Math.max(8, Math.round(cb.top));
      let rightPx = vpW > 320 ? 8 : 4;
      let leftPx = null;

      if (overlapsRight) {
        if (cb.top >= estH + 14) {
          topPx = Math.round(cb.top - estH - 6);
          rightPx = Math.max(6, Math.round(vpW - Math.min(vpW - 6, cbRight)));
        } else if (cb.top + cb.height + estH + 12 <= vpH) {
          topPx = Math.round(cb.top + cb.height + 6);
          rightPx = Math.max(6, Math.round(vpW - Math.min(vpW - 6, cbRight)));
        } else if (cb.left >= estW + 14) {
          leftPx = 8;
          rightPx = null;
        }
      }

      // Deduplicate identical NLI notes on the same page and stack non-overlapping notes vertically!
      const existingNotes = Array.from(slot.extractLayer.querySelectorAll(".theatre-margin-note"));
      for (const ex of existingNotes) {
        const exTop = parseFloat(ex.style.top || "0") || 0;
        const exH = ex.offsetHeight || estH;
        const sameText = ex.dataset?.noteKey === `${verificationState}:${noteText}`;
        if (sameText && Math.abs(topPx - exTop) < 160) {
          return;
        }
        if (topPx < exTop + exH + 6 && topPx + estH > exTop) {
          topPx = Math.round(exTop + exH + 6);
        }
      }
      topPx = Math.min(Math.max(6, vpH - estH - 6), Math.max(6, topPx));
      const note = document.createElement("div");
      note.className = `theatre-margin-note state-${verificationState}`;
      note.dataset.noteKey = `${verificationState}:${noteText}`;
      note.style.top = `${topPx}px`;
      if (leftPx !== null) {
        note.style.left = `${leftPx}px`;
        note.style.right = "auto";
      } else {
        note.style.right = `${rightPx}px`;
      }
      const badge = verificationState === "verified" ? "✓ NLI Xác minh" : "✕ NLI Bác bỏ";
      note.innerHTML = `<span class="tmn-badge">${badge}</span><span class="tmn-text">${escapeHtml(noteText)}</span>`;
      slot.extractLayer.appendChild(note);
      rec.noteEl = note;
      rec.els.push(note);
    }

    function markClusterState(clusterKey, verificationState = "verified", agentKey = "fact_checker", statusNote = "", { docId = null } = {}) {
      const rec = state.renderedClusters.get(clusterKey);
      if (!rec || !rec.clusterBounds) return;
      if (docId && rec.docId && String(docId).toLowerCase() !== String(rec.docId).toLowerCase()) {
        return;
      }
      const vState = ["retrieved", "cited", "verified", "rejected"].includes(verificationState)
        ? verificationState
        : "cited";
      rec.verificationState = vState;
      const ext = state.activeExtractions.get(clusterKey);
      if (ext) {
        ext.verified = vState === "verified";
        ext.verificationState = vState;
        ext.statusNote = statusNote || ext.statusNote || "";
      }
      rec.els.forEach(el => {
        if (el.classList.contains("theatre-hl-ribbon") || el.classList.contains("theatre-figure-frame")) {
          el.classList.remove("state-retrieved", "state-cited", "state-verified", "state-rejected", "is-verified", "is-rejected");
          el.classList.add(`state-${vState}`);
          if (vState === "verified") el.classList.add("is-verified");
          if (vState === "rejected") el.classList.add("is-rejected");
        }
      });
      attachMarginNoteToCluster(rec, vState, statusNote);
      const b = rec.clusterBounds;
      if (vState === "verified" || vState === "rejected") {
        moveTheatreCursor(agentKey, rec.pageNo, b.left + Math.min(b.width * 0.65, 165), b.top + b.height * 0.45, {
          actionText: statusNote || (vState === "verified" ? "✓ NLI Verified" : "✕ NLI Rejected"),
          durationMs: 580,
          arcSide: -1,
          roleMode: "active",
        });
        if (shouldCameraFollow(agentKey, false)) {
          scrollPdfToTarget(rec.pageNo, b.top, 580);
        }
      }
    }

    function markClusterVerified(clusterKey, agentKey = "fact_checker", statusNote = "✓ NLI Verified") {
      return markClusterState(clusterKey, "verified", agentKey, statusNote);
    }

    async function repaintActiveExtractionsAtCurrentScale() {
      if (!state.pdfDoc || state.activeExtractions.size === 0) return;
      const entries = Array.from(state.activeExtractions.entries());
      for (const [key, item] of entries) {
        const p = Math.min(state.pdfDoc.numPages, Math.max(1, parseInt(item.target.page, 10) || 1));
        const slot = await ensureTheatrePageRendered(p, state.pdfJobId);
        if (!slot || !slot.extractLayer) continue;
        const match = computeExactHighlightRects({
          slot,
          pageNo: p,
          quote: item.target.quote || null,
          regions: item.target.regions || [],
          figureBox: item.target.figureBox || null,
          scale: state.pdfScale,
        });
        const createdEls = [];
        const color = (THEATRE_CURSORS[item.agentKey] || THEATRE_CURSORS.retrieval).color;
        const itemState = item.verificationState || (item.verified ? "verified" : "retrieved");
        const stateCls = ` state-${itemState}${itemState === "verified" ? " is-verified" : ""}${itemState === "rejected" ? " is-rejected" : ""}`;
        if (match.figureRect) {
          const frame = document.createElement("div");
          frame.className = `theatre-figure-frame tone-${item.tone}${stateCls}`;
          frame.style.left = `${Math.max(2, Math.round(match.figureRect.left - 3))}px`;
          frame.style.top = `${Math.max(2, Math.round(match.figureRect.top - 3))}px`;
          frame.style.width = `${Math.round(match.figureRect.width + 6)}px`;
          frame.style.height = `${Math.round(match.figureRect.height + 6)}px`;
          slot.extractLayer.appendChild(frame);
          createdEls.push(frame);
        }
        const vpH = slot.viewport?.height || 660;
        const safeRibbons = Array.isArray(match.ribbons)
          ? match.ribbons.filter(r => r && r.height > 2 && r.height <= Math.max(48, vpH * 0.24))
          : [];
        if (safeRibbons.length > 0) {
          if (item.tagText && !match.figureRect) {
            const r0 = safeRibbons[0];
            const tag = document.createElement("span");
            tag.className = "theatre-line-pill";
            tag.style.left = `${Math.max(4, Math.round(r0.left))}px`;
            tag.style.top = `${Math.max(2, Math.round(r0.top - 18))}px`;
            tag.style.background = color;
            tag.textContent = item.tagText;
            slot.extractLayer.appendChild(tag);
            createdEls.push(tag);
          }
          safeRibbons.forEach((r) => {
            const el = document.createElement("div");
            el.className = `theatre-hl-ribbon tone-${item.tone}${stateCls}`;
            el.style.left = `${Math.round(r.left)}px`;
            el.style.top = `${Math.round(r.top)}px`;
            el.style.width = `${Math.round(r.width)}px`;
            el.style.height = `${Math.round(r.height)}px`;
            slot.extractLayer.appendChild(el);
            createdEls.push(el);
          });
        }
        if ((safeRibbons.length > 0 || match.figureRect) && match.clusterBounds) {
          const recObj = {
            pageNo: p,
            docId: item.target?.docId || state.mountedDocId || null,
            evidenceId: item.target?.evidenceId || item.target?.evidence_id || null,
            sourceUnitId: item.target?.sourceUnitId || item.target?.source_unit_id || null,
            verificationState: itemState,
            clusterBounds: match.clusterBounds,
            ribbons: safeRibbons,
            figureRect: match.figureRect,
            els: createdEls,
            noteEl: null,
          };
          state.renderedClusters.set(key, recObj);
          if (item.statusNote) {
            attachMarginNoteToCluster(recObj, itemState, item.statusNote);
          }
          // Re-anchor agent cursor cleanly inside the scaled cluster!
          const curAnchor = state.cursorAnchors.get(item.agentKey);
          if (curAnchor && curAnchor.pageNo === p) {
            curAnchor.localX = match.clusterBounds.left + Math.min(match.clusterBounds.width * 0.4, 90);
            curAnchor.localY = match.clusterBounds.top + Math.min(match.clusterBounds.height * 0.5, 40);
          }
        }
      }
      resyncAllTheatreCursors();
      refreshSpatialAwareness();
    }

    function rescaleCursorAnchors(ratio) {
      if (!Number.isFinite(ratio) || ratio <= 0 || Math.abs(ratio - 1) < 0.001) return;
      state.cursorAnchors.forEach((anchor) => {
        anchor.localX *= ratio;
        anchor.localY *= ratio;
      });
    }

    async function setPdfLayout(layoutMode = "detail", focusPageNo = null) {
      const next = layoutMode === "overview" ? "overview" : "detail";
      state.pdfLayout = next;
      if (els.layoutDetailBtn) els.layoutDetailBtn.classList.toggle("active", next === "detail");
      if (els.layoutOverviewBtn) els.layoutOverviewBtn.classList.toggle("active", next === "overview");
      if (els.pdfStack) els.pdfStack.classList.toggle("is-overview-grid", next === "overview");

      if (!state.pdfDoc) return;
      const prevScale = state.pdfScale || 1;
      const preservePage = focusPageNo || state.currentPage || 1;
      cancelAllCursorAnims();
      await mountTheatrePdf(state.pdfDoc, els.pdfDocName?.textContent, { forceRebuild: true, recalcAutoScale: true });
      rescaleCursorAnchors((state.pdfScale || 1) / prevScale);
      await repaintActiveExtractionsAtCurrentScale();

      // In Overview mode, pre-render pages where active agents are working so ALL agents are immediately crystal clear!
      if (next === "overview") {
        const pagesToWarm = new Set([1, 2, preservePage, Math.max(1, preservePage - 1), Math.min(state.pdfDoc.numPages, preservePage + 1)]);
        state.agentPresence.forEach(p => { if (p?.pageNo) pagesToWarm.add(p.pageNo); });
        state.highlightedPages.forEach(p => pagesToWarm.add(p));
        await Promise.all(Array.from(pagesToWarm).map(p => ensureTheatrePageRendered(p, state.pdfJobId)));
      }
      if (callbacks.isV2?.() && callbacks.session?.getFrame?.()) {
        await applyProjectedFrame(callbacks.session.getFrame(), { forceRepaint: true });
      }
      resyncAllTheatreCursors();
      state.userScrolledPdf = false;
      scrollPdfToTarget(preservePage, 20, 420);
      refreshSpatialAwareness();
    }

    function populatePdfDocSelect(run, sessionMeta, targets = []) {
      if (!els.pdfDocSelect) return;
      const docMap = new Map();
      const addDoc = (id, label) => {
        const cleanId = String(id || "").trim();
        if (!cleanId) return;
        const key = cleanId.toLowerCase();
        if (!docMap.has(key)) {
          docMap.set(key, { id: cleanId, name: String(label || cleanId).trim() });
        }
      };
      if (Array.isArray(sessionMeta?.documents)) {
        sessionMeta.documents.forEach(d => {
          if (d && (d.id || d.name || d.title)) addDoc(d.id || d.name || d.title, d.title || d.name || d.id);
        });
      }
      if (Array.isArray(run?.document_ids)) {
        run.document_ids.forEach(id => addDoc(id, id));
      }
      (Array.isArray(targets) ? targets : []).forEach(t => {
        if (t && (t.docId || t.catalog_id)) addDoc(t.docId || t.catalog_id, t.docName || t.docId || t.catalog_id);
      });
      state.availableDocs = Array.from(docMap.values());
      if (state.availableDocs.length <= 1) {
        els.pdfDocSelect.style.display = "none";
        els.pdfDocSelect.innerHTML = "";
        if (els.pdfDocName) els.pdfDocName.style.display = "";
        return;
      }
      els.pdfDocSelect.style.display = "inline-block";
      if (els.pdfDocName) els.pdfDocName.style.display = "none";
      els.pdfDocSelect.innerHTML = state.availableDocs.map((d) => {
        const selected = state.mountedDocId && String(d.id).toLowerCase() === String(state.mountedDocId).toLowerCase() ? " selected" : "";
        return `<option value="${escapeHtml(d.id)}"${selected}>${escapeHtml(truncate(d.name, 34))}</option>`;
      }).join("");
    }

    function applyCitationFilter(filterKey = "all") {
      state.citeFilter = ["all", "verified", "cited", "rejected"].includes(filterKey) ? filterKey : "all";
      if (els.citeFilterBar) {
        els.citeFilterBar.querySelectorAll("[data-cite-filter]").forEach((btn) => {
          btn.classList.toggle("active", btn.dataset.citeFilter === state.citeFilter);
        });
      }
      if (!els.typewriterBody) return;
      els.typewriterBody.querySelectorAll(".inline-citation-badge, .citation-chip, .pdf-cite-chip").forEach((chip) => {
        const chipState = String(chip.dataset.verificationState || "cited").toLowerCase();
        const match = state.citeFilter === "all" || chipState === state.citeFilter;
        chip.classList.toggle("is-filter-dimmed", !match);
        chip.classList.toggle("is-filter-focus", state.citeFilter !== "all" && match);
      });
    }

    function annotateCitationChipsState(targets = [], _sb = null) {
      if (!els.typewriterBody) return;
      const counts = { all: 0, verified: 0, cited: 0, rejected: 0 };
      els.typewriterBody.querySelectorAll(".inline-citation-badge, .citation-chip, .pdf-cite-chip").forEach((chip) => {
        const p = parseInt(chip.dataset.page || chip.getAttribute("data-page") || "", 10)
          || parseInt(((chip.textContent || "").match(/\d+/) || ["0"])[0], 10);
        const chipDocId = chip.dataset.docId || chip.getAttribute("data-doc-id") || null;
        const chipQuote = chip.dataset.quote || null;
        const matched = (Array.isArray(targets) ? targets : []).find(t =>
          t && t.page === p &&
          (!chipDocId || !t.docId || String(t.docId).toLowerCase() === String(chipDocId).toLowerCase()) &&
          (!chipQuote || t.quote === chipQuote)
        ) || (Array.isArray(targets) ? targets : []).find(t =>
          t && t.page === p && (!chipDocId || !t.docId || String(t.docId).toLowerCase() === String(chipDocId).toLowerCase())
        );
        // Only mark a citation chip "verified" or "rejected" when its matched passage actually carries that verdict!
        let st = String(matched?.verificationState || "").toLowerCase();
        if (!["verified", "rejected", "cited"].includes(st)) {
          st = "cited";
        }
        chip.dataset.verificationState = st;
        chip.classList.remove("cite-state-verified", "cite-state-cited", "cite-state-rejected");
        chip.classList.add(`cite-state-${st}`);
        counts.all += 1;
        if (counts[st] !== undefined) counts[st] += 1;
      });
      if (els.citeFilterBar) {
        els.citeFilterBar.style.display = counts.all > 0 ? "flex" : "none";
        els.citeFilterBar.querySelectorAll("[data-cite-filter]").forEach((btn) => {
          const fk = btn.dataset.citeFilter;
          const cntEl = btn.querySelector(".tcf-count");
          if (cntEl && counts[fk] !== undefined) cntEl.textContent = String(counts[fk]);
        });
      }
      applyCitationFilter(state.citeFilter);
    }

    async function mountTheatrePdf(pdfDoc, docName, { forceRebuild = false, recalcAutoScale = false, docId = null, navToken = null } = {}) {
      if (!els.pdfStack || !pdfDoc) return false;
      const targetDocId = docId !== null && docId !== undefined
        ? (String(docId).trim() || null)
        : (state.pdfDoc === pdfDoc ? state.mountedDocId : null);
      const targetDocName = String(
        docName || (state.pdfDoc === pdfDoc ? state.mountedDocName : "") || "Tài liệu PDF gốc"
      ).trim();

      if (!forceRebuild && state.pdfDoc === pdfDoc && state.pageSlots.size === pdfDoc.numPages) {
        if (navToken && !isNavigationTokenValid(navToken)) return false;
        if (els.pdfDocName) els.pdfDocName.textContent = targetDocName;
        if (targetDocId) state.mountedDocId = targetDocId;
        state.mountedDocName = targetDocName;
        if (els.pdfDocSelect && state.mountedDocId) {
          const matchOpt = Array.from(els.pdfDocSelect.options || []).find(
            o => String(o.value).toLowerCase() === String(state.mountedDocId).toLowerCase()
          );
          if (matchOpt) els.pdfDocSelect.value = matchOpt.value;
        }
        ensureTheatreCursorsLayer();
        return true;
      }

      const mountSeq = ++state.pdfMountSeq;
      const mountRecord = {
        mountSeq,
        pdfDoc,
        docId: targetDocId,
        docName: targetDocName,
        navToken: navToken || null,
        forceRebuild: Boolean(forceRebuild),
        promise: null,
      };
      const isMountStillCurrent = () => {
        if (mountSeq !== state.pdfMountSeq) return false;
        if (mountRecord.navToken && !isNavigationTokenValid(mountRecord.navToken)) return false;
        return true;
      };

      const mountPromise = (async () => {
        try {
          const page1 = await pdfDoc.getPage(1);
          if (!isMountStillCurrent()) return false;

          const baseVp = page1.getViewport({ scale: 1.0 });
          const available = (els.pdfScroll?.clientWidth || 480) - 26;
          const paneW = callbacks.isV2?.() ? Math.min(available, Math.max(510, available * 0.88)) : Math.max(260, available);
          if (!forceRebuild || recalcAutoScale) {
            if (state.pdfLayout === "overview") {
              const colW = Math.max(120, Math.floor((available - 30) / 2));
              state.pdfScale = Math.min(0.76, Math.max(0.28, Math.round((colW / Math.max(1, baseVp.width)) * 100) / 100));
            } else {
              state.pdfScale = Math.min(1.55, Math.max(callbacks.isV2?.() ? 0.35 : 0.62, Math.round((paneW / Math.max(1, baseVp.width)) * 100) / 100));
            }
          }
          const zoom = document.getElementById("rdmZoom");
          if (zoom) zoom.textContent = Math.round(state.pdfScale * 100) + "%";
          const scaledVp = page1.getViewport({ scale: state.pdfScale });

          // Commit pdfDoc, mountedDocId/Name, and ALL pageSlots atomically once page 1 is ready.
          const myJob = ++state.pdfJobId;
          state.pdfDoc = pdfDoc;
          state.mountedDocId = targetDocId;
          state.mountedDocName = targetDocName;
          if (els.pdfDocName) els.pdfDocName.textContent = targetDocName;
          if (els.pdfDocSelect && state.mountedDocId) {
            const matchOpt = Array.from(els.pdfDocSelect.options || []).find(
              o => String(o.value).toLowerCase() === String(state.mountedDocId).toLowerCase()
            );
            if (matchOpt) els.pdfDocSelect.value = matchOpt.value;
          }
          if (state.pageObserver) {
            try { state.pageObserver.disconnect(); } catch (_) {}
            state.pageObserver = null;
          }
          state.pageSlots.clear();
          state.renderedClusters.clear();
          els.pdfStack.innerHTML = "";
          state.cursorsLayer = null;

          const frag = document.createDocumentFragment();
          for (let p = 1; p <= pdfDoc.numPages; p++) {
            const wrapper = document.createElement("div");
            wrapper.className = "theatre-pdf-page";
            wrapper.dataset.page = String(p);
            wrapper.style.width = `${scaledVp.width}px`;
            wrapper.style.height = `${scaledVp.height}px`;
            wrapper.addEventListener("click", () => {
              if (state.pdfLayout === "overview") {
                setPdfLayout("detail", p);
              }
            });

            const canvas = document.createElement("canvas");
            canvas.style.width = `${scaledVp.width}px`;
            canvas.style.height = `${scaledVp.height}px`;

            const extractLayer = document.createElement("div");
            extractLayer.className = "theatre-pdf-extract-layer";

            const badge = document.createElement("span");
            badge.className = "theatre-page-badge";
            badge.textContent = `Trang ${p}`;

            wrapper.append(canvas, extractLayer, badge);
            frag.appendChild(wrapper);

            state.pageSlots.set(p, {
              pageNo: p,
              wrapper,
              canvas,
              extractLayer,
              rendered: false,
              renderPromise: null,
              viewport: null,
              textContent: null,
            });
          }
          els.pdfStack.appendChild(frag);
          els.pdfStack.classList.toggle("is-overview-grid", state.pdfLayout === "overview");
          ensureTheatreCursorsLayer();
          renderMinimapStructure();
          updatePageIndicator(1);

          if (state.pendingPdfMount === mountRecord) {
            state.pendingPdfMount = null;
          }

          if (typeof IntersectionObserver !== "undefined" && els.pdfScroll) {
            state.pageObserver = new IntersectionObserver(
              (entries) => {
                if (myJob !== state.pdfJobId) return;
                for (const entry of entries) {
                  if (!entry.isIntersecting) continue;
                  const pNo = parseInt(entry.target.dataset.page || "", 10);
                  if (Number.isSafeInteger(pNo)) ensureTheatrePageRendered(pNo, myJob);
                }
              },
              { root: els.pdfScroll, rootMargin: "650px 0px", threshold: 0.01 }
            );
            state.pageSlots.forEach(s => state.pageObserver.observe(s.wrapper));
          }

          await ensureTheatrePageRendered(1, myJob, page1);
          return myJob === state.pdfJobId;
        } finally {
          if (state.pendingPdfMount === mountRecord) {
            state.pendingPdfMount = null;
          }
        }
      })();
      mountRecord.promise = mountPromise;
      state.pendingPdfMount = mountRecord;
      return mountPromise;
    }

    async function startChoreography({ skipToEnd = false } = {}) {
      const run = state.selectedRun;
      const sb = state.storyboard;
      if (!run || !sb) return;

      stopTheatre({ clearTypewriter: true });
      const gen = state.choreoGen;
      state.userScrolledPdf = false;
      state.userScrolledReport = false;
      state.hasStartedForRunId = run.id || "__active__";

      // Resolve REAL high-fidelity citation/evidence targets from app.js!
      const richTargets = resolveEvidenceTargetsForRun(run);
      const targets = richTargets.length > 0
        ? richTargets
        : (sb.evidencePool || []).map(e => ({
            page: e.page,
            quote: e.quote,
            regions: [],
            figureBox: e.isFigure ? e.raw : null,
            docId: e.docId,
            docName: e.docName || null,
            evidenceId: e.evidenceId || null,
            sourceUnitId: e.sourceUnitId || null,
            verificationState: e.verificationState || "retrieved",
            label: e.label,
            isFigure: e.isFigure,
            isEquation: e.isEquation,
          }));
      state.evidenceTargets = targets;
      populatePdfDocSelect(run, state.sessionMeta, targets);

      if (els.manuscriptKicker) {
        const modeTxt = sb.mode ? `Chế độ ${sb.mode.toUpperCase()}` : "Hệ thống Đa tác tử";
        els.manuscriptKicker.textContent = `Báo cáo Nghiên cứu Học thuật • ${modeTxt}`;
      }
      if (els.manuscriptTitle) {
        els.manuscriptTitle.textContent = sb.query || "Báo cáo phân tích tài liệu";
      }
      if (els.manuscriptMeta) {
        const docLabel = sb.documents?.[0] || "Tài liệu gốc";
        const pubLabel = sb.publicationStatusLabel || formatPublicationStatus(sb.answerStatus);
        const pubUp = String(sb.answerStatus || "").toUpperCase();
        const pubTone = (pubUp.includes("INSUFFICIENT") || pubUp.includes("NOT_FOUND") || pubUp.includes("BLOCKED") || pubUp.includes("REFUSED")) ? "reject" : "support";
        const citeLabel = sb.hasCitationAudit ? `Kiểm toán: ${sb.citationCount} nguồn` : `${sb.citationCount} nguồn trích dẫn`;
        els.manuscriptMeta.innerHTML = `
          <span class="ams-mini-pill">Tài liệu: ${escapeHtml(truncate(docLabel, 38))}</span>
          <span class="ams-mini-pill support">✓ SUPPORT (${sb.supportCount})</span>
          ${sb.rejectCount > 0 ? `<span class="ams-mini-pill reject">✕ REJECT (${sb.rejectCount})</span>` : ""}
          <span class="ams-mini-pill highlight">${escapeHtml(citeLabel)}</span>
          ${pubLabel ? `<span class="ams-mini-pill ${pubTone}">Xuất bản: ${escapeHtml(pubLabel)}</span>` : ""}
        `;
      }

      const reportHtml = renderReportHtmlForRun(run) || `<p>Đang chờ báo cáo hoàn tất từ Agent 5 • Writer...</p>`;
      if (els.typewriterBody) {
        els.typewriterBody.innerHTML = reportHtml;
        els.typewriterBody.querySelectorAll(".inline-citation-badge, .citation-chip, .pdf-cite-chip, [data-page]").forEach((chip) => {
          chip.addEventListener("click", (e) => {
            e.preventDefault();
            e.stopPropagation();
            const p = parseInt(chip.dataset.page || chip.getAttribute("data-page") || "", 10)
              || parseInt(((chip.textContent || "").match(/\d+/) || ["1"])[0], 10);
            let chipRegions = [];
            let chipFig = null;
            try { if (chip.dataset.regions) chipRegions = JSON.parse(chip.dataset.regions); } catch (_) {}
            try { if (chip.dataset.figureBox) chipFig = JSON.parse(chip.dataset.figureBox); } catch (_) {}
            const chipQuote = chip.dataset.quote || null;
            const chipDocId = chip.dataset.docId || chip.getAttribute("data-doc-id") || null;
            const fallbackT = targets.find(t =>
                t.page === p &&
                (!chipDocId || !t.docId || String(t.docId).toLowerCase() === String(chipDocId).toLowerCase()) &&
                (!chipQuote || t.quote === chipQuote)
              )
              || targets.find(t => t.page === p && (!chipDocId || !t.docId || String(t.docId).toLowerCase() === String(chipDocId).toLowerCase()))
              || (!chipDocId ? targets.find(t => t.page === p) : null);
            const target = {
              page: p,
              docId: chipDocId || fallbackT?.docId || null,
              docName: fallbackT?.docName || null,
              evidenceId: fallbackT?.evidenceId || null,
              sourceUnitId: fallbackT?.sourceUnitId || null,
              verificationState: fallbackT?.verificationState || "cited",
              quote: chipQuote || fallbackT?.quote || null,
              regions: chipRegions.length ? chipRegions : (fallbackT?.regions || []),
              figureBox: chipFig || fallbackT?.figureBox || null,
            };
            state.userScrolledPdf = false;
            extractAndSweepTarget({
              agentKey: "reader",
              target,
              tone: "blue",
              actionText: `Đối chiếu trực tiếp Trang ${p}`,
              tagText: `Trích dẫn Trang ${p}`,
              keepPrevious: false,
              autoScroll: true,
              waitForScroll: true,
            });
          });
        });
        annotateCitationChipsState(targets, sb);
      }

      const pdfInfo = await loadPdfForRun(run, state.sessionMeta);
      if (gen !== state.choreoGen) return;
      if (pdfInfo && pdfInfo.pdfDoc) {
        await mountTheatrePdf(pdfInfo.pdfDoc, pdfInfo.docName || sb.documents?.[0], { docId: pdfInfo.docId || null });
      } else if (els.pdfStack) {
        els.pdfStack.innerHTML = `<div class="ams-empty-state" style="margin-top:40px;"><div class="ams-empty-title">Phiên này chưa gắn tệp PDF cục bộ</div><p class="ams-empty-desc">Báo cáo học thuật vẫn được diễn hoạt gõ từng chữ ở khung bên phải.</p></div>`;
      }
      if (gen !== state.choreoGen) return;

      clearExtractionFrames();
      hideAllTheatreCursors();

      // Prioritize ACTUALLY CITED targets sorted monotonically ascending by page -> ZERO back-and-forth page yanking!
      const citedOnly = targets.filter(t => t.isCited);
      const activePool = (citedOnly.length > 0 ? citedOnly : targets)
        .slice()
        .sort((a, b) => a.page - b.page);

      const primaryT = activePool[0] || null;
      const distinctSecondT = activePool.find(t => t !== primaryT && t.page !== primaryT?.page)
        || activePool.find(t => t !== primaryT)
        || null;

      if (skipToEnd) {
        if (els.waitingBanner) els.waitingBanner.style.display = "none";
        if (els.typewriterBody) els.typewriterBody.style.display = "block";
        setStageRibbon(roleToTheatreStageIdx("writer"), "Đã hoàn tất trích xuất PDF & biên soạn báo cáo học thuật", true);
        if (primaryT && state.pdfDoc) {
          const isVer = primaryT.verificationState === "verified";
          const isRej = primaryT.verificationState === "rejected";
          await extractAndSweepTarget({
            agentKey: "writer",
            target: {
              ...primaryT,
              verificationState: isRej ? "rejected" : (isVer ? "verified" : "cited"),
            },
            tone: isRej ? "amber" : "blue",
            actionText: `Nguồn trích dẫn chính (Trang ${primaryT.page})`,
            tagText: `Trang ${primaryT.page} • ${isRej ? "Bị bác bỏ" : (isVer ? "Đã xác minh" : "Đã trích dẫn")}`,
            keepPrevious: false,
            autoScroll: true,
            waitForScroll: true,
            clusterKey: "skip_primary",
            instant: true,
          });
        }
        return;
      }

      if (els.waitingBanner) els.waitingBanner.style.display = "flex";
      if (els.typewriterBody) els.typewriterBody.style.display = "none";

      const sMult = 1 / Math.max(0.5, state.speed);
      const schedule = (ms, fn) => {
        schedulePhaseTask(Math.round(ms * sMult), fn, gen);
      };

      function buildTraceDrivenPhases(runObj, sbObj, allTargets) {
        const rawTraces = Array.isArray(runObj?.reasoning_trace) ? runObj.reasoning_trace : [];
        const snapshots = [];
        const parseNonNegInt = (val) => {
          if (val === null || val === undefined || val === "") return null;
          const n = Number(val);
          return Number.isFinite(n) && n >= 0 ? Math.round(n) : null;
        };
        for (const ev of rawTraces) {
          if (ev && ev.live_pdf_snapshot && typeof ev.live_pdf_snapshot === "object") {
            const snap = ev.live_pdf_snapshot;
            const snapStats = (snap.stats && typeof snap.stats === "object") ? snap.stats : null;
            const evStats = (ev.stats && typeof ev.stats === "object") ? ev.stats : null;
            const evDetailsObj = (ev.details && typeof ev.details === "object" && !Array.isArray(ev.details)) ? ev.details : null;
            const claimVerifs = Array.isArray(snap.claim_verifications)
              ? snap.claim_verifications
              : (Array.isArray(ev.claim_verifications) ? ev.claim_verifications : []);
            let supCount =
              parseNonNegInt(snapStats?.support_count) ??
              parseNonNegInt(ev.support_count) ??
              parseNonNegInt(evStats?.support_count) ??
              parseNonNegInt(evDetailsObj?.support_count) ??
              parseNonNegInt(evDetailsObj?.supported_count) ??
              parseNonNegInt(evDetailsObj?.verified_claims_count) ??
              (Array.isArray(ev.verified_claims) ? ev.verified_claims.length : null);
            let rejCount =
              parseNonNegInt(snapStats?.reject_count) ??
              parseNonNegInt(ev.reject_count) ??
              parseNonNegInt(evStats?.reject_count) ??
              parseNonNegInt(evDetailsObj?.reject_count) ??
              parseNonNegInt(evDetailsObj?.rejected_count) ??
              parseNonNegInt(evDetailsObj?.rejected_claims_count) ??
              (Array.isArray(ev.rejected_claims) ? ev.rejected_claims.length : null);
            if (supCount === null && rejCount === null && claimVerifs.length > 0) {
              let supC = 0;
              let rejC = 0;
              for (const cv of claimVerifs) {
                const rawV = String(cv?.verdict || "").trim().toUpperCase();
                if (rawV === "SUPPORT" || rawV === "SUPPORTED" || rawV === "VERIFIED") supC += 1;
                else if (rawV === "CONTRADICT" || rawV === "REJECT" || rawV === "REJECTED") rejC += 1;
              }
              supCount = supC;
              rejCount = rejC;
            }
            const gapCount =
              parseNonNegInt(snapStats?.gap_count) ??
              parseNonNegInt(ev.gap_count) ??
              parseNonNegInt(evStats?.gap_count);
            snapshots.push({
              ...snap,
              round_index: Number.isInteger(snap.round_index)
                ? snap.round_index
                : (Number.isInteger(ev.round_index) ? ev.round_index : 0),
              verified_evidence_ids: Array.isArray(snap.verified_evidence_ids)
                ? snap.verified_evidence_ids
                : (Array.isArray(ev.verified_evidence_ids) ? ev.verified_evidence_ids : []),
              verified_unit_ids: Array.isArray(snap.verified_unit_ids)
                ? snap.verified_unit_ids
                : (Array.isArray(ev.verified_unit_ids) ? ev.verified_unit_ids : []),
              rejected_evidence_ids: Array.isArray(snap.rejected_evidence_ids)
                ? snap.rejected_evidence_ids
                : (Array.isArray(ev.rejected_evidence_ids) ? ev.rejected_evidence_ids : []),
              rejected_unit_ids: Array.isArray(snap.rejected_unit_ids)
                ? snap.rejected_unit_ids
                : (Array.isArray(ev.rejected_unit_ids) ? ev.rejected_unit_ids : []),
              claim_verifications: claimVerifs,
              _stepSupportCount: supCount,
              _stepRejectCount: rejCount,
              _stepGapCount: gapCount,
              duration_sec: ev.duration_sec || 0,
              action: ev.action || "",
            });
          }
        }
        if (snapshots.length > 0) {
          const verifiedByDocPage = new Map();
          const verifiedByBarePage = new Map();
          const distinctTargetDocs = new Set();
          (Array.isArray(allTargets) ? allTargets : []).forEach((t) => {
            if (!t || !t.page || !t.quote) return;
            const dKey = canonicalMotionDocKey(t);
            if (dKey) distinctTargetDocs.add(dKey);
            const dpKey = docPageKey(dKey, t.page);
            if (dpKey && !verifiedByDocPage.has(dpKey)) verifiedByDocPage.set(dpKey, t);
            if (!verifiedByBarePage.has(t.page)) verifiedByBarePage.set(t.page, t);
          });
          const allowBarePageFallback = distinctTargetDocs.size <= 1;
          const looksLikeRunningHeader = (q) => {
            const s = String(q || "").trim();
            if (!s) return false;
            return /^(?:TẠ\s*P\s*CHÍ|TẠP\s+CHÍ|TCNCYH|JOURNAL\s+OF|ISSN|DOI:|Vol\.|Tập\s+\d|Published\s+as\s+a\s+conference\s+paper|Preprint\.?\s+Under\s+review|arXiv:\d|Proceedings\s+of\s+the\s+|IEEE\s+TRANSACTIONS\s+ON|©\s*\d{4}|Copyright\s+©)/i.test(s);
          };
          return snapshots.map((snap) => {
            const snapRawTargets = Array.isArray(snap.targets) ? snap.targets : [];
            const usableTargets = [];
            let firstLocationRef = null;
            for (const rawT of snapRawTargets) {
              if (!rawT || typeof rawT !== "object") continue;
              const p = parseInt(rawT.page ?? rawT.page_no, 10);
              if (!Number.isSafeInteger(p) || p < 1) continue;
              const hasDirectRegionOrEv = isUsableEvidenceRef(rawT) || Boolean(rawT.figureBox);
              if (hasDirectRegionOrEv) {
                usableTargets.push(normalizeLiveTarget(rawT));
              } else if (!firstLocationRef) {
                firstLocationRef = {
                  document_id: rawT.catalog_id || rawT.document_id || rawT.docId || rawT.doc_id || snap.document_id || null,
                  doc_name: rawT.doc_name || rawT.docName || rawT.document_name || snap.doc_name || null,
                  page: p,
                };
              }
            }
            const refinedTargets = usableTargets.map((t) => {
              if (!t || !t.page) return t;
              // Replace generic running-header chunk prefixes with the exact verified sentence on that SAME (doc, page)!
              if (looksLikeRunningHeader(t.quote)) {
                const dpKey = docPageKey(t.docId || t.docName, t.page);
                const replacement = (dpKey && verifiedByDocPage.get(dpKey))
                  || (allowBarePageFallback ? verifiedByBarePage.get(t.page) : null);
                if (replacement) {
                  return { ...replacement, isFigure: t.isFigure || replacement.isFigure };
                }
              }
              return t;
            });
            const snapPages = Array.isArray(snap.pages) ? snap.pages.map(p => parseInt(p, 10)).filter(p => Number.isSafeInteger(p) && p >= 1) : [];
            let locationRef = null;
            if (refinedTargets.length === 0) {
              if (snap.location_ref && snap.location_ref.page) {
                locationRef = {
                  document_id: snap.location_ref.document_id || snap.document_id || null,
                  doc_name: snap.location_ref.doc_name || snap.doc_name || null,
                  page: parseInt(snap.location_ref.page, 10),
                };
              } else if (firstLocationRef) {
                locationRef = firstLocationRef;
              } else if (snapPages.length > 0) {
                locationRef = {
                  document_id: snap.document_id || null,
                  doc_name: snap.doc_name || null,
                  page: snapPages[0],
                };
              }
            }
            return {
              role: snap.role || "retrieval",
              activeRoles: Array.isArray(snap.active_roles) && snap.active_roles.length ? snap.active_roles : [snap.role || "retrieval"],
              dispatchedTasks: Array.isArray(snap.dispatched_tasks) ? snap.dispatched_tasks : [],
              roundIndex: Number(snap.round_index || 0),
              pages: snapPages,
              targets: refinedTargets,
              locationRef,
              verifiedEvidenceIds: Array.isArray(snap.verified_evidence_ids) ? snap.verified_evidence_ids : [],
              verifiedUnitIds: Array.isArray(snap.verified_unit_ids) ? snap.verified_unit_ids : [],
              rejectedEvidenceIds: Array.isArray(snap.rejected_evidence_ids) ? snap.rejected_evidence_ids : [],
              rejectedUnitIds: Array.isArray(snap.rejected_unit_ids) ? snap.rejected_unit_ids : [],
              claimVerifications: Array.isArray(snap.claim_verifications) ? snap.claim_verifications : [],
              stats: snap.stats || {},
              supportCount: snap._stepSupportCount ?? null,
              rejectCount: snap._stepRejectCount ?? null,
              gapCount: snap._stepGapCount ?? null,
              durationSec: Number(snap.duration_sec || 0),
            };
          });
        }
        return null;
      }

      const tracePhases = buildTraceDrivenPhases(run, sb, targets);

      if (tracePhases && tracePhases.length > 0) {
        // ===== TRACE-DRIVEN REAL REPLAY (PRESERVES ACTUAL PARALLEL FAN-OUT & REFLECTION LOOPS!) =====
        if (state.pdfDoc) {
          const warmPages = new Set([1]);
          tracePhases.forEach(ph => (ph.pages || []).forEach(p => warmPages.add(p)));
          targets.slice(0, 4).forEach(t => warmPages.add(t.page));
          warmPages.forEach(p => ensureTheatrePageRendered(p, state.pdfJobId));
        }

        let offsetMs = 0;
        let phaseIndex = 0;
        for (const ph of tracePhases) {
          if (ph.role === "writer") continue; // Writer launches after verification phases
          const myDelay = offsetMs;
          const idxCopy = phaseIndex++;
          const roundLabel = ph.roundIndex > 0 ? ` • Vòng ${ph.roundIndex + 1} (Phản hồi)` : "";

          schedule(myDelay, async () => {
            const roleKey = ph.role === "supervisor" ? (ph.activeRoles[0] || "supervisor") : ph.role;
            const stageIdx = roleToTheatreStageIdx(roleKey);
            const phTargets = ph.targets;

            if ((ph.dispatchedTasks.length > 1 || ph.activeRoles.length > 1) && phTargets.length > 0) {
              const rolesList = ph.dispatchedTasks.length > 1
                ? ph.dispatchedTasks.map(d => d.role || "retrieval")
                : ph.activeRoles;
              setStageRibbon(stageIdx, `Đang chạy song song ${rolesList.length} nhánh${roundLabel}...`);
              const batchTargets = phTargets.slice(0, 3);
              const navToken = beginNavigationToken();
              const primaryDoc = selectPrimaryEventDoc(batchTargets, null);
              if (primaryDoc) {
                const switched = await ensureTheatreDocMounted(primaryDoc.canonicalId, {
                  gen: navToken.choreoGen,
                  navToken,
                  docName: primaryDoc.displayName,
                });
                if (!switched || !isNavigationTokenValid(navToken)) return;
              }
              const sameDocBranches = batchTargets
                .map((t, bIdx) => ({ t, bIdx }))
                .filter(({ t }) => targetBelongsToResolvedDoc(t, primaryDoc));
              await Promise.all(sameDocBranches.map(({ t, bIdx }, sweepPos) => {
                const bRole = rolesList[bIdx] || rolesList[rolesList.length - 1] || roleKey || "retrieval";
                if (!THEATRE_CURSORS[bRole]) return Promise.resolve(null);
                return extractAndSweepTarget({
                  agentKey: bRole,
                  target: t,
                  tone: roleToTone(bRole),
                  actionText: `Nhánh #${bIdx + 1} • Trang ${t.page}${roundLabel}`,
                  tagText: `${THEATRE_CURSORS[bRole].short} • Trang ${t.page}`,
                  keepPrevious: true,
                  autoScroll: sweepPos === 0 && shouldCameraFollow(bRole, true),
                  waitForScroll: false,
                  arcSide: sweepPos % 2 === 0 ? 1 : -1,
                  clusterKey: `trace_${idxCopy}_${bIdx}_p${t.page}`,
                  navToken,
                  allowDocSwitch: false,
                });
              }));
              return;
            }

            if (roleKey === "fact_checker") {
              // Strictly per-phase counts — NEVER fall back to end-of-run sb.supportCount / sb.rejectCount!
              const hasPhaseCounts = ph.supportCount !== null || ph.rejectCount !== null;
              const gap = Number(ph.gapCount || 0);
              const gapNote = gap > 0 ? ` • ↺ Yêu cầu truy hồi bổ sung (${gap} khoảng trống)` : "";
              const verdictSummary = hasPhaseCounts
                ? `✓ ${ph.supportCount ?? 0} / ✕ ${ph.rejectCount ?? 0}`
                : "chưa có verdict";
              setStageRibbon(
                roleToTheatreStageIdx("fact_checker"),
                `Agent 4 • Fact-Checker thẩm định NLI${roundLabel}: ${verdictSummary}${gapNote}`
              );
              const targeted = resolveTargetedVerdictsFromEvent({
                verified_evidence_ids: ph.verifiedEvidenceIds,
                verified_unit_ids: ph.verifiedUnitIds,
                rejected_evidence_ids: ph.rejectedEvidenceIds,
                rejected_unit_ids: ph.rejectedUnitIds,
                claim_verifications: ph.claimVerifications,
                evidence_refs: phTargets,
              });
              let markedAny = false;
              if (targeted.hasExplicitIds) {
                state.renderedClusters.forEach((rec, ck) => {
                  const perClaimHit = (rec.evidenceId && targeted.perClaimMap.get(String(rec.evidenceId)))
                    || (rec.sourceUnitId && targeted.perClaimMap.get(String(rec.sourceUnitId)))
                    || null;
                  if (perClaimHit && (perClaimHit.verificationState === "rejected" || perClaimHit.verificationState === "verified")) {
                    const noteStr = perClaimHit.rationale
                      ? `${perClaimHit.claimIds?.[0] ? `${perClaimHit.claimIds[0]}: ` : ""}${perClaimHit.rationale}`
                      : (perClaimHit.verificationState === "rejected" ? `✕ NLI Bác bỏ${roundLabel}` : `✓ NLI Xác minh${roundLabel}`);
                    markClusterState(ck, perClaimHit.verificationState, "fact_checker", noteStr);
                    markedAny = true;
                  } else {
                    const idHitRej = (rec.evidenceId && targeted.rejSet.has(String(rec.evidenceId))) || (rec.sourceUnitId && targeted.rejSet.has(String(rec.sourceUnitId)));
                    const idHitVer = (rec.evidenceId && targeted.verSet.has(String(rec.evidenceId))) || (rec.sourceUnitId && targeted.verSet.has(String(rec.sourceUnitId)));
                    if (idHitRej) {
                      markClusterState(ck, "rejected", "fact_checker", `✕ NLI Bác bỏ${roundLabel}`);
                      markedAny = true;
                    } else if (idHitVer) {
                      markClusterState(ck, "verified", "fact_checker", `✓ NLI Xác minh${roundLabel}`);
                      markedAny = true;
                    }
                  }
                });
              }
              if (!markedAny && phTargets[0]) {
                const t0 = phTargets[0];
                const t0EvId = t0.evidenceId ? String(t0.evidenceId) : "";
                const t0UnitId = t0.sourceUnitId ? String(t0.sourceUnitId) : "";
                const t0Claim = (t0EvId && targeted.perClaimMap.get(t0EvId)) || (t0UnitId && targeted.perClaimMap.get(t0UnitId)) || null;
                const fcState = t0Claim?.verificationState
                  || ((t0EvId && targeted.rejSet.has(t0EvId)) || (t0UnitId && targeted.rejSet.has(t0UnitId)) ? "rejected" : null)
                  || ((t0EvId && targeted.verSet.has(t0EvId)) || (t0UnitId && targeted.verSet.has(t0UnitId)) ? "verified" : null)
                  || (["verified", "rejected", "cited"].includes(t0.verificationState) ? t0.verificationState : "retrieved");
                await extractAndSweepTarget({
                  agentKey: "fact_checker",
                  target: { ...t0, verificationState: fcState },
                  tone: fcState === "rejected" ? "amber" : (fcState === "verified" ? "green" : "teal"),
                  actionText: `Thẩm định NLI (Trang ${t0.page})${roundLabel}`,
                  tagText: `A4 • Trang ${t0.page}`,
                  keepPrevious: true,
                  autoScroll: shouldCameraFollow("fact_checker", true),
                  waitForScroll: false,
                  arcSide: -1,
                  clusterKey: `trace_fc_${idxCopy}`,
                });
              } else if (!markedAny && ph.locationRef && ph.locationRef.page) {
                await openLocationWithoutHighlight({
                  docId: ph.locationRef.document_id || null,
                  docName: ph.locationRef.doc_name || null,
                  page: ph.locationRef.page,
                  roleKey: "fact_checker",
                  actionText: `A4 • Trang ${ph.locationRef.page}${roundLabel}`,
                  autoScroll: true,
                });
              }
              return;
            }

            const t0 = phTargets[0];
            const safeRole = THEATRE_CURSORS[roleKey] ? roleKey : (roleKey === "supervisor" ? "supervisor" : "retrieval");
            if (!t0) {
              if (ph.locationRef && ph.locationRef.page && safeRole !== "supervisor") {
                setStageRibbon(stageIdx, `${resolveTheatreRoleMeta(safeRole).label} đang mở Trang ${ph.locationRef.page}${roundLabel}...`);
                await openLocationWithoutHighlight({
                  docId: ph.locationRef.document_id || null,
                  docName: ph.locationRef.doc_name || null,
                  page: ph.locationRef.page,
                  roleKey: safeRole,
                  actionText: `${resolveTheatreRoleMeta(safeRole).short} • Trang ${ph.locationRef.page}${roundLabel}`,
                  autoScroll: true,
                });
              } else if (safeRole === "supervisor") {
                setStageRibbon(roleToTheatreStageIdx("supervisor"), `Supervisor Hub • Đang điều phối${roundLabel}...`);
              } else if (state.pdfDoc) {
                setStageRibbon(stageIdx, `${resolveTheatreRoleMeta(safeRole).label} đang định vị tài liệu${roundLabel}...`);
                const p1Slot = state.pageSlots.get(1);
                const w1 = p1Slot?.viewport?.width || 480;
                moveTheatreCursor(THEATRE_CURSORS[safeRole] ? safeRole : "scout", 1, w1 * 0.25, 96, {
                  actionText: `Định vị cấu trúc tài liệu${roundLabel}`,
                  durationMs: 420,
                });
              }
              return;
            }
            const sweepRole = THEATRE_CURSORS[safeRole] ? safeRole : "retrieval";
            setStageRibbon(stageIdx, `${THEATRE_CURSORS[sweepRole].label} đang xử lý Trang ${t0.page}${roundLabel}...`);
            await extractAndSweepTarget({
              agentKey: sweepRole,
              target: t0,
              tone: roleToTone(sweepRole),
              actionText: `${THEATRE_CURSORS[sweepRole].short} • Trang ${t0.page}${roundLabel}`,
              tagText: `${THEATRE_CURSORS[sweepRole].short} • Trang ${t0.page}`,
              keepPrevious: true,
              autoScroll: shouldCameraFollow(sweepRole, true),
              waitForScroll: false,
              arcSide: idxCopy % 2 === 0 ? 1 : -1,
              clusterKey: `trace_${idxCopy}_${sweepRole}_p${t0.page}`,
            });
          });
          offsetMs += (ph.role === "scout" ? 560 : 880);
        }

        schedule(Math.max(900, offsetMs + 320), () => {
          launchWriterTypewriter(gen, targets);
        });
        return;
      }

      // ===== LEGACY FALLBACK REPLAY (FOR HISTORICAL RUNS WITHOUT live_pdf_snapshot) =====
      const legacyPrimaryDoc = primaryT ? selectPrimaryEventDoc([primaryT], null) : null;
      const sameDocPool = activePool.filter(t => targetBelongsToResolvedDoc(t, legacyPrimaryDoc));
      const secondaryEvidenceTargets = sameDocPool.filter(t => t !== primaryT && t.page !== primaryT?.page);
      const readerTarget = secondaryEvidenceTargets[0] || (distinctSecondT && targetBelongsToResolvedDoc(distinctSecondT, legacyPrimaryDoc) ? distinctSecondT : primaryT);
      const thirdPageTarget = secondaryEvidenceTargets.find(t => t.page !== readerTarget?.page) || null;
      const readerRunsOnSeparatePage = Boolean(readerTarget && primaryT && readerTarget.page !== primaryT.page);
      const legacyPhaseNav = beginNavigationToken();
      let legacyDocPromise = null;
      const ensureLegacyPrimaryDoc = () => {
        if (!legacyPrimaryDoc) return Promise.resolve(true);
        if (!legacyDocPromise) {
          legacyDocPromise = ensureTheatreDocMounted(legacyPrimaryDoc.canonicalId, {
            gen,
            navToken: legacyPhaseNav,
            docName: legacyPrimaryDoc.displayName,
          });
        }
        return legacyDocPromise;
      };

      if (state.pdfDoc) {
        const warmPages = new Set([1]);
        if (primaryT?.page) warmPages.add(primaryT.page);
        if (readerTarget?.page) warmPages.add(readerTarget.page);
        if (thirdPageTarget?.page) warmPages.add(thirdPageTarget.page);
        warmPages.forEach(p => ensureTheatrePageRendered(p, state.pdfJobId));
      }

      setStageRibbon(roleToTheatreStageIdx("scout"), `Agent 0 • Scout & các Agent đang hoạt động song song trên nhiều trang...`);
      if (state.pdfDoc) {
        const p1Slot = state.pageSlots.get(1);
        const w1 = p1Slot?.viewport?.width || 480;
        moveTheatreCursor("scout", 1, w1 * 0.22, 92, {
          actionText: "Định vị cấu trúc tài liệu (Trang 1)",
          durationMs: 420,
          arcSide: 1,
          onArrive: () => {
            if (gen !== state.choreoGen) return;
            moveTheatreCursor("scout", 1, w1 * 0.56, 114, {
              actionText: primaryT ? `Định tuyến chứng cứ → Trang ${primaryT.page}` : "Đã quét Trang 1",
              durationMs: 520,
              roleMode: "copilot",
              straight: true,
            });
          },
        });
      }

      schedule(320, async () => {
        if (!primaryT) return;
        const switched = await ensureLegacyPrimaryDoc();
        if (!switched || !isNavigationTokenValid(legacyPhaseNav)) return;
        const kind = primaryT.isEquation ? "Equation OCR" : (primaryT.isFigure ? "Figure Vision" : "Bảng & Văn bản");
        setStageRibbon(roleToTheatreStageIdx("retrieval"), `Agent 1 • Retrieval (Tr.${primaryT.page})${readerRunsOnSeparatePage ? ` & Agent 2 • Reader (Tr.${readerTarget.page})` : ` & Agent 2 • Reader`} đang quét trích xuất song song...`);
        await extractAndSweepTarget({
          agentKey: "retrieval",
          coAgentKey: readerRunsOnSeparatePage ? null : "reader",
          coTone: "amber",
          coActionText: `Bóc tách ${kind} (Trang ${primaryT.page})`,
          coTagText: "",
          target: primaryT,
          tone: "teal",
          actionText: `Truy hồi chứng cứ (Trang ${primaryT.page})`,
          tagText: readerRunsOnSeparatePage ? `Agent 1 • Trang ${primaryT.page}` : `Agent 1 & 2 • Trang ${primaryT.page}`,
          keepPrevious: true,
          autoScroll: shouldCameraFollow("retrieval", true),
          waitForScroll: shouldCameraFollow("retrieval", true),
          arcSide: 1,
          clusterKey: "primary",
          navToken: legacyPhaseNav,
          allowDocSwitch: false,
        });
      });

      if (readerRunsOnSeparatePage) {
        schedule(460, async () => {
          const switched = await ensureLegacyPrimaryDoc();
          if (!switched || !isNavigationTokenValid(legacyPhaseNav)) return;
          const kind = readerTarget.isEquation ? "Equation OCR" : (readerTarget.isFigure ? "Figure Vision" : "Bảng & Bố cục");
          await extractAndSweepTarget({
            agentKey: "reader",
            target: readerTarget,
            tone: "amber",
            actionText: `Bóc tách ${kind} (Trang ${readerTarget.page})`,
            tagText: `Agent 2 • Trang ${readerTarget.page}`,
            keepPrevious: true,
            autoScroll: shouldCameraFollow("reader", false),
            waitForScroll: shouldCameraFollow("reader", false),
            arcSide: -1,
            clusterKey: "secondary",
            navToken: legacyPhaseNav,
            allowDocSwitch: false,
          });
        });
      }

      schedule(900, async () => {
        const sumTarget = thirdPageTarget || primaryT;
        if (!sumTarget) return;
        if (thirdPageTarget) {
          const switched = await ensureLegacyPrimaryDoc();
          if (!switched || !isNavigationTokenValid(legacyPhaseNav)) return;
          await extractAndSweepTarget({
            agentKey: "summarizer",
            target: thirdPageTarget,
            tone: "teal",
            actionText: `Tổng hợp ngữ cảnh (Trang ${thirdPageTarget.page})`,
            tagText: `Agent 3 • Trang ${thirdPageTarget.page}`,
            keepPrevious: true,
            autoScroll: shouldCameraFollow("summarizer", false),
            waitForScroll: false,
            arcSide: 1,
            clusterKey: "tertiary",
            navToken: legacyPhaseNav,
            allowDocSwitch: false,
          });
        } else {
          const rec = state.renderedClusters.get("primary");
          const p = rec?.pageNo || primaryT.page;
          const slot = await ensureTheatrePageRendered(p, state.pdfJobId);
          const vpW = slot?.viewport?.width || 480;
          const x = rec?.clusterBounds ? Math.min(vpW - 44, rec.clusterBounds.left + rec.clusterBounds.width + 14) : vpW * 0.72;
          const y = rec?.clusterBounds ? rec.clusterBounds.top + 14 : 180;
          moveTheatreCursor("summarizer", p, Math.max(24, x), y, {
            actionText: "Tổng hợp luận điểm ứng viên",
            durationMs: 560,
            roleMode: "copilot",
            arcSide: 1,
          });
        }
      });

      schedule(2150, () => {
        const handoffNote = sb.handoffCounts?.revise_rejected_claims > 0
          ? ` • ↺ Phản hồi chỉnh sửa ×${sb.handoffCounts.revise_rejected_claims}`
          : "";
        setStageRibbon(roleToTheatreStageIdx("fact_checker"), `Agent 4 • Fact-Checker đang thẩm định NLI độc lập: ✓ SUPPORT (${sb.supportCount}) / ✕ REJECT (${sb.rejectCount})${handoffNote}`);
        const applyTruthfulCluster = (ck, fallbackNote) => {
          const rec = state.renderedClusters.get(ck);
          if (!rec) return;
          if (rec.verificationState === "rejected") {
            markClusterState(ck, "rejected", "fact_checker", `✕ NLI Bác bỏ`);
          } else if (rec.verificationState === "verified") {
            markClusterState(ck, "verified", "fact_checker", fallbackNote);
          }
        };
        if (state.renderedClusters.has("primary")) {
          applyTruthfulCluster("primary", `✓ NLI Xác minh`);
        }
        if (state.renderedClusters.has("secondary")) {
          schedule(680, () => {
            applyTruthfulCluster("secondary", `✓ Đã đối soát Trang ${state.renderedClusters.get("secondary")?.pageNo}`);
          });
        }
      });

      schedule(3050, () => {
        launchWriterTypewriter(gen, targets);
      });
    }

    function roleToTheatreStageIdx(roleKey) {
      if (roleKey === "supervisor") return 0;
      if (roleKey === "scout") return 1;
      if (roleKey === "retrieval") return 2;
      if (roleKey === "reader") return 3;
      if (roleKey === "summarizer") return 4;
      if (roleKey === "fact_checker") return 5;
      if (roleKey === "writer") return 6;
      return 0;
    }

    function roleToTone(roleKey) {
      if (roleKey === "reader") return "amber";
      if (roleKey === "fact_checker") return "green";
      if (roleKey === "writer") return "blue";
      return "teal";
    }

    function normalizeLiveTarget(raw) {
      const norm = normalizeEvidenceRef(raw) || {};
      const value = Number(raw?.page ?? raw?.page_no);
      const page = Number.isSafeInteger(value) && value > 0 ? value : null;
      const regions = Array.isArray(norm.regions) && norm.regions.length
        ? norm.regions
        : (norm.pdfjs_region
            ? [{ page, ...norm.pdfjs_region }]
            : (norm.bbox ? [{ page, bbox: norm.bbox }] : []));
      const unitType = norm.unit_type || raw?.unit_type || "text";
      const explicitCited = typeof norm.is_cited === "boolean"
        ? norm.is_cited
        : (typeof raw?.is_cited === "boolean" ? raw.is_cited : (typeof raw?.isCited === "boolean" ? raw.isCited : false));
      const isGraphicFigureType = unitType === "figure" || unitType === "chart" || unitType === "diagram";
      const figureCandidateBox = norm.visual_bbox || norm.normalized_bbox || norm.bbox || null;
      const hasGraphicFigureBox = (() => {
        if (!isGraphicFigureType) return false;
        if (norm.pdfjs_region) return true;
        if (!Array.isArray(figureCandidateBox) || figureCandidateBox.length < 4) return false;
        const [x0, y0, x1, y1] = figureCandidateBox.map(Number);
        if (![x0, y0, x1, y1].every(Number.isFinite) || x1 <= x0 || y1 <= y0) return false;
        const isNorm = x1 <= 1.05 && y1 <= 1.05;
        const h = y1 - y0;
        const w = x1 - x0;
        // Genuine figure/chart frame (NOT a 1-line caption < 56pt and NOT an oversized full-page chunk)
        return isNorm
          ? (h >= 0.08 && h <= 0.78 && w >= 0.12)
          : (h >= 58 && h <= 620 && w >= 72);
      })();
      const explicitFigureBox = raw?.figureBox || raw?.figure_box || (
        (hasGraphicFigureBox || (isGraphicFigureType && norm.figure_id && figureCandidateBox))
          ? { ...norm, page }
          : null
      );
      return {
        page,
        quote: norm.quote || String(raw?.quote || raw?.text || "").trim(),
        regions,
        pdfjsRegion: norm.pdfjs_region || null,
        pdfjs_region: norm.pdfjs_region || null,
        bbox: norm.bbox || null,
        normalizedBbox: norm.normalized_bbox || null,
        normalized_bbox: norm.normalized_bbox || null,
        visualBbox: norm.visual_bbox || null,
        visual_bbox: norm.visual_bbox || null,
        figureBox: explicitFigureBox,
        figureId: norm.figure_id || null,
        figure_id: norm.figure_id || null,
        chunkId: norm.chunk_id || null,
        chunk_id: norm.chunk_id || null,
        docId: norm.catalog_id || norm.document_id || raw?.catalog_id || raw?.document_id || raw?.docId || raw?.doc_id || null,
        docName: norm.doc_name || raw?.doc_name || raw?.docName || raw?.document_name || null,
        evidenceId: norm.evidence_id || raw?.evidence_id || raw?.evidenceId || raw?.id || null,
        sourceUnitId: norm.source_unit_id || raw?.source_unit_id || raw?.sourceUnitId || raw?.unit_id || null,
        verificationState: String(norm.verification_state || raw?.verification_state || raw?.verificationState || (explicitCited ? "cited" : "retrieved")).toLowerCase(),
        unitType,
        unit_type: unitType,
        extractionMethod: norm.extraction_method || null,
        extraction_method: norm.extraction_method || null,
        role: norm.role || null,
        originTaskId: norm.origin_task_id || null,
        origin_task_id: norm.origin_task_id || null,
        originRole: norm.origin_role || null,
        origin_role: norm.origin_role || null,
        isFigure: unitType === "figure" || unitType === "chart" || unitType === "diagram" || Boolean(norm.figure_id),
        isEquation: unitType === "equation",
        isCited: explicitCited,
        is_cited: explicitCited,
      };
    }

    function launchWriterTypewriter(gen, targets, { charsPerSecond = 84 } = {}) {
      if (gen !== state.choreoGen) return;
      if (els.waitingBanner) els.waitingBanner.style.display = "none";
      if (els.typewriterBody) els.typewriterBody.style.display = "block";
      setStageRibbon(roleToTheatreStageIdx("writer"), "Agent 5 • Writer đang biên soạn báo cáo chuẩn LaTeX đồng bộ với PDF...");

      if (els.reportScroll) els.reportScroll.scrollTop = 0;

      let lastCiteKey = "";
      let writerNavToken = null;
      let writerNavDoc = null;
      state.typewriter = createDomTypewriter(els.typewriterBody, {
        charsPerSecond,
        getSpeed: () => state.speed,
        onCitationTyped: ({ page, quote, docId, regions, figureBox }) => {
          if (!page) return;
          const cleanDocId = String(docId || "").trim() || null;
          const cKey = `${cleanDocId || state.mountedDocId || "doc"}:${page}:${String(quote || "").slice(0, 40)}`;
          if (cKey === lastCiteKey) return;
          lastCiteKey = cKey;

          // Match fallback target STRICTLY by (docId, page) first — never steal a quote from another PDF on the same page!
          const docMatches = (t) => {
            if (!cleanDocId) return true;
            if (!t || !t.docId) return false;
            return String(t.docId).toLowerCase() === cleanDocId.toLowerCase();
          };
          const fallbackT =
            targets.find(t => t && t.page === page && docMatches(t) && (!quote || t.quote === quote)) ||
            targets.find(t => t && t.page === page && docMatches(t)) ||
            (!cleanDocId ? targets.find(t => t && t.page === page) : null);

          // Truthful citation state: Writer paints "cited" (blue), ONLY promoting to "verified"/"rejected"
          // when Fact-Checker's real verification_state already says so (NEVER fake auto-verify after 420ms!).
          const truthfulState = (fallbackT?.verificationState === "verified" || fallbackT?.verificationState === "rejected")
            ? fallbackT.verificationState
            : "cited";

          const exactTarget = {
            page,
            docId: cleanDocId || fallbackT?.docId || null,
            docName: fallbackT?.docName || null,
            evidenceId: fallbackT?.evidenceId || null,
            sourceUnitId: fallbackT?.sourceUnitId || null,
            verificationState: truthfulState,
            quote: quote || fallbackT?.quote || null,
            regions: (Array.isArray(regions) && regions.length) ? regions : (fallbackT?.regions || []),
            figureBox: figureBox || fallbackT?.figureBox || null,
          };

          const citeResolved = resolveTheatreDocRef(exactTarget.docId, exactTarget.docName);
          const sameAsWriterNav = Boolean(
            writerNavToken &&
            isNavigationTokenValid(writerNavToken) &&
            (!citeResolved.hasRef || targetDocMatchesMounted(
              citeResolved.canonicalId,
              writerNavDoc?.canonicalId || state.mountedDocId,
              writerNavDoc?.displayName || state.mountedDocName,
              citeResolved.displayName
            ))
          );
          if (!sameAsWriterNav) {
            writerNavToken = beginNavigationToken();
            writerNavDoc = citeResolved.hasRef
              ? citeResolved
              : resolveTheatreDocRef(state.mountedDocId, state.mountedDocName);
          }

          extractAndSweepTarget({
            agentKey: "writer",
            target: exactTarget,
            tone: truthfulState === "rejected" ? "amber" : "blue",
            actionText: `Trích dẫn nguồn Trang ${page}`,
            tagText: `Agent 5 • Trang ${page}`,
            keepPrevious: true,
            autoScroll: shouldCameraFollow("writer", true),
            waitForScroll: shouldCameraFollow("writer", true),
            arcSide: 1,
            clusterKey: `cite_${cKey}`,
            navToken: writerNavToken,
          }).then((rec) => {
            if (!rec || gen !== state.choreoGen) return;
            if (truthfulState === "verified") {
              markClusterState(`cite_${cKey}`, "verified", "fact_checker", `✓ Đã xác minh NLI (Trang ${page})`);
            } else if (truthfulState === "rejected") {
              markClusterState(`cite_${cKey}`, "rejected", "fact_checker", `✕ Bị bác bỏ NLI (Trang ${page})`);
            }
          });
        },
        onProgress: (caretEl) => {
          if (!els.reportScroll || state.userScrolledReport || !caretEl) return;
          const cr = caretEl.getBoundingClientRect();
          const sr = els.reportScroll.getBoundingClientRect();
          if (cr.bottom > sr.bottom - 70) {
            els.reportScroll.scrollTop += Math.min(48, cr.bottom - (sr.bottom - 70));
          }
        },
        onComplete: () => {
          hideAllTheatreCursors();
          setStageRibbon(roleToTheatreStageIdx("writer"), "Hoàn tất diễn hoạt đa tác tử độc lập & biên soạn báo cáo học thuật", true);
        },
      });
      state.typewriter.start();
    }

    function renderLiveFeedBanner(statusHeadline = "", stats = null) {
      state.lastBannerHeadline = String(statusHeadline || "Đang diễn hoạt trực tiếp theo thời gian thực...");
      if (!els.waitingBanner) return;
      els.waitingBanner.style.display = "flex";
      const elapsedSec = state.liveRunStartedAt
        ? ((performance.now() - state.liveRunStartedAt) / 1000).toFixed(1)
        : "0.0";
      const itemsHtml = state.liveFeedItems.slice(-10).reverse().map((it) => {
        const meta = THEATRE_CURSORS[it.role] || (it.role === "supervisor" ? SUPERVISOR_HUB_META : { label: it.role, short: "HUB", color: "#0f766e" });
        const roundTag = it.roundIndex > 0 ? `<span class="theatre-live-round">Vòng ${it.roundIndex + 1}</span>` : "";
        const attTag = it.attemptLabel ? `<span class="theatre-live-attempt">${escapeHtml(it.attemptLabel)}</span>` : "";
        const pageTag = it.pages && it.pages.length
          ? `<span class="theatre-live-pages">Tr.${it.pages.slice(0, 4).join(", ")}</span>`
          : "";
        const durTag = it.durationSec > 0 ? `<span class="theatre-live-dur">${it.durationSec}s</span>` : "";
        return `
          <div class="theatre-live-feed-item">
            <span class="theatre-live-badge" style="background:${meta.color}">${escapeHtml(meta.short)}</span>
            <div class="theatre-live-feed-body">
              <div class="theatre-live-feed-row">
                <strong>${escapeHtml(meta.label)}</strong>
                ${attTag}${roundTag}${pageTag}${durTag}
              </div>
              <div class="theatre-live-feed-desc">${escapeHtml(it.detail || "")}</div>
            </div>
          </div>
        `;
      }).join("");

      const statsRow = stats ? `
        <div class="theatre-live-stats">
          <span>Đoạn truy hồi: <b>${stats.retrieved_count || 0}</b></span>
          <span>Đơn vị đọc: <b>${stats.source_units_count || 0}</b></span>
          <span>Luận điểm: <b>${stats.claims_count || 0}</b></span>
          <span class="sup">✓ ${stats.support_count || 0}</span>
          ${stats.reject_count ? `<span class="rej">✕ ${stats.reject_count}</span>` : ""}
        </div>
      ` : "";

      const showLivePulse = Boolean(state.isLiveStreaming && (!state.liveMotionState || !state.liveMotionState.isTerminal));
      els.waitingBanner.innerHTML = `
        <div class="theatre-live-panel">
          <div class="theatre-live-panel-head">
            <span class="${showLivePulse ? "theatre-live-pulse" : "theatre-live-dot-stopped"}" aria-hidden="true"></span>
            <span class="theatre-live-panel-title">${escapeHtml(statusHeadline || "Đang diễn hoạt trực tiếp theo thời gian thực...")}</span>
            <span class="theatre-live-elapsed">${elapsedSec}s</span>
          </div>
          ${statsRow}
          <div class="theatre-live-feed">${itemsHtml || `<div class="theatre-live-feed-empty">Đang khởi động luồng điều phối đa tác tử...</div>`}</div>
        </div>
      `;
    }

    function startLivePatrol(roleKey, pageNo, actionText) {
      stopLivePatrol();
      state.liveWaitingRole = roleKey;
      state.liveWaitingPage = pageNo;
      state.liveWaitingAction = actionText || "Đang xử lý";
    }

    async function ensureLivePdfMounted(runData, sessionMeta) {
      if (!runData) return false;
      const runId = runData.id || "__live__";
      if (state.livePdfDocForRunId === runId && isMountedPdfReady()) return true;
      if (state.livePdfPromise) return state.livePdfPromise;

      const gen = state.choreoGen;
      state.livePdfPromise = (async () => {
        try {
          const pdfInfo = await loadPdfForRun(runData, sessionMeta || state.sessionMeta);
          if (gen !== state.choreoGen) return false;
          if (pdfInfo && pdfInfo.pdfDoc) {
            const mountedOk = await mountTheatrePdf(pdfInfo.pdfDoc, pdfInfo.docName || "Tài liệu PDF gốc", { docId: pdfInfo.docId || null });
            if (gen !== state.choreoGen || (!mountedOk && !isMountedPdfReady())) return false;
            state.livePdfDocForRunId = runId;
            return true;
          }
          return false;
        } finally {
          state.livePdfPromise = null;
        }
      })();
      return state.livePdfPromise;
    }

    function onLiveRunStart(runStub, sessionMeta = {}) {
      if (!runStub || !runStub.id) return;
      stopTheatre({ clearTypewriter: true });
      state.sessionMeta = (sessionMeta && Object.keys(sessionMeta).length) ? sessionMeta : state.sessionMeta;
      state.isLiveStreaming = true;
      state.liveRunId = runStub.id;
      state.pendingLiveRun = runStub;
      state.liveLastStep = -1;
      state.liveAppliedSteps.clear();
      state.liveVisualAppliedSteps.clear();
      state.liveTaskStates.clear();
      state.ingestedEventsById.clear();
      state.ingestedClaimVerifications = [];
      state.livePdfDocForRunId = null;
      state.livePdfPromise = null;
      state.renderTheatreSeq += 1;
      state.pdfSwitchGen += 1;
      state.renderGenerationId += 1;
      state.lastBannerHeadline = "";
      state.liveFeedItems = [];
      state.liveMotionState = null;
      state.liveRunStartedAt = performance.now();
      state.userScrolledPdf = false;
      state.userScrolledReport = false;
      state.hasStartedForRunId = runStub.id;

      const idx = state.sessionRuns.findIndex(r => r.id === runStub.id);
      if (idx >= 0) state.sessionRuns[idx] = runStub;
      else state.sessionRuns.push(runStub);
      state.selectedRun = runStub;
      state.storyboard = compileRunToStoryboard(runStub, state.sessionMeta);
      populateRunSelect();
      populatePdfDocSelect(runStub, state.sessionMeta, []);

      if (els.emptyState) els.emptyState.style.display = "none";
      if (els.splitBody) els.splitBody.style.display = "grid";
      if (els.typewriterBody) {
        els.typewriterBody.style.display = "none";
        els.typewriterBody.innerHTML = "";
      }
      if (els.citeFilterBar) els.citeFilterBar.style.display = "none";
      if (els.manuscriptKicker) {
        els.manuscriptKicker.textContent = "ĐANG DIỄN HOẠT TRỰC TIẾP • LIVE MULTI-AGENT";
      }
      if (els.manuscriptTitle) {
        els.manuscriptTitle.textContent = runStub.question || runStub.query || "Đang phân tích tài liệu...";
      }
      if (els.manuscriptMeta) {
        const docName = state.sessionMeta?.documents?.[0]?.title || state.sessionMeta?.documents?.[0]?.name || "Tài liệu đang chọn";
        els.manuscriptMeta.innerHTML = `
          <span class="ams-mini-pill">Tài liệu: ${escapeHtml(truncate(docName, 36))}</span>
          <span class="ams-mini-pill highlight">● LIVE STREAM</span>
        `;
      }

      clearExtractionFrames();
      hideAllTheatreCursors();
      setStageRibbon(roleToTheatreStageIdx("supervisor"), "Supervisor Hub • Đang điều phối & lập kế hoạch...");
      renderLiveFeedBanner("Supervisor Hub • Đang điều phối & lập kế hoạch...", null);

      // Lazy-load Theatre PDF ONLY when Theatre tab is actually visible!
      if (!state.isVisible) {
        return;
      }

      ensureLivePdfMounted(runStub, state.sessionMeta).then((ok) => {
        if (ok && state.isVisible && state.isLiveStreaming && state.liveRunId === runStub.id) {
          resyncAllTheatreCursors();
          refreshSpatialAwareness();
        }
      });
    }

    function resolveReducedTheatreHeadline(ms, lp, options = {}) {
      const acceptedEv = ms?.latestAcceptedEvent || null;
      const nextR = ms?.activeRoles?.[0] || acceptedEv?.role || "supervisor";
      const safeNext = (THEATRE_CURSORS[nextR] || nextR === "supervisor") ? nextR : "supervisor";
      const roleMeta = resolveTheatreRoleMeta(safeNext);
      const roundIdx = Number(lp?.round_index ?? acceptedEv?.round_index ?? 0);
      const roundLabel = roundIdx > 0 ? ` (Vòng ${roundIdx + 1})` : "";
      const curPages = Array.isArray(lp?.pages) && lp.pages.length
        ? lp.pages
        : (Array.isArray(acceptedEv?.pages) ? acceptedEv.pages : []);
      if (options?.awaitingFinalMotion) {
        return "Đang đồng bộ sự kiện kết thúc từ hệ thống...";
      }
      if (ms?.waitingRetryTasks?.length > 0) {
        return resolveWaitingRetryHeadline(ms) || "Đang chờ thử lại tác vụ...";
      }
      if (ms?.activeSource === "predicted" && ms.activeRoles.length > 0) {
        return `Dự kiến bước tiếp theo: ${roleMeta.label}${roundLabel}...`;
      }
      if (ms?.runningTasks?.length > 1) {
        return `Đang chạy song song ${ms.activeRoles.map(r => resolveTheatreRoleMeta(r).short).join(" + ")}${roundLabel}...`;
      }
      if (ms?.activeRoles?.length > 0) {
        if (safeNext === "supervisor") {
          return `Supervisor Hub • Đang điều phối${roundLabel}...`;
        }
        return `${roleMeta.label} đang xử lý trực tiếp${curPages[0] ? ` trên Trang ${curPages[0]}` : ""}${roundLabel}...`;
      }
      return resolveAcceptedEventHeadline(ms, "Supervisor Hub • Đang điều phối...");
    }

    function selectPrimaryEventDoc(targets = [], ev = null) {
      const list = Array.isArray(targets) ? targets : [];
      for (const t of list) {
        if (!t || typeof t !== "object") continue;
        const tId = t.docId || t.catalog_id || t.document_id || null;
        const tName = t.docName || t.doc_name || t.document_name || null;
        const resolved = resolveTheatreDocRef(tId, tName);
        if (resolved.hasRef) return resolved;
      }
      const evResolved = resolveTheatreDocRef(ev?.document_id || null, ev?.document_name || ev?.doc_name || null);
      return evResolved.hasRef ? evResolved : null;
    }

    function targetBelongsToResolvedDoc(target, primaryDoc) {
      if (!primaryDoc || !primaryDoc.hasRef) return true;
      const tId = target?.docId || target?.catalog_id || target?.document_id || null;
      const tName = target?.docName || target?.doc_name || target?.document_name || null;
      const tRes = resolveTheatreDocRef(tId, tName);
      if (!tRes.hasRef) return true;
      return targetDocMatchesMounted(tRes.canonicalId, primaryDoc.canonicalId, primaryDoc.displayName, tRes.displayName);
    }

    async function applyLiveStepEvent(ev, lp, { visualOnly = false } = {}) {
      const stepKey = String(ev.event_id);
      const feedAlreadyApplied = visualOnly || state.liveAppliedSteps.has(stepKey);
      const visualAlreadyApplied = state.liveVisualAppliedSteps.has(stepKey);
      if (feedAlreadyApplied && visualAlreadyApplied) return;

      const pres = deriveMotionEventPresentation(ev);
      const safeRole = THEATRE_CURSORS[ev.role] ? ev.role : (ev.role === "supervisor" ? "supervisor" : "retrieval");
      const roundIdx = Number(ev.round_index ?? lp?.round_index ?? 0);
      const roundTag = roundIdx > 0 ? ` (Vòng ${roundIdx + 1})` : "";

      // Strict direct evidence only using the SAME canonical target selector as Sidecar & Overlay!
      const primarySel = ev.has_direct_evidence ? selectPrimaryEvidenceTarget(ev) : null;
      const orderedRefs = primarySel ? primarySel.orderedRefs : [];
      const rawTargets = orderedRefs.map(normalizeLiveTarget);
      const pages = Array.isArray(ev.pages) && ev.pages.length ? ev.pages : rawTargets.map(t => t.page);
      const stats = ev.stats || lp?.stats || null;
      const ms = state.liveMotionState;
      const activeRoles = ms?.activeRoles || [];
      const activeSrc = ms?.activeSource || "idle";
      const primaryRole = activeRoles[0] || ms?.latestAcceptedEvent?.role || safeRole;
      const safePrimary = (THEATRE_CURSORS[primaryRole] || primaryRole === "supervisor") ? primaryRole : safeRole;

      if (!feedAlreadyApplied) {
        state.liveAppliedSteps.add(stepKey);
        if (Number.isInteger(ev.step)) {
          state.liveLastStep = Math.max(state.liveLastStep, Number(ev.step));
        }

        let transitionAccepted = ev.accepted !== false;
        if (ev.task_id && pres.isTaskLifecycle) {
          const tKey = taskStateKey(ev);
          const transitionTarget = resolveTaskTransitionTarget(ev);
          const prevTaskState = transitionTarget ? state.liveTaskStates.get(tKey) : null;
          if (ev.accepted === false) {
            transitionAccepted = false;
          } else if (ev.accepted === true) {
            transitionAccepted = true;
          } else {
            transitionAccepted = transitionTarget
              ? canTransitionTaskState(prevTaskState, transitionTarget.attempt, transitionTarget.status)
              : true;
          }
          if (transitionTarget && transitionAccepted) {
            state.liveTaskStates.set(tKey, { attempt: transitionTarget.attempt, status: transitionTarget.status });
          }
        } else if (RUN_LIFECYCLE_TYPES.has(ev.event_type) && ev.event_type !== "run_started") {
          state.liveTaskStates.clear();
        }

        if ((ev.event_type === "task_started" || ev.event_type === "task_retried") && ev.task_id && transitionAccepted) {
          const queuedKey = taskRowKey(ev, 0);
          state.liveFeedItems = state.liveFeedItems.filter(it => !(it.rowKey === queuedKey && it.phase === "queued"));
        }

        const feedEntry = {
          rowKey: pres.rowKey,
          eventId: ev.event_id,
          sequence: ev.sequence,
          taskId: ev.task_id || null,
          attempt: pres.attempt,
          attemptLabel: pres.attemptLabel,
          statusLabel: pres.statusLabel,
          phase: pres.phase,
          eventType: ev.event_type,
          step: ev.step ?? null,
          role: safeRole,
          roundIndex: roundIdx,
          pages,
          durationSec: ev.duration_sec || 0,
          detail: pres.detailText,
          willRetry: Boolean(ev.will_retry),
        };
        let feedUpdated = false;
        const existingIdx = state.liveFeedItems.findIndex(it => it.rowKey === pres.rowKey);
        if (existingIdx >= 0) {
          if (!pres.isTaskLifecycle || canAdvanceTaskRowPhase(state.liveFeedItems[existingIdx].phase, pres.phase)) {
            state.liveFeedItems[existingIdx] = feedEntry;
            feedUpdated = true;
          }
        } else if (
          !pres.isTaskLifecycle ||
          !ev.task_id ||
          transitionAccepted ||
          (TERMINAL_TASK_PHASES.has(pres.phase) && pres.attempt >= 1)
        ) {
          state.liveFeedItems.push(feedEntry);
          feedUpdated = true;
        }

        const rejectedByReducer = Boolean(ms?.acceptedEventIds && !ms.acceptedEventIds.has(stepKey));
        if ((pres.isTaskLifecycle && ev.task_id && !transitionAccepted) || rejectedByReducer) {
          state.liveVisualAppliedSteps.add(stepKey);
          if (feedUpdated) {
            const reducedHeadline = ms ? resolveReducedTheatreHeadline(ms, lp) : state.lastBannerHeadline;
            renderLiveFeedBanner(reducedHeadline, lp?.stats || null);
          }
          return;
        }

        const liveHeadline = ms ? resolveReducedTheatreHeadline(ms, lp) : pres.detailText;
        setStageRibbon(roleToTheatreStageIdx(safePrimary), liveHeadline, pres.isRunLifecycle && pres.phase !== "running");
        renderLiveFeedBanner(liveHeadline, stats);
        if (rawTargets.length > 0) {
          populatePdfDocSelect(state.selectedRun, state.sessionMeta, rawTargets);
        }
      }

      if (visualAlreadyApplied || (!state.pdfDoc && !state.pendingPdfMount) || !state.isVisible) return;
      if (ev.accepted === false || (ms?.acceptedEventIds && !ms.acceptedEventIds.has(stepKey))) {
        state.liveVisualAppliedSteps.add(stepKey);
        return;
      }
      state.liveVisualAppliedSteps.add(stepKey);

      const fcHasOwnVerdict = hasOwnFactCheckerVerdictPayload(ev);
      const fcShouldUpdate = ev.role === "fact_checker" && !pres.isRunLifecycle && (
        (!pres.isTaskLifecycle && (fcHasOwnVerdict || rawTargets.length > 0)) ||
        (ev.event_type === "task_completed" && (fcHasOwnVerdict || rawTargets.length > 0))
      );

      let didVisualNavigation = false;
      let navToken = null;
      let navigatedPage = null;

      if (fcShouldUpdate) {
        let marked = false;
        const ownStats = ev.stats && typeof ev.stats === "object" ? ev.stats : null;
        const sup = Number(ownStats?.support_count || 0);
        const rej = Number(ownStats?.reject_count || 0);
        const targeted = resolveTargetedVerdictsFromEvent(ev);
        if (fcHasOwnVerdict) {
          if (sup > 0 || rej > 0) {
            setStageRibbon(
              roleToTheatreStageIdx("fact_checker"),
              `Agent 4 • Fact-Checker thẩm định NLI${roundTag}: ✓ ${sup}${rej > 0 ? ` / ✕ ${rej}` : ""}`,
              false
            );
          }
          if (targeted.hasExplicitIds) {
            state.renderedClusters.forEach((rec, ck) => {
              const perClaimHit = (rec.evidenceId && targeted.perClaimMap.get(String(rec.evidenceId)))
                || (rec.sourceUnitId && targeted.perClaimMap.get(String(rec.sourceUnitId)))
                || null;
              if (perClaimHit) {
                const noteStr = perClaimHit.rationale
                  ? `${perClaimHit.claimIds?.[0] ? `${perClaimHit.claimIds[0]}: ` : ""}${perClaimHit.rationale}`
                  : (perClaimHit.verificationState === "rejected" ? `✕ NLI Bác bỏ${roundTag}` : `✓ NLI Xác minh${roundTag}`);
                if (perClaimHit.verificationState === "rejected" || perClaimHit.verificationState === "verified") {
                  markClusterState(ck, perClaimHit.verificationState, "fact_checker", noteStr);
                  marked = true;
                }
              } else {
                const hitRej = (rec.evidenceId && targeted.rejSet.has(String(rec.evidenceId))) || (rec.sourceUnitId && targeted.rejSet.has(String(rec.sourceUnitId)));
                const hitVer = (rec.evidenceId && targeted.verSet.has(String(rec.evidenceId))) || (rec.sourceUnitId && targeted.verSet.has(String(rec.sourceUnitId)));
                if (hitRej) {
                  markClusterState(ck, "rejected", "fact_checker", `✕ NLI Bác bỏ${roundTag}`);
                  marked = true;
                } else if (hitVer) {
                  markClusterState(ck, "verified", "fact_checker", `✓ NLI Xác minh${roundTag}`);
                  marked = true;
                }
              }
            });
          }
          if (marked) {
            didVisualNavigation = true;
          }
        }
        if (!marked && rawTargets[0]) {
          navToken = beginNavigationToken();
          const t0 = rawTargets[0];
          const t0EvId = t0.evidenceId ? String(t0.evidenceId) : "";
          const t0UnitId = t0.sourceUnitId ? String(t0.sourceUnitId) : "";
          const t0Claim = (t0EvId && targeted.perClaimMap.get(t0EvId)) || (t0UnitId && targeted.perClaimMap.get(t0UnitId)) || null;
          const explicitT0State = t0Claim?.verificationState
            || ((t0EvId && targeted.rejSet.has(t0EvId)) || (t0UnitId && targeted.rejSet.has(t0UnitId)) ? "rejected" : null)
            || ((t0EvId && targeted.verSet.has(t0EvId)) || (t0UnitId && targeted.verSet.has(t0UnitId)) ? "verified" : null)
            || (["verified", "rejected", "cited"].includes(t0.verificationState) ? t0.verificationState : null);
          const fcState = explicitT0State || "retrieved";
          const fcRec = await extractAndSweepTarget({
            agentKey: "fact_checker",
            target: { ...t0, verificationState: fcState },
            tone: fcState === "rejected" ? "amber" : (fcState === "verified" ? "green" : "teal"),
            actionText: `Thẩm định NLI (Tr.${t0.page})${roundTag}`,
            tagText: `A4 • Tr.${t0.page}`,
            keepPrevious: true,
            autoScroll: shouldCameraFollow("fact_checker", true),
            waitForScroll: false,
            arcSide: -1,
            clusterKey: `live_fc_${ev.step || ev.sequence}_p${t0.page}`,
            navToken,
          });
          if (!isNavigationTokenValid(navToken)) return;
          if (fcRec) {
            didVisualNavigation = true;
            navigatedPage = t0.page;
          }
        }
      } else if (!pres.isRunLifecycle && Array.isArray(ev.dispatched_tasks) && ev.dispatched_tasks.length > 1 && rawTargets.length > 0) {
        navToken = beginNavigationToken();
        const primaryDoc = selectPrimaryEventDoc(rawTargets, ev);
        if (primaryDoc) {
          const switched = await ensureTheatreDocMounted(primaryDoc.canonicalId, {
            gen: navToken.choreoGen,
            navToken,
            docName: primaryDoc.displayName,
          });
          if (!switched) {
            if (isNavigationTokenValid(navToken)) state.liveVisualAppliedSteps.delete(stepKey);
            return;
          }
          if (!isNavigationTokenValid(navToken)) return;
        }
        const paired = rawTargets
          .slice(0, 3)
          .map((t, idx) => ({ t, idx, owner: resolveTargetOwner(t, ev, { index: idx, runningTasks: ms?.runningTasks || [] }) }))
          .filter(({ t }) => targetBelongsToResolvedDoc(t, primaryDoc));
        await Promise.all(paired.map(({ t, idx, owner }, sweepPos) => {
          const rKey = owner.role;
          if (!rKey || !THEATRE_CURSORS[rKey]) return Promise.resolve(null);
          return extractAndSweepTarget({
            agentKey: rKey,
            target: t,
            tone: roleToTone(rKey),
            actionText: `Song song #${idx + 1} • Tr.${t.page}${roundTag}`,
            tagText: `${THEATRE_CURSORS[rKey].short} • Tr.${t.page}`,
            keepPrevious: true,
            autoScroll: sweepPos === 0 && shouldCameraFollow(rKey, true),
            waitForScroll: false,
            arcSide: sweepPos % 2 === 0 ? 1 : -1,
            clusterKey: `live_par_${ev.step || ev.sequence}_${idx}_p${t.page}`,
            navToken,
            allowDocSwitch: false,
          });
        }));
        if (!isNavigationTokenValid(navToken)) return;
        didVisualNavigation = paired.length > 0;
        navigatedPage = paired[0]?.t?.page || null;
      } else if (!pres.isRunLifecycle && rawTargets.length > 0 && ev.role !== "supervisor") {
        // Sweep ONLY when THIS event itself carried direct evidence targets (never on retry/timeout/start!)
        navToken = beginNavigationToken();
        const primaryDoc = selectPrimaryEventDoc(rawTargets, ev);
        if (primaryDoc) {
          const switched = await ensureTheatreDocMounted(primaryDoc.canonicalId, {
            gen: navToken.choreoGen,
            navToken,
            docName: primaryDoc.displayName,
          });
          if (!switched) {
            if (isNavigationTokenValid(navToken)) state.liveVisualAppliedSteps.delete(stepKey);
            return;
          }
          if (!isNavigationTokenValid(navToken)) return;
        }
        const sameDocTargets = rawTargets.filter(t => targetBelongsToResolvedDoc(t, primaryDoc));
        const picked = sameDocTargets.length > 0 ? [sameDocTargets[0]] : [];
        const secondPageT = sameDocTargets.find(t => t.page !== sameDocTargets[0].page);
        if (secondPageT) picked.push(secondPageT);
        await Promise.all(picked.map((t, idx) => {
          const owner = resolveTargetOwner(t, ev, { index: idx, runningTasks: ms?.runningTasks || [] });
          const ag = owner.role || safeRole;
          if (!THEATRE_CURSORS[ag]) return Promise.resolve(null);
          return extractAndSweepTarget({
            agentKey: ag,
            target: t,
            tone: roleToTone(ag),
            actionText: `${THEATRE_CURSORS[ag].short} • Trang ${t.page}${roundTag}`,
            tagText: `${THEATRE_CURSORS[ag].short} • Tr.${t.page}`,
            keepPrevious: true,
            autoScroll: idx === 0 && shouldCameraFollow(ag, true),
            waitForScroll: false,
            arcSide: idx === 0 ? 1 : -1,
            clusterKey: `live_${ev.step || ev.sequence}_${ag}_${t.docId || "doc"}_p${t.page}`,
            navToken,
            allowDocSwitch: false,
          });
        }));
        if (!isNavigationTokenValid(navToken)) return;
        didVisualNavigation = picked.length > 0;
        navigatedPage = picked[0]?.page || null;
      }

      // Decoupled location-only navigation: runs for ANY non-supervisor agent (including Fact-Checker)
      // when the event has no direct evidence target and did not perform a verdict/sweep action.
      if (!didVisualNavigation && !pres.isRunLifecycle && !pres.hasDirectEvidence && ev.location_ref && ev.location_ref.page && ev.role !== "supervisor") {
        navToken = beginNavigationToken();
        const opened = await openLocationWithoutHighlight({
          docId: ev.location_ref.document_id || ev.document_id || null,
          docName: ev.location_ref.doc_name || ev.document_name || null,
          page: ev.location_ref.page,
          roleKey: safeRole,
          actionText: `${THEATRE_CURSORS[safeRole]?.short || safeRole} • Trang ${ev.location_ref.page}${roundTag}`,
          autoScroll: true,
          navToken,
        });
        if (!opened) {
          if (isNavigationTokenValid(navToken)) state.liveVisualAppliedSteps.delete(stepKey);
          return;
        }
        if (!isNavigationTokenValid(navToken)) return;
        navigatedPage = ev.location_ref.page;
      }

      if (navToken && !isNavigationTokenValid(navToken)) return;

      const nextPage = navigatedPage || pages[0] || rawTargets[0]?.page || null;
      const canPatrol =
        ms &&
        !ms.isTerminal &&
        ms.waitingRetryTasks.length === 0 &&
        activeRoles.length > 0 &&
        Boolean(THEATRE_CURSORS[safePrimary]) &&
        activeSrc !== "predicted" &&
        activeSrc !== "idle" &&
        Boolean(nextPage);
      if (canPatrol) {
        startLivePatrol(safePrimary, nextPage, `Đang xử lý trực tiếp${roundTag}...`);
      } else {
        stopLivePatrol();
      }
    }

    // Điểm 5: Cleanly separate headless live event ingestion (always active, zero PDF/DOM work while hidden)
    // from visual Theatre rendering (ONLY runs when `state.isVisible === true`).
    function ingestLiveEvents(eventsOrRun, sessionMeta = {}, options = {}) {
      if (sessionMeta && Object.keys(sessionMeta).length > 0) state.sessionMeta = sessionMeta;
      const frame = options && options.frame && typeof options.frame === "object" ? options.frame : null;
      if (eventsOrRun && !Array.isArray(eventsOrRun) && typeof eventsOrRun === "object") {
        state.pendingLiveRun = eventsOrRun;
        const lpObj = eventsOrRun.live_progress || null;
        if (lpObj && Array.isArray(lpObj.claim_verifications) && lpObj.claim_verifications.length > 0) {
          state.ingestedClaimVerifications = lpObj.claim_verifications.slice();
        }
      }
      if (frame && Array.isArray(frame.events) && (!frame.runId || !state.liveRunId || frame.runId === state.liveRunId)) {
        state.ingestedEventsById.clear();
        for (const ev of frame.events) {
          if (ev && typeof ev === "object" && ev.event_id) {
            state.ingestedEventsById.set(String(ev.event_id), ev);
          }
        }
        state.liveMotionState = frame.motionState || reduceLiveMotionState(
          frame.events,
          eventsOrRun?.live_progress || null,
          options?.awaitingFinalMotion ? "processing" : (frame.status || eventsOrRun?.status || "processing")
        );
        return frame.events.slice();
      }
      let runObj = null;
      let lpObj = null;
      if (Array.isArray(eventsOrRun)) {
        runObj = {
          id: state.liveRunId,
          status: state.pendingLiveRun?.status || "processing",
          motion_events: eventsOrRun,
        };
      } else if (eventsOrRun && typeof eventsOrRun === "object") {
        runObj = eventsOrRun;
        lpObj = eventsOrRun.live_progress || null;
      }
      const normList = runObj ? normalizeMotionEvents(runObj, state.sessionMeta) : [];
      for (const ev of normList) {
        if (!ev || typeof ev !== "object") continue;
        const key = String(ev.event_id);
        const prev = state.ingestedEventsById.get(key);
        if (prev) {
          // Never let a stale copy overwrite an established acceptance decision
          const preservedAccepted = typeof prev.accepted === "boolean" && typeof ev.accepted !== "boolean"
            ? prev.accepted
            : ev.accepted;
          state.ingestedEventsById.set(key, { ...prev, ...ev, accepted: preservedAccepted });
        } else {
          state.ingestedEventsById.set(key, ev);
        }
      }
      const ordered = Array.from(state.ingestedEventsById.values()).sort(
        (a, b) => Number(a.sequence ?? 0) - Number(b.sequence ?? 0)
      );
      const effectiveStatus = options?.awaitingFinalMotion ? "processing" : (eventsOrRun?.status || lpObj?.status || "processing");
      state.liveMotionState = reduceLiveMotionState(ordered, lpObj, effectiveStatus);
      return ordered;
    }

    async function renderTheatre(snapshot = null, options = {}) {
      if (!state.isVisible) return false;
      const runData = snapshot || state.pendingLiveRun || state.selectedRun;
      if (!runData) return false;
      const renderSeq = ++state.renderTheatreSeq;
      state.selectedRun = runData;
      const mounted = await ensureLivePdfMounted(runData, state.sessionMeta);
      if (!mounted || !state.isVisible || !state.isLiveStreaming || state.liveRunId !== runData.id || renderSeq !== state.renderTheatreSeq) {
        return false;
      }

      const lp = runData.live_progress || null;
      const orderedEvents = Array.from(state.ingestedEventsById.values()).sort(
        (a, b) => Number(a.sequence ?? 0) - Number(b.sequence ?? 0)
      );
      if (orderedEvents.length > 0) {
        for (const ev of orderedEvents) {
          await applyLiveStepEvent(ev, lp);
          if (renderSeq !== state.renderTheatreSeq) return false;
        }
        if (renderSeq !== state.renderTheatreSeq) return false;
        const ms = state.liveMotionState || reduceLiveMotionState(orderedEvents, lp, options?.awaitingFinalMotion ? "processing" : runData.status);

        // Priority 2 (Mid-run visual recovery): if Theatre opened after accepted evidence rolled out of the
        // 80-event buffer, visually restore `ms.latestEvidenceEvent` WITHOUT altering timeline/task history,
        // unless a strictly newer accepted event in `orderedEvents` already navigated to a valid location.
        const recoveredEv = ms?.latestEvidenceEvent || null;
        if (
          recoveredEv &&
          recoveredEv.accepted !== false &&
          recoveredEv.has_direct_evidence &&
          !state.liveVisualAppliedSteps.has(String(recoveredEv.event_id))
        ) {
          const recSeq = Number(recoveredEv.sequence || 0);
          const latestLocSeq = findLatestValidLocationSeq(orderedEvents, ms?.acceptedEventIds || null, lp);
          const hasNewerVisualEvent = recSeq < latestLocSeq || orderedEvents.some((e) => {
            if (!e || Number(e.sequence || 0) <= recSeq) return false;
            if (ms?.acceptedEventIds && !ms.acceptedEventIds.has(String(e.event_id))) return false;
            return Boolean(e.has_direct_evidence || (e.location_ref && e.location_ref.page));
          });
          if (!hasNewerVisualEvent) {
            await applyLiveStepEvent(recoveredEv, lp, { visualOnly: true });
            if (renderSeq !== state.renderTheatreSeq) return false;
          }
        }

        const waitText = resolveReducedTheatreHeadline(ms, lp, options);
        renderLiveFeedBanner(waitText, lp?.stats || null);
      } else {
        const ms = state.liveMotionState || reduceLiveMotionState([], lp, options?.awaitingFinalMotion ? "processing" : runData.status);
        const recoveredEv = ms?.latestEvidenceEvent || null;
        const latestLocSeq = findLatestValidLocationSeq([], ms?.acceptedEventIds || null, lp);
        if (
          recoveredEv &&
          recoveredEv.accepted !== false &&
          recoveredEv.has_direct_evidence &&
          Number(recoveredEv.sequence || 0) >= latestLocSeq &&
          !state.liveVisualAppliedSteps.has(String(recoveredEv.event_id))
        ) {
          await applyLiveStepEvent(recoveredEv, lp, { visualOnly: true });
          if (renderSeq !== state.renderTheatreSeq) return false;
        }
        const liveStage = resolveLiveStageIndex(runData);
        setStageRibbon(roleToTheatreStageIdx(liveStage.role || "supervisor"), liveStage.text);
        renderLiveFeedBanner(liveStage.text, null);
      }
      if (renderSeq !== state.renderTheatreSeq) return false;
      resyncAllTheatreCursors();
      refreshSpatialAwareness();
      return true;
    }

    async function onLiveRunUpdate(runData, sessionMeta = {}, options = {}) {
      if (!runData || !runData.id) return;
      if (sessionMeta && Object.keys(sessionMeta).length > 0) state.sessionMeta = sessionMeta;
      const idx = state.sessionRuns.findIndex(r => r.id === runData.id);
      if (idx >= 0) state.sessionRuns[idx] = runData;
      else state.sessionRuns.push(runData);

      if (callbacks.isV2?.()) {
        if (callbacks.session?.getViewingRunId() === runData.id) state.selectedRun = runData;
        return;
      }

      const status = String(runData.status || "").toLowerCase();
      const awaitingFinalMotion = Boolean(options?.awaitingFinalMotion);
      const timelineIncomplete = Boolean(options?.timelineIncomplete);

      if (status === "processing" || status === "queued" || status === "pending" || awaitingFinalMotion) {
        if (!state.isLiveStreaming || state.liveRunId !== runData.id) {
          state.ingestedEventsById.clear();
          state.ingestedClaimVerifications = [];
          onLiveRunStart(runData, state.sessionMeta);
        }
        state.selectedRun = runData;
        // Always ingest & buffer incoming events even when Theatre is hidden (zero lost events!)
        ingestLiveEvents(runData, state.sessionMeta, { awaitingFinalMotion, frame: options?.frame || null });
        // Lazy-load guard (Lỗi 9 + Điểm 5): renderTheatre() ONLY executes when tab is open!
        if (!state.isVisible) {
          return;
        }
        await renderTheatre(runData, { awaitingFinalMotion, frame: options?.frame || null });
        return;
      }

      if (status === "completed") {
        const wasLiveThisRun = state.isLiveStreaming && state.liveRunId === runData.id;
        // Ingest final batch events (including final task_completed & run_completed) BEFORE closing live mode!
        if (state.liveRunId !== runData.id) {
          state.ingestedEventsById.clear();
          state.liveAppliedSteps.clear();
          state.liveVisualAppliedSteps.clear();
          state.liveTaskStates.clear();
          state.liveFeedItems = [];
          state.liveRunId = runData.id;
        }
        const orderedFinal = ingestLiveEvents(runData, state.sessionMeta, { frame: options?.frame || null });
        for (const ev of orderedFinal) {
          await applyLiveStepEvent(ev, runData.live_progress || null);
        }
        stopLivePatrol();
        state.isLiveStreaming = false;
        state.pendingLiveRun = null;
        state.selectedRun = runData;
        state.storyboard = compileRunToStoryboard(runData, state.sessionMeta);
        populateRunSelect();

        if (els.emptyState) els.emptyState.style.display = "none";
        if (els.splitBody) els.splitBody.style.display = "grid";

        if (wasLiveThisRun && state.isVisible) {
          // Seamless completion transition: keep all live PDF highlights intact & immediately launch Writer reveal!
          const gen = state.choreoGen;
          const sb = state.storyboard;
          const richTargets = resolveEvidenceTargetsForRun(runData);
          const targets = richTargets.length > 0 ? richTargets : (sb.evidencePool || []).map(normalizeLiveTarget);
          state.evidenceTargets = targets;
          populatePdfDocSelect(runData, state.sessionMeta, targets);
          if (els.manuscriptKicker) {
            const modeTxt = sb.mode ? `Chế độ ${sb.mode.toUpperCase()}` : "Hệ thống Đa tác tử";
            els.manuscriptKicker.textContent = `Báo cáo Nghiên cứu Học thuật • ${modeTxt}`;
          }
          if (els.manuscriptMeta) {
            const docLabel = sb.documents?.[0] || "Tài liệu gốc";
            const pubLabel = sb.publicationStatusLabel || formatPublicationStatus(sb.answerStatus);
            const pubUp = String(sb.answerStatus || "").toUpperCase();
            const pubTone = (pubUp.includes("INSUFFICIENT") || pubUp.includes("NOT_FOUND") || pubUp.includes("BLOCKED") || pubUp.includes("REFUSED")) ? "reject" : "support";
            const citeLabel = sb.hasCitationAudit ? `Kiểm toán: ${sb.citationCount} nguồn` : `${sb.citationCount} nguồn trích dẫn`;
            els.manuscriptMeta.innerHTML = `
              <span class="ams-mini-pill">Tài liệu: ${escapeHtml(truncate(docLabel, 38))}</span>
              <span class="ams-mini-pill support">✓ SUPPORT (${sb.supportCount})</span>
              ${sb.rejectCount > 0 ? `<span class="ams-mini-pill reject">✕ REJECT (${sb.rejectCount})</span>` : ""}
              <span class="ams-mini-pill highlight">${escapeHtml(citeLabel)}</span>
              ${pubLabel ? `<span class="ams-mini-pill ${pubTone}">Xuất bản: ${escapeHtml(pubLabel)}</span>` : ""}
              ${timelineIncomplete ? `<span class="ams-mini-pill">Timeline chưa nhận đủ sự kiện cuối</span>` : ""}
            `;
          }
          const reportHtml = renderReportHtmlForRun(runData) || `<p>Đã hoàn tất báo cáo học thuật.</p>`;
          if (els.typewriterBody) {
            els.typewriterBody.innerHTML = reportHtml;
            annotateCitationChipsState(targets, sb);
          }
          await ensureLivePdfMounted(runData, state.sessionMeta);
          state.hasStartedForRunId = runData.id;
          launchWriterTypewriter(gen, targets, { charsPerSecond: 112 });
        } else {
          // Not currently watching live -> prepare for lazy trace-driven replay when user opens Diễn hoạt PDF
          state.hasStartedForRunId = null;
          if (state.isVisible && !callbacks.isV2?.()) startChoreography({ skipToEnd: false });
        }
        return;
      }

      if (status === "failed" || status === "cancelled") {
        if (state.liveRunId !== runData.id) {
          state.ingestedEventsById.clear();
          state.liveAppliedSteps.clear();
          state.liveVisualAppliedSteps.clear();
          state.liveTaskStates.clear();
          state.liveFeedItems = [];
          state.liveRunId = runData.id;
        }
        const orderedFinal = ingestLiveEvents(runData, state.sessionMeta, { frame: options?.frame || null });
        for (const ev of orderedFinal) {
          await applyLiveStepEvent(ev, runData.live_progress || null);
        }
        stopLivePatrol();
        hideAllTheatreCursors();
        state.isLiveStreaming = false;
        state.pendingLiveRun = null;
        state.selectedRun = runData;
        state.storyboard = compileRunToStoryboard(runData, state.sessionMeta);
        populateRunSelect();
        if (els.manuscriptKicker) {
          els.manuscriptKicker.textContent = status === "cancelled"
            ? "Lượt nghiên cứu đã hủy • ĐÃ DỪNG"
            : "Lượt nghiên cứu gặp lỗi • ĐÃ DỪNG";
        }
        if (els.manuscriptMeta) {
          const docLabel = state.storyboard?.documents?.[0]
            || state.sessionMeta?.documents?.[0]?.title
            || state.sessionMeta?.documents?.[0]?.name
            || "Tài liệu đang chọn";
          els.manuscriptMeta.innerHTML = `
            <span class="ams-mini-pill">Tài liệu: ${escapeHtml(truncate(docLabel, 38))}</span>
            <span class="ams-mini-pill ${status === "cancelled" ? "reject" : "highlight"}">${status === "cancelled" ? "Đã hủy" : "Lỗi"}</span>
            ${timelineIncomplete ? `<span class="ams-mini-pill">Timeline chưa nhận đủ sự kiện cuối</span>` : ""}
          `;
        }
        const baseMsg = status === "cancelled"
          ? "Đã dừng lượt nghiên cứu theo yêu cầu."
          : (runData.error || "Lượt nghiên cứu gặp lỗi trong quá trình xử lý.");
        const msg = timelineIncomplete ? `${baseMsg} (Timeline chưa nhận đủ sự kiện cuối.)` : baseMsg;
        setStageRibbon(0, msg, true);
        renderLiveFeedBanner(msg, runData.live_progress?.stats || null);
      }
    }

    function populateRunSelect() {
      if (!els.runSelect) return;
      if (state.sessionRuns.length <= 1) {
        els.runSelect.style.display = "none";
        els.runSelect.innerHTML = "";
        return;
      }
      els.runSelect.style.display = "inline-block";
      els.runSelect.innerHTML = state.sessionRuns.map((r, idx) => {
        const q = truncate(r.question || r.query || `Lượt #${idx + 1}`, 32);
        const sel = state.selectedRun && r.id === state.selectedRun.id ? " selected" : "";
        return `<option value="${escapeHtml(r.id)}"${sel}>Lượt ${idx + 1}: ${escapeHtml(q)}</option>`;
      }).join("");
    }

    function showEmpty() {
      stopTheatre({ clearTypewriter: true });
      if (els.emptyState) els.emptyState.style.display = "flex";
      if (els.splitBody) els.splitBody.style.display = "none";
    }

    function setSessionRuns(runs = [], sessionMeta = {}, { selectRunId = null } = {}) {
      const nextRuns = Array.isArray(runs) ? runs.filter(Boolean) : [];
      if (state.isLiveStreaming && state.liveRunId) {
        // Never interrupt an active live stream when sidebar history refreshes!
        const liveMatch = nextRuns.find(r => r.id === state.liveRunId);
        if (liveMatch) {
          state.sessionRuns = nextRuns;
          if (sessionMeta && Object.keys(sessionMeta).length) state.sessionMeta = sessionMeta;
          populateRunSelect();
          return;
        }
      }
      state.sessionRuns = nextRuns;
      state.sessionMeta = sessionMeta || {};
      if (state.sessionRuns.length === 0) {
        stopLivePatrol();
        state.isLiveStreaming = false;
        state.liveRunId = null;
        state.selectedRun = null;
        state.storyboard = null;
        state.hasStartedForRunId = null;
        populateRunSelect();
        showEmpty();
        return;
      }
      const chosen = (selectRunId && state.sessionRuns.find(r => r.id === selectRunId))
        || state.sessionRuns[state.sessionRuns.length - 1];
      const chosenStatus = String(chosen?.status || "").toLowerCase();
      if (chosenStatus === "processing" || chosenStatus === "queued" || chosenStatus === "pending") {
        onLiveRunUpdate(chosen, state.sessionMeta);
        return;
      }
      const runChanged = !state.selectedRun || state.selectedRun.id !== chosen.id;
      state.selectedRun = chosen;
      state.storyboard = compileRunToStoryboard(chosen, state.sessionMeta);
      populateRunSelect();

      if (els.emptyState) els.emptyState.style.display = "none";
      if (els.splitBody) els.splitBody.style.display = "grid";

      if (!callbacks.isV2?.() && state.isVisible && (runChanged || state.hasStartedForRunId !== chosen.id)) {
        startChoreography({ skipToEnd: false });
      }
    }

    function setVisible(visible) {
      state.isVisible = Boolean(visible);
      if (els.root) els.root.setAttribute("aria-hidden", visible ? "false" : "true");
      if (callbacks.isV2?.()) {
        if (visible) projectWorkspace(callbacks.session?.getFrame(), true);
        else {
          projectedKey = "";
          projectionId++;
          cancelPendingEffects();
        }
        return;
      }
      if (visible) {
        if (state.isLiveStreaming && (state.pendingLiveRun || state.selectedRun)) {
          const liveRun = state.pendingLiveRun || state.selectedRun;
          state.selectedRun = liveRun;
          if (els.emptyState) els.emptyState.style.display = "none";
          if (els.splitBody) els.splitBody.style.display = "grid";
          renderTheatre(liveRun);
          return;
        }
        if (!state.selectedRun) {
          showEmpty();
          return;
        }
        if (els.emptyState) els.emptyState.style.display = "none";
        if (els.splitBody) els.splitBody.style.display = "grid";
        if (state.hasStartedForRunId !== state.selectedRun.id) {
          requestAnimationFrame(() => startChoreography({ skipToEnd: false }));
        } else if (state.typewriter && state.typewriter.isPaused()) {
          state.typewriter.resume();
        }
      } else {
        if (state.typewriter && !state.typewriter.isDone()) {
          state.typewriter.pause();
        }
        // Pause background animations & live patrol timers unconditionally while hidden (Lỗi 9)
        stopLivePatrol();
        const hadPendingPhases = state.pendingPhaseTasks.length > 0 && !state.typewriter;
        clearTimers();
        cancelAllCursorAnims();
        // If user switched tabs away during Phases 1–4 before typewriter started, allow clean restart on return!
        if (!state.isLiveStreaming) {
          if (hadPendingPhases) {
            state.hasStartedForRunId = null;
          }
        }
      }
    }

    function reset() {
      stopLivePatrol();
      state.isLiveStreaming = false;
      state.liveRunId = null;
      state.pendingLiveRun = null;
      state.livePdfDocForRunId = null;
      state.livePdfPromise = null;
      state.liveAppliedSteps.clear();
      state.liveVisualAppliedSteps.clear();
      state.liveTaskStates.clear();
      state.ingestedEventsById.clear();
      state.ingestedClaimVerifications = [];
      state.pdfMountSeq += 1;
      state.pendingPdfMount = null;
      state.renderGenerationId += 1;
      state.liveFeedItems = [];
      state.liveMotionState = null;
      state.sessionRuns = [];
      state.sessionMeta = {};
      state.selectedRun = null;
      state.storyboard = null;
      state.hasStartedForRunId = null;
      state.followAgent = "auto";
      state.citeFilter = "all";
      syncAgentBarFollowState();
      populateRunSelect();
      populatePdfDocSelect(null, {}, []);
      showEmpty();
    }

    if (els.pdfScroll) {
      const manualPdf = () => {
        if (state.cancelPdfScroll) { state.cancelPdfScroll(); state.cancelPdfScroll = null; }
        state.userScrolledPdf = true;
      };
      els.pdfScroll.addEventListener("wheel", manualPdf, { passive: true });
      els.pdfScroll.addEventListener("touchstart", manualPdf, { passive: true });
      els.pdfScroll.addEventListener("pointerdown", manualPdf, { passive: true });
      els.pdfScroll.addEventListener("scroll", () => {
        if (state.scrollSyncRaf || !state.pdfDoc) return;
        state.scrollSyncRaf = requestAnimationFrame(() => {
          state.scrollSyncRaf = 0;
          const midY = els.pdfScroll.scrollTop + els.pdfScroll.clientHeight * 0.34;
          let bestPage = state.currentPage;
          let bestDist = Infinity;
          state.pageSlots.forEach((slot, pNo) => {
            const top = slot.wrapper.offsetTop;
            const bottom = top + slot.wrapper.offsetHeight;
            if (midY >= top && midY <= bottom) {
              bestPage = pNo;
              bestDist = -1;
            } else if (bestDist >= 0) {
              const d = Math.min(Math.abs(midY - top), Math.abs(midY - bottom));
              if (d < bestDist) { bestDist = d; bestPage = pNo; }
            }
          });
          if (bestPage !== state.currentPage) updatePageIndicator(bestPage);
          refreshSpatialAwareness();
        });
      }, { passive: true });
    }
    if (els.layoutDetailBtn) {
      els.layoutDetailBtn.addEventListener("click", () => setPdfLayout("detail"));
    }
    if (els.layoutOverviewBtn) {
      els.layoutOverviewBtn.addEventListener("click", () => setPdfLayout("overview"));
    }
    if (els.agentBar) {
      els.agentBar.querySelectorAll(".theatre-agent-chip").forEach((chip) => {
        chip.addEventListener("click", () => {
          setFollowAgent(chip.dataset.followAgent || "auto");
        });
      });
    }
    if (els.reportScroll) {
      const manualRep = () => { state.userScrolledReport = true; };
      els.reportScroll.addEventListener("wheel", manualRep, { passive: true });
      els.reportScroll.addEventListener("touchstart", manualRep, { passive: true });
    }
    function cancelPendingEffects() {
      state.choreoGen += 1;
      state.renderGenerationId += 1;
      stopLivePatrol();
      clearTimers();
      cancelAllCursorAnims();
      if (state.cancelPdfScroll) {
        try { state.cancelPdfScroll(); } catch (_) {}
        state.cancelPdfScroll = null;
      }
      if (state.typewriter && typeof state.typewriter.stop === "function") {
        try { state.typewriter.stop(); } catch (_) {}
      } else if (state.typewriter && typeof state.typewriter.pause === "function") {
        try { state.typewriter.pause(); } catch (_) {}
      }
    }

    // Only a projected frame may drive V2. A poll for a different run cannot replace the viewed PDF.
    let projectionId = 0;
    let projectedKey = "";
    let projectedRun = null;
    let lastProjectedStep = { runId: null, stepIndex: -1 };

    function resolveStepTargetDocId(frame) {
      const curEv = frame?.currentEvent || frame?.latestAcceptedEvent || null;
      const curRefs = Array.isArray(curEv?.evidence_refs) ? curEv.evidence_refs : [];
      for (const r of curRefs) {
        const did = r?.catalog_id || r?.document_id || r?.doc_id || r?.docId || null;
        if (did) return String(did);
      }
      if (curEv?.location_ref?.document_id) return String(curEv.location_ref.document_id);
      if (curEv?.document_id) return String(curEv.document_id);
      const evs = Array.isArray(frame?.evidence) ? frame.evidence : [];
      for (let i = evs.length - 1; i >= 0; i--) {
        if (evs[i]?.document_id) return String(evs[i].document_id);
      }
      return null;
    }

    async function projectWorkspace(frame, force = false) {
      if (!callbacks.isV2?.() || !state.isVisible) return;
      const key = JSON.stringify([
        frame?.runId,
        frame?.playhead,
        frame?.currentEvent?.event_id,
        frame?.evidence?.length,
        frame?.kpi?.verifiedCount,
        frame?.kpi?.rejectedCount,
        frame?.kpi?.citedCount,
        frame?.activeRoles,
      ]);
      if (!force && key === projectedKey) return;
      projectedKey = key;
      const seq = ++projectionId;
      const run = state.sessionRuns.find(r => r.id === frame?.runId) || { id: frame?.runId };
      if (!run.id) { showEmpty(); return; }
      if (state.selectedRun?.id !== run.id) {
        state.userScrolledPdf = false;
      }
      state.selectedRun = run;
      const documents = (frame.documents || []).map(doc => {
        const pinned = (frame.evidence || []).find(e => e.document_id === doc.id && e.document_sha256);
        return { ...doc, document_sha256: doc.document_sha256 || pinned?.document_sha256 };
      });
      state.sessionMeta = { ...state.sessionMeta, documents };
      if (els.emptyState) els.emptyState.style.display = "none";
      if (els.splitBody) els.splitBody.style.display = "grid";
      if (els.typewriterBody) els.typewriterBody.replaceChildren();
      const stack = els.pdfStack;
      const notice = document.getElementById("rdmPdfNotice");
      try {
        const desiredDocId = resolveStepTargetDocId(frame);
        const desiredDocObj = desiredDocId
          ? (documents.find(d => String(d.id) === String(desiredDocId)) ||
             documents.find(d => targetDocMatchesMounted(desiredDocId, d.id, d.name || d.title)))
          : null;
        const versionKey = JSON.stringify([run.id, documents.map(doc => [doc.id, doc.document_sha256])]);
        const needInitialMount = projectedRun !== versionKey || !isMountedPdfReady();
        const needDocSwitch = Boolean(
          !needInitialMount &&
          !state.userPinnedDocId &&
          desiredDocObj &&
          state.mountedDocId &&
          !targetDocMatchesMounted(desiredDocObj.id, state.mountedDocId, state.mountedDocName, desiredDocObj.name || desiredDocObj.title)
        );
        if (needInitialMount || needDocSwitch) {
          cancelPendingEffects();
          if (needInitialMount) {
            if (stack) stack.style.visibility = "hidden";
            if (notice) notice.textContent = "Đang tải tài liệu…";
          }
          const info = await loadPdfForRun(run, state.sessionMeta, desiredDocObj ? desiredDocObj.id : null);
          if (seq !== projectionId) return;
          if (!info?.pdfDoc) throw new Error("missing PDF");
          await mountTheatrePdf(info.pdfDoc, info.docName, { docId: info.docId });
          if (seq !== projectionId) return;
          projectedRun = versionKey;
          populatePdfDocSelect(run, state.sessionMeta, frame.evidence);
        }
        if (stack) stack.style.visibility = "";
        if (notice) notice.textContent = "";
        await applyProjectedFrame(frame);
      } catch (err) {
        if (seq !== projectionId) return;
        projectedRun = null;
        if (notice) notice.textContent = "Không thể mở PDF của phiên này. Bạn vẫn có thể xem nhật ký và báo cáo.";
        if (els.pdfDocName) els.pdfDocName.textContent = "Chưa mở được tài liệu";
        if (stack) stack.style.visibility = "hidden";
        console.warn("[ResearchDesk] PDF projection", err);
      }
    }
    callbacks.session?.subscribe?.(frame => projectWorkspace(frame));

    async function applyProjectedFrame(frame, meta = {}) {
      if (!frame || typeof frame !== "object") return;
      const isForwardStep = !meta.forceRepaint && (
        frame.runId === lastProjectedStep.runId &&
        frame.stepIndex > lastProjectedStep.stepIndex &&
        frame.stepIndex <= lastProjectedStep.stepIndex + 2
      );
      const isForwardAnimated = !staticProjection() && (
        isForwardStep ||
        (frame.runId !== lastProjectedStep.runId && frame.stepIndex === 0)
      );
      lastProjectedStep = { runId: frame.runId || null, stepIndex: Number(frame.stepIndex ?? 0) };

      cancelPendingEffects();

      // Clear extract overlays before painting projection up to frame.stepIndex (A07 anti-leak)!
      // During forward step-by-step playback, keep prior specialist cursors visible in `is-copilot` mode
      // so cursors glide smoothly from their previous page/coords like Figma multiplayer instead of vanishing!
      state.pageSlots.forEach((slot) => {
        if (slot && slot.extractLayer) slot.extractLayer.innerHTML = "";
      });
      state.renderedClusters.clear();
      state.activeExtractions.clear();
      state.highlightedPages.clear();
      if (!isForwardStep) {
        hideAllTheatreCursors();
      } else {
        demoteActiveCursorsToCopilot(null);
      }

      // V2 renders its report from the projected session. Keep the legacy typewriter empty.
      if (els.typewriterBody) els.typewriterBody.innerHTML = "";

      const curEv = frame.currentEvent || frame.latestAcceptedEvent || null;
      const curRoleRaw = String(curEv?.role || frame.activeRoles?.[0] || "supervisor").toLowerCase();
      const roleKey = THEATRE_CURSORS[curRoleRaw] ? curRoleRaw : "supervisor";
      const isSpecialistActor = Boolean(THEATRE_CURSORS[curRoleRaw]);
      const curActionLow = String(curEv?.action || "").toLowerCase();
      setStageRibbon(
        roleToTheatreStageIdx(roleKey),
        curEv?.detail || curEv?.title || `Bước ${(frame.stepIndex ?? 0) + 1}/${frame.allEventCount ?? 0}`,
        Boolean(frame.isTerminal)
      );

      if (!state.pdfDoc || !state.isVisible) return;

      const navToken = beginNavigationToken();
      const evList = Array.isArray(frame.evidence) ? frame.evidence : [];
      const sameDocEvidence = evList.filter((item) => {
        if (!item || !item.page) return false;
        const itemDocRef = item.catalog_id || item.document_id || null;
        if (itemDocRef) {
          const doc = state.sessionMeta.documents?.find(d => d.id === itemDocRef);
          if (item.document_sha256 && doc?.document_sha256 && doc.document_sha256 !== item.document_sha256) return false;
        }
        return targetDocMatchesMounted(itemDocRef, state.mountedDocId, state.mountedDocName, item.doc_name);
      });

      const curSeq = Number(curEv?.sequence ?? -1);
      const curEvRefs = Array.isArray(curEv?.evidence_refs) ? curEv.evidence_refs : [];
      const refSigOf = (obj) => {
        if (!obj || typeof obj !== "object") return "";
        const pg = Number(obj.page ?? obj.page_no ?? 0) || 0;
        const q = String(obj.quote || obj.text || "").trim().toLowerCase().replace(/\s+/g, " ").slice(0, 56);
        const bb = Array.isArray(obj.bbox) && obj.bbox.length >= 4
          ? obj.bbox.slice(0, 4).map(v => Math.round(Number(v) || 0)).join(",")
          : "";
        return pg && (q || bb) ? `${pg}|${q}|${bb}` : "";
      };
      const curEvRefIds = new Set();
      const curEvRankById = new Map();
      const curEvRankBySig = new Map();
      curEvRefs.forEach((r, idx) => {
        if (!r || typeof r !== "object") return;
        for (const id of [r.evidence_id, r.id, r.source_unit_id]) {
          if (id) {
            const k = String(id);
            curEvRefIds.add(k);
            if (!curEvRankById.has(k)) curEvRankById.set(k, idx);
          }
        }
        const sig = refSigOf(r);
        if (sig && !curEvRankBySig.has(sig)) curEvRankBySig.set(sig, idx);
      });
      // Include evidence IDs touched by Fact-Checker NLI verdicts on THIS step!
      if (Array.isArray(curEv?.claim_verifications)) {
        for (const cv of curEv.claim_verifications) {
          for (const er of (Array.isArray(cv?.evidence_results) ? cv.evidence_results : [])) {
            if (er?.evidence_id) curEvRefIds.add(String(er.evidence_id));
            if (er?.source_unit_id) curEvRefIds.add(String(er.source_unit_id));
          }
        }
      }
      for (const id of [
        ...(Array.isArray(curEv?.verified_evidence_ids) ? curEv.verified_evidence_ids : []),
        ...(Array.isArray(curEv?.rejected_evidence_ids) ? curEv.rejected_evidence_ids : []),
        ...(Array.isArray(curEv?.verified_unit_ids) ? curEv.verified_unit_ids : []),
        ...(Array.isArray(curEv?.rejected_unit_ids) ? curEv.rejected_unit_ids : []),
      ]) {
        if (id) curEvRefIds.add(String(id));
      }

      // Determine which matched evidence items are actively touched on THIS step, preserving backend relevance rank!
      // NEVER place a fake Supervisor cursor, and NEVER misclassify Fact-Checker/Summarizer as Reader figure_reading!
      const isFigureReadingStep = curRoleRaw === "reader" && (
        curActionLow === "figure_reading" ||
        (curEvRefs.length > 0 && curEvRefs.every(r => r && r.unit_type === "figure"))
      );
      const activeRankByIdx = new Map();
      sameDocEvidence.forEach((item, i) => {
        let rank = Infinity;
        if (item.evidence_id && curEvRankById.has(String(item.evidence_id))) {
          rank = Math.min(rank, curEvRankById.get(String(item.evidence_id)));
        }
        if (item.source_unit_id && curEvRankById.has(String(item.source_unit_id))) {
          rank = Math.min(rank, curEvRankById.get(String(item.source_unit_id)));
        }
        const sig = refSigOf(item);
        if (sig && curEvRankBySig.has(sig)) {
          rank = Math.min(rank, curEvRankBySig.get(sig));
        }
        if (rank === Infinity) {
          const directMatch = Boolean(
            (curSeq > 0 && item.first_sequence === curSeq) ||
            (item.evidence_id && curEvRefIds.has(String(item.evidence_id))) ||
            (item.source_unit_id && curEvRefIds.has(String(item.source_unit_id)))
          );
          if (directMatch) rank = 100 + i;
        }
        if (rank < Infinity) activeRankByIdx.set(i, rank);
      });

      // For specialist synthesis/verification/writing/Round-2 reader steps whose trace doesn't re-list refs,
      // point the specialist cursor cleanly onto the real matched evidence spans already on this PDF.
      if (activeRankByIdx.size === 0 && isSpecialistActor && sameDocEvidence.length > 0 && !isFigureReadingStep) {
        if (curRoleRaw === "writer") {
          const citedIdxs = sameDocEvidence.map((it, i) => (it.is_cited ? i : -1)).filter(i => i >= 0);
          const verifiedIdxs = sameDocEvidence.map((it, i) => (it.verification_state === "verified" ? i : -1)).filter(i => i >= 0);
          const pick = citedIdxs.length > 0 ? citedIdxs : (verifiedIdxs.length > 0 ? verifiedIdxs : [0]);
          pick.slice(0, 2).forEach((idx, r) => activeRankByIdx.set(idx, r));
        } else if (curRoleRaw === "fact_checker" || curRoleRaw === "summarizer" || (curRoleRaw === "reader" && Number(curEv?.round_index || 0) >= 0)) {
          const textIdxs = sameDocEvidence.map((it, i) => (it.unit_type !== "figure" ? i : -1)).filter(i => i >= 0);
          const pick = textIdxs.length > 0 ? textIdxs : [0];
          pick.slice(0, 2).forEach((idx, r) => activeRankByIdx.set(idx, r));
        }
      }

      // Order processing:
      // 1) Background (inactive) evidence items painted silently first (instant, showPointer=false)
      // 2) Active items painted in priority order (highest-ranked FIRST — preferring real figureBox on figure_reading,
      //    and equation/verified text on reader/fact_checker/writer!). The FIRST active item that ACTUALLY locates
      //    on the PDF gets the primary animated cursor sweep + smooth camera scroll!
      const normalizedTargets = sameDocEvidence.map(item => ({ ...normalizeLiveTarget(item), key: item.key }));
      const inactiveOrder = [];
      const activeOrder = [];
      sameDocEvidence.forEach((item, i) => {
        if (activeRankByIdx.has(i)) activeOrder.push(i);
        else inactiveOrder.push(i);
      });
      activeOrder.sort((a, b) => {
        const ta = normalizedTargets[a];
        const tb = normalizedTargets[b];
        const ia = sameDocEvidence[a];
        const ib = sameDocEvidence[b];
        if (isFigureReadingStep) {
          const aHasFig = ta.figureBox ? 0 : 1;
          const bHasFig = tb.figureBox ? 0 : 1;
          if (aHasFig !== bHasFig) return aHasFig - bHasFig;
        } else if (curRoleRaw === "fact_checker" || curRoleRaw === "writer" || curRoleRaw === "summarizer") {
          // Prefer genuine text/equation claims over raw chart/caption items when both are in evidence_refs
          const aNonFig = ia.unit_type !== "figure" ? 0 : 1;
          const bNonFig = ib.unit_type !== "figure" ? 0 : 1;
          if (aNonFig !== bNonFig) return aNonFig - bNonFig;
        }
        return (activeRankByIdx.get(a) ?? 999) - (activeRankByIdx.get(b) ?? 999);
      });

      const orderedIndices = [...inactiveOrder, ...activeOrder];
      const pointerClaimedByActor = new Set();
      let scrolledThisFrame = false;
      let locatedActiveMatch = false;
      const unlocatedFigurePages = [];

      for (const i of orderedIndices) {
        const item = sameDocEvidence[i];
        const liveTarget = normalizedTargets[i];
        const ownerRole = item.origin_role || item.role || "reader";
        const safeOwner = THEATRE_CURSORS[ownerRole] ? ownerRole : "reader";
        const isCurrentStepItem = activeRankByIdx.has(i);
        const actor = isCurrentStepItem && isSpecialistActor ? curRoleRaw : safeOwner;
        const canClaimPrimary = Boolean(
          isCurrentStepItem &&
          isSpecialistActor &&
          THEATRE_CURSORS[actor] &&
          !pointerClaimedByActor.has(actor)
        );
        const animateThis = Boolean(isForwardAnimated && canClaimPrimary);
        const shouldScrollHere = Boolean(canClaimPrimary && !scrolledThisFrame && shouldCameraFollow(actor, true));

        const actorMeta = THEATRE_CURSORS[actor] || THEATRE_CURSORS.reader;
        const actionLabel = curRoleRaw === "fact_checker" && canClaimPrimary
          ? (item.verification_state === "rejected" ? `✕ NLI Mâu thuẫn · Tr.${item.page}` : `✓ Đối soát NLI · Tr.${item.page}`)
          : (curRoleRaw === "writer" && canClaimPrimary
              ? `Kiểm toán trích dẫn · Tr.${item.page}`
              : (curRoleRaw === "summarizer" && canClaimPrimary
                  ? `Tổng hợp luận điểm · Tr.${item.page}`
                  : (curRoleRaw === "reader" && canClaimPrimary
                      ? (liveTarget.figureBox ? `Đọc hiểu Hình/Biểu đồ · Tr.${item.page}` : `Đọc hiểu & trích xuất · Tr.${item.page}`)
                      : `${actorMeta.short} · Nguồn Tr.${item.page}`)));

        const rec = await extractAndSweepTarget({
          agentKey: actor,
          showPointer: canClaimPrimary,
          target: liveTarget,
          tone: item.verification_state === "rejected"
            ? "amber"
            : (item.verification_state === "verified" ? "green" : roleToTone(canClaimPrimary ? actor : safeOwner)),
          actionText: actionLabel,
          tagText: `${actorMeta.short} · Tr.${item.page}`,
          keepPrevious: true,
          autoScroll: shouldScrollHere,
          instant: !animateThis,
          clusterKey: `proj_${frame.stepIndex}_${item.evidence_id || item.source_unit_id || i}`,
          navToken,
          allowDocSwitch: false,
        });
        if (!isNavigationTokenValid(navToken)) return;
        if (rec) {
          if (canClaimPrimary) {
            pointerClaimedByActor.add(actor);
          }
          if (shouldScrollHere) scrolledThisFrame = true;
          if (isCurrentStepItem) {
            locatedActiveMatch = true;
            markActivePdfPage(item.page);
          }
          if (item.verification_state === "verified" || item.verification_state === "rejected") {
            attachMarginNoteToCluster(
              rec,
              item.verification_state,
              item.rationale || (item.verification_state === "verified" ? "NLI Xác minh" : "NLI Bác bỏ")
            );
          }
        } else if (isCurrentStepItem && item.unit_type === "figure" && Number.isSafeInteger(Number(item.page))) {
          unlocatedFigurePages.push(Number(item.page));
        }
      }

      // Handle Figure reading steps with real page numbers (e.g. Page 4 & Page 55) that lack PDF bbox:
      // smoothly scroll & glide Reader's cursor across the real figure caption/page WITHOUT drawing any fake box!
      if (!locatedActiveMatch && isSpecialistActor && isFigureReadingStep) {
        const figPages = Array.from(new Set([
          ...unlocatedFigurePages,
          ...curEvRefs.filter(r => r && Number.isSafeInteger(Number(r.page))).map(r => Number(r.page)),
          ...(Array.isArray(curEv?.pages) ? curEv.pages.map(Number) : []),
        ].filter(p => Number.isSafeInteger(p) && p >= 1 && p <= state.pdfDoc.numPages)));

        if (figPages.length > 0) {
          const pFirst = figPages[0];
          await openLocationWithoutHighlight({
            docId: state.mountedDocId,
            page: pFirst,
            roleKey: curRoleRaw,
            actionText: `Đọc hiểu Figure · Trang ${pFirst}`,
            isFigure: true,
            queryText: frame.question || curEv?.detail || "",
            autoScroll: true,
            navToken,
          });
          if (!isNavigationTokenValid(navToken)) return;
          locatedActiveMatch = true;

          // During active playback, if a figure_reading step inspects a 2nd real page (e.g. Page 55), smoothly glide there too!
          if (isForwardAnimated && figPages.length > 1) {
            const pSecond = figPages[1];
            const gen = navToken.choreoGen;
            const tid = setTimeout(() => {
              if (gen !== state.choreoGen || !isNavigationTokenValid(navToken) || !state.isVisible) return;
              openLocationWithoutHighlight({
                docId: state.mountedDocId,
                page: pSecond,
                roleKey: curRoleRaw,
                actionText: `Đọc hiểu Figure · Trang ${pSecond}`,
                isFigure: true,
                queryText: frame.question || curEv?.detail || "",
                autoScroll: true,
                navToken,
              });
            }, Math.round(740 / Math.max(0.6, state.speed)));
            state.timers.push(tid);
          }
        }
      }

      // Handle specialist steps with explicit page location_ref / pages / Scout on Page 1 (ZERO fake highlight box — D06!)
      if (!locatedActiveMatch && isSpecialistActor) {
        const loc = curEv?.location_ref || curEv;
        const rawPage = Number(loc?.page ?? loc?.page_no ?? (Array.isArray(curEv?.pages) ? curEv.pages[0] : NaN));
        const fallbackPage = curRoleRaw === "scout" ? 1 : rawPage;
        const locMatchesMounted = !loc?.document_id || targetDocMatchesMounted(loc.document_id, state.mountedDocId, state.mountedDocName, loc.doc_name);
        if (locMatchesMounted && Number.isSafeInteger(fallbackPage) && fallbackPage > 0 && fallbackPage <= state.pdfDoc.numPages) {
          const locAction = curRoleRaw === "scout"
            ? `Định vị cấu trúc · Trang ${fallbackPage}`
            : (curRoleRaw === "retrieval"
                ? (Number(curEv?.round_index || 0) > 0 ? `Mở rộng truy hồi · Trang ${fallbackPage}` : `Truy hồi đa nhánh · Trang ${fallbackPage}`)
                : `${THEATRE_CURSORS[curRoleRaw].short} · Trang ${fallbackPage}`);
          await openLocationWithoutHighlight({
            docId: loc?.document_id || state.mountedDocId,
            page: fallbackPage,
            roleKey: curRoleRaw,
            actionText: locAction,
            isFigure: false,
            queryText: frame.question || curEv?.detail || "",
            autoScroll: true,
            navToken,
          });
          if (!isNavigationTokenValid(navToken)) return;
        }
      }

      resyncAllTheatreCursors();
      refreshSpatialAwareness();
    }

    // Debounced ResizeObserver on PDF stack so zoom/resize resyncs cursors cleanly without re-running sweeps!
    let theatreResizeRaf = 0;
    if (typeof ResizeObserver !== "undefined" && els.pdfStack) {
      state.pdfResizeObserver = new ResizeObserver(() => {
        if (!state.isVisible || !state.pdfDoc) return;
        if (theatreResizeRaf) cancelAnimationFrame(theatreResizeRaf);
        theatreResizeRaf = requestAnimationFrame(() => {
          theatreResizeRaf = 0;
          if (!state.isVisible || !state.pdfDoc) return;
          resyncAllTheatreCursors();
          refreshSpatialAwareness();
        });
      });
      state.pdfResizeObserver.observe(els.pdfStack);
    }

    if (els.backBtn) els.backBtn.addEventListener("click", () => onRequestResearchView());
    if (els.replayBtn) {
      els.replayBtn.addEventListener("click", () => {
        const pb = typeof callbacks.getPlayback === "function" ? callbacks.getPlayback() : null;
        if (pb && typeof pb.seek === "function" && typeof pb.resume === "function" && typeof callbacks.isV2 === "function" && callbacks.isV2()) {
          pb.seek(0);
          pb.resume();
          return;
        }
        if (state.selectedRun) startChoreography({ skipToEnd: false });
      });
    }
    if (els.skipBtn) {
      els.skipBtn.addEventListener("click", () => {
        const pb = typeof callbacks.getPlayback === "function" ? callbacks.getPlayback() : null;
        if (pb && typeof pb.goLive === "function" && typeof callbacks.isV2 === "function" && callbacks.isV2()) {
          pb.goLive();
          return;
        }
        if (state.typewriter && !state.typewriter.isDone()) {
          clearTimers();
          state.typewriter.skip();
        } else if (state.selectedRun) {
          startChoreography({ skipToEnd: true });
        }
      });
    }
    if (els.pauseBtn) {
      els.pauseBtn.addEventListener("click", () => {
        const pb = typeof callbacks.getPlayback === "function" ? callbacks.getPlayback() : null;
        if (pb && typeof pb.pause === "function" && typeof pb.resume === "function" && typeof callbacks.isV2 === "function" && callbacks.isV2()) {
          const st = pb.getState();
          if (st.isPlaying) pb.pause();
          else pb.resume();
          return;
        }
        const hasPendingPhases = state.pendingPhaseTasks.length > 0;
        const hasActiveTypewriter = Boolean(state.typewriter && !state.typewriter.isDone());
        if (!hasPendingPhases && !hasActiveTypewriter) return;
        if (state.paused || (hasActiveTypewriter && state.typewriter.isPaused())) {
          resumeTheatre();
        } else {
          pauseTheatre();
        }
      });
    }
    if (els.runSelect) {
      els.runSelect.addEventListener("change", () => {
        const found = state.sessionRuns.find(r => r.id === els.runSelect.value);
        if (found) {
          state.selectedRun = found;
          state.storyboard = compileRunToStoryboard(found, state.sessionMeta);
          if (callbacks.session && typeof callbacks.session.setViewingRun === "function") {
            callbacks.session.setViewingRun(found.id, found, state.sessionMeta);
          }
          if (!(typeof callbacks.isV2 === "function" && callbacks.isV2())) {
            startChoreography({ skipToEnd: false });
          }
        }
      });
    }
    document.querySelectorAll(".theatre-speed-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const sp = parseFloat(btn.dataset.theatreSpeed || "1") || 1;
        state.speed = sp;
        document.querySelectorAll(".theatre-speed-btn").forEach(b => b.classList.toggle("active", b === btn));
        const pb = typeof callbacks.getPlayback === "function" ? callbacks.getPlayback() : null;
        if (pb && typeof pb.setSpeed === "function" && typeof callbacks.isV2 === "function" && callbacks.isV2()) {
          pb.setSpeed(sp);
        }
      });
    });
    if (els.pdfPrevBtn) {
      els.pdfPrevBtn.addEventListener("click", () => {
        if (!state.pdfDoc) return;
        state.userScrolledPdf = false;
        const p = Math.max(1, state.currentPage - 1);
        const slot = state.pageSlots.get(p);
        if (slot && els.pdfScroll) {
          updatePageIndicator(p);
          ensureTheatrePageRendered(p, state.pdfJobId);
          smoothScrollTo(els.pdfScroll, Math.max(0, slot.wrapper.offsetTop - 12), 450);
        }
      });
    }
    if (els.pdfNextBtn) {
      els.pdfNextBtn.addEventListener("click", () => {
        if (!state.pdfDoc) return;
        state.userScrolledPdf = false;
        const p = Math.min(state.pdfDoc.numPages, state.currentPage + 1);
        const slot = state.pageSlots.get(p);
        if (slot && els.pdfScroll) {
          updatePageIndicator(p);
          ensureTheatrePageRendered(p, state.pdfJobId);
          smoothScrollTo(els.pdfScroll, Math.max(0, slot.wrapper.offsetTop - 12), 450);
        }
      });
    }
    if (els.pdfZoomInBtn) {
      els.pdfZoomInBtn.addEventListener("click", async () => {
        if (!state.pdfDoc) return;
        const prevScale = state.pdfScale || 1;
        state.pdfScale = Math.min(1.85, Math.round((state.pdfScale + 0.15) * 100) / 100);
        cancelAllCursorAnims();
        await mountTheatrePdf(state.pdfDoc, els.pdfDocName?.textContent, { forceRebuild: true });
        rescaleCursorAnchors(state.pdfScale / prevScale);
        await repaintActiveExtractionsAtCurrentScale();
        resyncAllTheatreCursors();
      });
    }
    if (els.pdfZoomOutBtn) {
      els.pdfZoomOutBtn.addEventListener("click", async () => {
        if (!state.pdfDoc) return;
        const prevScale = state.pdfScale || 1;
        const minScale = state.pdfLayout === "overview" ? 0.36 : 0.6;
        state.pdfScale = Math.max(minScale, Math.round((state.pdfScale - 0.15) * 100) / 100);
        cancelAllCursorAnims();
        await mountTheatrePdf(state.pdfDoc, els.pdfDocName?.textContent, { forceRebuild: true });
        rescaleCursorAnchors(state.pdfScale / prevScale);
        await repaintActiveExtractionsAtCurrentScale();
        resyncAllTheatreCursors();
      });
    }

    if (els.pdfDocSelect) {
      els.pdfDocSelect.addEventListener("change", async () => {
        const chosenId = els.pdfDocSelect.value;
        if (!chosenId || !state.selectedRun) return;
        const navToken = beginNavigationToken();
        try {
          const switched = await loadPdfForRun(state.selectedRun, state.sessionMeta, chosenId);
          if (!isNavigationTokenValid(navToken)) return;
          if (switched && switched.pdfDoc) {
            await mountTheatrePdf(switched.pdfDoc, switched.docName || chosenId, {
              docId: switched.docId || chosenId,
              navToken,
            });
            if (callbacks.isV2?.()) await projectWorkspace(callbacks.session.getFrame(), true);
          }
        } catch (_) {}
      });
    }
    if (els.citeFilterBar) {
      els.citeFilterBar.querySelectorAll("[data-cite-filter]").forEach((btn) => {
        btn.addEventListener("click", () => {
          applyCitationFilter(btn.dataset.citeFilter || "all");
        });
      });
    }

    return {
      setSessionRuns,
      onLiveRunStart,
      onLiveRunUpdate,
      ingestLiveEvents,
      renderTheatre,
      applyCitationFilter,
      markClusterState,
      extractAndSweepTarget,
      cancelPendingEffects,
      applyProjectedFrame,
      resyncAllTheatreCursors,
      setPdfLayout,
      resetManualScroll: () => {
        state.userScrolledPdf = false;
        state.followAgent = "auto";
        syncAgentBarFollowState();
      },
      getDebugState: () => ({
        isVisible: state.isVisible,
        isLiveStreaming: state.isLiveStreaming,
        mountedDocId: state.mountedDocId,
        mountedDocName: state.mountedDocName,
        stageIdx: state.stageIdx,
        stageText: state.stageText,
        bannerHeadline: state.lastBannerHeadline,
        liveWaitingRole: state.liveWaitingRole,
        agentPresence: Object.fromEntries(state.agentPresence.entries()),
        currentPage: state.currentPage,
        renderedPages: Array.from(state.pageSlots.values()).filter(s => s.rendered).map(s => s.pageNo),
        renderGenerationId: state.renderGenerationId,
        ingestedEventCount: state.ingestedEventsById.size,
        ingestedEvents: Array.from(state.ingestedEventsById.values()).sort(
          (a, b) => Number(a.sequence ?? 0) - Number(b.sequence ?? 0)
        ),
        liveFeedItems: state.liveFeedItems.slice(),
        timelineRows: state.liveMotionState?.timelineRows || [],
        runningTasks: state.liveMotionState?.runningTasks || [],
        activeRoles: state.liveMotionState?.activeRoles || [],
        liveMotionState: state.liveMotionState,
        renderedClusters: state.renderedClusters,
        activeExtractions: state.activeExtractions,
        availableDocs: state.availableDocs,
        citeFilter: state.citeFilter,
      }),
      openRun: (runData, sessionMeta = {}) => {
        if (!runData) return;
        if (sessionMeta && Object.keys(sessionMeta).length > 0) state.sessionMeta = sessionMeta;
        const status = String(runData.status || "").toLowerCase();
        if (status === "processing" || status === "queued" || status === "pending") {
          onLiveRunUpdate(runData, state.sessionMeta);
          return;
        }
        stopLivePatrol();
        state.isLiveStreaming = false;
        const idx = state.sessionRuns.findIndex(r => r.id === runData.id);
        if (idx >= 0) state.sessionRuns[idx] = runData;
        else state.sessionRuns.push(runData);
        state.selectedRun = runData;
        state.storyboard = compileRunToStoryboard(runData, state.sessionMeta);
        state.hasStartedForRunId = null;
        populateRunSelect();
        if (els.emptyState) els.emptyState.style.display = "none";
        if (els.splitBody) els.splitBody.style.display = "grid";
        if (state.isVisible && !callbacks.isV2?.()) startChoreography({ skipToEnd: false });
      },
      setVisible,
      reset,
    };
  }

  /* ==================== WAVE 34: WARM EDITORIAL ORBITAL LIVE MOTION STAGE (LEFT RESEARCH TAB) ==================== */
  function createInlineLiveMotionStage(hostEl, callbacks = {}) {
    const STATIONS = [
      {
        key: "supervisor",
        code: "Hub",
        shortLabel: "Điều phối",
        fullLabel: "Supervisor Hub",
        idleDesc: "Phân tích câu hỏi & lập chiến lược điều phối đa tác tử",
        color: "#1d3b8b",
        icon: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4M4.93 19.07l2.83-2.83M16.24 7.76l2.83-2.83"/></svg>',
      },
      {
        key: "scout",
        code: "A0",
        shortLabel: "Tìm nguồn",
        fullLabel: "Agent 0 • Scout",
        idleDesc: "Tìm kiếm & tuyển chọn bài báo khoa học từ ArXiv, Crossref, OpenAlex",
        color: "#0284c7",
        icon: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76"/></svg>',
      },
      {
        key: "retrieval",
        code: "A1",
        shortLabel: "Truy hồi",
        fullLabel: "Agent 1 • Retrieval",
        idleDesc: "Truy hồi đoạn văn, số liệu & bảng biểu liên quan",
        color: "#0f766e",
        icon: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="7"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>',
      },
      {
        key: "reader",
        code: "A2",
        shortLabel: "Đọc PDF",
        fullLabel: "Agent 2 • Reader",
        idleDesc: "Đọc cấu trúc trang PDF, công thức & tọa độ BBox gốc",
        color: "#b45309",
        icon: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/></svg>',
      },
      {
        key: "summarizer",
        code: "A3",
        shortLabel: "Tổng hợp",
        fullLabel: "Agent 3 • Summarizer",
        idleDesc: "Tổng hợp luận điểm khoa học kèm liên kết trích dẫn",
        color: "#6d28d9",
        icon: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>',
      },
      {
        key: "fact_checker",
        code: "A4",
        shortLabel: "NLI",
        fullLabel: "Agent 4 • Fact-Checker",
        idleDesc: "Thẩm định NLI đa tầng, đối chiếu số liệu & chống bịa số",
        color: "#059669",
        icon: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><polyline points="9 12 11 14 15 10"/></svg>',
      },
      {
        key: "writer",
        code: "A5",
        shortLabel: "Biên soạn",
        fullLabel: "Agent 5 • Writer",
        idleDesc: "Biên soạn báo cáo học thuật & kiểm toán trích dẫn gốc",
        color: "#1d4ed8",
        icon: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20h9"/><path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z"/></svg>',
      },
    ];
    const STATION_ORDER = STATIONS.map(s => s.key);
    const STATION_MAP = new Map(STATIONS.map(s => [s.key, s]));
    const SPEEDS = ["1", "1.5", "2"];

    const state = {
      runData: null,
      sessionMeta: {},
      storyboard: null,
      isLive: false,
      isReplaying: false,
      replayIndex: 0,
      replayTimer: null,
      speedKey: "1",
      activeRoles: ["supervisor"],
      completedRoles: new Set(),
      activeHandoff: null,
      activePage: null,
      evidenceItems: [],
      motionRows: [],
      showRawLog: false,
      destroyed: false,
    };

    if (!hostEl || typeof document === "undefined") {
      return {
        onLiveRunStart: () => {},
        onLiveRunUpdate: () => {},
        loadCompletedRun: () => {},
        startReplay: () => {},
        stopReplay: () => {},
        isReplaying: () => false,
        destroy: () => {},
      };
    }

    hostEl.innerHTML = `
      <div class="inline-live-stage" data-state="idle">
        <div class="ils-stage-canvas">
          <div class="ils-top-meta">
            <div class="ils-meta-left">
              <span class="ils-status-badge is-live"><span class="ils-status-dot"></span><span class="ils-status-label">LIVE</span></span>
              <span class="ils-hub-mode">HUB</span>
              <span class="ils-round-pill" style="display:none;">Vòng 1</span>
              <span class="ils-handoff-arc" style="display:none;"></span>
            </div>
            <div class="ils-meta-right">
              <span class="ils-step-counter">Bước 1/1</span>
              <button type="button" class="ils-ext-btn" data-ils-action="open-studio" title="Mở Sơ đồ Agent toàn màn hình">Sơ đồ ↗</button>
              <button type="button" class="ils-ext-btn" data-ils-action="open-theatre" title="Mở Rạp Diễn hoạt PDF toàn màn hình">Rạp PDF ↗</button>
            </div>
          </div>

          <div class="ils-orbit-wrap">
            <svg class="ils-orbit-svg" viewBox="0 0 700 50" preserveAspectRatio="none" aria-hidden="true">
              <line class="ils-track-base" x1="50" y1="30" x2="650" y2="30" />
              <line class="ils-spoke-flow" x1="50" y1="30" x2="50" y2="30" />
              <path class="ils-handoff-svg-arc" d="" />
            </svg>
            <div class="ils-cursor" aria-hidden="true"></div>
            <div class="ils-orbit-nodes">
              ${STATIONS.map(s => `
                <button type="button" class="ils-node" data-role="${s.key}" style="--station-color:${s.color};" title="${s.fullLabel}: ${s.idleDesc}">
                  <span class="ils-node-circle">
                    <span class="ils-node-ring"></span>
                    ${s.icon}
                    <span class="ils-node-check" aria-hidden="true">✓</span>
                  </span>
                  <span class="ils-node-label">${s.shortLabel}</span>
                </button>
              `).join("")}
            </div>
          </div>
        </div>

        <div class="ils-spotlight" style="--spot-color:#1d3b8b;">
          <div class="ils-spotlight-head">
            <div class="ils-spotlight-agent-wrap">
              <span class="ils-spotlight-agent">Supervisor Hub</span>
              <span class="ils-spotlight-dur" style="display:none;">0.2s</span>
            </div>
            <div class="ils-spotlight-metrics"></div>
          </div>
          <div class="ils-spotlight-title">Phân tích câu hỏi & lập chiến lược điều phối đa tác tử</div>
          <div class="ils-evidence-chips"></div>
        </div>

        <div class="ils-activity-feed" style="display:none;" aria-label="Dòng sự kiện nghiên cứu theo trình tự"></div>

        <div class="ils-playback-bar">
          <div class="ils-pb-controls">
            <button type="button" class="ils-pb-btn" data-ils-action="prev" title="Bước trước">◀</button>
            <button type="button" class="ils-pb-btn ils-pb-play" data-ils-action="replay" title="Phát / Tạm dừng diễn hoạt đồng bộ PDF">
              <span class="ils-replay-icon">▶</span>
            </button>
            <button type="button" class="ils-pb-btn" data-ils-action="next" title="Bước tiếp theo">▶</button>
          </div>
          <input type="range" class="ils-scrubber" min="0" max="0" value="0" aria-label="Tua dòng thời gian diễn hoạt Agent">
          <div class="ils-pb-right">
            <button type="button" class="ils-pb-chip" data-ils-action="speed" title="Đổi tốc độ phát">1×</button>
            <button type="button" class="ils-pb-chip ils-log-toggle" data-ils-action="toggle-log" title="Ẩn/Hiện nhật ký chi tiết">Nhật ký ▾</button>
          </div>
        </div>
      </div>
    `;

    const root = hostEl.querySelector(".inline-live-stage");
    const statusBadge = root.querySelector(".ils-status-badge");
    const statusLabel = root.querySelector(".ils-status-label");
    const hubModeEl = root.querySelector(".ils-hub-mode");
    const roundPill = root.querySelector(".ils-round-pill");
    const handoffPill = root.querySelector(".ils-handoff-arc");
    const stepCounterEl = root.querySelector(".ils-step-counter");
    const spokeFlowEl = root.querySelector(".ils-spoke-flow");
    const handoffSvgArc = root.querySelector(".ils-handoff-svg-arc");
    const cursorEl = root.querySelector(".ils-cursor");
    const spotlightEl = root.querySelector(".ils-spotlight");
    const spotlightAgentEl = root.querySelector(".ils-spotlight-agent");
    const spotlightDurEl = root.querySelector(".ils-spotlight-dur");
    const spotlightMetricsEl = root.querySelector(".ils-spotlight-metrics");
    const spotlightTitleEl = root.querySelector(".ils-spotlight-title");
    const chipsEl = root.querySelector(".ils-evidence-chips");
    const activityFeedEl = root.querySelector(".ils-activity-feed");
    const prevBtn = root.querySelector('[data-ils-action="prev"]');
    const replayBtn = root.querySelector('[data-ils-action="replay"]');
    const replayIcon = root.querySelector(".ils-replay-icon");
    const nextBtn = root.querySelector('[data-ils-action="next"]');
    const scrubberEl = root.querySelector(".ils-scrubber");
    const speedBtn = root.querySelector('[data-ils-action="speed"]');
    const openStudioBtn = root.querySelector('[data-ils-action="open-studio"]');
    const openTheatreBtn = root.querySelector('[data-ils-action="open-theatre"]');
    const logToggleBtn = root.querySelector('[data-ils-action="toggle-log"]');
    const nodeEls = new Map();
    root.querySelectorAll(".ils-node").forEach(el => nodeEls.set(el.dataset.role, el));

    function canonicalRole(raw) {
      const r = normalizeRoleKey(raw) || String(raw || "").toLowerCase();
      if (STATION_MAP.has(r)) return r;
      return "supervisor";
    }

    function renderActivityTimeline(sb) {
      if (!activityFeedEl) return;
      const motionRows = Array.isArray(state.motionRows) ? state.motionRows : [];
      const steps = Array.isArray(sb?.steps) ? sb.steps : [];
      if (!state.showRawLog || (motionRows.length === 0 && steps.length === 0)) {
        activityFeedEl.style.display = "none";
        return;
      }
      activityFeedEl.style.display = "flex";
      if (motionRows.length > 0) {
        const totalRows = motionRows.length;
        activityFeedEl.innerHTML = motionRows.map((row, idx) => {
          const rk = canonicalRole(row.role);
          const prof = STATION_MAP.get(rk) || STATIONS[0];
          const attemptPill = row.attemptLabel
            ? `<span class="ils-act-pill is-attempt">${escapeHtml(row.attemptLabel)}</span>`
            : "";
          const phaseCls = row.phase === "waiting_retry" || row.phase === "timeout"
            ? "is-queued"
            : (row.phase === "predicted" ? "is-predicted" : `is-${escapeHtml(row.phase || "info")}`);
          const statusPill = row.statusLabel
            ? `<span class="ils-act-pill ${phaseCls}">${escapeHtml(row.statusLabel)}</span>`
            : "";
          const durText = Number(row.duration_ms) > 0
            ? `${(Number(row.duration_ms) / 1000).toFixed(1)}s`
            : (Number(row.duration_sec) > 0 ? `${Number(row.duration_sec).toFixed(1)}s` : (row.sequence != null ? `#${row.sequence}` : ""));
          const jumpPage = Array.isArray(row.pages) && row.pages.length > 0 ? row.pages[0] : null;
          const jumpDocId = row.evidence_refs?.[0]?.document_id || "";
          const pageChip = jumpPage
            ? `<button type="button" class="ils-act-jump" data-act-page="${jumpPage}" data-act-doc-id="${escapeHtml(jumpDocId)}" title="Nhảy tới nguồn PDF">Tr.${jumpPage}</button>`
            : "";
          return `
          <div class="ils-act-row${idx === totalRows - 1 && !state.isLive ? " is-current" : ""}" data-row-key="${escapeHtml(row.rowKey || "")}">
            <span class="ils-act-dot" style="background:${prof.color}"></span>
            <div class="ils-act-body">
              <div class="ils-act-head">
                <strong style="color:${prof.color}">${escapeHtml(prof.fullLabel)}</strong>
                ${attemptPill}
                ${statusPill}
                <span class="ils-act-dur">${escapeHtml(durText)}</span>
              </div>
              <div class="ils-act-title">${escapeHtml(row.detail || "")}</div>
            </div>
            ${pageChip}
          </div>
        `;
        }).join("");
        activityFeedEl.querySelectorAll(".ils-act-jump").forEach((btn) => {
          btn.addEventListener("click", (e) => {
            e.stopPropagation();
            const p = parseInt(btn.dataset.actPage || "0", 10);
            if (p >= 1 && typeof callbacks.onJumpToPdfPage === "function") {
              callbacks.onJumpToPdfPage({ page: p, docId: btn.dataset.actDocId || null, quote: "" });
            }
          });
        });
        return;
      }
      activityFeedEl.innerHTML = steps.map((st, idx) => {
        const rk = canonicalRole(st.agentKey);
        const prof = STATION_MAP.get(rk) || STATIONS[0];
        let transitionPill = "";
        if (st.isP2P && st.handoffFromRole && st.handoffToRole) {
          const fl = STATION_MAP.get(canonicalRole(st.handoffFromRole))?.shortLabel || st.handoffFromRole;
          const tl = STATION_MAP.get(canonicalRole(st.handoffToRole))?.shortLabel || st.handoffToRole;
          transitionPill = `<span class="ils-act-pill is-p2p">${escapeHtml(fl)} ⇢ ${escapeHtml(tl)} [P2P]</span>`;
        } else if (st.handoff?.isP2P && st.handoff?.status && st.handoff.status !== "executed") {
          transitionPill = `<span class="ils-act-pill is-muted">P2P ${escapeHtml(st.handoff.status)}</span>`;
        } else if (st.handoffKind) {
          transitionPill = `<span class="ils-act-pill is-handoff">↺ ${escapeHtml(st.handoffKind)}</span>`;
        } else if (st.activitySource === "predicted") {
          transitionPill = `<span class="ils-act-pill is-predicted">Dự kiến tiếp theo</span>`;
        } else if (st.activitySource === "queued") {
          transitionPill = `<span class="ils-act-pill is-queued">Queued → Running</span>`;
        }
        const pageChip = st.pdfPage
          ? `<button type="button" class="ils-act-jump" data-act-step="${idx}" title="Nhảy tới nguồn PDF">Tr.${st.pdfPage}</button>`
          : "";
        return `
          <div class="ils-act-row${idx === state.replayIndex && !state.isLive ? " is-current" : ""}" data-act-idx="${idx}">
            <span class="ils-act-dot" style="background:${prof.color}"></span>
            <div class="ils-act-body">
              <div class="ils-act-head">
                <strong style="color:${prof.color}">${escapeHtml(prof.fullLabel)}</strong>
                ${transitionPill}
                <span class="ils-act-dur">${escapeHtml(st.duration || "")}</span>
              </div>
              <div class="ils-act-title">${escapeHtml(st.title || "")}</div>
            </div>
            ${pageChip}
          </div>
        `;
      }).join("");
      activityFeedEl.querySelectorAll(".ils-act-jump").forEach((btn) => {
        btn.addEventListener("click", (e) => {
          e.stopPropagation();
          const s = steps[parseInt(btn.dataset.actStep || "0", 10)];
          if (s && s.pdfPage && typeof callbacks.onJumpToPdfPage === "function") {
            callbacks.onJumpToPdfPage({ page: s.pdfPage, docId: s.pdfDocId || null, quote: s.quote || "" });
          }
        });
      });
    }

    function syncRawLogVisibility() {
      const parentBody = hostEl.closest(".thinking-traces-body");
      const timeline = parentBody ? parentBody.querySelector(".thinking-timeline") : null;
      if (timeline) {
        timeline.style.display = state.showRawLog ? "block" : "none";
      }
      renderActivityTimeline(state.storyboard);
      if (logToggleBtn) {
        logToggleBtn.textContent = state.showRawLog ? "Nhật ký ▴" : "Nhật ký ▾";
        logToggleBtn.classList.toggle("is-active", state.showRawLog);
      }
    }

    function updateOrbitVisuals(primaryRole) {
      if (state.destroyed) return;
      if (!primaryRole) {
        if (cursorEl) cursorEl.classList.remove("is-visible");
        if (handoffSvgArc && handoffPill) {
          const normHandoff = state.activeHandoff
            ? normalizeHandoff(
                {
                  status: state.activeHandoff.status || (state.activeHandoff.shouldDrawArc !== false && state.activeHandoff.should_draw_arc !== false ? "executed" : "offered"),
                  ...state.activeHandoff,
                },
                { allowNested: true }
              )
            : null;
          if (normHandoff && normHandoff.shouldDrawArc && normHandoff.from && normHandoff.to) {
            const fromRole = canonicalRole(normHandoff.from);
            const toRole = canonicalRole(normHandoff.to);
            const fromIdx = STATION_ORDER.indexOf(fromRole);
            const toIdx = STATION_ORDER.indexOf(toRole);
            if (fromIdx >= 0 && toIdx >= 0 && fromIdx !== toIdx) {
              const x1 = (fromIdx + 0.5) * 100;
              const x2 = (toIdx + 0.5) * 100;
              const midX = (x1 + x2) / 2;
              handoffSvgArc.setAttribute("d", `M ${x1} 22 Q ${midX} 2 ${x2} 22`);
              handoffSvgArc.classList.add("is-visible");
              handoffSvgArc.classList.toggle("is-p2p", Boolean(normHandoff.isP2P));
            } else {
              handoffSvgArc.classList.remove("is-visible");
            }
            handoffPill.style.display = "inline-flex";
            handoffPill.classList.toggle("is-p2p", Boolean(normHandoff.isP2P));
            const fromL = STATION_MAP.get(fromRole)?.shortLabel || fromRole;
            const toL = STATION_MAP.get(toRole)?.shortLabel || toRole;
            const statusTag = normHandoff.status === "accepted" ? "Đã nhận" : "Đã chuyển";
            handoffPill.textContent = `${normHandoff.isP2P ? "P2P" : "↺"} ${fromL} → ${toL} · ${statusTag}`;
          } else {
            handoffSvgArc.classList.remove("is-visible");
            handoffPill.style.display = "none";
          }
        }
        return;
      }

      const roleKey = canonicalRole(primaryRole);
      const idx = Math.max(0, STATION_ORDER.indexOf(roleKey));
      const prof = STATION_MAP.get(roleKey) || STATIONS[0];
      const activeX = (idx + 0.5) * 100;

      if (spokeFlowEl) {
        spokeFlowEl.setAttribute("x2", String(activeX));
        spokeFlowEl.style.stroke = prof.color;
      }
      if (cursorEl) {
        const pct = ((idx + 0.5) / STATIONS.length) * 100;
        cursorEl.style.left = `${pct}%`;
        cursorEl.style.background = prof.color;
        cursorEl.style.boxShadow = `0 0 0 3px color-mix(in srgb, ${prof.color} 24%, transparent), 0 2px 6px rgba(28,25,23,0.22)`;
        cursorEl.classList.toggle("is-visible", state.isLive || state.isReplaying);
      }

      if (handoffSvgArc && handoffPill) {
        const normHandoff = state.activeHandoff
          ? normalizeHandoff(
              {
                status: state.activeHandoff.status || (state.activeHandoff.shouldDrawArc !== false && state.activeHandoff.should_draw_arc !== false ? "executed" : "offered"),
                ...state.activeHandoff,
              },
              { allowNested: true }
            )
          : null;
        if (normHandoff && normHandoff.shouldDrawArc && normHandoff.from && normHandoff.to) {
          const fromRole = canonicalRole(normHandoff.from);
          const toRole = canonicalRole(normHandoff.to);
          const fromIdx = STATION_ORDER.indexOf(fromRole);
          const toIdx = STATION_ORDER.indexOf(toRole);
          if (fromIdx >= 0 && toIdx >= 0 && fromIdx !== toIdx) {
            const x1 = (fromIdx + 0.5) * 100;
            const x2 = (toIdx + 0.5) * 100;
            const midX = (x1 + x2) / 2;
            handoffSvgArc.setAttribute("d", `M ${x1} 22 Q ${midX} 2 ${x2} 22`);
            handoffSvgArc.classList.add("is-visible");
            handoffSvgArc.classList.toggle("is-p2p", Boolean(normHandoff.isP2P));
          } else {
            handoffSvgArc.classList.remove("is-visible");
          }
          handoffPill.style.display = "inline-flex";
          handoffPill.classList.toggle("is-p2p", Boolean(normHandoff.isP2P));
          const fromL = STATION_MAP.get(fromRole)?.shortLabel || fromRole;
          const toL = STATION_MAP.get(toRole)?.shortLabel || toRole;
          const statusTag = normHandoff.status === "accepted" ? "Đã nhận" : "Đã chuyển";
          handoffPill.textContent = `${normHandoff.isP2P ? "P2P" : "↺"} ${fromL} → ${toL} · ${statusTag}`;
        } else {
          handoffSvgArc.classList.remove("is-visible");
          handoffPill.style.display = "none";
        }
      }
    }

    function syncActiveNodes(roles, { activitySource = "actual" } = {}) {
      const cleanRoles = Array.isArray(roles)
        ? roles.filter(r => r !== null && r !== undefined && String(r).trim() !== "").map(canonicalRole)
        : [];
      const unique = Array.from(new Set(cleanRoles));
      const isPredicted = activitySource === "predicted";
      state.activeRoles = unique;

      nodeEls.forEach((el, key) => {
        const isActive = unique.includes(key);
        const isDone = state.completedRoles.has(key) && !isActive;
        el.classList.toggle("is-active", isActive && !isPredicted);
        el.classList.toggle("is-predicted", isActive && isPredicted);
        el.classList.toggle("is-pulsing", isActive && !isPredicted && (state.isLive || state.isReplaying));
        el.classList.toggle("is-done", isDone);
        el.classList.toggle("is-pending", !isActive && !isDone);
      });

      updateOrbitVisuals(unique[0] || null);
      if (typeof callbacks.onLayoutChange === "function") {
        callbacks.onLayoutChange();
      }
    }

    function updateSpotlight({ roleKey = "supervisor", title = "", duration = "", metrics = [] } = {}) {
      const rk = canonicalRole(roleKey);
      const st = STATION_MAP.get(rk) || STATIONS[0];
      if (spotlightEl) spotlightEl.style.setProperty("--spot-color", st.color);
      if (spotlightAgentEl) {
        spotlightAgentEl.textContent = st.fullLabel;
        spotlightAgentEl.style.color = st.color;
      }
      if (spotlightDurEl) {
        const cleanDur = duration && duration !== "—" ? String(duration) : "";
        spotlightDurEl.style.display = cleanDur ? "inline-flex" : "none";
        spotlightDurEl.textContent = cleanDur;
      }
      if (spotlightTitleEl) {
        spotlightTitleEl.textContent = title || st.idleDesc;
      }
      if (spotlightMetricsEl) {
        spotlightMetricsEl.innerHTML = (metrics || [])
          .filter(Boolean)
          .slice(0, 3)
          .map(m => `<span class="ils-metric-pill${m.tone ? ` tone-${m.tone}` : ""}">${escapeHtml(m.text)}</span>`)
          .join("");
      }
    }

    function setBadgeMode(mode) {
      root.dataset.state = mode;
      statusBadge.classList.toggle("is-live", mode === "live");
      statusBadge.classList.toggle("is-replay", mode === "replay");
      statusBadge.classList.toggle("is-done", mode === "done");
      statusBadge.classList.toggle("is-error", mode === "error");
      if (mode === "live") statusLabel.textContent = "LIVE";
      else if (mode === "replay") statusLabel.textContent = "DIỄN HOẠT";
      else if (mode === "error") statusLabel.textContent = "DỪNG";
      else statusLabel.textContent = "HOÀN TẤT";

      const isLiveMode = mode === "live";
      if (replayBtn) {
        replayBtn.disabled = isLiveMode;
        if (replayIcon) replayIcon.textContent = state.isReplaying ? "⏸" : "▶";
      }
      if (prevBtn) prevBtn.disabled = isLiveMode || !state.storyboard?.steps?.length;
      if (nextBtn) nextBtn.disabled = isLiveMode || !state.storyboard?.steps?.length;
      if (scrubberEl) scrubberEl.disabled = isLiveMode || !state.storyboard?.steps?.length;
    }

    function renderEvidenceChips(targets, activePage = null, activeDocId = null, { alwaysIncludeDocName = false } = {}) {
      if (!chipsEl) return;
      const list = Array.isArray(targets) ? targets : [];
      const docNameById = new Map();
      if (Array.isArray(state.sessionMeta?.documents)) {
        state.sessionMeta.documents.forEach(d => {
          if (d && d.id) docNameById.set(String(d.id).toLowerCase(), d.title || d.name || d.id);
        });
      }
      const uniquePages = [];
      const seen = new Set();
      const distinctDocs = new Set();
      for (const t of list) {
        const p = parseInt(t?.page || t?.page_no, 10);
        if (!Number.isSafeInteger(p) || p < 1) continue;
        const docId = t.catalog_id || t.document_id || t.docId || t.doc_id || null;
        const rawDocName = t.docName || t.doc_name || t.document_name || (docId ? docNameById.get(String(docId).toLowerCase()) : null) || null;
        const dKey = canonicalMotionDocKey({ docId, docName: rawDocName }) || "_single";
        const dpKey = `${dKey}:${p}`;
        if (seen.has(dpKey)) continue;
        seen.add(dpKey);
        if (dKey !== "_single") distinctDocs.add(dKey);
        uniquePages.push({
          page: p,
          quote: t.quote || t.text || "",
          bbox: t.bbox || null,
          docId,
          docKey: dKey,
          docName: rawDocName,
          verificationState: t.verificationState || t.verification_state || "retrieved",
        });
        if (uniquePages.length >= 8) break;
      }
      const isMultiDoc = distinctDocs.size > 1;
      const normActiveDoc = activeDocId ? canonicalMotionDocKey({ docId: activeDocId }) : null;
      state.evidenceItems = uniquePages;
      state.activePage = activePage;

      if (uniquePages.length === 0) {
        chipsEl.innerHTML = `<span class="ils-chip-empty">Đang đối chiếu nguồn PDF gốc...</span>`;
        return;
      }
      chipsEl.innerHTML = `<span class="ils-chips-label">Nguồn PDF:</span>` + uniquePages.map(item => {
        const includeName = isMultiDoc || (alwaysIncludeDocName && Boolean(item.docName || item.docId));
        const chipLabel = formatDocPageLabel(item.docName, item.docId, item.page, { includeDocName: includeName });
        const isActiveChip = activePage === item.page && (!isMultiDoc || !normActiveDoc || item.docKey === normActiveDoc);
        const stCls = item.verificationState === "verified"
          ? " is-verified"
          : (item.verificationState === "rejected" ? " is-rejected" : "");
        return `
        <button type="button" class="ils-ev-chip${isActiveChip ? " is-active" : ""}${stCls}" data-page="${item.page}" data-doc-id="${escapeHtml(item.docId || "")}" title="Đối chiếu ${escapeHtml(chipLabel)} trên PDF bên phải">${escapeHtml(chipLabel)}</button>
      `;
      }).join("");
      chipsEl.querySelectorAll(".ils-ev-chip").forEach((btn, idx) => {
        btn.addEventListener("click", (e) => {
          e.stopPropagation();
          const item = uniquePages[idx];
          if (item && typeof callbacks.onJumpToPdfPage === "function") {
            callbacks.onJumpToPdfPage(item);
          }
        });
      });
    }

    function syncScrubber(idx, total) {
      const safeTotal = Math.max(1, total || 1);
      const safeIdx = Math.max(0, Math.min(safeTotal - 1, idx || 0));
      if (scrubberEl) {
        scrubberEl.max = String(Math.max(0, safeTotal - 1));
        scrubberEl.value = String(safeIdx);
      }
      if (stepCounterEl) {
        stepCounterEl.textContent = state.isLive ? "Trực tiếp" : `Bước ${safeIdx + 1}/${safeTotal}`;
      }
    }

    function onLiveRunStart(runStub, sessionMeta = {}) {
      stopReplay();
      state.runData = runStub || null;
      state.sessionMeta = sessionMeta || {};
      state.storyboard = null;
      state.motionRows = [];
      state.isLive = true;
      state.completedRoles.clear();
      state.activeHandoff = null;
      setBadgeMode("live");
      if (roundPill) roundPill.style.display = "none";
      if (hubModeEl) hubModeEl.textContent = "HUB";
      syncScrubber(0, 1);
      updateSpotlight({
        roleKey: "supervisor",
        title: "Đang phân tích câu hỏi & phân công tác vụ cho các Agent...",
        metrics: [{ text: "Khởi chạy", tone: "blue" }],
      });
      renderEvidenceChips([], null);
      syncRawLogVisibility();
      syncActiveNodes(["supervisor"]);
    }

    function onLiveRunUpdate(runData, sessionMeta = {}, options = {}) {
      if (state.destroyed || !runData) return;
      state.runData = runData;
      if (sessionMeta && Object.keys(sessionMeta).length) state.sessionMeta = sessionMeta;
      const status = String(runData.status || "").toLowerCase();
      const awaitingFinalMotion = Boolean(options?.awaitingFinalMotion);
      const timelineIncomplete = Boolean(options?.timelineIncomplete);
      const isTerminal = !awaitingFinalMotion && (status === "completed" || status === "failed" || status === "cancelled");
      const sb = compileRunToStoryboard(runData, state.sessionMeta);
      state.storyboard = sb;

      const traces = Array.isArray(runData.reasoning_trace) ? runData.reasoning_trace : [];
      const hasExecutedP2P = sb.steps.some(st => Boolean(st.isP2P && st.handoff?.shouldDrawArc))
        || traces.some(t => normalizeP2PEvent(t)?.shouldDrawArc);
      if (hubModeEl) hubModeEl.textContent = hasExecutedP2P ? "HYBRID P2P" : "HUB";

      const frame = options && options.frame && typeof options.frame === "object" ? options.frame : null;
      const useFrame = Boolean(frame && (!frame.runId || !runData.id || frame.runId === runData.id) && Array.isArray(frame.events));
      const normalized = useFrame ? frame.events : normalizeMotionEvents(runData, state.sessionMeta);
      const lp = runData.live_progress;
      const motionState = (useFrame && frame.motionState)
        ? frame.motionState
        : reduceLiveMotionState(normalized, lp, awaitingFinalMotion ? "processing" : status);
      state.motionRows = Array.isArray(motionState.timelineRows) ? motionState.timelineRows : [];
      if (isTerminal) {
        state.isLive = false;
      }
      syncRawLogVisibility();

      if (isTerminal) {
        state.isLive = false;
        const ok = status === "completed";
        state.completedRoles = new Set(motionState.completedRoles.map(canonicalRole));
        STATIONS.forEach(s => {
          const hit = sb.steps.some(st => canonicalRole(st.agentKey) === s.key);
          if (hit || (ok && s.key === "supervisor")) state.completedRoles.add(s.key);
        });

        const handoffStep = [...sb.steps].reverse().find(st => st.handoffFromRole && st.handoffToRole);
        state.activeHandoff = handoffStep
          ? {
              from: handoffStep.handoffFromRole,
              to: handoffStep.handoffToRole,
              isP2P: Boolean(handoffStep.isP2P),
            }
          : null;

        const maxR = Math.max(1, ...sb.steps.map(s => Number(s.roundIndex || 1)));
        if (roundPill) {
          roundPill.style.display = maxR > 1 ? "inline-flex" : "none";
          roundPill.textContent = `${maxR} vòng`;
        }

        const lastStep = ok
          ? ([...sb.steps].reverse().find(s => canonicalRole(s.agentKey) === "writer") || sb.steps[sb.steps.length - 1])
          : sb.steps[sb.steps.length - 1];
        const finalRole = ok ? "writer" : canonicalRole(lastStep?.agentKey || motionState.terminalEvent?.role || "supervisor");
        state.replayIndex = Math.max(0, sb.steps.length - 1);
        setBadgeMode(ok ? "done" : "error");
        syncScrubber(state.replayIndex, sb.steps.length);

        const metrics = [];
        if (sb.supportCount > 0 || sb.rejectCount > 0) {
          metrics.push({
            text: `✓ ${sb.supportCount}${sb.rejectCount ? ` / ✕ ${sb.rejectCount}` : ""} NLI`,
            tone: sb.verificationPassed ? "green" : "amber",
          });
        } else if (sb.verificationStatus) {
          metrics.push({ text: sb.verificationStatus, tone: "amber" });
        }
        if (sb.hasCitationAudit || sb.citationCount > 0) {
          metrics.push({
            text: sb.hasCitationAudit ? `Kiểm toán: ${sb.citationCount} nguồn` : `${sb.citationCount} trích dẫn`,
            tone: "blue",
          });
        }
        if (sb.answerStatus) {
          const pubLbl = sb.publicationStatusLabel || formatPublicationStatus(sb.answerStatus) || sb.answerStatus;
          const pubUp = String(sb.answerStatus).toUpperCase();
          const pubTone = (pubUp.includes("INSUFFICIENT") || pubUp.includes("NOT_FOUND") || pubUp.includes("BLOCKED") || pubUp.includes("REFUSED")) ? "amber" : "green";
          metrics.push({ text: `Xuất bản: ${pubLbl}`, tone: pubTone });
        }
        if (timelineIncomplete) {
          metrics.push({ text: "Timeline chưa đủ sự kiện cuối", tone: "amber" });
        }

        updateSpotlight({
          roleKey: finalRole,
          duration: lastStep?.duration || "",
          title: ok
            ? (lastStep?.title || "Hoàn tất thẩm định & biên soạn báo cáo có trích dẫn gốc")
            : (runData.error || lastStep?.title || (status === "cancelled" ? "Phiên nghiên cứu đã dừng theo yêu cầu" : "Phiên nghiên cứu thất bại")),
          metrics,
        });
        renderEvidenceChips(sb.evidencePool || [], sb.evidencePool?.[0]?.page || null, sb.evidencePool?.[0]?.docId || null);
        // Terminal runs MUST turn off ALL active/pulsing nodes (never leave finalRole or supervisor active!).
        syncActiveNodes([], { activitySource: "actual" });
        return;
      }

      // LIVE streaming state driven by unified normalizer + state reducer!
      state.isLive = true;
      setBadgeMode("live");

      if (normalized.length > 0 || (lp && Array.isArray(lp.events) && lp.events.length > 0)) {
        const acceptedEv = motionState.latestAcceptedEvent || null;
        const stats = acceptedEv?.stats || lp?.stats || {};
        const roundIdx = Number(lp?.round_index ?? acceptedEv?.round_index ?? 0);
        if (roundPill) {
          roundPill.style.display = roundIdx > 0 ? "inline-flex" : "none";
          roundPill.textContent = `Vòng ${roundIdx + 1}`;
        }

        state.completedRoles = new Set(motionState.completedRoles.map(canonicalRole));

        const nextSource = motionState.activeSource;
        const activeRoles = motionState.activeRoles.map(canonicalRole);
        const primaryNext = activeRoles[0] || (acceptedEv ? canonicalRole(acceptedEv.role || acceptedEv.node) : "supervisor");
        const prevRole = acceptedEv ? canonicalRole(acceptedEv.role || acceptedEv.node) : primaryNext;
        const prevIdx = STATION_ORDER.indexOf(prevRole);
        const nextIdx = STATION_ORDER.indexOf(primaryNext);

        // Accurate P2P arc (Lỗi 6): ONLY mark isP2P=true when THIS event actually executed a P2P handoff!
        const evHandoff = acceptedEv?.handoff || null;
        if (evHandoff && evHandoff.from && evHandoff.to && evHandoff.should_draw_arc !== false && evHandoff.executed !== false) {
          state.activeHandoff = {
            from: canonicalRole(evHandoff.from),
            to: canonicalRole(evHandoff.to),
            isP2P: Boolean(evHandoff.is_p2p),
          };
        } else if (prevIdx >= 0 && nextIdx >= 0 && nextIdx < prevIdx && nextSource !== "predicted" && activeRoles.length > 0) {
          state.activeHandoff = { from: prevRole, to: primaryNext, isP2P: false };
        } else {
          state.activeHandoff = null;
        }

        const pageHint = lp?.pages?.[0] ? ` (Trang ${lp.pages[0]})` : "";
        const metrics = [];
        if (awaitingFinalMotion) metrics.push({ text: "Đang đồng bộ cuối", tone: "blue" });
        else if (nextSource === "predicted") metrics.push({ text: "Dự kiến tiếp theo", tone: "blue" });
        else if (motionState.waitingRetryTasks.length > 0) metrics.push({ text: "Chờ thử lại", tone: "amber" });
        if (stats.retrieved_count) metrics.push({ text: `${stats.retrieved_count} đoạn`, tone: "teal" });
        if (stats.source_units_count) metrics.push({ text: `${stats.source_units_count} đơn vị`, tone: "amber" });
        if (stats.support_count || stats.reject_count) {
          metrics.push({
            text: `✓${stats.support_count || 0}${stats.reject_count ? ` / ✕${stats.reject_count}` : ""}`,
            tone: stats.reject_count ? "amber" : "green",
          });
        }

        const rowTotal = Math.max(1, motionState.timelineRows.length || normalized.length);
        syncScrubber(rowTotal - 1, rowTotal);

        let nextTitle = `${STATION_MAP.get(primaryNext)?.fullLabel || "Agent"} đang thực thi trực tiếp${pageHint}${roundIdx > 0 ? ` • Vòng ${roundIdx + 1}` : ""}...`;
        if (awaitingFinalMotion) {
          nextTitle = "Đang đồng bộ sự kiện kết thúc từ hệ thống...";
        } else if (motionState.waitingRetryTasks.length > 0) {
          nextTitle = resolveWaitingRetryHeadline(motionState) || nextTitle;
        } else if (motionState.runningTasks.length > 1) {
          nextTitle = `Đang chạy song song ${motionState.runningTasks.length} nhánh (${motionState.runningTasks.map(t => `${STATION_MAP.get(canonicalRole(t.role))?.shortLabel || t.role}${t.attempt >= 1 ? ` Lần ${t.attempt}` : ""}`).join(" + ")})`;
        } else if (motionState.runningTasks.length === 1) {
          const rt = motionState.runningTasks[0];
          const isMatchingRunningEv = Boolean(
            acceptedEv &&
            acceptedEv.task_id === rt.task_id &&
            Number(acceptedEv.attempt) === Number(rt.attempt) &&
            taskRoundOf(acceptedEv) === Number(rt.round_index || 0) &&
            (acceptedEv.event_type === "task_started" || acceptedEv.event_type === "task_retried")
          );
          const rPres = isMatchingRunningEv
            ? deriveMotionEventPresentation(acceptedEv)
            : deriveMotionEventPresentation({
                event_type: rt.event_type || (rt.attempt > 1 ? "task_retried" : "task_started"),
                role: rt.role,
                attempt: rt.attempt,
                task_id: rt.task_id,
                round_index: rt.round_index,
              });
          nextTitle = rPres.detailText;
        } else if (nextSource === "predicted" && activeRoles.length > 0) {
          nextTitle = `${STATION_MAP.get(primaryNext)?.fullLabel || "Agent"} (dự kiến bước tiếp theo)${roundIdx > 0 ? ` • Vòng ${roundIdx + 1}` : ""}...`;
        } else if (nextSource === "queued" && activeRoles.length > 0) {
          nextTitle = `${STATION_MAP.get(primaryNext)?.fullLabel || "Agent"} đã xếp hàng thực thi${roundIdx > 0 ? ` • Vòng ${roundIdx + 1}` : ""}...`;
        } else if (acceptedEv) {
          nextTitle = resolveAcceptedEventHeadline(motionState, nextTitle);
        }

        updateSpotlight({
          roleKey: primaryNext,
          title: nextTitle,
          metrics,
        });
        const liveChips = motionState.latestEvidenceEvent?.evidence_refs
          || (motionState.waitingRetryTasks.length === 0 && !TASK_LIFECYCLE_TYPES.has(acceptedEv?.event_type || "") ? (lp?.targets || []) : []);
        if (liveChips && liveChips.length > 0) {
          renderEvidenceChips(liveChips, lp?.pages?.[0] || liveChips[0]?.page || null, liveChips[0]?.document_id || liveChips[0]?.catalog_id || liveChips[0]?.doc_id || null);
        } else if (state.evidenceItems.length === 0) {
          renderEvidenceChips([], null, null);
        }
        syncActiveNodes(activeRoles, { activitySource: nextSource });
        return;
      }

      const liveStage = resolveLiveStageIndex(runData);
      const roleByIdx = ["supervisor", "retrieval", "reader", "summarizer", "fact_checker", "writer"];
      const activeR = liveStage.role || roleByIdx[Math.min(roleByIdx.length - 1, Math.max(0, liveStage.index))] || "supervisor";
      for (let i = 0; i < STATION_ORDER.indexOf(activeR); i++) {
        state.completedRoles.add(STATION_ORDER[i]);
      }
      syncScrubber(0, 1);
      updateSpotlight({
        roleKey: activeR,
        title: liveStage.text || "Đang phân tích câu hỏi & lập kế hoạch điều phối...",
      });
      renderEvidenceChips(sb.evidencePool || [], sb.evidencePool?.[0]?.page || null, sb.evidencePool?.[0]?.docId || null);
      syncActiveNodes([activeR], { activitySource: "actual" });
    }

    function loadCompletedRun(runData, sessionMeta = {}) {
      stopReplay();
      onLiveRunUpdate(runData, sessionMeta);
    }

    function stopReplay() {
      if (state.replayTimer) {
        clearTimeout(state.replayTimer);
        state.replayTimer = null;
      }
      state.isReplaying = false;
      if (!state.isLive && state.runData) {
        const st = String(state.runData.status || "").toLowerCase();
        setBadgeMode(st === "completed" ? "done" : (st === "failed" || st === "cancelled" ? "error" : "live"));
      }
      syncActiveNodes(state.activeRoles);
    }

    function applyStepAt(idx, { notifyPdf = true } = {}) {
      if (state.destroyed || !state.storyboard || !state.storyboard.steps?.length) return;
      const steps = state.storyboard.steps;
      const safeIdx = Math.max(0, Math.min(steps.length - 1, idx));
      state.replayIndex = safeIdx;
      const step = steps[safeIdx];
      const roleKey = canonicalRole(step.agentKey);
      const isP2P = Boolean(step.isP2P && step.handoff?.shouldDrawArc);

      state.completedRoles.clear();
      for (let i = 0; i < safeIdx; i++) {
        state.completedRoles.add(canonicalRole(steps[i].agentKey));
      }

      const hFrom = step.handoffFromRole || null;
      const hTo = step.handoffToRole || null;
      state.activeHandoff = (hFrom && hTo) ? { from: hFrom, to: hTo, isP2P } : null;

      if (roundPill) {
        const rNum = Number(step.roundIndex || 1);
        roundPill.style.display = rNum > 1 ? "inline-flex" : "none";
        roundPill.textContent = `Vòng ${rNum}`;
      }

      const metrics = [];
      if (step.pdfPage) {
        const includeStepDoc = (state.storyboard.documents || []).length > 1
          || ((roleKey === "summarizer" || roleKey === "fact_checker") && Boolean(step.pdfDocName || step.pdfDocId));
        const stepPageLbl = formatDocPageLabel(step.pdfDocName, step.pdfDocId, step.pdfPage, { includeDocName: includeStepDoc });
        metrics.push({ text: stepPageLbl, tone: "blue" });
      }
      if (roleKey === "summarizer" && step.stepClaimsCount !== null && step.stepClaimsCount !== undefined) {
        metrics.push({
          text: `${step.stepClaimsCount} luận điểm • Vòng ${Number(step.roundIndex || 1)}`,
          tone: "teal",
        });
      }
      if ((step.supportCount !== null && step.supportCount !== undefined) || (step.rejectCount !== null && step.rejectCount !== undefined)) {
        const sc = Number(step.supportCount || 0);
        const rc = Number(step.rejectCount || 0);
        metrics.push({
          text: `✓ ${sc}${rc ? ` / ✕ ${rc}` : ""}`,
          tone: rc && !sc ? "amber" : "green",
        });
      }
      if (roleKey === "writer") {
        if (step.hasCitationAudit || String(step.action || "").toLowerCase() === "citation_audit") {
          metrics.push({ text: `Kiểm toán: ${Number(step.citationCount || 0)} nguồn`, tone: "blue" });
        }
        if (step.answerStatus) {
          const pubLbl = step.publicationStatusLabel || formatPublicationStatus(step.answerStatus) || step.answerStatus;
          const pubUp = String(step.answerStatus).toUpperCase();
          const pubTone = (pubUp.includes("INSUFFICIENT") || pubUp.includes("NOT_FOUND") || pubUp.includes("BLOCKED") || pubUp.includes("REFUSED")) ? "amber" : "green";
          metrics.push({ text: `Xuất bản: ${pubLbl}`, tone: pubTone });
        }
      }
      if (step.parallelBranches > 1) {
        metrics.push({ text: `${step.parallelBranches} nhánh`, tone: "teal" });
      }

      syncScrubber(safeIdx, steps.length);
      updateSpotlight({
        roleKey,
        duration: step.duration || "",
        title: step.title || STATION_MAP.get(roleKey)?.idleDesc || "",
        metrics,
      });
      if (roleKey === "summarizer" || roleKey === "fact_checker") {
        const scopedSources = Array.isArray(step.sourceChips) ? step.sourceChips : [];
        renderEvidenceChips(
          scopedSources,
          step.pdfPage || scopedSources[0]?.page || null,
          step.pdfDocId || scopedSources[0]?.docId || null,
          { alwaysIncludeDocName: true }
        );
      } else {
        renderEvidenceChips(state.storyboard.evidencePool || [], step.pdfPage || null, step.pdfDocId || null);
      }
      renderActivityTimeline(state.storyboard);
      syncActiveNodes([roleKey], { activitySource: step.activitySource || "actual" });

      if (notifyPdf && typeof callbacks.onReplayStep === "function") {
        const allPages = (state.storyboard.evidencePool || []).map(e => e.page).filter(Boolean);
        callbacks.onReplayStep(step, safeIdx, steps.length, allPages);
      }
    }

    function runReplayStep(idx) {
      if (state.destroyed || !root.isConnected || !state.isReplaying || !state.storyboard) return;
      const steps = state.storyboard.steps || [];
      if (idx >= steps.length) {
        stopReplay();
        if (state.runData) onLiveRunUpdate(state.runData, state.sessionMeta);
        if (typeof callbacks.onReplayEnd === "function") {
          const finalWriter = [...steps].reverse().find(s => canonicalRole(s.agentKey) === "writer") || steps[steps.length - 1] || null;
          callbacks.onReplayEnd(state.runData, finalWriter);
        }
        return;
      }
      applyStepAt(idx, { notifyPdf: true });
      const intervalMs = SPEED_INTERVAL_MS[state.speedKey] || 1550;
      state.replayTimer = setTimeout(() => runReplayStep(idx + 1), intervalMs);
    }

    function startReplay(startFromIndex = null) {
      if (state.isLive || !state.runData) return;
      if (state.isReplaying && startFromIndex === null) {
        stopReplay();
        return;
      }
      const sb = state.storyboard || compileRunToStoryboard(state.runData, state.sessionMeta);
      state.storyboard = sb;
      if (!sb.steps || sb.steps.length === 0) return;
      if (state.replayTimer) {
        clearTimeout(state.replayTimer);
        state.replayTimer = null;
      }
      state.isReplaying = true;
      const startIdx = startFromIndex !== null
        ? Math.max(0, Math.min(sb.steps.length - 1, startFromIndex))
        : (state.replayIndex >= sb.steps.length - 1 ? 0 : state.replayIndex);
      setBadgeMode("replay");
      if (startIdx === 0 && typeof callbacks.onReplayStart === "function") {
        callbacks.onReplayStart(state.runData);
      }
      runReplayStep(startIdx);
    }

    if (replayBtn) {
      replayBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        startReplay(null);
      });
    }
    if (prevBtn) {
      prevBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        if (state.isLive || !state.storyboard?.steps?.length) return;
        stopReplay();
        applyStepAt(Math.max(0, state.replayIndex - 1), { notifyPdf: true });
      });
    }
    if (nextBtn) {
      nextBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        if (state.isLive || !state.storyboard?.steps?.length) return;
        stopReplay();
        applyStepAt(Math.min(state.storyboard.steps.length - 1, state.replayIndex + 1), { notifyPdf: true });
      });
    }
    if (scrubberEl) {
      scrubberEl.addEventListener("input", (e) => {
        e.stopPropagation();
        if (state.isLive || !state.storyboard?.steps?.length) return;
        stopReplay();
        const targetIdx = parseInt(scrubberEl.value, 10) || 0;
        applyStepAt(targetIdx, { notifyPdf: true });
      });
    }
    if (speedBtn) {
      speedBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        const curIdx = SPEEDS.indexOf(state.speedKey);
        state.speedKey = SPEEDS[(curIdx + 1) % SPEEDS.length];
        speedBtn.textContent = `${state.speedKey}×`;
      });
    }
    if (openStudioBtn) {
      openStudioBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        if (typeof callbacks.onOpenFullStudio === "function" && state.runData) callbacks.onOpenFullStudio(state.runData);
      });
    }
    if (openTheatreBtn) {
      openTheatreBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        if (typeof callbacks.onOpenFullTheatre === "function" && state.runData) callbacks.onOpenFullTheatre(state.runData);
      });
    }
    if (logToggleBtn) {
      logToggleBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        state.showRawLog = !state.showRawLog;
        syncRawLogVisibility();
        if (typeof callbacks.onLayoutChange === "function") callbacks.onLayoutChange();
      });
    }

    nodeEls.forEach((el, roleKey) => {
      el.addEventListener("click", (e) => {
        e.stopPropagation();
        if (state.isLive || !state.storyboard?.steps?.length) return;
        let matchIdx = -1;
        for (let i = state.storyboard.steps.length - 1; i >= 0; i--) {
          if (canonicalRole(state.storyboard.steps[i].agentKey) === roleKey) {
            matchIdx = i;
            break;
          }
        }
        if (matchIdx >= 0) {
          stopReplay();
          applyStepAt(matchIdx, { notifyPdf: true });
        }
      });
    });

    function destroy() {
      state.destroyed = true;
      stopReplay();
    }

    return {
      onLiveRunStart,
      onLiveRunUpdate,
      loadCompletedRun,
      startReplay,
      stopReplay,
      syncActiveNodes,
      isReplaying: () => state.isReplaying,
      getDebugState: () => ({
        activeRoles: state.activeRoles.slice(),
        completedRoles: Array.from(state.completedRoles),
        isLive: state.isLive,
      }),
      destroy,
    };
  }

  /* ==================== EXPORTS (BROWSER + NODE.JS UNIT TESTS) ==================== */
  const api = {
    AGENT_PROFILES,
    STAGE_LABELS,
    escapeHtml,
    truncate,
    buildPrecisionCursorSvg,
    normalizeRoleKey,
    roleToStation,
    formatPublicationStatus,
    sanitizeBox4,
    extractRealEvidencePool,
    compileRunToStoryboard,
    normalizeEvidenceRef,
    normalizeHandoff,
    resolveTargetOwner,
    normalizeMotionEvents,
    deriveMotionEventPresentation,
    reduceLiveMotionState,
    selectPrimaryEvidenceTarget,
    pickLiveSidecarTarget,
    createLiveSidecarSyncController,
    evaluateLivePollCompletion,
    normalizeP2PEvent,
    resolveEvidenceVerdictMapFromClaims,
    isRunVerificationPositive,
    canonicalMotionDocKey,
    docPageKey,
    formatDocPageLabel,
    resolveLiveStageIndex,
    smoothScrollTo,
    createDomTypewriter,
    createAgentMotionStudio,
    createAgentTheatre,
    createPdfAgentOverlay,
    createInlineLiveMotionStage,
    animateLiveAnswerReveal,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  if (globalScope) {
    globalScope.ResearchDeskMotion = api;
  }
})(typeof window !== "undefined" ? window : globalThis);
