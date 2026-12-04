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

  function humanizeActionTitle(rawAction, event) {
    const raw = String(rawAction || "").trim();
    const low = raw.toLowerCase();
    const map = {
      bypass_discovery: "Bỏ qua Auto-Scout (sử dụng tài liệu đã chọn trong kho)",
      research_dag_executed: "Thực thi DAG truy hồi đa nhánh song song",
      supervisor_parallel_batch_completed: "Hoàn tất lô tác vụ song song từ Supervisor",
      supervisor_hub_dispatched: "Trung tâm Điều phối phân bổ tác vụ cho Agent",
      supervisor_decision_evaluated: "Supervisor Gatekeeper thẩm định quyết định chuyển tiếp",
      figure_reading: "Đọc hiểu hình minh họa & tọa độ Figure trên PDF",
      vision_equation_reading: "Nhận diện công thức toán học (Vision Equation OCR)",
      summarized_figure_evidence: "Tổng hợp luận điểm từ bằng chứng hình ảnh",
      checked_figure_source_text: "Đối soát chéo chú thích Figure với văn bản gốc",
      reviewed_abstention: "Kiểm tra điều kiện từ chối khi thiếu chứng cứ",
      citation_audit: "Kiểm toán trích dẫn & ánh xạ nguồn PDF gốc",
      publication_gate_applied: "Áp dụng Cổng Xuất Bản (PublicationGate)",
      gpu_finetune_reader_completed: "Reader (GPU Finetune) bóc tách cấu trúc PDF & bảng biểu",
      gpu_finetune_retrieval_completed: "Retrieval (GPU Finetune) truy hồi đa tầng hoàn tất",
      gpu_finetune_summarization_completed: "Summarizer (GPU Finetune) tổng hợp luận điểm hoàn tất",
      gpu_finetune_fact_check_completed: "Fact-Checker (GPU Finetune) kiểm chứng NLI hoàn tất",
      gpu_finetune_report_written: "Writer (GPU Finetune) biên soạn báo cáo học thuật",
      gemini_retrieval_completed: "Retrieval (Gemini) truy hồi ngữ nghĩa & từ khóa hoàn tất",
      gemini_reading_completed: "Reader (Gemini) đọc hiểu tài liệu PDF hoàn tất",
      gemini_summarization_completed: "Summarizer (Gemini) tổng hợp luận điểm hoàn tất",
      gemini_fact_check_completed: "Fact-Checker (Gemini) đối soát luận điểm hoàn tất",
      gemini_report_written: "Writer (Gemini) biên soạn báo cáo hoàn tất",
      cpu_min_agentic_retrieval_completed: "Retrieval (CPU Min) truy hồi tài liệu hoàn tất",
      cpu_min_reading_completed: "Reader (CPU Min) đọc hiểu văn bản & trang PDF hoàn tất",
      cpu_min_page_summary_completed: "Summarizer (CPU Min) tổng hợp luận điểm hoàn tất",
      cpu_min_fact_check_completed: "Fact-Checker (CPU Min) đối soát luận điểm hoàn tất",
      cpu_min_report_written: "Writer (CPU Min) xuất báo cáo hoàn tất",
      cpu_max_agentic_retrieval_completed: "Retrieval (CPU Max) truy hồi BM25 + FTS5 hoàn tất",
      cpu_max_reading_completed: "Reader (CPU Max) bóc tách bố cục PDF hoàn tất",
      cpu_max_page_summary_completed: "Summarizer (CPU Max) tổng hợp trích dẫn sâu hoàn tất",
      cpu_max_fact_check_completed: "Fact-Checker (CPU Max) kiểm chứng NLI hoàn tất",
      cpu_max_report_written: "Writer (CPU Max) biên tập báo cáo học thuật hoàn tất",
    };
    if (map[low]) return map[low];
    if (low === "agent_handoff") {
      const from = (AGENT_PROFILES[normalizeRoleKey(event?.sender)] || { label: event?.sender || "Agent" }).label;
      const to = (AGENT_PROFILES[normalizeRoleKey(event?.recipient)] || { label: event?.recipient || "Agent" }).label;
      const reason = event?.reason ? ` (${event.reason})` : "";
      return `Chuyển giao ${from} → ${to}${reason}`;
    }
    if (low === "agent_handoff_received") {
      const to = (AGENT_PROFILES[normalizeRoleKey(event?.recipient || event?.agent)] || { label: "Agent" }).label;
      return `${to} tiếp nhận yêu cầu bổ sung`;
    }
    if (low === "handoff_outcome_recorded") {
      const status = event?.outcome_status ? ` • ${event.outcome_status}` : "";
      return `Ghi nhận kết quả bàn giao${status}`;
    }
    return raw.replace(/_/g, " ") || "Thực thi bước điều phối";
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

  function extractRealEvidencePool(runData, traces) {
    const pool = [];
    const seen = new Set();

    function pushItem(item) {
      if (!item) return;
      const page = parseInt(item.page ?? item.page_no ?? item.page_number, 10);
      if (!Number.isSafeInteger(page) || page < 1) return;
      const docId = item.catalog_id || item.document_id || item.doc_id || item.source_id || null;
      const docName = item.source_name || item.document_name || item.title || item.source || item.document_id || item.doc_id || null;
      const quote = String(item.quote || item.text || item.snippet || item.excerpt || item.caption || "").trim();
      const bbox = item.normalized_bbox || item.visual_bbox || item.bbox || null;
      const unitId = String(item.source_unit_id || item.unit_id || "");
      const key = `${docId || docName || ""}:${page}:${quote.slice(0, 48)}`;
      if (seen.has(key)) return;
      seen.add(key);
      pool.push({
        page,
        docId,
        docName: docName ? String(docName) : null,
        quote: truncate(quote, 220),
        bbox,
        label: item.label || item.figure_label || null,
        isFigure: Boolean(item.figure_id || item.label || item.image_url),
        isEquation: unitId.startsWith("vis_eq_") || quote.includes("$$"),
        raw: item,
      });
    }

    // 1. citation_audit references (highest fidelity)
    for (const ev of traces) {
      if (!ev || typeof ev !== "object") continue;
      if (ev.action === "citation_audit" && ev.citation_audit && Array.isArray(ev.citation_audit.references)) {
        ev.citation_audit.references.forEach(pushItem);
      }
      if (ev.action === "answer_figures" && Array.isArray(ev.figures)) {
        ev.figures.forEach(pushItem);
      }
      if (ev.action === "figure_reading" && Array.isArray(ev.figures)) {
        ev.figures.forEach(pushItem);
      }
    }

    // 2. evidence_spans / evidence / figures directly on runData
    const rawEvidence = runData?.evidence_spans || runData?.evidence || runData?.result?.evidence || [];
    if (Array.isArray(rawEvidence)) rawEvidence.forEach(pushItem);

    const rawFigures = runData?.figures || runData?.result?.figures || [];
    if (Array.isArray(rawFigures)) rawFigures.forEach(pushItem);

    return pool;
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
    let figuresList = Array.isArray(runData.figures) ? runData.figures : (Array.isArray(runData?.result?.figures) ? runData.result.figures : []);
    let plannerSubQueries = [];
    let plannerIntent = "";
    let plannerComplexity = "";
    let answerStatus = String(runData.answer_status || "").trim();
    let verificationStatus = String(runData.verification_status || runData?.result?.verification_status || "").trim();
    const docNameMap = new Map();
    function addDocName(raw) {
      const cleaned = cleanDocDisplayName(raw);
      const key = docDedupeKey(raw);
      if (cleaned && key && !docNameMap.has(key)) {
        docNameMap.set(key, cleaned);
      }
    }

    if (Array.isArray(sessionMeta?.documents)) {
      sessionMeta.documents.forEach(d => addDocName(d?.title || d?.name));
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
      } else if (act === "citation_audit" && ev.citation_audit && Array.isArray(ev.citation_audit.references)) {
        citationRefs = ev.citation_audit.references;
        citationRefs.forEach(r => addDocName(r && (r.source_name || r.document_name || r.document_id || r.doc_id)));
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

    const evidencePool = extractRealEvidencePool(runData, rawTraces);
    evidencePool.forEach(item => addDocName(item.docName));

    const verifiedClaims = Array.isArray(runData.verified_claims) ? runData.verified_claims : [];
    const rejectedClaims = Array.isArray(runData.rejected_claims) ? runData.rejected_claims : [];
    const supportCount = verifiedClaims.length;
    const rejectCount = rejectedClaims.length;
    const documents = Array.from(docNameMap.values());

    const steps = [];
    const handoffCounts = { revise_rejected_claims: 0, revise_draft: 0, expand_retrieval: 0 };
    let currentRound = 1;
    let prevIncludedTrace = null;
    let evidenceCursorIdx = 0;

    function nextEvidenceForRole(roleKey) {
      if (evidencePool.length === 0) return null;
      if (roleKey === "reader") {
        const fig = evidencePool.find(e => e.isFigure);
        if (fig) return fig;
      }
      const item = evidencePool[evidenceCursorIdx % evidencePool.length];
      evidenceCursorIdx += 1;
      return item;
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
          quote: null,
          handoffKind: null,
          handoffFrom: null,
          handoffTo: null,
          dispatchTarget: null,
          parallelBranches: 1,
          supportCount: null,
          rejectCount: null,
        });
        prevIncludedTrace = ev;
        continue;
      }

      // 2. Agent Handoff (Real Handoff Arc!)
      if (lowAction === "agent_handoff") {
        const fromRole = normalizeRoleKey(ev.sender || ev.agent || ev.node) || "fact_checker";
        const toRole = normalizeRoleKey(ev.recipient) || "summarizer";
        const hKind = extractHandoffKind(fromRole, toRole, ev.reason);
        if (hKind && Object.prototype.hasOwnProperty.call(handoffCounts, hKind)) {
          handoffCounts[hKind] += 1;
        }
        const fromProfile = AGENT_PROFILES[fromRole] || AGENT_PROFILES.fact_checker;
        const toProfile = AGENT_PROFILES[toRole] || AGENT_PROFILES.summarizer;
        const evHit = nextEvidenceForRole(fromRole);

        steps.push({
          step: steps.length + 1,
          station: roleToStation(toRole),
          agentKey: fromRole,
          agentLabel: `${fromProfile.label} ⇢ ${toProfile.label}`,
          title: humanizeActionTitle(rawAction, ev),
          duration: formatDurationLabel(ev, prevIncludedTrace),
          model: inferEngineLabel(ev, servedModels, runMode),
          tools: `Handoff: ${hKind || ev.reason || "coordination"}`,
          excerpt: [
            ev.reason ? `Lý do: ${ev.reason}` : "",
            ev.focus ? `Trọng tâm: ${typeof ev.focus === "string" ? ev.focus : JSON.stringify(ev.focus)}` : "",
            ev.message ? String(ev.message) : "",
          ].filter(Boolean).join("\n") || `Bàn giao trực tiếp từ ${fromProfile.label} sang ${toProfile.label}.`,
          roundIndex: currentRound,
          handoffKind: hKind,
          handoffFrom: roleToStation(fromRole),
          handoffTo: roleToStation(toRole),
          handoffFromRole: fromRole,
          handoffToRole: toRole,
          dispatchTarget: null,
          parallelBranches: 1,
          pdfPage: evHit?.page || null,
          pdfDocId: evHit?.docId || null,
          quote: evHit?.quote || null,
          supportCount: fromRole === "fact_checker" ? supportCount : null,
          rejectCount: fromRole === "fact_checker" ? rejectCount : null,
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
        const targetRole = normalizeRoleKey(ev.next_role || ev.target_agent || ev.next_node);
        const targetStation = targetRole ? roleToStation(targetRole) : "1";
        const targetProfile = AGENT_PROFILES[targetRole] || null;
        const last = steps[steps.length - 1];
        // Deduplicate consecutive dispatches to the exact same station
        if (last && last.station === "hub" && last.dispatchTarget === targetStation) {
          continue;
        }
        const reasonStr = ev.reason || ev.proposed_action || ev.policy_source || "Điều phối bước tiếp theo";
        steps.push({
          step: steps.length + 1,
          station: "hub",
          agentKey: "supervisor",
          agentLabel: lowAction === "supervisor_decision_evaluated" ? "Supervisor • Gatekeeper" : "Supervisor • Hub",
          title: targetProfile
            ? `Điều phối → ${targetProfile.label} (${truncate(reasonStr, 46)})`
            : humanizeActionTitle(rawAction, ev),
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
          handoffKind: null,
          handoffFrom: null,
          handoffTo: null,
          parallelBranches: 1,
          pdfPage: null,
          pdfDocId: null,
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
        const evHit = nextEvidenceForRole("retrieval");
        const isParallel = branches > 1 || lowAction.includes("parallel") || lowAction.includes("dag");
        const detailText = typeof ev.details === "string"
          ? ev.details
          : (ev.details && typeof ev.details === "object" ? JSON.stringify(ev.details) : "");

        steps.push({
          step: steps.length + 1,
          station: "1",
          agentKey: detectedRole,
          agentLabel: detectedRole === "scout" ? "Scout" : (isParallel ? `Retrieval ×${branches}` : "Retrieval"),
          title: humanizeActionTitle(rawAction, ev),
          duration: formatDurationLabel(ev, prevIncludedTrace),
          model: inferEngineLabel(ev, servedModels, runMode),
          tools: detectedRole === "scout"
            ? (lowAction === "bypass_discovery" ? "Kho tài liệu cục bộ" : "ArXiv / CrossRef Scout")
            : (isParallel ? `DAG Song song (${branches} nhánh) • BM25 + Dense + RRF` : "Hybrid Retrieval (BM25 + Dense + RRF)"),
          excerpt: [
            detailText,
            documents.length > 0 ? `Tài liệu: ${documents.slice(0, 3).join(", ")}` : "",
            evHit?.quote ? `Đoạn truy hồi (Trang ${evHit.page}): "${truncate(evHit.quote, 140)}"` : "",
          ].filter(Boolean).join("\n") || humanizeActionTitle(rawAction, ev),
          roundIndex: currentRound,
          parallelBranches: isParallel ? Math.min(3, Math.max(2, branches)) : 1,
          subQueries: plannerSubQueries,
          pdfPage: evHit?.page || (documents.length > 0 ? 1 : null),
          pdfDocId: evHit?.docId || null,
          quote: evHit?.quote || null,
          handoffKind: null,
          handoffFrom: null,
          handoffTo: null,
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
        const firstFig = evFigures[0] || null;
        const evHit = firstFig
          ? {
              page: parseInt(firstFig.page ?? firstFig.page_no, 10) || null,
              docId: firstFig.catalog_id || firstFig.document_id || null,
              quote: firstFig.caption || firstFig.label || "",
              bbox: firstFig.normalized_bbox || firstFig.visual_bbox || firstFig.bbox || null,
              isFigure: true,
              raw: firstFig,
            }
          : nextEvidenceForRole("reader");
        const isEq = lowAction.includes("equation");
        const isFig = lowAction.includes("figure") || evFigures.length > 0;
        const detailText = typeof ev.details === "string" ? ev.details : "";

        steps.push({
          step: steps.length + 1,
          station: "2",
          agentKey: "reader",
          agentLabel: isEq ? "Reader • Equation OCR" : (isFig ? "Reader • Figure Vision" : "Reader"),
          title: humanizeActionTitle(rawAction, ev),
          duration: formatDurationLabel(ev, prevIncludedTrace),
          model: inferEngineLabel(ev, servedModels, runMode),
          tools: isEq ? "Vision Equation OCR" : (isFig ? `Figure Extraction (${evFigures.length || figuresList.length})` : "PyMuPDF Layout & Table Parser"),
          excerpt: [
            detailText,
            evHit?.page ? `Trang PDF đang đọc: Trang ${evHit.page}` : "",
            evHit?.quote ? `Trích đoạn: "${truncate(evHit.quote, 150)}"` : "",
          ].filter(Boolean).join("\n") || "Đọc hiểu văn bản, công thức và bảng biểu từ PDF gốc.",
          roundIndex: currentRound,
          isEquationOcr: isEq,
          isFigureReading: isFig,
          figureBox: evHit?.isFigure ? evHit.raw : null,
          pdfPage: evHit?.page || null,
          pdfDocId: evHit?.docId || null,
          quote: evHit?.quote || null,
          handoffKind: null,
          handoffFrom: null,
          handoffTo: null,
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
        const detailText = typeof ev.details === "string" ? ev.details : "";
        const evHit = nextEvidenceForRole("summarizer");
        const claimPreview = verifiedClaims[0]
          ? truncate(verifiedClaims[0].claim || verifiedClaims[0].text || "", 140)
          : "";
        steps.push({
          step: steps.length + 1,
          station: "3",
          agentKey: "summarizer",
          agentLabel: "Summarizer",
          title: humanizeActionTitle(rawAction, ev),
          duration: formatDurationLabel(ev, prevIncludedTrace),
          model: inferEngineLabel(ev, servedModels, runMode),
          tools: "Synthesis & Inner Critic",
          excerpt: [
            detailText,
            verifiedClaims.length + rejectedClaims.length > 0
              ? `Tổng hợp ${verifiedClaims.length + rejectedClaims.length} luận điểm ứng viên từ chứng cứ.`
              : "",
            claimPreview ? `Luận điểm tiêu biểu: "${claimPreview}"` : "",
          ].filter(Boolean).join("\n") || "Đúc kết luận điểm khoa học và tự phản biện Inner Critic.",
          roundIndex: currentRound,
          pdfPage: evHit?.page || null,
          pdfDocId: evHit?.docId || null,
          quote: evHit?.quote || null,
          handoffKind: null,
          handoffFrom: null,
          handoffTo: null,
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
        const detailText = typeof ev.details === "string" ? ev.details : "";
        const evHit = nextEvidenceForRole("fact_checker");
        steps.push({
          step: steps.length + 1,
          station: "4",
          agentKey: "fact_checker",
          agentLabel: "Fact-Checker",
          title: humanizeActionTitle(rawAction, ev),
          duration: formatDurationLabel(ev, prevIncludedTrace),
          model: inferEngineLabel(ev, servedModels, runMode),
          tools: "Cross-NLI Verification",
          excerpt: [
            detailText,
            `Kết quả thẩm định thực tế: SUPPORT(${supportCount}) • REJECT(${rejectCount})`,
            evHit?.quote ? `Đối chiếu Trang ${evHit.page}: "${truncate(evHit.quote, 130)}"` : "",
          ].filter(Boolean).join("\n"),
          roundIndex: currentRound,
          pdfPage: evHit?.page || null,
          pdfDocId: evHit?.docId || null,
          quote: evHit?.quote || null,
          handoffKind: null,
          handoffFrom: null,
          handoffTo: null,
          dispatchTarget: null,
          parallelBranches: 1,
          supportCount,
          rejectCount,
        });
        prevIncludedTrace = ev;
        continue;
      }

      // 8. Writer, Citation Audit & PublicationGate (Station 5)
      if (detectedRole === "writer" || lowAction === "citation_audit" || lowAction === "publication_gate_applied" || lowAction === "run_outcome") {
        // Avoid adding duplicate run_outcome right after publication_gate/writer
        if (lowAction === "run_outcome" && steps.length > 0 && steps[steps.length - 1].station === "5") {
          steps[steps.length - 1].answerStatus = answerStatus || steps[steps.length - 1].answerStatus;
          continue;
        }
        const firstRef = citationRefs[0] || evidencePool[0] || null;
        const refPage = firstRef ? (parseInt(firstRef.page ?? firstRef.page_no, 10) || null) : null;
        const detailText = typeof ev.details === "string" ? ev.details : "";
        const gateInfo = lowAction === "publication_gate_applied"
          ? `Policy: ${ev.policy || "default"} • Allowed: ${(ev.allowed_claim_ids || []).length} • Blocked: ${(ev.blocked_claim_ids || []).length}`
          : "";
        const auditInfo = lowAction === "citation_audit"
          ? `Đã kiểm toán ${citationRefs.length} nguồn trích dẫn PDF hợp lệ.`
          : "";

        steps.push({
          step: steps.length + 1,
          station: "5",
          agentKey: "writer",
          agentLabel: lowAction === "publication_gate_applied" ? "Writer • Gate" : "Writer",
          title: humanizeActionTitle(rawAction, ev),
          duration: formatDurationLabel(ev, prevIncludedTrace),
          model: inferEngineLabel(ev, servedModels, runMode),
          tools: lowAction === "citation_audit" ? "Citation Audit" : (lowAction === "publication_gate_applied" ? "PublicationGate" : "Academic Report Writer"),
          excerpt: [
            detailText,
            auditInfo,
            gateInfo,
            answerStatus ? `Trạng thái xuất bản: ${answerStatus}` : "",
          ].filter(Boolean).join("\n") || "Biên soạn báo cáo học thuật & gắn trích dẫn trang PDF gốc.",
          roundIndex: currentRound,
          answerStatus,
          citationCount: citationRefs.length || evidencePool.length,
          pdfPage: refPage,
          pdfDocId: firstRef?.catalog_id || firstRef?.document_id || firstRef?.docId || null,
          quote: firstRef?.quote || null,
          handoffKind: null,
          handoffFrom: null,
          handoffTo: null,
          dispatchTarget: null,
          parallelBranches: 1,
          supportCount,
          rejectCount,
        });
        prevIncludedTrace = ev;
      }
    }

    // Collapse back-to-back identical (station, agentKey, title) rows to keep animation crisp
    const compacted = [];
    for (const s of steps) {
      const prev = compacted[compacted.length - 1];
      if (prev && prev.station === s.station && prev.agentKey === s.agentKey && prev.title === s.title && !s.handoffKind) {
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
        title: "Tiếp nhận và phân tích câu hỏi nghiên cứu",
        duration: "—",
        model: runMode || "SupervisorPlanner",
        tools: "Query Intake",
        excerpt: q,
        roundIndex: 1,
        subQueries: plannerSubQueries,
        pdfPage: null,
        pdfDocId: null,
        quote: null,
        handoffKind: null,
        handoffFrom: null,
        handoffTo: null,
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
            title: `Truy hồi ${evidencePool.length} đoạn chứng cứ từ tài liệu`,
            duration: "—",
            model: runMode || "Hybrid Retrieval",
            tools: "BM25 + Dense + RRF",
            excerpt: evidencePool[0]?.quote || documents.join(", ") || "Đã truy hồi chứng cứ nguồn.",
            roundIndex: 1,
            pdfPage: evidencePool[0]?.page || 1,
            pdfDocId: evidencePool[0]?.docId || null,
            quote: evidencePool[0]?.quote || null,
            handoffKind: null,
            handoffFrom: null,
            handoffTo: null,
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
          title: "Hoàn tất báo cáo nghiên cứu",
          duration: "—",
          model: runMode || "Writer",
          tools: "Report Generation",
          excerpt: truncate(runData.final_report || "Báo cáo đã hoàn tất.", 200),
          roundIndex: 1,
          answerStatus: answerStatus || "COMPLETED",
          citationCount: evidencePool.length,
          pdfPage: evidencePool[0]?.page || null,
          pdfDocId: evidencePool[0]?.docId || null,
          quote: evidencePool[0]?.quote || null,
          handoffKind: null,
          handoffFrom: null,
          handoffTo: null,
          dispatchTarget: null,
          parallelBranches: 1,
          supportCount,
          rejectCount,
        });
      }
    }

    // If run is LIVE ("processing" / "running"), append a live in-progress cursor indicator for the next active role
    const isLive = runData.status === "processing" || runData.status === "running";
    if (isLive && compacted.length > 0) {
      const last = compacted[compacted.length - 1];
      let nextRole = "retrieval";
      if (last.dispatchRole) nextRole = last.dispatchRole;
      else if (last.handoffToRole) nextRole = last.handoffToRole;
      else if (last.agentKey === "supervisor" && last.station === "0") nextRole = "retrieval";
      else if (last.agentKey === "scout") nextRole = "retrieval";
      else if (last.agentKey === "retrieval") nextRole = "reader";
      else if (last.agentKey === "reader") nextRole = "summarizer";
      else if (last.agentKey === "summarizer") nextRole = "fact_checker";
      else if (last.agentKey === "fact_checker") nextRole = "writer";
      else nextRole = last.agentKey;

      const nextProfile = AGENT_PROFILES[nextRole] || AGENT_PROFILES.supervisor;
      compacted.push({
        step: compacted.length + 1,
        station: roleToStation(nextRole),
        agentKey: nextRole,
        agentLabel: `${nextProfile.label} • Live`,
        title: `${nextProfile.label} đang xử lý...`,
        duration: "Live",
        model: servedModels[nextRole] || runMode || "Đang suy luận",
        tools: "Live Execution",
        excerpt: `Đang chờ kết quả thời gian thực từ ${nextProfile.label}...`,
        roundIndex: currentRound,
        isLiveInProgress: true,
        pdfPage: evidencePool[0]?.page || (documents.length > 0 ? 1 : null),
        pdfDocId: evidencePool[0]?.docId || null,
        quote: null,
        handoffKind: null,
        handoffFrom: null,
        handoffTo: null,
        dispatchTarget: null,
        parallelBranches: nextRole === "retrieval" && plannerSubQueries.length > 1 ? Math.min(3, plannerSubQueries.length) : 1,
        supportCount: null,
        rejectCount: null,
      });
    }

    return {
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
      supportCount,
      rejectCount,
      citationCount: citationRefs.length || evidencePool.length,
      figureCount: figuresList.length,
      totalTokens,
      servedModels,
      handoffCounts,
      evidencePool,
      steps: compacted,
    };
  }

  /* ==================== LIVE 5-STAGE RESOLVER (RESEARCH VIEW BAR) ==================== */
  function resolveLiveStageIndex(runData) {
    if (!runData || typeof runData !== "object") return { index: 0, text: "Đang khởi tạo quy trình điều phối..." };
    if (runData.status === "completed") {
      return { index: 5, text: "Đã hoàn tất phân tích & kiểm chứng nguồn PDF" };
    }
    const traces = Array.isArray(runData.reasoning_trace) ? runData.reasoning_trace : [];
    let lastStageIdx = 0;
    let statusText = "Supervisor & Scout đang kiểm tra phạm vi tài liệu...";

    for (let i = traces.length - 1; i >= 0; i--) {
      const ev = traces[i];
      if (!ev || typeof ev !== "object") continue;
      const act = String(ev.action || "").toLowerCase();
      if (!act || IGNORED_TELEMETRY_ACTIONS.has(act)) continue;
      const role = normalizeRoleKey(ev.agent || ev.node || act);
      if (act === "agent_handoff" && ev.recipient) {
        const rec = normalizeRoleKey(ev.recipient);
        if (rec === "retrieval") { lastStageIdx = 1; statusText = "Đang quay lại Retrieval để bổ sung chứng cứ còn thiếu..."; break; }
        if (rec === "summarizer") { lastStageIdx = 3; statusText = "Đang phản hồi Summarizer chỉnh sửa luận điểm..."; break; }
      }
      if (role === "writer" || act === "citation_audit" || act === "publication_gate_applied") {
        lastStageIdx = 4;
        statusText = "Writer đang biên soạn báo cáo & kiểm toán trích dẫn...";
        break;
      }
      if (role === "fact_checker") {
        lastStageIdx = 3;
        statusText = "Fact-Checker đang thẩm định NLI từng luận điểm...";
        break;
      }
      if (role === "summarizer") {
        lastStageIdx = 3;
        statusText = "Summarizer & Fact-Checker đang tổng hợp và đối soát...";
        break;
      }
      if (role === "reader") {
        lastStageIdx = 2;
        statusText = act.includes("equation")
          ? "Reader đang nhận diện công thức toán (Equation OCR)..."
          : (act.includes("figure") ? "Reader đang phân tích hình minh họa (Figure Vision)..." : "Reader đang đọc hiểu bảng biểu & văn bản PDF...");
        break;
      }
      if (role === "retrieval") {
        lastStageIdx = 1;
        statusText = "Retrieval đang truy hồi đa tầng (BM25 + Dense + RRF)...";
        break;
      }
      if (role === "scout" || role === "supervisor") {
        lastStageIdx = 0;
        statusText = "Supervisor & Scout đang phân rã truy vấn & xác định tài liệu...";
        break;
      }
    }
    return { index: lastStageIdx, text: statusText };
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
          <svg class="ams-cursor-svg" viewBox="0 0 24 24" fill="${color}" stroke="#ffffff" stroke-width="2" stroke-linejoin="round">
            <path d="M4 2l16 10-7 2-3 7z"/>
          </svg>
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
      node.classList.remove("is-clicking");
      void node.offsetWidth;
      node.classList.add("is-clicking");
      setTimeout(() => node.classList.remove("is-clicking"), 760);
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

      // Trạm 3: Summarizer & Inner Critic
      const st3 = document.getElementById("amsSt3Body");
      if (st3) {
        const sumModel = sb.servedModels?.summarizer || sb.mode || "Summarizer";
        const totalClaims = sb.supportCount + sb.rejectCount;
        st3.innerHTML = `
          <div class="ams-pill-group">
            <span class="ams-mini-pill violet">${escapeHtml(truncate(sumModel, 26))}</span>
            ${totalClaims > 0 ? `<span class="ams-mini-pill">${totalClaims} luận điểm</span>` : ""}
          </div>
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

      // Trạm 5: Writer & PublicationGate
      const st5 = document.getElementById("amsSt5Body");
      if (st5) {
        const verdict = sb.answerStatus || (sb.isLive ? "ĐANG XỬ LÝ" : "COMPLETED");
        const verdictCls = verdict.includes("INSUFFICIENT") || verdict.includes("NOT_FOUND") ? "amber" : "support";
        st5.innerHTML = `
          <div class="ams-pill-group">
            <span class="ams-mini-pill ${verdictCls}">${escapeHtml(verdict)}</span>
            <span class="ams-mini-pill highlight">${sb.citationCount} trích dẫn</span>
          </div>
          <div style="font-size:11px;color:#52525b;">
            ${sb.totalTokens > 0 ? `Tổng token thực tế: ${sb.totalTokens.toLocaleString("vi-VN")}` : "Kiểm toán trích dẫn & xuất báo cáo"}
          </div>
        `;
      }
    }

    function renderTimelineList(sb) {
      if (!els.timelineList) return;
      if (!sb || sb.steps.length === 0) {
        els.timelineList.innerHTML = "";
        if (els.timelineCount) els.timelineCount.textContent = "0 bước";
        return;
      }
      if (els.timelineCount) els.timelineCount.textContent = `${sb.steps.length} bước`;
      els.timelineList.innerHTML = sb.steps.map((s, idx) => {
        const profile = AGENT_PROFILES[s.agentKey] || AGENT_PROFILES.supervisor;
        let handoffBadge = "";
        if (s.handoffKind) {
          const cls = s.handoffKind === "revise_draft" ? " violet" : (s.handoffKind === "expand_retrieval" ? " teal" : "");
          handoffBadge = `<span class="ams-tl-handoff-tag${cls}">↺ ${escapeHtml(s.handoffKind)}</span>`;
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

    function animateCursorsForStep(step) {
      if (!step) return;
      ensureCursorsMounted();

      // Dim inactive cursors, hide parallel burst sub-cursors by default
      state.cursorNodes.forEach((node, key) => {
        if (key.startsWith("retrieval_p")) {
          node.classList.add("is-hidden");
          node.classList.remove("is-parallel", "is-active");
        } else {
          node.classList.remove("is-active");
        }
      });

      const activeKey = AGENT_PROFILES[step.agentKey] ? step.agentKey : "supervisor";
      const activeNode = state.cursorNodes.get(activeKey);
      if (activeNode) {
        activeNode.classList.add("is-active");
        const bubble = activeNode.querySelector(".ams-cursor-bubble");
        if (bubble) bubble.textContent = truncate(step.title, 36);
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

      // 2. Hub Dispatch: Supervisor flies to Hub then points slightly toward target station!
      if (step.station === "hub") {
        const hubPt = getAnchorPoint("hub", 0.56, 0.46);
        let aimX = hubPt.x;
        let aimY = hubPt.y;
        if (step.dispatchTarget && stationEls[step.dispatchTarget]) {
          const targetPt = getAnchorPoint(step.dispatchTarget, 0.5, 0.5);
          const dx = targetPt.x - hubPt.x;
          const dy = targetPt.y - hubPt.y;
          const dist = Math.hypot(dx, dy) || 1;
          aimX = hubPt.x + (dx / dist) * 34;
          aimY = hubPt.y + (dy / dist) * 34;
        }
        animateCursorBezier("supervisor", aimX, aimY, { durationMs: 520, clickOnArrive: true });
        return;
      }

      // 3. Parallel Retrieval Burst on Trạm 1: spawn multiple Retrieval cursors scanning simultaneously!
      if (step.station === "1" && step.agentKey === "retrieval" && step.parallelBranches > 1) {
        const mainPt = getAnchorPoint("1", 0.28, 0.48);
        animateCursorBezier("retrieval", mainPt.x, mainPt.y, { durationMs: 500, clickOnArrive: true });

        const fanTargets = [
          [0.44, 0.68],
          [0.72, 0.46],
          [0.64, 0.78],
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
          if (pBubble) pBubble.textContent = sq ? truncate(sq, 24) : `Nhánh song song #${i}`;
          const startPt = getAnchorPoint("hub", 0.5, 0.5);
          if (!state.cursorPositions.has(pid)) {
            setCursorPositionImmediate(pid, startPt.x, startPt.y);
          }
          const [fx, fy] = fanTargets[i - 1];
          const pt = getAnchorPoint("1", fx, fy);
          animateCursorBezier(pid, pt.x, pt.y, { durationMs: 520 + i * 90, clickOnArrive: true });
        }
        return;
      }

      // 4. Standard station focus: fly smoothly to an authentic point inside that station
      const targetAnchorMap = {
        "0": [0.42, 0.52],
        "1": [0.46, 0.54],
        "2": [0.62, 0.64], // right onto the mini PDF Equation OCR / Figure box!
        "3": [0.46, 0.52],
        "4": [0.44, 0.46], // right onto SUPPORT / REJECT badges!
        "5": [0.48, 0.52],
      };
      const [fx, fy] = targetAnchorMap[step.station] || [0.5, 0.5];
      const pt = getAnchorPoint(step.station, fx, fy);
      animateCursorBezier(activeKey, pt.x, pt.y, { durationMs: 560, clickOnArrive: true });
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

    function onLiveRunUpdate(runData, sessionMeta = {}) {
      if (!runData) return;
      if (sessionMeta && Object.keys(sessionMeta).length > 0) {
        state.sessionMeta = { ...state.sessionMeta, ...sessionMeta };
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
        if (state.particleRaf) {
          cancelAnimationFrame(state.particleRaf);
          state.particleRaf = 0;
        }
      }
    }

    function reset() {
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

    // Click any Station card -> seek straight to the latest step at that station!
    Object.entries(stationEls).forEach(([stKey, el]) => {
      if (!el) return;
      el.addEventListener("click", () => {
        if (!state.storyboard || state.storyboard.steps.length === 0) return;
        const idx = state.storyboard.steps.findIndex(s => s.station === stKey);
        if (idx >= 0) {
          stopPlayback();
          state.followLive = false;
          goToStep(idx);
        }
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

    return {
      setSessionRuns,
      openRunReplay,
      onLiveRunUpdate,
      setVisible,
      reset,
      goToStep,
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
  function createPdfAgentOverlay() {
    const toggleBtn = document.getElementById("pdfAgentOverlayBtn");
    const pdfjsContainer = document.getElementById("pdfjsContainer");
    const pagesStack = document.getElementById("pdfPagesStack");

    const state = {
      enabled: localStorage.getItem("researchdesk_pdf_agent_overlay") !== "0",
      userTookScrollControl: false,
      cancelScroll: null,
      fadeTimer: null,
      cursorEl: null,
      currentPage: null,
      lastLiveSignature: "",
    };

    function syncToggleButton() {
      if (!toggleBtn) return;
      toggleBtn.classList.toggle("active", state.enabled);
      toggleBtn.setAttribute("aria-pressed", state.enabled ? "true" : "false");
    }

    function clearCursor() {
      if (state.fadeTimer) {
        clearTimeout(state.fadeTimer);
        state.fadeTimer = null;
      }
      if (state.cursorEl && state.cursorEl.parentNode) {
        state.cursorEl.remove();
      }
      state.cursorEl = null;
      state.currentPage = null;
    }

    // Respect manual user scroll immediately (same philosophy as smoothMotion.ts!)
    function onManualScrollIntent() {
      if (state.cancelScroll) {
        state.cancelScroll();
        state.cancelScroll = null;
      }
      state.userTookScrollControl = true;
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
        localStorage.setItem("researchdesk_pdf_agent_overlay", state.enabled ? "1" : "0");
        syncToggleButton();
        if (!state.enabled) clearCursor();
      });
    }

    function renderCursorOnPage(pageNo, { xPx = null, yPx = null, xPercent = 48, yPercent = 34, agentLabel = "Agent", actionText = "", color = "#004ac6", autoHideMs = 0, autoScroll = true } = {}) {
      if (!state.enabled || !pagesStack) return;
      const p = Math.max(1, parseInt(pageNo, 10) || 1);
      const wrapper = pagesStack.querySelector(`.pdf-page-wrapper[data-page="${p}"]`);
      if (!wrapper) return;

      if (state.fadeTimer) {
        clearTimeout(state.fadeTimer);
        state.fadeTimer = null;
      }

      const w = wrapper.clientWidth || parseFloat(wrapper.style.width) || 460;
      const h = wrapper.clientHeight || parseFloat(wrapper.style.height) || 640;
      const clampedX = Math.max(12, Math.min(w - 150, xPx !== null ? xPx : (w * xPercent) / 100));
      const clampedY = Math.max(12, Math.min(h - 56, yPx !== null ? yPx : (h * yPercent) / 100));

      if (!state.cursorEl || state.cursorEl.parentNode !== wrapper) {
        clearCursor();
        const el = document.createElement("div");
        el.className = "pdf-agent-cursor";
        el.innerHTML = `
          <div class="pdf-agent-cursor-icon-wrap">
            <span class="pdf-agent-cursor-ping"></span>
            <svg width="18" height="18" viewBox="0 0 24 24" stroke="#ffffff" stroke-width="2" stroke-linejoin="round" style="position:relative;filter:drop-shadow(0 2px 4px rgba(15,23,42,0.28))">
              <path d="M4 2l16 10-7 2-3 7z"/>
            </svg>
          </div>
          <div class="pdf-agent-cursor-tags">
            <span class="pdf-agent-cursor-name"></span>
            <span class="pdf-agent-cursor-action"></span>
          </div>
        `;
        // Initial subtle glide-in offset
        el.style.transform = `translate3d(${Math.max(8, Math.round(clampedX - 28))}px, ${Math.max(8, Math.round(clampedY - 18))}px, 0)`;
        wrapper.appendChild(el);
        state.cursorEl = el;
        state.currentPage = p;
        void el.offsetWidth;
      }

      const svg = state.cursorEl.querySelector("svg");
      const ping = state.cursorEl.querySelector(".pdf-agent-cursor-ping");
      const nameEl = state.cursorEl.querySelector(".pdf-agent-cursor-name");
      const actEl = state.cursorEl.querySelector(".pdf-agent-cursor-action");
      if (svg) svg.setAttribute("fill", color);
      if (ping) ping.style.backgroundColor = color;
      if (nameEl) {
        nameEl.textContent = agentLabel;
        nameEl.style.backgroundColor = color;
      }
      if (actEl) {
        actEl.textContent = actionText || `Đang xử lý Trang ${p}`;
        actEl.style.display = actionText ? "block" : "none";
      }

      state.cursorEl.classList.remove("fading");
      state.cursorEl.style.transform = `translate3d(${Math.round(clampedX)}px, ${Math.round(clampedY)}px, 0)`;

      if (autoScroll && pdfjsContainer && !state.userTookScrollControl) {
        const targetTop = Math.max(0, wrapper.offsetTop + clampedY - pdfjsContainer.clientHeight * 0.36);
        if (state.cancelScroll) state.cancelScroll();
        state.cancelScroll = smoothScrollTo(pdfjsContainer, targetTop, 720);
      }

      if (autoHideMs > 0) {
        state.fadeTimer = setTimeout(() => {
          if (state.cursorEl) state.cursorEl.classList.add("fading");
          state.fadeTimer = setTimeout(() => clearCursor(), 320);
        }, autoHideMs);
      }
    }

    function pointAtCitation({ pageNo, scrollTarget = null, agentLabel = "Reader • Trích dẫn", actionText = "", color = "#004ac6" } = {}) {
      if (!state.enabled || !pagesStack) return;
      const p = Math.max(1, parseInt(pageNo, 10) || 1);
      const wrapper = pagesStack.querySelector(`.pdf-page-wrapper[data-page="${p}"]`);
      if (!wrapper) return;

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
        autoScroll: false, // citation navigation already scrolls cleanly via Wave 24!
      });
    }

    function onLiveRunStart() {
      state.userTookScrollControl = false;
      state.lastLiveSignature = "";
    }

    function onLiveRunUpdate(runData, { ensurePageRendered } = {}) {
      if (!state.enabled || !runData || !pagesStack) return;
      if (runData.status === "completed" || runData.status === "failed" || runData.status === "cancelled") {
        // Land calmly on the primary real evidence page if available, then fade cleanly
        const sb = compileRunToStoryboard(runData);
        const firstEv = sb.evidencePool?.[0];
        if (firstEv && firstEv.page && pagesStack.querySelector(`.pdf-page-wrapper[data-page="${firstEv.page}"]`)) {
          renderCursorOnPage(firstEv.page, {
            xPercent: 44,
            yPercent: 40,
            agentLabel: "Writer • Hoàn tất",
            actionText: `Đã xác minh trích dẫn Trang ${firstEv.page}`,
            color: "#059669",
            autoHideMs: 2600,
            autoScroll: false,
          });
        } else {
          clearCursor();
        }
        return;
      }

      // Only animate on PDF when the PDF viewer is actually mounted & visible
      if (!pdfjsContainer || pdfjsContainer.style.display === "none") return;

      const sb = compileRunToStoryboard(runData);
      const lastStep = sb.steps[sb.steps.length - 1];
      if (!lastStep) return;

      const sig = `${sb.runId}:${sb.steps.length}:${lastStep.agentKey}:${lastStep.pdfPage || 1}`;
      if (sig === state.lastLiveSignature) return;
      state.lastLiveSignature = sig;

      const profile = AGENT_PROFILES[lastStep.agentKey] || AGENT_PROFILES.supervisor;
      const totalPages = pagesStack.querySelectorAll(".pdf-page-wrapper").length || 1;
      const targetPage = Math.min(totalPages, Math.max(1, lastStep.pdfPage || 1));

      if (typeof ensurePageRendered === "function") {
        try { ensurePageRendered(targetPage); } catch (_) {}
      }

      const stageBand = {
        supervisor: [42, 22],
        scout: [50, 26],
        retrieval: [34, 48],
        reader: [58, 56],
        summarizer: [44, 62],
        fact_checker: [38, 44],
        writer: [48, 38],
      };
      const [xPct, yPct] = stageBand[lastStep.agentKey] || [45, 36];

      renderCursorOnPage(targetPage, {
        xPercent: xPct,
        yPercent: yPct,
        agentLabel: lastStep.agentLabel,
        actionText: truncate(lastStep.title, 44),
        color: profile.color,
        autoHideMs: 0,
        autoScroll: true,
      });
    }

    return {
      isEnabled: () => state.enabled,
      onLiveRunStart,
      onLiveRunUpdate,
      pointAtCitation,
      clearCursor,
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
      scout: { label: "Agent 0 • Scout", short: "A0", color: "#0284c7" },
      retrieval: { label: "Agent 1 • Retrieval", short: "A1", color: "#0f766e" },
      reader: { label: "Agent 2 • Reader", short: "A2", color: "#d97706" },
      summarizer: { label: "Agent 3 • Summarizer", short: "A3", color: "#6d28d9" },
      fact_checker: { label: "Agent 4 • Fact-Checker", short: "A4", color: "#059669" },
      writer: { label: "Agent 5 • Writer", short: "A5", color: "#1d4ed8" },
    };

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
      pdfScale: 1.0,
      pdfLayout: "detail", // "detail" (1-col readable) | "overview" (2-col multi-page bird's-eye grid!)
      followAgent: "auto", // "auto" | "scout" | "retrieval" | "reader" | "summarizer" | "fact_checker" | "writer"
      currentPage: 1,
      pageSlots: new Map(),
      pageObserver: null,
      pdfJobId: 0,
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
      activeExtractions: new Map(), // clusterKey -> { agentKey, target, tone, tagText, verified }
      renderedClusters: new Map(), // key -> { pageNo, clusterBounds, ribbons, els[] }
      scrollSyncRaf: 0,
      timers: [],
      typewriter: null,
      hasStartedForRunId: null,
      choreoGen: 0,
      // Real-time live streaming state (Wave 30)
      isLiveStreaming: false,
      liveRunId: null,
      livePdfDocForRunId: null,
      livePdfPromise: null,
      liveAppliedSteps: new Set(),
      liveLastStep: -1,
      livePatrolTimer: null,
      livePatrolPhase: 0,
      liveWaitingRole: null,
      liveWaitingPage: 1,
      liveWaitingAction: "",
      liveFeedItems: [],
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
      stopLivePatrol();
    }

    function cancelAllCursorAnims() {
      state.cursorAnims.forEach(rafId => cancelAnimationFrame(rafId));
      state.cursorAnims.clear();
    }

    function stopTheatre({ clearTypewriter = true } = {}) {
      state.choreoGen++;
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
      if (els.pdfPageInd) els.pdfPageInd.textContent = `Trang ${p} / ${total}`;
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
            <span class="pdf-agent-cursor-ping" style="background:${meta.color}"></span>
            <svg width="18" height="18" viewBox="0 0 24 24" fill="${meta.color}" stroke="#ffffff" stroke-width="2" stroke-linejoin="round" style="position:relative;filter:drop-shadow(0 2px 4px rgba(28,25,23,0.28))">
              <path d="M4 2l16 10-7 2-3 7z"/>
            </svg>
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
      if (state.pdfLayout === "overview") return false; // Bird's-eye overview shows multiple pages at once!
      if (state.followAgent !== "auto") {
        return state.followAgent === agentKey;
      }
      if (state.userScrolledPdf) return false;
      return Boolean(isLeadAuto);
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

    function setTheatreCursorPos(agentKey, x, y, pageRight = 560) {
      const node = state.cursorNodes.get(agentKey);
      if (!node) return;
      state.cursorPos.set(agentKey, { x, y });
      node.style.transform = `translate3d(${Math.round(x)}px, ${Math.round(y)}px, 0)`;
      const flipThreshold = state.pdfLayout === "overview" ? 128 : 195;
      node.classList.toggle("flip-left", x > pageRight - flipThreshold);
    }

    // Spread multiple visible cursors sharing the same PDF page so tags NEVER pile up over tables/figures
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
        if (items.length <= 1) return;
        const slot = state.pageSlots.get(pNo);
        const vpW = slot?.viewport?.width || 480;
        const vpH = slot?.viewport?.height || 660;
        items.sort((a, b) => (ROLE_PRIORITY[a.agentKey] ?? 9) - (ROLE_PRIORITY[b.agentKey] ?? 9));

        const placed = [];
        for (const item of items) {
          let lx = item.anchor.localX;
          let ly = item.anchor.localY;
          let attempts = 0;
          const offsets = [
            [0, 0],
            [0, -44],
            [0, 46],
            [Math.min(185, vpW * 0.36), -38],
            [-Math.min(140, vpW * 0.28), 46],
            [Math.min(185, vpW * 0.36), 46],
            [0, -86],
            [0, 88],
          ];
          for (const [ox, oy] of offsets) {
            const cx = Math.max(10, Math.min(vpW - 28, item.anchor.localX + ox));
            const cy = Math.max(10, Math.min(vpH - 36, item.anchor.localY + oy));
            const collides = placed.some(p => Math.abs(p.x - cx) < 156 && Math.abs(p.y - cy) < 40);
            if (!collides || attempts === offsets.length - 1) {
              lx = cx;
              ly = cy;
              break;
            }
            attempts++;
          }
          placed.push({ x: lx, y: ly });
          const pt = pageLocalToStackCoords(pNo, lx, ly);
          setTheatreCursorPos(item.agentKey, pt.x, pt.y, pt.pageRight);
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

    function moveTheatreCursor(agentKey, pageNo, localX, localY, {
      actionText = "",
      durationMs = 540,
      roleMode = "active", // "active" | "copilot" | "sweeping"
      arcSide = 1,
      straight = false,
      onArrive = null,
    } = {}) {
      ensureTheatreCursorsLayer();
      const node = state.cursorNodes.get(agentKey);
      if (!node) return;
      const prevRaf = state.cursorAnims.get(agentKey);
      if (prevRaf) {
        cancelAnimationFrame(prevRaf);
        state.cursorAnims.delete(agentKey);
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
      const effDur = Math.max(120, Math.round(durationMs / Math.max(0.6, state.speed)));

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
          state.cursorAnims.set(agentKey, requestAnimationFrame(frame));
        } else {
          state.cursorAnims.delete(agentKey);
          rebalancePageCursors(pageNo);
          if (typeof onArrive === "function") onArrive();
        }
      }
      state.cursorAnims.set(agentKey, requestAnimationFrame(frame));
    }

    // Dynamic rAF scroll: recalculates target offsetTop every frame so lazy page resizes NEVER overshoot/undershoot!
    function scrollPdfToTarget(pageNo, localY, durationMs = 740) {
      if (!els.pdfScroll || state.userScrolledPdf) return Promise.resolve();
      const slot = state.pageSlots.get(pageNo);
      if (!slot) return Promise.resolve();
      if (state.cancelPdfScroll) {
        state.cancelPdfScroll();
        state.cancelPdfScroll = null;
      }

      const container = els.pdfScroll;
      const startTop = container.scrollTop;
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
            Math.max(0, slot.wrapper.offsetTop + localY - container.clientHeight * 0.34)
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

    async function ensureTheatrePageRendered(pageNo, jobId) {
      if (!state.pdfDoc || jobId !== state.pdfJobId) return null;
      const slot = state.pageSlots.get(pageNo);
      if (!slot) return null;
      if (slot.rendered) return slot;
      if (slot.renderPromise) return slot.renderPromise;

      slot.renderPromise = (async () => {
        try {
          const page = await state.pdfDoc.getPage(pageNo);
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
    }) {
      const createdEls = [];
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
        el.style.left = `${Math.round(r.left)}px`;
        el.style.top = `${Math.round(r.top)}px`;
        el.style.width = `${Math.round(r.width)}px`;
        el.style.height = `${Math.round(r.height)}px`;
        if (delayMs > 0) el.style.animationDelay = `${delayMs}ms`;
        slot.extractLayer.appendChild(el);
        createdEls.push(el);
      };

      const r0 = ribbonsSlice[0];
      moveTheatreCursor(agentKey, pageNo, r0.left, r0.top + r0.height * 0.55, {
        actionText,
        durationMs: 480,
        arcSide,
        onArrive: () => {
          if (gen !== state.choreoGen) return;
          let lineIdx = 0;
          const sweepNextLine = () => {
            if (gen !== state.choreoGen) return;
            if (lineIdx >= ribbonsSlice.length) {
              extraRibbons.forEach((r, idx) => paintRibbonAt(r, idx * 40));
              return;
            }
            const ln = ribbonsSlice[lineIdx];
            paintRibbonAt(ln, 0);
            const sweepMs = Math.min(440, Math.max(190, Math.round(ln.width * 1.05)));
            moveTheatreCursor(agentKey, pageNo, ln.left + ln.width, ln.top + ln.height * 0.55, {
              actionText,
              durationMs: sweepMs,
              straight: true,
              roleMode: "sweeping",
              onArrive: () => {
                lineIdx++;
                if (lineIdx < ribbonsSlice.length) {
                  const nextLn = ribbonsSlice[lineIdx];
                  moveTheatreCursor(agentKey, pageNo, nextLn.left, nextLn.top + nextLn.height * 0.55, {
                    actionText,
                    durationMs: 160,
                    arcSide: -1,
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
    } = {}) {
      if (!state.pdfDoc || !target) return null;
      const gen = state.choreoGen;
      const p = Math.min(state.pdfDoc.numPages, Math.max(1, parseInt(target.page, 10) || 1));
      updatePageIndicator(p);
      const slot = await ensureTheatrePageRendered(p, state.pdfJobId);
      if (!slot || gen !== state.choreoGen) return null;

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
      const ribbons = Array.isArray(match.ribbons) ? match.ribbons : [];
      const figureRect = match.figureRect || null;
      const clusterBounds = match.clusterBounds || null;

      if (!keepPrevious && slot.extractLayer) {
        slot.extractLayer.innerHTML = "";
      }

      const scrollAnchorY = clusterBounds
        ? clusterBounds.top
        : (p === 1 ? vpH * 0.16 : vpH * 0.28);
      if (autoScroll) {
        const scrollPromise = scrollPdfToTarget(p, scrollAnchorY, 720);
        if (waitForScroll) {
          await scrollPromise;
          if (gen !== state.choreoGen) return null;
        }
      }

      // CRITICAL ACCURACY GUARD: Never draw a fake extraction box when Wave 21 has zero match!
      if (!clusterBounds) {
        moveTheatreCursor(agentKey, p, vpW * 0.24, scrollAnchorY + 24, {
          actionText: actionText || `Đang rà soát Trang ${p}`,
          durationMs: 600,
          arcSide,
          onArrive: () => {
            if (gen !== state.choreoGen) return;
            moveTheatreCursor(agentKey, p, vpW * 0.62, scrollAnchorY + 34, {
              actionText: actionText || `Đang rà soát Trang ${p}`,
              durationMs: 740,
              straight: true,
              roleMode: "sweeping",
            });
          },
        });
        return null;
      }

      const createdEls = [];
      const color = (THEATRE_CURSORS[agentKey] || THEATRE_CURSORS.retrieval).color;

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

        moveTheatreCursor(agentKey, p, figureRect.left + 8, figureRect.top + 10, {
          actionText,
          durationMs: 540,
          arcSide,
          onArrive: () => {
            if (gen !== state.choreoGen) return;
            moveTheatreCursor(agentKey, p, figureRect.left + Math.min(figureRect.width - 14, 180), figureRect.top + Math.min(figureRect.height * 0.65, 90), {
              actionText,
              durationMs: 660,
              straight: true,
              roleMode: "sweeping",
            });
          },
        });
      }

      if (ribbons.length > 0 && slot.extractLayer) {
        // When a coAgentKey is specified and the quote spans >= 2 lines (e.g. Table 2 or multi-line quote),
        // split the exact Wave 21 matched lines between BOTH agents so they sweep concurrently side-by-side!
        if (coAgentKey && ribbons.length >= 2) {
          const splitAt = Math.max(1, Math.min(3, Math.ceil(Math.min(ribbons.length, 6) / 2)));
          const topSlice = ribbons.slice(0, splitAt);
          const bottomSlice = ribbons.slice(splitAt, Math.min(ribbons.length, splitAt + 3));
          const remainder = ribbons.slice(splitAt + bottomSlice.length);

          createdEls.push(...paintAndSweepRibbonSlice({
            slot, pageNo: p, ribbonsSlice: topSlice, extraRibbons: [],
            agentKey, tone, actionText, tagText: figureRect ? "" : tagText, arcSide, gen,
          }));
          const coDelay = Math.round(240 / Math.max(0.6, state.speed));
          const tid = setTimeout(() => {
            if (gen !== state.choreoGen || !state.isVisible) return;
            const coEls = paintAndSweepRibbonSlice({
              slot, pageNo: p, ribbonsSlice: bottomSlice, extraRibbons: remainder,
              agentKey: coAgentKey, tone: coTone, actionText: coActionText, tagText: coTagText, arcSide: -arcSide, gen,
            });
            createdEls.push(...coEls);
          }, coDelay);
          state.timers.push(tid);
        } else {
          const sweepLines = ribbons.slice(0, 4);
          const remainder = ribbons.slice(4);
          createdEls.push(...paintAndSweepRibbonSlice({
            slot, pageNo: p, ribbonsSlice: sweepLines, extraRibbons: remainder,
            agentKey, tone, actionText, tagText: figureRect ? "" : tagText, arcSide, gen,
          }));
        }
      }

      const record = { pageNo: p, clusterBounds, ribbons, figureRect, els: createdEls };
      if (clusterKey) {
        state.renderedClusters.set(clusterKey, record);
        state.activeExtractions.set(clusterKey, { agentKey, target, tone, tagText, verified: false });
      }
      state.highlightedPages.add(p);
      refreshSpatialAwareness();
      return record;
    }

    function markClusterVerified(clusterKey, agentKey = "fact_checker", statusNote = "✓ NLI Verified") {
      const rec = state.renderedClusters.get(clusterKey);
      if (!rec || !rec.clusterBounds) return;
      const ext = state.activeExtractions.get(clusterKey);
      if (ext) ext.verified = true;
      rec.els.forEach(el => {
        if (el.classList.contains("theatre-hl-ribbon") || el.classList.contains("theatre-figure-frame")) {
          el.classList.add("is-verified");
        }
      });
      const b = rec.clusterBounds;
      moveTheatreCursor(agentKey, rec.pageNo, b.left + Math.min(b.width * 0.65, 165), b.top + b.height * 0.45, {
        actionText: statusNote,
        durationMs: 580,
        arcSide: -1,
        roleMode: "active",
      });
      if (shouldCameraFollow(agentKey, false)) {
        scrollPdfToTarget(rec.pageNo, b.top, 580);
      }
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
        if (match.figureRect) {
          const frame = document.createElement("div");
          frame.className = `theatre-figure-frame tone-${item.tone}${item.verified ? " is-verified" : ""}`;
          frame.style.left = `${Math.max(2, Math.round(match.figureRect.left - 3))}px`;
          frame.style.top = `${Math.max(2, Math.round(match.figureRect.top - 3))}px`;
          frame.style.width = `${Math.round(match.figureRect.width + 6)}px`;
          frame.style.height = `${Math.round(match.figureRect.height + 6)}px`;
          slot.extractLayer.appendChild(frame);
          createdEls.push(frame);
        }
        if (Array.isArray(match.ribbons) && match.ribbons.length > 0) {
          if (item.tagText && !match.figureRect) {
            const r0 = match.ribbons[0];
            const tag = document.createElement("span");
            tag.className = "theatre-line-pill";
            tag.style.left = `${Math.max(4, Math.round(r0.left))}px`;
            tag.style.top = `${Math.max(2, Math.round(r0.top - 18))}px`;
            tag.style.background = color;
            tag.textContent = item.tagText;
            slot.extractLayer.appendChild(tag);
            createdEls.push(tag);
          }
          match.ribbons.forEach((r) => {
            const el = document.createElement("div");
            el.className = `theatre-hl-ribbon tone-${item.tone}${item.verified ? " is-verified" : ""}`;
            el.style.left = `${Math.round(r.left)}px`;
            el.style.top = `${Math.round(r.top)}px`;
            el.style.width = `${Math.round(r.width)}px`;
            el.style.height = `${Math.round(r.height)}px`;
            slot.extractLayer.appendChild(el);
            createdEls.push(el);
          });
        }
        if (match.clusterBounds) {
          state.renderedClusters.set(key, {
            pageNo: p,
            clusterBounds: match.clusterBounds,
            ribbons: match.ribbons,
            figureRect: match.figureRect,
            els: createdEls,
          });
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
        const pagesToWarm = new Set([1, 2, preservePage]);
        state.agentPresence.forEach(p => { if (p?.pageNo) pagesToWarm.add(p.pageNo); });
        state.highlightedPages.forEach(p => pagesToWarm.add(p));
        await Promise.all(Array.from(pagesToWarm).map(p => ensureTheatrePageRendered(p, state.pdfJobId)));
      }
      resyncAllTheatreCursors();
      state.userScrolledPdf = false;
      scrollPdfToTarget(preservePage, 20, 420);
      refreshSpatialAwareness();
    }

    async function mountTheatrePdf(pdfDoc, docName, { forceRebuild = false, recalcAutoScale = false } = {}) {
      if (!els.pdfStack || !pdfDoc) return;
      if (els.pdfDocName) els.pdfDocName.textContent = docName || "Tài liệu PDF gốc";
      if (!forceRebuild && state.pdfDoc === pdfDoc && state.pageSlots.size === pdfDoc.numPages) {
        ensureTheatreCursorsLayer();
        return;
      }

      const myJob = ++state.pdfJobId;
      state.pdfDoc = pdfDoc;
      if (state.pageObserver) {
        try { state.pageObserver.disconnect(); } catch (_) {}
        state.pageObserver = null;
      }
      state.pageSlots.clear();
      state.renderedClusters.clear();
      els.pdfStack.innerHTML = "";
      state.cursorsLayer = null;

      const page1 = await pdfDoc.getPage(1);
      if (myJob !== state.pdfJobId) return;
      const baseVp = page1.getViewport({ scale: 1.0 });
      const paneW = Math.max(300, (els.pdfScroll?.clientWidth || 500) - 38);
      if (!forceRebuild || recalcAutoScale) {
        if (state.pdfLayout === "overview") {
          const colW = Math.max(170, (paneW - 22) / 2);
          state.pdfScale = Math.min(0.82, Math.max(0.36, Math.round((colW / Math.max(1, baseVp.width)) * 100) / 100));
        } else {
          state.pdfScale = Math.min(1.55, Math.max(0.62, Math.round((paneW / Math.max(1, baseVp.width)) * 100) / 100));
        }
      }
      const scaledVp = page1.getViewport({ scale: state.pdfScale });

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

      await ensureTheatrePageRendered(1, myJob);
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
            label: e.label,
            isFigure: e.isFigure,
            isEquation: e.isEquation,
          }));
      state.evidenceTargets = targets;

      if (els.manuscriptKicker) {
        const modeTxt = sb.mode ? `Chế độ ${sb.mode.toUpperCase()}` : "Hệ thống Đa tác tử";
        els.manuscriptKicker.textContent = `Báo cáo Nghiên cứu Học thuật • ${modeTxt}`;
      }
      if (els.manuscriptTitle) {
        els.manuscriptTitle.textContent = sb.query || "Báo cáo phân tích tài liệu";
      }
      if (els.manuscriptMeta) {
        const docLabel = sb.documents?.[0] || "Tài liệu gốc";
        els.manuscriptMeta.innerHTML = `
          <span class="ams-mini-pill">Tài liệu: ${escapeHtml(truncate(docLabel, 38))}</span>
          <span class="ams-mini-pill support">✓ SUPPORT (${sb.supportCount})</span>
          ${sb.rejectCount > 0 ? `<span class="ams-mini-pill reject">✕ REJECT (${sb.rejectCount})</span>` : ""}
          <span class="ams-mini-pill highlight">${sb.citationCount} nguồn trích dẫn</span>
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
            const fallbackT = targets.find(t => t.page === p && (!chipQuote || t.quote === chipQuote)) || targets.find(t => t.page === p);
            const target = {
              page: p,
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
      }

      const pdfInfo = await loadPdfForRun(run, state.sessionMeta);
      if (gen !== state.choreoGen) return;
      if (pdfInfo && pdfInfo.pdfDoc) {
        await mountTheatrePdf(pdfInfo.pdfDoc, pdfInfo.docName || sb.documents?.[0]);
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
        setStageRibbon(4, "Đã hoàn tất trích xuất PDF & biên soạn báo cáo học thuật", true);
        if (primaryT && state.pdfDoc) {
          await extractAndSweepTarget({
            agentKey: "writer",
            target: primaryT,
            tone: "blue",
            actionText: `Nguồn trích dẫn chính (Trang ${primaryT.page})`,
            tagText: `Trang ${primaryT.page} • Đã xác minh`,
            keepPrevious: false,
            autoScroll: true,
            waitForScroll: true,
          });
        }
        return;
      }

      if (els.waitingBanner) els.waitingBanner.style.display = "flex";
      if (els.typewriterBody) els.typewriterBody.style.display = "none";

      const sMult = 1 / Math.max(0.5, state.speed);
      const schedule = (ms, fn) => {
        const id = setTimeout(() => {
          if (!state.isVisible || gen !== state.choreoGen) return;
          fn();
        }, Math.round(ms * sMult));
        state.timers.push(id);
      };

      function buildTraceDrivenPhases(runObj, sbObj, allTargets) {
        const rawTraces = Array.isArray(runObj?.reasoning_trace) ? runObj.reasoning_trace : [];
        const snapshots = [];
        for (const ev of rawTraces) {
          if (ev && ev.live_pdf_snapshot && typeof ev.live_pdf_snapshot === "object") {
            snapshots.push({
              ...ev.live_pdf_snapshot,
              duration_sec: ev.duration_sec || 0,
              action: ev.action || "",
            });
          }
        }
        if (snapshots.length > 0) {
          return snapshots.map((snap) => ({
            role: snap.role || "retrieval",
            activeRoles: Array.isArray(snap.active_roles) && snap.active_roles.length ? snap.active_roles : [snap.role || "retrieval"],
            dispatchedTasks: Array.isArray(snap.dispatched_tasks) ? snap.dispatched_tasks : [],
            roundIndex: Number(snap.round_index || 0),
            pages: Array.isArray(snap.pages) ? snap.pages : [],
            targets: Array.isArray(snap.targets) ? snap.targets.map(normalizeLiveTarget) : [],
            stats: snap.stats || {},
            durationSec: Number(snap.duration_sec || 0),
          }));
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
            const roleKey = ph.role === "supervisor" ? (ph.activeRoles[0] || "retrieval") : ph.role;
            const stageIdx = roleToTheatreStageIdx(roleKey);
            const phTargets = ph.targets.length > 0 ? ph.targets : (primaryT ? [primaryT] : []);

            if (ph.dispatchedTasks.length > 1 || ph.activeRoles.length > 1) {
              const rolesList = ph.dispatchedTasks.length > 1
                ? ph.dispatchedTasks.map(d => d.role || "retrieval")
                : ph.activeRoles;
              setStageRibbon(stageIdx, `Đang chạy song song ${rolesList.length} nhánh${roundLabel}...`);
              phTargets.slice(0, 3).forEach((t, bIdx) => {
                const bRole = rolesList[bIdx] || (bIdx === 0 ? "retrieval" : (bIdx === 1 ? "reader" : "summarizer"));
                if (!THEATRE_CURSORS[bRole]) return;
                extractAndSweepTarget({
                  agentKey: bRole,
                  target: t,
                  tone: roleToTone(bRole),
                  actionText: `Nhánh #${bIdx + 1} • Trang ${t.page}${roundLabel}`,
                  tagText: `${THEATRE_CURSORS[bRole].short} • Trang ${t.page}`,
                  keepPrevious: true,
                  autoScroll: bIdx === 0 && shouldCameraFollow(bRole, true),
                  waitForScroll: false,
                  arcSide: bIdx % 2 === 0 ? 1 : -1,
                  clusterKey: `trace_${idxCopy}_${bIdx}_p${t.page}`,
                });
              });
              return;
            }

            if (roleKey === "fact_checker") {
              const sup = ph.stats?.support_count ?? sb.supportCount;
              const rej = ph.stats?.reject_count ?? sb.rejectCount;
              const gap = ph.stats?.gap_count ?? 0;
              const gapNote = gap > 0 ? ` • ↺ Yêu cầu truy hồi bổ sung (${gap} khoảng trống)` : "";
              setStageRibbon(3, `Agent 4 • Fact-Checker thẩm định NLI${roundLabel}: ✓ ${sup} / ✕ ${rej}${gapNote}`);
              let markedAny = false;
              state.renderedClusters.forEach((_, ck) => {
                markClusterVerified(ck, "fact_checker", `✓ NLI (${sup}) / ✕ (${rej})${roundLabel}`);
                markedAny = true;
              });
              if (!markedAny && phTargets[0]) {
                await extractAndSweepTarget({
                  agentKey: "fact_checker",
                  target: phTargets[0],
                  tone: "green",
                  actionText: `Thẩm định NLI (Trang ${phTargets[0].page})${roundLabel}`,
                  tagText: `A4 • Trang ${phTargets[0].page}`,
                  keepPrevious: true,
                  autoScroll: shouldCameraFollow("fact_checker", true),
                  waitForScroll: false,
                  arcSide: -1,
                  clusterKey: `trace_fc_${idxCopy}`,
                });
              }
              return;
            }

            const t0 = phTargets[0];
            if (!t0) {
              if (state.pdfDoc) {
                const p1Slot = state.pageSlots.get(1);
                const w1 = p1Slot?.viewport?.width || 480;
                moveTheatreCursor(THEATRE_CURSORS[roleKey] ? roleKey : "scout", 1, w1 * 0.25, 96, {
                  actionText: `Định vị cấu trúc tài liệu${roundLabel}`,
                  durationMs: 420,
                });
              }
              return;
            }
            const safeRole = THEATRE_CURSORS[roleKey] ? roleKey : "retrieval";
            setStageRibbon(stageIdx, `${THEATRE_CURSORS[safeRole].label} đang xử lý Trang ${t0.page}${roundLabel}...`);
            await extractAndSweepTarget({
              agentKey: safeRole,
              target: t0,
              tone: roleToTone(safeRole),
              actionText: `${THEATRE_CURSORS[safeRole].short} • Trang ${t0.page}${roundLabel}`,
              tagText: `${THEATRE_CURSORS[safeRole].short} • Trang ${t0.page}`,
              keepPrevious: true,
              autoScroll: shouldCameraFollow(safeRole, true),
              waitForScroll: false,
              arcSide: idxCopy % 2 === 0 ? 1 : -1,
              clusterKey: `trace_${idxCopy}_${safeRole}_p${t0.page}`,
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
      const secondaryEvidenceTargets = targets.filter(t => t !== primaryT && t.page !== primaryT?.page);
      const readerTarget = distinctSecondT || secondaryEvidenceTargets[0] || primaryT;
      const thirdPageTarget = secondaryEvidenceTargets.find(t => t.page !== readerTarget?.page) || null;
      const readerRunsOnSeparatePage = Boolean(readerTarget && primaryT && readerTarget.page !== primaryT.page);

      if (state.pdfDoc) {
        const warmPages = new Set([1]);
        if (primaryT?.page) warmPages.add(primaryT.page);
        if (readerTarget?.page) warmPages.add(readerTarget.page);
        if (thirdPageTarget?.page) warmPages.add(thirdPageTarget.page);
        warmPages.forEach(p => ensureTheatrePageRendered(p, state.pdfJobId));
      }

      setStageRibbon(0, `Các Agent đang hoạt động song song độc lập trên nhiều trang (bấm "Toàn cảnh" hoặc tên Agent để theo dõi)...`);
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
        const kind = primaryT.isEquation ? "Equation OCR" : (primaryT.isFigure ? "Figure Vision" : "Bảng & Văn bản");
        setStageRibbon(1, `Agent 1 • Retrieval (Tr.${primaryT.page})${readerRunsOnSeparatePage ? ` & Agent 2 • Reader (Tr.${readerTarget.page})` : ` & Agent 2 • Reader`} đang quét trích xuất song song...`);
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
        });
      });

      if (readerRunsOnSeparatePage) {
        schedule(460, async () => {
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
          });
        });
      }

      schedule(900, async () => {
        const sumTarget = thirdPageTarget || primaryT;
        if (!sumTarget) return;
        if (thirdPageTarget) {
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
        setStageRibbon(3, `Agent 4 • Fact-Checker đang thẩm định NLI độc lập: ✓ SUPPORT (${sb.supportCount}) / ✕ REJECT (${sb.rejectCount})${handoffNote}`);
        if (state.renderedClusters.has("primary")) {
          markClusterVerified("primary", "fact_checker", `✓ NLI SUPPORT (${sb.supportCount}) • REJECT (${sb.rejectCount})`);
        }
        if (state.renderedClusters.has("secondary")) {
          schedule(680, () => {
            markClusterVerified("secondary", "fact_checker", `✓ Đã đối soát Trang ${state.renderedClusters.get("secondary")?.pageNo}`);
          });
        }
      });

      schedule(3050, () => {
        launchWriterTypewriter(gen, targets);
      });
    }

    function roleToTheatreStageIdx(roleKey) {
      if (roleKey === "scout" || roleKey === "retrieval" || roleKey === "supervisor") return 0;
      if (roleKey === "reader") return 1;
      if (roleKey === "summarizer") return 2;
      if (roleKey === "fact_checker") return 3;
      if (roleKey === "writer") return 4;
      return 0;
    }

    function roleToTone(roleKey) {
      if (roleKey === "reader") return "amber";
      if (roleKey === "fact_checker") return "green";
      if (roleKey === "writer") return "blue";
      return "teal";
    }

    function normalizeLiveTarget(raw) {
      const page = Math.max(1, parseInt(raw?.page ?? raw?.page_no ?? 1, 10) || 1);
      const regions = Array.isArray(raw?.regions) && raw.regions.length
        ? raw.regions
        : (Array.isArray(raw?.bbox) && raw.bbox.length >= 4 ? [{ page, bbox: raw.bbox }] : []);
      return {
        page,
        quote: String(raw?.quote || raw?.text || "").trim(),
        regions,
        figureBox: raw?.figureBox || null,
        docId: raw?.catalog_id || raw?.doc_id || null,
        unitType: raw?.unit_type || "text",
        isFigure: raw?.unit_type === "figure" || raw?.unit_type === "chart" || raw?.unit_type === "diagram",
        isEquation: raw?.unit_type === "equation",
        isCited: Boolean(raw?.is_cited),
      };
    }

    function launchWriterTypewriter(gen, targets, { charsPerSecond = 84 } = {}) {
      if (gen !== state.choreoGen) return;
      if (els.waitingBanner) els.waitingBanner.style.display = "none";
      if (els.typewriterBody) els.typewriterBody.style.display = "block";
      setStageRibbon(4, "Agent 5 • Writer đang biên soạn báo cáo chuẩn LaTeX đồng bộ với PDF...");

      if (els.reportScroll) els.reportScroll.scrollTop = 0;

      let lastCiteKey = "";
      state.typewriter = createDomTypewriter(els.typewriterBody, {
        charsPerSecond,
        getSpeed: () => state.speed,
        onCitationTyped: ({ page, quote, regions, figureBox }) => {
          if (!page) return;
          const cKey = `${page}:${String(quote || "").slice(0, 40)}`;
          if (cKey === lastCiteKey) return;
          lastCiteKey = cKey;

          const fallbackT = targets.find(t => t.page === page && (!quote || t.quote === quote)) || targets.find(t => t.page === page);
          const exactTarget = {
            page,
            quote: quote || fallbackT?.quote || null,
            regions: (Array.isArray(regions) && regions.length) ? regions : (fallbackT?.regions || []),
            figureBox: figureBox || fallbackT?.figureBox || null,
          };

          extractAndSweepTarget({
            agentKey: "writer",
            target: exactTarget,
            tone: "blue",
            actionText: `Trích dẫn nguồn Trang ${page}`,
            tagText: `Agent 5 • Trang ${page}`,
            keepPrevious: true,
            autoScroll: shouldCameraFollow("writer", true),
            waitForScroll: shouldCameraFollow("writer", true),
            arcSide: 1,
            clusterKey: `cite_${cKey}`,
          }).then((rec) => {
            if (!rec || gen !== state.choreoGen) return;
            const tid = setTimeout(() => {
              if (!state.isVisible || gen !== state.choreoGen) return;
              markClusterVerified(`cite_${cKey}`, "fact_checker", `✓ Đã đối soát Trang ${page}`);
            }, Math.round(420 / Math.max(0.5, state.speed)));
            state.timers.push(tid);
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
          setStageRibbon(4, "Hoàn tất diễn hoạt đa tác tử độc lập & biên soạn báo cáo học thuật", true);
        },
      });
      state.typewriter.start();
    }

    function renderLiveFeedBanner(statusHeadline = "", stats = null) {
      if (!els.waitingBanner) return;
      els.waitingBanner.style.display = "flex";
      const elapsedSec = state.liveRunStartedAt
        ? ((performance.now() - state.liveRunStartedAt) / 1000).toFixed(1)
        : "0.0";
      const itemsHtml = state.liveFeedItems.slice(-10).reverse().map((it) => {
        const meta = THEATRE_CURSORS[it.role] || { label: it.role, short: "HUB", color: "#0f766e" };
        const roundTag = it.roundIndex > 0 ? `<span class="theatre-live-round">Vòng ${it.roundIndex + 1}</span>` : "";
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
                ${roundTag}${pageTag}${durTag}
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

      els.waitingBanner.innerHTML = `
        <div class="theatre-live-panel">
          <div class="theatre-live-panel-head">
            <span class="theatre-live-pulse"></span>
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
      const safeRole = THEATRE_CURSORS[roleKey] ? roleKey : "retrieval";
      state.liveWaitingRole = safeRole;
      state.liveWaitingPage = Math.max(1, parseInt(pageNo, 10) || 1);
      state.liveWaitingAction = actionText || "Đang xử lý trực tiếp...";
      state.livePatrolPhase = 0;

      const tick = async () => {
        if (!state.isLiveStreaming || !state.pdfDoc || !state.liveWaitingRole) return;
        const p = Math.min(state.pdfDoc.numPages, Math.max(1, state.liveWaitingPage));
        const slot = await ensureTheatrePageRendered(p, state.pdfJobId);
        if (!slot || !state.isLiveStreaming) return;
        const vpW = slot.viewport?.width || 480;
        const vpH = slot.viewport?.height || 660;
        // Anchor gently near an active cluster on this page if one exists
        let anchorX = vpW * (0.24 + 0.42 * (state.livePatrolPhase % 2));
        let anchorY = vpH * (0.22 + 0.14 * ((state.livePatrolPhase >> 1) % 3));
        for (const rec of state.renderedClusters.values()) {
          if (rec.pageNo === p && rec.clusterBounds) {
            const b = rec.clusterBounds;
            anchorX = state.livePatrolPhase % 2 === 0 ? Math.max(14, b.left + 8) : Math.min(vpW - 32, b.left + Math.min(b.width * 0.72, 220));
            anchorY = Math.max(14, b.top + (state.livePatrolPhase % 2 === 0 ? 10 : Math.min(b.height * 0.55, 64)));
            break;
          }
        }
        state.livePatrolPhase++;
        moveTheatreCursor(state.liveWaitingRole, p, anchorX, anchorY, {
          actionText: state.liveWaitingAction,
          durationMs: 850,
          roleMode: "sweeping",
          straight: true,
        });
      };

      tick();
      state.livePatrolTimer = setInterval(tick, 2200);
    }

    async function ensureLivePdfMounted(runData, sessionMeta) {
      if (!runData) return false;
      const runId = runData.id || "__live__";
      if (state.livePdfDocForRunId === runId && state.pdfDoc) return true;
      if (state.livePdfPromise) return state.livePdfPromise;

      const gen = state.choreoGen;
      state.livePdfPromise = (async () => {
        try {
          const pdfInfo = await loadPdfForRun(runData, sessionMeta || state.sessionMeta);
          if (gen !== state.choreoGen) return false;
          if (pdfInfo && pdfInfo.pdfDoc) {
            await mountTheatrePdf(pdfInfo.pdfDoc, pdfInfo.docName || "Tài liệu PDF gốc");
            if (gen !== state.choreoGen) return false;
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
      state.liveLastStep = -1;
      state.liveAppliedSteps.clear();
      state.livePdfDocForRunId = null;
      state.livePdfPromise = null;
      state.liveFeedItems = [];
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

      if (els.emptyState) els.emptyState.style.display = "none";
      if (els.splitBody) els.splitBody.style.display = "grid";
      if (els.typewriterBody) {
        els.typewriterBody.style.display = "none";
        els.typewriterBody.innerHTML = "";
      }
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
      setStageRibbon(0, "Đang khởi chạy đa tác tử trực tiếp trên tài liệu PDF...");
      renderLiveFeedBanner("Đang khởi chạy Planner & định tuyến tài liệu...", null);

      ensureLivePdfMounted(runStub, state.sessionMeta).then((ok) => {
        if (ok && state.isLiveStreaming && state.liveRunId === runStub.id) {
          startLivePatrol("scout", 1, "Đang phân tích câu hỏi & quét cấu trúc PDF");
        }
      });
    }

    async function applyLiveStepEvent(ev, lp) {
      const stepKey = `${ev.step}:${ev.node}:${ev.role}:${ev.timestamp || ""}`;
      if (state.liveAppliedSteps.has(stepKey)) return;
      state.liveAppliedSteps.add(stepKey);
      state.liveLastStep = Math.max(state.liveLastStep, Number(ev.step || 0));

      const roleKey = ev.role === "supervisor" ? ((ev.next_active_roles && ev.next_active_roles[0]) || "retrieval") : (ev.role || "retrieval");
      const safeRole = THEATRE_CURSORS[roleKey] ? roleKey : "retrieval";
      const roundIdx = Number(ev.round_index ?? lp?.round_index ?? 0);
      const roundTag = roundIdx > 0 ? ` (Vòng ${roundIdx + 1})` : "";
      const rawTargets = (Array.isArray(ev.targets) && ev.targets.length ? ev.targets : (lp?.targets || [])).map(normalizeLiveTarget);
      const pages = Array.isArray(ev.pages) && ev.pages.length ? ev.pages : rawTargets.map(t => t.page);
      const stats = ev.stats || lp?.stats || null;

      let detail = `Hoàn tất bước ${ev.node || safeRole}`;
      if (ev.dispatched_tasks && ev.dispatched_tasks.length > 1) {
        detail = `Điều phối song song ${ev.dispatched_tasks.length} nhánh: ${ev.dispatched_tasks.map(t => t.target_doc || t.role).join(" + ")}`;
      } else if (ev.role === "retrieval") {
        detail = `Truy hồi ${stats?.retrieved_count || rawTargets.length} đoạn liên quan${pages.length ? ` tại Trang ${pages.slice(0, 4).join(", ")}` : ""}`;
      } else if (ev.role === "reader") {
        detail = `Đọc & bóc tách ${stats?.source_units_count || rawTargets.length} đơn vị cấu trúc${pages.length ? ` (Trang ${pages.slice(0, 4).join(", ")})` : ""}`;
      } else if (ev.role === "summarizer") {
        detail = `Tổng hợp ${stats?.claims_count || 0} luận điểm ứng viên từ trích đoạn PDF`;
      } else if (ev.role === "fact_checker") {
        const gNote = stats?.gap_count > 0 ? ` • ↺ Yêu cầu truy hồi lại (${stats.gap_count} thiếu hụt)` : "";
        detail = `Thẩm định NLI: ✓ ${stats?.support_count || 0} hỗ trợ / ✕ ${stats?.reject_count || 0} loại${gNote}`;
      } else if (ev.role === "supervisor") {
        const nextList = (ev.next_active_roles || []).map(r => (THEATRE_CURSORS[r]?.label || r)).join(" + ");
        detail = nextList ? `Hub chuyển tiếp → ${nextList}` : "Supervisor Hub đánh giá tiến trình";
      }

      state.liveFeedItems.push({
        step: ev.step,
        role: safeRole,
        roundIndex: roundIdx,
        pages,
        durationSec: ev.duration_sec || 0,
        detail,
      });

      const nextRoles = Array.isArray(ev.next_active_roles) && ev.next_active_roles.length
        ? ev.next_active_roles
        : [safeRole];
      const nextPrimary = THEATRE_CURSORS[nextRoles[0]] ? nextRoles[0] : safeRole;
      const liveHeadline = nextRoles.length > 1
        ? `Đang chạy song song ${nextRoles.map(r => THEATRE_CURSORS[r]?.short || r).join(" + ")}${roundTag}...`
        : `${THEATRE_CURSORS[nextPrimary].label} đang xử lý trực tiếp${pages[0] ? ` (Trang ${pages[0]})` : ""}${roundTag}...`;

      setStageRibbon(roleToTheatreStageIdx(nextPrimary), liveHeadline);
      renderLiveFeedBanner(liveHeadline, stats);

      if (!state.pdfDoc) return;

      // Highlight real targets immediately on arrival!
      if (ev.role === "fact_checker") {
        let marked = false;
        state.renderedClusters.forEach((_, ck) => {
          markClusterVerified(ck, "fact_checker", `✓ ${stats?.support_count || 0} / ✕ ${stats?.reject_count || 0}${roundTag}`);
          marked = true;
        });
        if (!marked && rawTargets[0]) {
          await extractAndSweepTarget({
            agentKey: "fact_checker",
            target: rawTargets[0],
            tone: "green",
            actionText: `Thẩm định NLI (Tr.${rawTargets[0].page})${roundTag}`,
            tagText: `A4 • Tr.${rawTargets[0].page}`,
            keepPrevious: true,
            autoScroll: shouldCameraFollow("fact_checker", true),
            waitForScroll: false,
            arcSide: -1,
            clusterKey: `live_fc_${ev.step}_p${rawTargets[0].page}`,
          });
        }
      } else if (ev.dispatched_tasks && ev.dispatched_tasks.length > 1 && rawTargets.length > 0) {
        rawTargets.slice(0, 3).forEach((t, idx) => {
          const rKey = ev.dispatched_tasks[idx]?.role || (idx === 0 ? "retrieval" : "reader");
          if (!THEATRE_CURSORS[rKey]) return;
          extractAndSweepTarget({
            agentKey: rKey,
            target: t,
            tone: roleToTone(rKey),
            actionText: `Song song #${idx + 1} • Tr.${t.page}${roundTag}`,
            tagText: `${THEATRE_CURSORS[rKey].short} • Tr.${t.page}`,
            keepPrevious: true,
            autoScroll: idx === 0 && shouldCameraFollow(rKey, true),
            waitForScroll: false,
            arcSide: idx % 2 === 0 ? 1 : -1,
            clusterKey: `live_par_${ev.step}_${idx}_p${t.page}`,
          });
        });
      } else if (rawTargets.length > 0 && ev.role !== "supervisor") {
        // Sweep up to 2 distinct pages returned by this live node simultaneously
        const picked = [rawTargets[0]];
        const secondPageT = rawTargets.find(t => t.page !== rawTargets[0].page);
        if (secondPageT) picked.push(secondPageT);
        picked.forEach((t, idx) => {
          const ag = idx === 0 ? safeRole : (safeRole === "retrieval" ? "reader" : safeRole);
          extractAndSweepTarget({
            agentKey: ag,
            target: t,
            tone: roleToTone(ag),
            actionText: `${THEATRE_CURSORS[ag].short} • Trang ${t.page}${roundTag}`,
            tagText: `${THEATRE_CURSORS[ag].short} • Tr.${t.page}`,
            keepPrevious: true,
            autoScroll: idx === 0 && shouldCameraFollow(ag, true),
            waitForScroll: false,
            arcSide: idx === 0 ? 1 : -1,
            clusterKey: `live_${ev.step}_${ag}_p${t.page}`,
          });
        });
      }

      // Keep the NEXT active agent visibly sweeping/scanning while Kaggle/Gemini executes!
      const nextPage = pages[0] || rawTargets[0]?.page || state.currentPage || 1;
      startLivePatrol(nextPrimary, nextPage, `Đang xử lý trực tiếp${roundTag}...`);
    }

    async function onLiveRunUpdate(runData, sessionMeta = {}) {
      if (!runData || !runData.id) return;
      if (sessionMeta && Object.keys(sessionMeta).length > 0) state.sessionMeta = sessionMeta;
      const idx = state.sessionRuns.findIndex(r => r.id === runData.id);
      if (idx >= 0) state.sessionRuns[idx] = runData;
      else state.sessionRuns.push(runData);

      const status = String(runData.status || "").toLowerCase();

      if (status === "processing" || status === "queued" || status === "pending") {
        if (!state.isLiveStreaming || state.liveRunId !== runData.id) {
          onLiveRunStart(runData, state.sessionMeta);
        }
        state.selectedRun = runData;
        await ensureLivePdfMounted(runData, state.sessionMeta);
        if (!state.isLiveStreaming || state.liveRunId !== runData.id) return;

        const lp = runData.live_progress;
        if (lp && Array.isArray(lp.events) && lp.events.length > 0) {
          for (const ev of lp.events) {
            await applyLiveStepEvent(ev, lp);
          }
          // Update elapsed timer display even when waiting between backend steps
          const lastEv = lp.events[lp.events.length - 1];
          const nextR = (lp.next_active_roles && lp.next_active_roles[0]) || lastEv?.role || "retrieval";
          const safeNext = THEATRE_CURSORS[nextR] ? nextR : "retrieval";
          const roundLabel = Number(lp.round_index || 0) > 0 ? ` (Vòng ${Number(lp.round_index) + 1})` : "";
          const curPages = Array.isArray(lp.pages) ? lp.pages : [];
          renderLiveFeedBanner(
            `${THEATRE_CURSORS[safeNext].label} đang xử lý trực tiếp${curPages[0] ? ` trên Trang ${curPages[0]}` : ""}${roundLabel}...`,
            lp.stats || null
          );
        } else {
          // Fallback if live_progress is unavailable: derive live status from reasoning_trace
          const liveStage = resolveLiveStageIndex(runData);
          setStageRibbon(Math.min(4, liveStage.index), liveStage.text);
          renderLiveFeedBanner(liveStage.text, null);
        }
        return;
      }

      if (status === "completed") {
        const wasLiveThisRun = state.isLiveStreaming && state.liveRunId === runData.id;
        stopLivePatrol();
        state.isLiveStreaming = false;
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
          if (els.manuscriptKicker) {
            const modeTxt = sb.mode ? `Chế độ ${sb.mode.toUpperCase()}` : "Hệ thống Đa tác tử";
            els.manuscriptKicker.textContent = `Báo cáo Nghiên cứu Học thuật • ${modeTxt}`;
          }
          if (els.manuscriptMeta) {
            const docLabel = sb.documents?.[0] || "Tài liệu gốc";
            els.manuscriptMeta.innerHTML = `
              <span class="ams-mini-pill">Tài liệu: ${escapeHtml(truncate(docLabel, 38))}</span>
              <span class="ams-mini-pill support">✓ SUPPORT (${sb.supportCount})</span>
              ${sb.rejectCount > 0 ? `<span class="ams-mini-pill reject">✕ REJECT (${sb.rejectCount})</span>` : ""}
              <span class="ams-mini-pill highlight">${sb.citationCount} nguồn trích dẫn</span>
            `;
          }
          const reportHtml = renderReportHtmlForRun(runData) || `<p>Đã hoàn tất báo cáo học thuật.</p>`;
          if (els.typewriterBody) {
            els.typewriterBody.innerHTML = reportHtml;
          }
          await ensureLivePdfMounted(runData, state.sessionMeta);
          state.hasStartedForRunId = runData.id;
          launchWriterTypewriter(gen, targets, { charsPerSecond: 112 });
        } else {
          // Not currently watching live -> prepare for trace-driven replay when user opens Diễn hoạt PDF
          state.hasStartedForRunId = null;
          if (state.isVisible) startChoreography({ skipToEnd: false });
        }
        return;
      }

      if (status === "failed" || status === "cancelled") {
        stopLivePatrol();
        state.isLiveStreaming = false;
        const msg = status === "cancelled"
          ? "Đã dừng lượt nghiên cứu theo yêu cầu."
          : (runData.error || "Lượt nghiên cứu gặp lỗi trong quá trình xử lý.");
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

      if (state.isVisible && (runChanged || state.hasStartedForRunId !== chosen.id)) {
        startChoreography({ skipToEnd: false });
      }
    }

    function setVisible(visible) {
      state.isVisible = Boolean(visible);
      if (els.root) els.root.setAttribute("aria-hidden", visible ? "false" : "true");
      if (visible) {
        if (state.isLiveStreaming && state.selectedRun) {
          if (els.emptyState) els.emptyState.style.display = "none";
          if (els.splitBody) els.splitBody.style.display = "grid";
          ensureLivePdfMounted(state.selectedRun, state.sessionMeta).then(() => {
            resyncAllTheatreCursors();
            refreshSpatialAwareness();
          });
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
        if (!state.isLiveStreaming) {
          clearTimers();
          cancelAllCursorAnims();
        }
      }
    }

    function reset() {
      stopLivePatrol();
      state.isLiveStreaming = false;
      state.liveRunId = null;
      state.livePdfDocForRunId = null;
      state.livePdfPromise = null;
      state.liveAppliedSteps.clear();
      state.liveFeedItems = [];
      state.sessionRuns = [];
      state.sessionMeta = {};
      state.selectedRun = null;
      state.storyboard = null;
      state.hasStartedForRunId = null;
      state.followAgent = "auto";
      syncAgentBarFollowState();
      populateRunSelect();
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
    if (els.backBtn) els.backBtn.addEventListener("click", () => onRequestResearchView());
    if (els.replayBtn) {
      els.replayBtn.addEventListener("click", () => {
        if (state.selectedRun) startChoreography({ skipToEnd: false });
      });
    }
    if (els.skipBtn) {
      els.skipBtn.addEventListener("click", () => {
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
        if (!state.typewriter || state.typewriter.isDone()) return;
        if (state.typewriter.isPaused()) {
          state.typewriter.resume();
          if (els.pauseLabel) els.pauseLabel.textContent = "Tạm dừng";
        } else {
          state.typewriter.pause();
          if (els.pauseLabel) els.pauseLabel.textContent = "Tiếp tục";
        }
      });
    }
    if (els.runSelect) {
      els.runSelect.addEventListener("change", () => {
        const found = state.sessionRuns.find(r => r.id === els.runSelect.value);
        if (found) {
          state.selectedRun = found;
          state.storyboard = compileRunToStoryboard(found, state.sessionMeta);
          startChoreography({ skipToEnd: false });
        }
      });
    }
    document.querySelectorAll(".theatre-speed-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.speed = parseFloat(btn.dataset.theatreSpeed || "1") || 1;
        document.querySelectorAll(".theatre-speed-btn").forEach(b => b.classList.toggle("active", b === btn));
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

    return {
      setSessionRuns,
      onLiveRunStart,
      onLiveRunUpdate,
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
        if (state.isVisible) startChoreography({ skipToEnd: false });
      },
      setVisible,
      reset,
    };
  }

  /* ==================== EXPORTS (BROWSER + NODE.JS UNIT TESTS) ==================== */
  const api = {
    AGENT_PROFILES,
    STAGE_LABELS,
    compileRunToStoryboard,
    resolveLiveStageIndex,
    smoothScrollTo,
    createDomTypewriter,
    createAgentMotionStudio,
    createAgentTheatre,
    createPdfAgentOverlay,
    animateLiveAnswerReveal,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  if (globalScope) {
    globalScope.ResearchDeskMotion = api;
  }
})(typeof window !== "undefined" ? window : globalThis);
