/**
 * ResearchDesk — Three-Column Motion Workspace & 7-Role Renderer (PR 2–4)
 *
 * Pure keyed renderers (`renderAgentRail`, `renderActivity`, `renderEvidence`,
 * `renderAgentDetail`, `renderOrchestrationMapV2`, `renderHandoffCard`) plus
 * `animateEvidenceTransfer` (PR 3) and `createMotionWorkspaceController`.
 *
 * Dual-mode: browser global (`window.ResearchDeskMotionWorkspace`) + CommonJS (`module.exports`).
 */

(function (globalScope) {
  "use strict";

  function getArt() {
    if (globalScope && globalScope.ResearchDeskMotionArt) return globalScope.ResearchDeskMotionArt;
    if (typeof require === "function") {
      try { return require("./motion-art.js"); } catch (_) {}
    }
    return {
      roleTheme: (r) => ({ role: r || "supervisor", code: "Hub", label: String(r || "Supervisor"), color: "#004ac6", softBg: "#eff6ff", border: "#bfdbfe", ink: "#1e3a8a", subtitle: "" }),
      renderAvatar: () => "",
      renderIcon: () => "",
    };
  }

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function trunc(str, max = 140) {
    const s = String(str ?? "").replace(/\s+/g, " ").trim();
    if (!s) return "";
    return s.length > max ? s.slice(0, max - 1) + "…" : s;
  }

  function isReducedMotionPreferred() {
    try {
      if (typeof window !== "undefined" && typeof window.matchMedia === "function") {
        return Boolean(window.matchMedia("(prefers-reduced-motion: reduce)").matches);
      }
    } catch (_) {}
    return false;
  }

  function formatDurationMs(ms) {
    if (ms === null || ms === undefined || !Number.isFinite(Number(ms))) return "Chưa có dữ liệu";
    const v = Math.max(0, Number(ms));
    if (v < 1000) return `${Math.round(v)} ms`;
    return `${(v / 1000).toFixed(2)}s`;
  }

  function unitTypeLabel(unitType) {
    const u = String(unitType || "text").toLowerCase();
    if (u === "equation") return "Công thức";
    if (u === "figure" || u === "chart" || u === "diagram") return "Hình/Biểu đồ";
    if (u === "table") return "Bảng";
    return "Đoạn văn";
  }

  function extractionMethodLabel(method) {
    const m = String(method || "").trim().toLowerCase();
    if (!m) return "";
    if (m === "vision") return "Vision";
    if (m === "ocr") return "OCR";
    if (m === "text_layer") return "Text";
    return m;
  }

  /* ==================== KEYED RENDERERS ==================== */

  const waves = '<span class="rdm-waves" aria-hidden="true"><i></i><i></i><i></i><i></i></span>';
  const actionLabels = {
    supervisor: "Đang điều phối", scout: "Đang khảo sát", retrieval: "Đang truy hồi",
    reader: "Đang trích xuất", summarizer: "Đang tổng hợp", fact_checker: "Đang kiểm chứng", writer: "Đang viết",
  };
  const eventTypeLabels = {
    run_started: "Khởi tạo phiên nghiên cứu đa tác tử",
    run_completed: "Hoàn tất tổng hợp & kiểm chứng toàn phiên",
    run_failed: "Lượt nghiên cứu gặp lỗi",
    run_cancelled: "Đã dừng theo yêu cầu người dùng",
    task_created: "Đã xếp hàng tác vụ mới",
    task_started: "Bắt đầu thực thi tác vụ trên tài liệu",
    task_retried: "Thử lại tác vụ sau bước trước",
    task_timed_out: "Tác vụ quá thời gian chờ",
    task_completed: "Hoàn tất bóc tách bằng chứng từ tài liệu",
    node_completed: "Hoàn tất bước xử lý chuyên môn",
    claim_verified: "Thẩm định chéo NLI với bằng chứng gốc",
    peer_handoff: "Bàn giao bằng chứng trực tiếp giữa Agent",
    agent_handoff: "Điều phối chuyển giao kết quả giữa Agent",
  };

  function humanEventSummary(ev) {
    if (!ev || typeof ev !== "object") return "";
    const raw = String(ev.detail || ev.title || "").trim();
    const rawKey = raw.toLowerCase().replace(/\s+/g, "_");
    if (raw && !eventTypeLabels[rawKey] && !/^[a-z0-9_]+$/.test(raw)) return raw;
    if (ev.role === "supervisor" && ev.next_role) {
      if (ev.next_role === "__end__" || ev.next_role === "end") {
        return "Supervisor Hub hoàn tất chu trình điều phối";
      }
      const nextTheme = getArt().roleTheme(ev.next_role);
      if (nextTheme && nextTheme.role !== "supervisor") {
        return `Supervisor điều phối → ${nextTheme.label}`;
      }
    }
    const roleCompletedLabels = {
      scout: "Khảo sát & định vị tài liệu nguồn",
      retrieval: "Truy hồi các đoạn trích liên quan từ PDF",
      reader: "Đọc hiểu & trích xuất công thức / hình ảnh",
      summarizer: "Tổng hợp luận điểm từ bằng chứng gốc",
      fact_checker: "Thẩm định chéo NLI với bằng chứng gốc",
      writer: "Biên soạn & kiểm toán trích dẫn báo cáo",
    };
    const et = String(ev.event_type || rawKey || "").toLowerCase().replace(/\s+/g, "_");
    if (et === "node_completed" && ev.role && roleCompletedLabels[ev.role]) {
      return roleCompletedLabels[ev.role];
    }
    return eventTypeLabels[et] || eventTypeLabels[rawKey] || raw || "Đang xử lý bước thực thi";
  }

  function mmss(seconds) {
    const pad = n => String(Math.floor(n)).padStart(2, "0");
    return pad(seconds / 60) + ":" + pad(seconds % 60);
  }

  function stepTime(frame, ev) {
    const parse = globalScope.ResearchDeskMotionPlayback?.parseReliableEpochMs;
    const start = parse?.(frame.events?.[0]);
    const time = parse?.(ev);
    return start && time >= start ? mmss((time - start) / 1000) : `Bước ${ev?.sequence ?? frame.stepIndex + 1}`;
  }

  function renderQuote(el, item) {
    const quote = item.quote || "Không có đoạn trích văn bản";
    if (!el || el.dataset?.quote === quote) return;
    if (el.dataset) el.dataset.quote = quote;
    el.textContent = quote;
    if (item.unit_type === "equation" && globalScope.katex && item.quote) {
      const trimmed = quote.trim();
      const mathBlock = trimmed.match(/\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]/);
      const isPureLatex = /^(\$\$[\s\S]+\$\$|\$[^$]+\$|\\\[[\s\S]+\\\])$/.test(trimmed);
      if (isPureLatex) {
        globalScope.katex.render(trimmed.replace(/^\$+|\$+$/g, "").replace(/^\\\[|\\\]$/g, ""), el, { throwOnError: false, trust: false });
      } else if (mathBlock && (mathBlock[1] || mathBlock[2])) {
        const expr = (mathBlock[1] || mathBlock[2]).trim();
        const lead = trimmed.slice(0, mathBlock.index).trim();
        const tail = trimmed.slice(mathBlock.index + mathBlock[0].length).trim();
        el.innerHTML = "";
        if (lead) { const s = document.createElement("span"); s.textContent = lead + " "; el.appendChild(s); }
        const mEl = document.createElement("span");
        globalScope.katex.render(expr, mEl, { throwOnError: false, trust: false });
        el.appendChild(mEl);
        if (tail) { const s = document.createElement("span"); s.textContent = " " + tail; el.appendChild(s); }
      }
    }
  }

  function renderAgentRail(container, frame, handlers = {}) {
    if (!container) return;
    const art = getArt();
    const roleOrder = Array.isArray(frame?.roleOrder)
      ? frame.roleOrder
      : ["supervisor", "scout", "retrieval", "reader", "summarizer", "fact_checker", "writer"];
    const roles = frame?.roles || {};
    const selectedRole = frame?.selection?.role || null;

    const existingMap = new Map();
    if (typeof container.querySelectorAll === "function") {
      container.querySelectorAll(".rdm-agent-card[data-role]").forEach((el) => {
        existingMap.set(el.dataset.role, el);
      });
    }

    roleOrder.forEach((roleKey) => {
      const info = roles[roleKey] || {
        role: roleKey,
        status: "idle",
        statusLabel: "Chờ",
        activeTasks: [],
        queuedTasks: [],
        completedTaskCount: 0,
        evidenceCount: 0,
      };
      const theme = art.roleTheme(roleKey);
      let card = existingMap.get(roleKey);
      const isNew = !card;
      if (!card) {
        card = document.createElement("button");
        card.type = "button";
        card.className = "rdm-agent-card";
        card.dataset.role = roleKey;
        card.style.setProperty("--role-color", theme.color);
        card.style.setProperty("--role-soft", theme.softBg);
        card.style.setProperty("--role-border", theme.border);
        card.style.setProperty("--role-ink", theme.ink);
        card.innerHTML = `
          <span class="rdm-agent-av">${art.renderAvatar(roleKey, `rail_${roleKey}`)}</span>
          <span class="rdm-agent-meta">
            <span class="rdm-agent-row1">
              <span class="rdm-agent-name"></span>

            </span>
            <span class="rdm-agent-row2">
              <span class="rdm-state-pill"></span>
              <span class="rdm-agent-count"></span>
            </span>
          </span>
          <span class="rdm-agent-state" aria-hidden="true"></span>
        `;
        card.addEventListener("click", () => {
          // Clicking an agent ONLY selects & filters log — NEVER seeks playhead (Section 07)!
          if (typeof handlers.onSelectRole === "function") {
            handlers.onSelectRole(roleKey);
          }
        });
        container.appendChild(card);
      }

      const st = String(info.status || "idle");
      const curEv = frame?.currentEvent || null;
      const curEvRole = curEv?.role ? art.normalizeRole(curEv.role) : null;
      const isActiveReplayStep = Boolean(!frame?.isLive && frame?.allEventCount > 0 && frame?.playhead >= 0 && frame?.playhead < frame?.liveHead);
      const isStepActor = curEvRole === roleKey && (st === "running" || isActiveReplayStep);
      card.className = `rdm-agent-card state-${st}${isStepActor ? " is-step-active" : ""}${selectedRole === roleKey ? " is-selected" : ""}`;
      card.setAttribute("aria-pressed", selectedRole === roleKey ? "true" : "false");

      const nameEl = card.querySelector(".rdm-agent-name");
      const mark = card.querySelector(".rdm-agent-state");
      const pillEl = card.querySelector(".rdm-state-pill");
      const cntEl = card.querySelector(".rdm-agent-count");
      if (nameEl && (isNew || nameEl.textContent !== theme.label)) nameEl.textContent = theme.label;
      let subtitle = (st === "running" || isStepActor) ? actionLabels[roleKey]
        : (["idle","completed"].includes(st) ? theme.subtitle : info.statusLabel);
      if (isStepActor && roleKey === "supervisor" && curEv?.next_role && curEv.next_role !== "__end__" && curEv.next_role !== "end") {
        const nextTheme = art.roleTheme(curEv.next_role);
        if (nextTheme && nextTheme.role !== "supervisor") {
          subtitle = `Điều phối → ${nextTheme.shortLabel || nextTheme.label}`;
        }
      }
      const n = info.activeTasks?.length || info.queuedTasks?.length || 0;
      card.title = `${theme.code} · ${theme.label} · ${info.statusLabel} · ${info.evidenceCount || 0} nguồn`;
      card.setAttribute("aria-label", card.title);
      if (pillEl) pillEl.textContent = subtitle;
      if (cntEl) cntEl.textContent = n > 1 ? ` ×${n}` : "";
      const markKey = `${st}:${isStepActor ? 1 : 0}`;
      if (mark && mark.dataset?.status !== markKey) {
        if (mark.dataset) mark.dataset.status = markKey;
        mark.innerHTML = (st === "running" || isStepActor) ? waves : st === "completed" ? art.renderIcon("check", 13) : "";
      }
    });
  }

  function renderActivity(container, frame, handlers = {}) {
    if (!container) return;
    const art = getArt();
    const filterRole = frame?.selection?.filterRole || null;
    const events = Array.isArray(frame?.events) ? frame.events : [];
    const acceptedIds = frame?.motionState?.acceptedEventIds || null;
    const currentEventId = frame?.currentEvent?.event_id || null;

    const visibleEvents = events.filter((ev) => {
      if (!ev || typeof ev !== "object") return false;
      if (ev.accepted === false || (acceptedIds && !acceptedIds.has(String(ev.event_id)))) return false;
      if (filterRole && ev.role !== filterRole) return false;
      return true;
    });

    if (visibleEvents.length === 0) {
      container.innerHTML = `<div class="rdm-detail-box"><span class="rdm-quote-text">${
        filterRole ? `Chưa có hoạt động nào của ${esc(art.roleTheme(filterRole).label)}.` : "Chưa có sự kiện thực thi."
      }</span></div>`;
      return;
    }

    const prevScrollTop = container.scrollTop || 0;
    const existingByKey = new Map();
    if (typeof container.querySelectorAll === "function") {
      container.querySelectorAll(".rdm-activity-row[data-event-id]").forEach((el) => {
        existingByKey.set(el.dataset.eventId, el);
      });
    }

    const keepIds = new Set();
    const indices = new Map(events.map((ev, i) => [String(ev?.event_id), i]));
    const bySequence = new Map();
    for (const item of frame.evidence || []) {
      if (item.first_sequence != null && !bySequence.has(item.first_sequence)) {
        bySequence.set(item.first_sequence, item);
      }
    }
    visibleEvents.forEach((ev) => {
      const eid = String(ev.event_id);
      keepIds.add(eid);
      const stepIdx = indices.get(eid);
      const theme = art.roleTheme(ev.role);
      const isCur = currentEventId && String(currentEventId) === eid;
      const handoff = ev.handoff && typeof ev.handoff === "object" ? ev.handoff : null;
      const handoffNote = handoff
        ? ` · ${handoff.isP2P ? "P2P" : "Bàn giao"} ${handoff.sender || "?"} → ${handoff.recipient || "?"} (${
            handoff.status === "accepted" ? "Đã nhận" : (handoff.status === "executed" ? "Đã chuyển" : handoff.status)
          })`
        : "";
      const titleText = `${humanEventSummary(ev)}${handoffNote}`;
      const roundText = Number(ev.round_index || 0) > 0 ? `Vòng ${Number(ev.round_index) + 1}` : "Vòng 1";
      const attText = Number.isInteger(ev.attempt) ? `Lần ${ev.attempt}` : "";

      let row = existingByKey.get(eid);
      if (!row) {
        row = document.createElement("div");
        row.className = "rdm-activity-row";
        row.dataset.eventId = eid;
        row.innerHTML = `
          <button type="button" class="rdm-act-seek" title="Xem bước này">
            <span class="rdm-act-dot">${art.renderIcon(({reader:"pdf",retrieval:"target",supervisor:"map",writer:"report",fact_checker:"check",scout:"eye"})[ev.role] || "text",16)}</span>
            <span class="rdm-act-role"></span><span class="rdm-act-seq"></span>
          </button>
          <div class="rdm-act-detail"></div>
          <button type="button" class="rdm-act-source" hidden><span></span><small></small></button>`;
        row.querySelector(".rdm-act-seek")?.addEventListener("click", () => handlers.onSeekStep?.(row.step, row.event));
        row.querySelector(".rdm-act-source")?.addEventListener("click", () => handlers.onJumpToEvidence?.(row.source));
        if (container.prepend) container.prepend(row);
        else container.appendChild(row);
      }
      row.step = stepIdx;
      row.event = ev;
      row.source = bySequence.get(ev.sequence);
      row.title = [roundText,attText].filter(Boolean).join(" · ");
      row.className = `rdm-activity-row${isCur ? " is-current" : ""}`;
      row.style.setProperty("--role-color", theme.color);
      row.style.setProperty("--role-soft", theme.softBg);
      const roleBadge = row.querySelector(".rdm-act-role");
      const seqBadge = row.querySelector(".rdm-act-seq");
      const detailEl = row.querySelector(".rdm-act-detail");
      if (roleBadge) roleBadge.innerHTML = esc(theme.label) + (isCur && frame.roles?.[ev.role]?.status === "running" ? waves : "");
      if (seqBadge) seqBadge.textContent = stepTime(frame, ev);
      const source = row.querySelector(".rdm-act-source");
      if (source) {
        source.hidden = !row.source?.quote;
        if (!source.hidden) {
          renderQuote(source.querySelector("span"), row.source);
          const page = row.source.page ? `Trang ${row.source.page}` : "Chưa rõ trang";
          const caption = source.querySelector("small");
          if (caption) caption.innerHTML = `${art.renderIcon("pdf")} ${esc(page)} · ${esc(unitTypeLabel(row.source.unit_type))} ${art.renderIcon("target",16)}`;
        }
      }
      if (detailEl && detailEl.textContent !== titleText) {
        detailEl.textContent = titleText;
      }
    });

    existingByKey.forEach((el, key) => {
      if (!keepIds.has(key) && el.parentNode) el.remove();
    });
    container.scrollTop = prevScrollTop;
  }

  function renderEvidence(container, frame, handlers = {}) {
    if (!container) return;
    const art = getArt();
    const role = frame?.selection?.filterRole;
    const list = (frame?.evidence || []).filter(e => !role || e.origin_role === role || e.role === role);
    const mountedDocId = handlers.getMountedDocId ? handlers.getMountedDocId() : null;
    const unlocatedKeys = handlers.unlocatedKeys instanceof Set ? handlers.unlocatedKeys : new Set();

    if (list.length === 0) {
      container.innerHTML = `<div class="rdm-detail-box"><span class="rdm-quote-text">Chưa có bằng chứng trích xuất ở bước này.</span></div>`;
      return;
    }

    const prevScrollTop = container.scrollTop || 0;
    const existingByKey = new Map();
    if (typeof container.querySelectorAll === "function") {
      container.querySelectorAll(".rdm-evidence-card[data-ev-key]").forEach((el) => {
        existingByKey.set(el.dataset.evKey, el);
      });
    }

    // Optional truncation notice (Section 04)
    let truncNotice = container.querySelector?.(".rdm-trunc-notice") || null;
    if (frame?.kpi?.targetsTruncated) {
      if (!truncNotice) {
        truncNotice = document.createElement("div");
        truncNotice.className = "rdm-detail-box rdm-trunc-notice";
        truncNotice.textContent = "Một số nguồn trích dẫn đã được rút gọn trong gói live; con số đang hiển thị không phải tổng toàn lượt.";
        container.prepend ? container.prepend(truncNotice) : container.appendChild(truncNotice);
      }
    } else if (truncNotice && truncNotice.parentNode) {
      truncNotice.remove();
    }

    const keepKeys = new Set();
    list.forEach((item) => {
      const key = String(item.key || item.evidence_id || item.source_unit_id || `${item.document_id}:${item.page}`);
      keepKeys.add(key);

      let card = existingByKey.get(key);
      if (!card) {
        card = document.createElement("div");
        card.className = "rdm-evidence-card";
        card.dataset.evKey = key;
        card.innerHTML = `
          <div class="rdm-card-head rdm-ev-badges"></div>
          <div class="rdm-quote-text rdm-ev-quote"></div>
          <div class="rdm-claim-list rdm-ev-claims" hidden></div>
          <div class="rdm-card-head">
            <span class="rdm-badge rdm-ev-source"></span>
            <button type="button" class="rdm-inline-btn rdm-ev-jump">Mở nguồn</button>
          </div>
        `;
        const jumpBtn = card.querySelector(".rdm-ev-jump");
        if (jumpBtn) {
          jumpBtn.addEventListener("click", () => {
            if (typeof handlers.onJumpToEvidence === "function") {
              handlers.onJumpToEvidence(card.source);
            }
          });
        }
        container.appendChild(card);
      }

      card.source = item;
      const roleForTint = item.origin_role || item.role || "retrieval";
      const tintTheme = art.roleTheme(roleForTint);
      if (card.style && typeof card.style.setProperty === "function") {
        card.style.setProperty("--role-color", tintTheme.color);
        card.style.setProperty("--role-soft", tintTheme.softBg);
      }
      const badgesEl = card.querySelector(".rdm-ev-badges");
      if (badgesEl) {
        const parts = [];
        parts.push(`<span class="rdm-badge">${esc(unitTypeLabel(item.unit_type))}</span>`);
        const meth = extractionMethodLabel(item.extraction_method);
        if (meth) parts.push(`<span class="rdm-badge">${esc(meth)}</span>`);
        if (item.origin_role) {
          const ot = art.roleTheme(item.origin_role);
          parts.push(`<span class="rdm-badge" style="background:${ot.softBg};color:${ot.ink}">${esc(ot.label)}</span>`);
        }

        // Verification verdict badge — strictly independent from citation badge (R01, R02)!
        if (item.verdict === "CONTRADICT" || item.verification_state === "rejected") {
          parts.push(`<span class="rdm-badge tone-rejected">✕ Mâu thuẫn</span>`);
        } else if (item.verdict === "SUPPORT" || item.verification_state === "verified") {
          parts.push(`<span class="rdm-badge tone-verified">✓ Đã kiểm chứng</span>`);
        } else if (item.verdict === "NOT_ENOUGH_INFO") {
          parts.push(`<span class="rdm-badge tone-nei">? Chưa đủ dữ kiện</span>`);
        } else {
          parts.push(`<span class="rdm-badge">Chờ kiểm chứng</span>`);
        }

        if (item.is_cited === true) {
          parts.push(`<span class="rdm-badge tone-cited">Có trích dẫn</span>`);
        }

        const isOtherPdf = Boolean(
          mountedDocId &&
          item.document_id &&
          String(mountedDocId).toLowerCase() !== String(item.document_id).toLowerCase()
        );
        if (isOtherPdf) {
          parts.push(`<span class="rdm-badge tone-offscreen">PDF khác</span>`);
        }
        if (unlocatedKeys.has(key)) {
          parts.push(`<span class="rdm-badge tone-nei">Chưa định vị trên PDF</span>`);
        }
        badgesEl.innerHTML = parts.join("");
      }

      const quoteEl = card.querySelector(".rdm-ev-quote");
      renderQuote(quoteEl, item);

      const claimsEl = card.querySelector(".rdm-ev-claims");
      const claims = Array.isArray(item.claim_results) ? item.claim_results : [];
      if (claimsEl) {
        if (claims.length > 0) {
          claimsEl.hidden = false;
          claimsEl.innerHTML = claims.map((c) => {
            const vLabel = c.verdict === "CONTRADICT"
              ? "✕ Mâu thuẫn"
              : (c.verdict === "SUPPORT" ? "✓ Ủng hộ" : "? Chưa đủ dữ kiện");
            const cid = c.claim_id ? `${esc(c.claim_id)}: ` : "";
            const rat = c.rationale ? ` — ${esc(trunc(c.rationale, 110))}` : "";
            return `<div><strong>${cid}${esc(vLabel)}</strong>${rat}</div>`;
          }).join("");
        } else {
          claimsEl.hidden = true;
          claimsEl.innerHTML = "";
        }
      }

      const srcEl = card.querySelector(".rdm-ev-source");
      if (srcEl) {
        const docLabel = item.doc_name || item.document_id || "Chưa xác định tệp";
        const pageLabel = item.page ? `Tr.${item.page}` : "Chưa có trang";
        const srcText = `${trunc(docLabel, 26)} · ${pageLabel}`;
        if (srcEl.textContent !== srcText) srcEl.textContent = srcText;
      }
    });

    existingByKey.forEach((el, k) => {
      if (!keepKeys.has(k) && el.parentNode) el.remove();
    });
    container.scrollTop = prevScrollTop;
  }

  function renderAgentDetail(container, frame, handlers = {}) {
    if (!container) return;
    const art = getArt();
    const roleKey = frame?.selection?.role || frame?.activeRoles?.[0] || frame?.currentEvent?.role || "supervisor";
    const info = frame?.roles?.[roleKey] || null;
    const theme = art.roleTheme(roleKey);
    const events = Array.isArray(frame?.events) ? frame.events : [];
    const lastStepIdx = (() => {
      for (let i = events.length - 1; i >= 0; i--) {
        if (events[i] && events[i].role === roleKey) return i;
      }
      return -1;
    })();
    const lastEv = lastStepIdx >= 0 ? events[lastStepIdx] : null;
    const roleEvidence = (Array.isArray(frame?.evidence) ? frame.evidence : []).filter(
      e => e && (e.origin_role === roleKey || e.role === roleKey)
    );

    const activeTask = info?.activeTasks?.[0] || info?.queuedTasks?.[0] || info?.waitingRetryTasks?.[0] || null;
    const taskIdText = activeTask?.task_id || lastEv?.task_id || "Chưa có dữ liệu";
    const roundText = info ? `Vòng ${(info.roundIndex || 0) + 1}` : "Chưa có dữ liệu";
    const attemptText = Number.isInteger(activeTask?.attempt)
      ? `Lần ${activeTask.attempt}`
      : (Number.isInteger(lastEv?.attempt) ? `Lần ${lastEv.attempt}` : "Chưa có dữ liệu");
    const inputText = info?.latestInput || "Chưa có dữ liệu";
    const outputText = info?.latestOutput || (lastEv?.detail ? trunc(lastEv.detail, 180) : "Chưa có dữ liệu");
    const durationText = formatDurationMs(info?.durationMs ?? lastEv?.duration_ms ?? null);

    container.innerHTML = `
      <div class="rdm-detail-box">
        <div class="rdm-card-head">
          <div style="display:flex;align-items:center;gap:8px;min-width:0;">
            ${art.renderAvatar(roleKey, `detail_${roleKey}`)}
            <div style="min-width:0;">
              <div style="font-weight:600;color:var(--ink,#1f2937);">${esc(theme.code)} · ${esc(theme.label)}</div>
              <div style="font-size:11.5px;color:var(--muted,#6b7280);">${esc(theme.subtitle)}</div>
            </div>
          </div>
          <span class="rdm-state-pill st-${esc(info?.status || "idle")}">${esc(info?.statusLabel || "Chờ")}</span>
        </div>
        <div><strong>Tác vụ:</strong> <span>${esc(taskIdText)}</span></div>
        <div><strong>Vòng / Lần thử:</strong> <span>${esc(roundText)} · ${esc(attemptText)}</span></div>
        <div><strong>Thời gian:</strong> <span>${esc(durationText)}</span></div>
        <div><strong>Đầu vào quan sát:</strong> <div class="rdm-quote-text">${esc(inputText)}</div></div>
        <div><strong>Đầu ra quan sát:</strong> <div class="rdm-quote-text">${esc(outputText)}</div></div>
        <div><strong>Nguồn liên quan (${roleEvidence.length}):</strong> ${
          roleEvidence.length > 0
            ? roleEvidence.slice(0, 4).map(e => `<span class="rdm-badge">${esc(trunc(e.doc_name || e.document_id || "PDF", 18))} · Tr.${e.page}</span>`).join(" ")
            : `<span>Chưa có dữ liệu</span>`
        }</div>
        ${lastStepIdx >= 0 ? `<button type="button" class="rdm-inline-btn" data-detail-seek="${lastStepIdx}">Xem bước này</button>` : ""}
      </div>
    `;
    const seekBtn = container.querySelector("[data-detail-seek]");
    if (seekBtn) {
      seekBtn.addEventListener("click", () => {
        if (typeof handlers.onSeekStep === "function") {
          handlers.onSeekStep(lastStepIdx, lastEv);
        }
      });
    }
  }

  function renderHandoffCard(handoff) {
    if (!handoff || !handoff.sender || !handoff.recipient || !handoff.shouldDrawArc) return "";
    const art = getArt();
    const fromT = art.roleTheme(handoff.sender);
    const toT = art.roleTheme(handoff.recipient);
    const statusTxt = handoff.status === "accepted" ? "Đã nhận" : "Đã chuyển";
    const evCount = Array.isArray(handoff.evidenceRefs) ? handoff.evidenceRefs.length : (handoff.evidenceCount || 0);
    const countPart = evCount > 0 ? ` · ${evCount} bằng chứng` : "";
    return `
      <div class="rdm-handoff-banner" data-handoff-key="${esc(handoff.dedupeKey || "")}">
        <span><strong>${handoff.isP2P ? "Bàn giao P2P" : "Điều phối"}:</strong> ${esc(fromT.code)} ${esc(fromT.label)} → ${esc(toT.code)} ${esc(toT.label)} (${esc(statusTxt)}${esc(countPart)})</span>
        <span class="rdm-badge">${esc(trunc(handoff.reason || statusTxt, 48))}</span>
      </div>
    `;
  }

  function renderOrchestrationMapV2(container, frame, handlers = {}) {
    if (!container) return;
    const art = getArt();
    const roles = frame?.roles || {};
    const specialistRoles = ["scout", "retrieval", "reader", "summarizer", "fact_checker", "writer"];
    const confirmedHandoffs = (Array.isArray(frame?.handoffs) ? frame.handoffs : []).filter(
      h => h && h.shouldDrawArc && h.sender && h.recipient
    );
    const latestHandoff = confirmedHandoffs.length > 0 ? confirmedHandoffs[confirmedHandoffs.length - 1] : null;
    const curEv = frame?.currentEvent || frame?.latestAcceptedEvent || null;
    const curEvRole = curEv?.role ? art.normalizeRole(curEv.role) : null;
    const curEvType = String(curEv?.event_type || "").toLowerCase();
    const curActionLow = String(curEv?.action || "").toLowerCase();
    const isRunFinishedStep = curEvType === "run_completed" || curEv?.next_role === "__end__" || curEv?.next_role === "end";
    const isReturnEvent = !isRunFinishedStep && (
      curEvType === "task_completed" ||
      curEvType === "node_completed" ||
      curEvType === "claim_verified"
    );

    // Detect explicit Hub -> Specialist dispatch (`supervisor_hub_dispatched.next_role` or `next_active_roles`)!
    const dispatchedRoles = new Set();
    if (!isRunFinishedStep && curEvRole === "supervisor") {
      const rawNext = curEv?.next_role ? art.normalizeRole(curEv.next_role) : null;
      if (rawNext && specialistRoles.includes(rawNext)) {
        dispatchedRoles.add(rawNext);
      }
      if (Array.isArray(curEv?.next_active_roles)) {
        for (const nr of curEv.next_active_roles) {
          const norm = art.normalizeRole(nr);
          if (norm && specialistRoles.includes(norm)) dispatchedRoles.add(norm);
        }
      }
      if (Array.isArray(curEv?.dispatched_tasks)) {
        for (const dt of curEv.dispatched_tasks) {
          const norm = dt?.role ? art.normalizeRole(dt.role) : null;
          if (norm && specialistRoles.includes(norm)) dispatchedRoles.add(norm);
        }
      }
    }

    // Check if the current step IS a direct handoff (e.g. `agent_handoff`, `agent_handoff_received`, `peer_handoff`)
    const curHandoff = curEv?.handoff && curEv.handoff.shouldDrawArc && curEv.handoff.sender && curEv.handoff.recipient
      ? curEv.handoff
      : null;

    // Determine currently active roles (real running tasks + Hub dispatch target + active specialist step + handoff endpoints)
    const activeRoleSet = new Set();
    for (const sr of specialistRoles) {
      const info = roles[sr] || {};
      if ((info.activeTasks?.length || 0) > 0 || info.status === "running") {
        activeRoleSet.add(sr);
      }
    }
    dispatchedRoles.forEach(r => activeRoleSet.add(r));
    if (curEvRole && curEvRole !== "supervisor" && !isRunFinishedStep && !curHandoff) {
      activeRoleSet.add(curEvRole);
    }

    // Deterministic SVG viewBox 1000x620 matching exact node percentages (NEVER 0x0 on tab reveal!)
    const VB_W = 1000;
    const VB_H = 620;
    const nodePos = { supervisor: { xPct: 50, yPct: 50, cx: 500, cy: 310 } };
    specialistRoles.forEach((key, idx) => {
      const angle = (Math.PI * idx) / 3;
      const xPct = 50 + 36 * Math.sin(angle);
      const yPct = 50 - 36 * Math.cos(angle);
      nodePos[key] = { xPct, yPct, cx: (xPct / 100) * VB_W, cy: (yPct / 100) * VB_H };
    });

    const isHubTransmitting = activeRoleSet.size > 0 || (curEvRole === "supervisor" && !isRunFinishedStep);
    const reduced = isReducedMotionPreferred() || Boolean(typeof document !== "undefined" && document.getElementById("rdMotionWorkspace")?.dataset?.reduced === "true");
    const mapMode = handlers.mapMode === "classic" ? "classic" : "orbital";

    // Build SVG edges + animated glowing energy packets + midpoint flow badges
    let paths = "";
    const flowPills = [];
    const hubPt = nodePos.supervisor;

    for (const sr of specialistRoles) {
      const targetPt = nodePos[sr];
      const roleInfo = roles[sr] || {};
      const theme = art.roleTheme(sr);
      const isLiveRunning = (roleInfo.activeTasks?.length || 0) > 0 || roleInfo.status === "running";
      const isDispatched = dispatchedRoles.has(sr);
      const isCurrentActor = curEvRole === sr;
      const isFlowing = activeRoleSet.has(sr);
      const isDone = roleInfo.status === "completed";

      if (!isFlowing) {
        const dStatic = `M ${hubPt.cx.toFixed(1)} ${hubPt.cy.toFixed(1)} L ${targetPt.cx.toFixed(1)} ${targetPt.cy.toFixed(1)}`;
        paths += `<path class="rdm-map-edge${isDone ? " is-done" : ""}" stroke="${isDone ? "#9bb3dc" : "#cdd6e6"}" d="${dStatic}"/>`;
        continue;
      }

      // Direction: Hub dispatch or live start = Supervisor -> Agent; completed specialist step = Agent -> Supervisor
      const goingBackToHub = Boolean(!isDispatched && isCurrentActor && !isLiveRunning && isReturnEvent);
      const fromPt = goingBackToHub ? targetPt : hubPt;
      const toPt = goingBackToHub ? hubPt : targetPt;
      const dFlow = `M ${fromPt.cx.toFixed(1)} ${fromPt.cy.toFixed(1)} L ${toPt.cx.toFixed(1)} ${toPt.cy.toFixed(1)}`;

      // Subtle glowing halo line + vibrant animated dashed energy stream + 2 staggered glowing packets
      paths += `<path class="rdm-map-edge-glow" stroke="${theme.color}" d="${dFlow}"/>`;
      paths += `<path class="rdm-map-edge is-active" stroke="${theme.color}" d="${dFlow}"/>`;
      if (!reduced) {
        paths += `<circle class="rdm-map-packet" r="6.5" fill="${theme.color}" stroke="#ffffff" stroke-width="2.2"><animateMotion dur="1.35s" repeatCount="indefinite" path="${dFlow}"/></circle>`;
        paths += `<circle class="rdm-map-packet" r="4.5" fill="${theme.light || theme.color}" stroke="#ffffff" stroke-width="1.6" opacity="0.85"><animateMotion dur="1.35s" begin="0.675s" repeatCount="indefinite" path="${dFlow}"/></circle>`;
      }

      // Midpoint flow pill describing real orchestration transfer (compact so it never clips behind nodes)
      const midX = ((fromPt.xPct + toPt.xPct) / 2).toFixed(1);
      const midY = ((fromPt.yPct + toPt.yPct) / 2).toFixed(1);
      const refCount = isCurrentActor ? (Array.isArray(curEv?.evidence_refs) ? curEv.evidence_refs.length : 0) : 0;
      const claimCount = isCurrentActor ? (Array.isArray(curEv?.claim_verifications) ? curEv.claim_verifications.length : 0) : 0;
      let pillLabel = goingBackToHub ? `Trả kết quả → Hub` : `Điều phối → ${theme.shortLabel}`;
      if (isDispatched && curActionLow === "supervisor_hub_dispatched" && String(curEv?.next_node || "").includes("parallel")) {
        pillLabel = `Song song → ${theme.shortLabel}`;
      } else if (goingBackToHub && refCount > 0) {
        pillLabel = `+${refCount} nguồn → Hub`;
      } else if (goingBackToHub && claimCount > 0) {
        pillLabel = `Kiểm chứng NLI → Hub`;
      } else if (goingBackToHub && sr === "writer") {
        pillLabel = `Xuất báo cáo → Hub`;
      }

      flowPills.push(
        `<div class="rdm-map-flow-pill" style="left:${midX}%;top:${midY}%;--pill-color:${theme.color};--pill-soft:${theme.softBg}">${esc(pillLabel)}</div>`
      );
    }

    // Draw curved glowing P2P / direct handoff arc + traveling packets for confirmed handoffs
    const handoffsToDraw = confirmedHandoffs.slice(-2);
    const handoffActiveNodes = new Set();
    for (const h of handoffsToDraw) {
      const fromKey = art.normalizeRole(h.sender);
      const toKey = art.normalizeRole(h.recipient);
      const fromPt = nodePos[fromKey];
      const toPt = nodePos[toKey];
      if (!fromPt || !toPt || fromKey === toKey) continue;
      const isCurHandoff = Boolean(
        (curEv?.event_id && h.event_id && String(curEv.event_id) === String(h.event_id)) ||
        (curHandoff && curHandoff.dedupeKey && h.dedupeKey === curHandoff.dedupeKey)
      );
      if (isCurHandoff) {
        handoffActiveNodes.add(fromKey);
        handoffActiveNodes.add(toKey);
      }
      const mx = (fromPt.cx + toPt.cx) / 2 + (fromPt.cy > toPt.cy ? -55 : 55);
      const my = (fromPt.cy + toPt.cy) / 2 - 42;
      const dArc = `M ${fromPt.cx.toFixed(1)} ${fromPt.cy.toFixed(1)} Q ${mx.toFixed(1)} ${my.toFixed(1)}, ${toPt.cx.toFixed(1)} ${toPt.cy.toFixed(1)}`;
      const arcColor = h.isP2P ? "#9355df" : "#295af5";
      paths += `<path class="rdm-map-edge-glow" stroke="${arcColor}" d="${dArc}" opacity="${isCurHandoff ? "0.35" : "0.18"}"/>`;
      paths += `<path class="rdm-map-edge is-handoff${h.isP2P ? " is-p2p" : ""}${isCurHandoff ? " is-active" : ""}" stroke="${arcColor}" d="${dArc}"/>`;
      if (!reduced) {
        paths += `<circle class="rdm-map-packet" r="6.5" fill="${arcColor}" stroke="#ffffff" stroke-width="2.2"><animateMotion dur="1.45s" repeatCount="indefinite" path="${dArc}"/></circle>`;
        if (isCurHandoff) {
          paths += `<circle class="rdm-map-packet" r="4.5" fill="#ffffff" stroke="${arcColor}" stroke-width="2"><animateMotion dur="1.45s" begin="0.72s" repeatCount="indefinite" path="${dArc}"/></circle>`;
        }
      }
      if (isCurHandoff) {
        const pxPct = (((fromPt.cx + 2 * mx + toPt.cx) / 4) / VB_W * 100).toFixed(1);
        const pyPct = (((fromPt.cy + 2 * my + toPt.cy) / 4) / VB_H * 100).toFixed(1);
        const evCnt = h.evidenceCount || (Array.isArray(h.evidenceRefs) ? h.evidenceRefs.length : 0);
        const channel = h.isP2P ? "P2P" : "Bàn giao";
        const label = evCnt > 0 ? `${channel} · ${evCnt} nguồn` : `${channel} → ${art.roleTheme(toKey).shortLabel}`;
        flowPills.push(
          `<div class="rdm-map-flow-pill is-handoff" style="left:${pxPct}%;top:${pyPct}%;--pill-color:${arcColor};--pill-soft:#f6efff">${esc(label)}</div>`
        );
      }
    }

    const renderNode = (key) => {
      const theme = art.roleTheme(key);
      const info = roles[key] || {};
      const st = String(info.status || "idle");
      const pos = nodePos[key];
      const isStepActive = key === "supervisor"
        ? isHubTransmitting
        : (activeRoleSet.has(key) || handoffActiveNodes.has(key));
      const doneCheck = st === "completed" && !isStepActive
        ? `<i class="rdm-map-check" aria-hidden="true">${art.renderIcon("check", 11)}</i>`
        : "";
      const subLabel = isStepActive
        ? (key === "supervisor"
            ? (dispatchedRoles.size > 0
                ? `Điều phối → ${art.roleTheme(Array.from(dispatchedRoles)[0]).shortLabel}`
                : "Đang điều phối")
            : (dispatchedRoles.has(key) ? "Nhận lệnh từ Hub" : (actionLabels[key] || theme.runningSubtitle || "Đang xử lý")))
        : (st === "completed" ? "Hoàn tất" : theme.subtitle);
      return `<button type="button" class="rdm-map-node state-${esc(st)}${isStepActive ? " is-step-active" : ""}" data-map-role="${key}"
        aria-pressed="${key === frame.selection?.role}" title="${esc(info.statusLabel || theme.subtitle)}"
        style="left:${pos.xPct.toFixed(2)}%;top:${pos.yPct.toFixed(2)}%;--role-color:${theme.color};--role-soft:${theme.softBg};--role-border:${theme.border}">
        <span>${art.renderAvatar(key, "map_" + key)}${doneCheck}</span>
        <strong>${esc(theme.label)}</strong>
        <em class="rdm-map-sub">${esc(subLabel)}</em>
      </button>`;
    };

    const captionText = humanEventSummary(curEv) || frame.concurrency?.label || "Bấm Phát hoặc chọn từng bước ở thanh dưới để xem luồng điều phối giữa 7 Agent.";

    container.innerHTML = `
      <div class="rdm-panel-head rdm-map-head">
        <span class="rdm-map-head-title">Điều phối qua Supervisor</span>
        <div class="rdm-map-mode-switch" role="group" aria-label="Chọn giao diện sơ đồ Agent">
          <button type="button" class="rdm-map-mode-btn${mapMode === "orbital" ? " active" : ""}" data-rdm-map-mode="orbital" aria-pressed="${mapMode === "orbital"}">Vòng điều phối</button>
          <button type="button" class="rdm-map-mode-btn${mapMode === "classic" ? " active" : ""}" data-rdm-map-mode="classic" aria-pressed="${mapMode === "classic"}">Sơ đồ S-Curve</button>
        </div>
        <span class="rdm-map-head-time">${frame.currentEvent ? esc(stepTime(frame, frame.currentEvent)) : ""}</span>
      </div>
      <div class="rdm-map-canvas"${mapMode === "classic" ? " hidden" : ""}>
        <svg class="rdm-map-svg" viewBox="0 0 ${VB_W} ${VB_H}" preserveAspectRatio="none" aria-hidden="true">${paths}</svg>
        <div class="rdm-map-flow-layer" aria-hidden="true">${flowPills.join("")}</div>
        ${renderNode("supervisor")}
        ${specialistRoles.map(renderNode).join("")}
      </div>
      <div class="rdm-map-note"${mapMode === "classic" ? " hidden" : ""}>${latestHandoff && curEv?.handoff ? renderHandoffCard(latestHandoff) : esc(captionText)}</div>
    `;

    // Bind click -> select role (never seeks playhead directly)
    if (typeof container.querySelectorAll === "function") {
      container.querySelectorAll("[data-map-role]").forEach((btn) => {
        btn.addEventListener("click", () => {
          if (typeof handlers.onSelectRole === "function") {
            handlers.onSelectRole(btn.dataset.mapRole);
          }
        });
      });
      container.querySelectorAll("[data-rdm-map-mode]").forEach((btn) => {
        btn.addEventListener("click", () => {
          if (typeof handlers.onChangeMapMode === "function") {
            handlers.onChangeMapMode(btn.dataset.rdmMapMode);
          }
        });
      });
    }
  }

  function renderHandoffOverlay(container, frame) {
    if (!container) return;
    const curEv = frame?.currentEvent || null;
    const rawH = curEv?.handoff && typeof curEv.handoff === "object" ? curEv.handoff : null;
    const matching = rawH
      ? (frame?.handoffs || []).find(h => h && h.shouldDrawArc && h.sender && h.recipient && (
          (rawH.dedupeKey && h.dedupeKey === rawH.dedupeKey) ||
          (h.event_id && curEv.event_id && String(h.event_id) === String(curEv.event_id))
        ))
      : null;
    if (!matching) {
      container.hidden = true;
      container.innerHTML = "";
      return;
    }
    const art = getArt();
    const fromT = art.roleTheme(matching.sender);
    const toT = art.roleTheme(matching.recipient);
    const evIds = Array.isArray(matching.evidenceRefs) && matching.evidenceRefs.length > 0
      ? matching.evidenceRefs.slice(0, 3)
      : [];
    const evCount = evIds.length || matching.evidenceCount || 0;
    const title = evCount > 0
      ? `Chuyển ${evCount} bằng chứng cho ${toT.label}`
      : `${fromT.label} bàn giao cho ${toT.label}`;
    const pillsHtml = evIds.length > 0
      ? `<div class="rdm-handoff-pills">${evIds.map(id => `<span class="rdm-handoff-pill">${esc(String(id))}</span>`).join("")}</div>`
      : (matching.reason ? `<div class="rdm-handoff-pills"><span class="rdm-handoff-pill">${esc(trunc(matching.reason, 42))}</span></div>` : "");
    container.hidden = false;
    container.innerHTML = `
      <div class="rdm-handoff-card-float" data-handoff-key="${esc(matching.dedupeKey || "")}">
        <div class="rdm-handoff-sender">${art.renderAvatar(matching.sender, `ho_from_${matching.sender}`, 42)}</div>
        <div class="rdm-handoff-center">
          <div class="rdm-handoff-title">${esc(title)}</div>
          ${pillsHtml}
        </div>
        <div class="rdm-handoff-receiver">${art.renderAvatar(matching.recipient, `ho_to_${matching.recipient}`, 42)}</div>
      </div>
    `;
  }

  /* ==================== PR 3: EVIDENCE TRANSFER FLYING EFFECT ==================== */

  const activeFlyClones = new Set();

  function animateEvidenceTransfer({
    sourceRect = null,
    targetRect = null,
    label = "",
    color = "#004ac6",
    effectKey = "",
    session = null,
    isScrubbing = false,
    durationMs = 240,
  } = {}) {
    // Always skip animation if scrubbing, hidden tab, reduced motion, offscreen rects, or already played!
    if (isScrubbing || isReducedMotionPreferred()) return false;
    if (typeof document === "undefined" || document.hidden) return false;
    if (!sourceRect || !targetRect) return false;
    if (sourceRect.width <= 0 || sourceRect.height <= 0 || targetRect.width <= 0 || targetRect.height <= 0) return false;
    const vw = typeof window !== "undefined" ? (window.innerWidth || 1280) : 1280;
    const vh = typeof window !== "undefined" ? (window.innerHeight || 800) : 800;
    const inViewport = (r) => r.right >= 0 && r.bottom >= 0 && r.left <= vw && r.top <= vh;
    if (!inViewport(sourceRect) || !inViewport(targetRect)) return false;

    if (session && effectKey && typeof session.markEffectPlayed === "function") {
      if (!session.markEffectPlayed("transfer", effectKey)) return false;
    }

    // Under burst load, shorten/complete older active animations immediately so DOM stays lean
    if (activeFlyClones.size >= 3) {
      for (const oldEl of Array.from(activeFlyClones)) {
        if (oldEl && oldEl.parentNode) oldEl.remove();
        activeFlyClones.delete(oldEl);
      }
    }

    const clone = document.createElement("div");
    clone.className = "rdm-fly-card";
    clone.setAttribute("aria-hidden", "true");
    if (clone.style && typeof clone.style.setProperty === "function") {
      clone.style.setProperty("--fly-color", color || "#285ef0");
    }
    clone.style.left = `${Math.round(sourceRect.left)}px`;
    clone.style.top = `${Math.round(sourceRect.top)}px`;
    clone.style.opacity = "0.96";
    clone.textContent = trunc(label || "Bằng chứng", 36);
    document.body.appendChild(clone);
    activeFlyClones.add(clone);

    const dx = Math.round(targetRect.left - sourceRect.left);
    const dy = Math.round(targetRect.top - sourceRect.top);
    const dur = Math.max(80, Math.min(360, Number(durationMs) || 240));

    if (typeof clone.animate === "function") {
      const anim = clone.animate(
        [
          { transform: "translate3d(0px, 0px, 0) scale(1)", opacity: 0.96 },
          { transform: `translate3d(${Math.round(dx * 0.5)}px, ${Math.round(dy * 0.5 - 18)}px, 0) scale(0.95)`, opacity: 0.92 },
          { transform: `translate3d(${dx}px, ${dy}px, 0) scale(0.86)`, opacity: 0.1 },
        ],
        { duration: dur, easing: "cubic-bezier(0.22, 1, 0.36, 1)", fill: "forwards" }
      );
      const cleanup = () => {
        if (clone.parentNode) clone.remove();
        activeFlyClones.delete(clone);
      };
      anim.onfinish = cleanup;
      anim.oncancel = cleanup;
    } else {
      setTimeout(() => {
        if (clone.parentNode) clone.remove();
        activeFlyClones.delete(clone);
      }, dur);
    }
    return true;
  }

  /* ==================== WORKSPACE V2 CONTROLLER (MOUNT / UNMOUNT / SYNC) ==================== */

  function createMotionWorkspaceController(options = {}) {
    const session = options.session || null;
    const playback = options.playback || null;
    const onSwitchPane = typeof options.onSwitchPane === "function" ? options.onSwitchPane : () => {};
    const onJumpToEvidence = typeof options.onJumpToEvidence === "function" ? options.onJumpToEvidence : () => {};
    const onRequestResearchView = typeof options.onRequestResearchView === "function" ? options.onRequestResearchView : () => {};
    const onRollbackLegacy = typeof options.onRollbackLegacy === "function" ? options.onRollbackLegacy : () => {};
    const getMountedDocId = typeof options.getMountedDocId === "function" ? options.getMountedDocId : () => null;

    const state = {
      mounted: false,
      centerPane: "pdf", // "pdf" | "map" | "report"
      mapMode: (() => {
        try {
          return localStorage.getItem("rdm.mapMode") === "classic" ? "classic" : "orbital";
        } catch (_) {
          return "orbital";
        }
      })(),
      inspectorTab: "activity", // "activity" | "evidence" | "detail"
      mobileCol: "center", // "rail" | "center" | "inspector"
      unlocatedKeys: new Set(),
      unsubscribeSession: null,
      unsubscribePlayback: null,
      listeners: [],
      resizeObserver: null,
      originalParents: new Map(),
      lastFrame: null,
    };

    function getEls() {
      return {
        root: document.getElementById("rdMotionWorkspace"),
        centerHost: document.getElementById("rdMotionCenterHost"),
        railList: document.getElementById("rdMotionAgentRail"),
        concurrencyBadge: document.getElementById("rdMotionConcurrencyBadge"),
        statusChip: document.getElementById("rdMotionStatusChip"),
        inspectorBody: document.getElementById("rdMotionInspectorBody"),
        mapV2: document.getElementById("rdMotionMapV2"),
        playerPlayBtn: document.getElementById("rdmPlayBtn"),
        playerPrevBtn: document.getElementById("rdmPrevBtn"),
        playerNextBtn: document.getElementById("rdmNextBtn"),
        playerScrubber: document.getElementById("rdmScrubber"),
        playerClock: document.getElementById("rdmClock"),
        playerLiveBtn: document.getElementById("rdmLiveBtn"),
        motionSection: document.getElementById("agentMotionView"),
        theatreSection: document.getElementById("agentTheatreView"),
      };
    }

    function bind(el, type, fn, opts) {
      if (!el || typeof el.addEventListener !== "function") return;
      el.addEventListener(type, fn, opts);
      state.listeners.push(() => {
        try { el.removeEventListener(type, fn, opts); } catch (_) {}
      });
    }

    function setMapMode(mode) {
      const next = mode === "classic" ? "classic" : "orbital";
      state.mapMode = next;
      try { localStorage.setItem("rdm.mapMode", next); } catch (_) {}
      const els = getEls();
      if (els.root) els.root.dataset.mapMode = next;
      if (els.motionSection) els.motionSection.hidden = !(state.centerPane === "map" && next === "classic");
      if (state.centerPane === "map" && els.mapV2 && state.lastFrame) {
        renderOrchestrationMapV2(els.mapV2, state.lastFrame, buildRenderHandlers());
      }
      if (typeof options.onMapModeChange === "function") {
        options.onMapModeChange(next, state.centerPane, state.lastFrame);
      }
    }

    function setCenterPane(pane) {
      const next = pane === "map" ? "map" : (pane === "report" ? "report" : "pdf");
      state.centerPane = next;
      const els = getEls();
      if (els.root) {
        els.root.dataset.centerPane = next;
        els.root.dataset.mapMode = state.mapMode;
      }
      if (els.root && typeof els.root.querySelectorAll === "function") {
        els.root.querySelectorAll("[data-rdm-pane]").forEach((btn) => {
          const active = btn.dataset.rdmPane === next;
          btn.classList.toggle("active", active);
          btn.setAttribute("aria-pressed", active ? "true" : "false");
        });
      }
      if (els.motionSection) els.motionSection.hidden = !(next === "map" && state.mapMode === "classic");
      if (els.mapV2) els.mapV2.hidden = next !== "map";
      if (els.theatreSection) els.theatreSection.hidden = next !== "pdf";
      const report = document.getElementById("rdmReport");
      if (report) report.hidden = next !== "report";
      if (next !== "pdf") setExpanded(false);
      setMobileCol("center");
      if (next === "map" && els.mapV2 && state.lastFrame) {
        renderOrchestrationMapV2(els.mapV2, state.lastFrame, buildRenderHandlers());
      }
      onSwitchPane(next, state.mapMode);
    }

    function setInspectorTab(tab) {
      const next = tab === "evidence" ? "evidence" : (tab === "detail" ? "detail" : "activity");
      if (next !== state.inspectorTab) getEls().inspectorBody?.replaceChildren?.();
      state.inspectorTab = next;
      const els = getEls();
      if (els.root && typeof els.root.querySelectorAll === "function") {
        els.root.querySelectorAll("[data-rdm-insp]").forEach((btn) => {
          const active = btn.dataset.rdmInsp === next;
          btn.classList.toggle("active", active);
          btn.setAttribute("aria-selected", active ? "true" : "false");
        });
      }
      if (state.lastFrame) renderInspector(state.lastFrame);
    }

    function setMobileCol(col) {
      const next = col === "rail" ? "rail" : (col === "inspector" ? "inspector" : "center");
      state.mobileCol = next;
      const els = getEls();
      if (els.root) els.root.dataset.mobileCol = next;
      if (els.root && typeof els.root.querySelectorAll === "function") {
        els.root.querySelectorAll("[data-rdm-mobile-col]").forEach((btn) => {
          btn.classList.toggle("active", btn.dataset.rdmMobileCol === next);
        });
      }
    }

    function buildRenderHandlers() {
      return {
        getMountedDocId,
        unlocatedKeys: state.unlocatedKeys,
        mapMode: state.mapMode,
        onChangeMapMode: (mode) => setMapMode(mode),
        onSelectRole: (roleKey) => {
          if (!session) return;
          const cur = session.getFrame()?.selection || {};
          const nextRole = cur.role === roleKey ? null : roleKey;
          session.setSelection({ role: nextRole, filterRole: nextRole });
          if (state.inspectorTab === "detail") setInspectorTab("activity");
          if (nextRole) setMobileCol("inspector");
        },
        onSeekStep: (stepIdx) => {
          options.onUserPlaybackAction?.("seek");
          if (playback && typeof playback.seek === "function") {
            playback.seek(stepIdx);
          } else if (session) {
            session.setPlayhead(stepIdx, { followLive: false });
          }
        },
        onJumpToEvidence: (item) => {
          onJumpToEvidence(item);
        },
      };
    }

    function renderInspector(frame) {
      const els = getEls();
      if (!els.inspectorBody) return;
      const handlers = buildRenderHandlers();
      const role = frame.selection?.filterRole;
      const filter = document.getElementById("rdmFilter");
      if (filter) {
        filter.hidden = !role && state.inspectorTab !== "detail";
        document.getElementById("rdmFilterClear").textContent = role ? getArt().roleTheme(role).label + " ×" : "Tất cả Agent";
        document.getElementById("rdmAgentDetails").hidden = state.inspectorTab === "detail";
      }
      const body = els.inspectorBody;
      if (body.dataset && (body.dataset.tab !== state.inspectorTab || body.dataset.run !== String(frame.runId) ||
          body.querySelector?.(":scope > .rdm-detail-box:not(.rdm-trunc-notice)"))) {
        body.innerHTML = "";
        body.dataset.tab = state.inspectorTab;
        body.dataset.run = String(frame.runId);
        body.scrollTop = 0;
      }
      if (state.inspectorTab === "evidence") {
        renderEvidence(els.inspectorBody, frame, handlers);
      } else if (state.inspectorTab === "detail") {
        renderAgentDetail(els.inspectorBody, frame, handlers);
      } else {
        renderActivity(els.inspectorBody, frame, handlers);
      }
    }

    function renderPlayer(frame, pbState = null) {
      const els = getEls();
      const total = Math.max(0, Number(frame?.allEventCount ?? frame?.stepCount ?? 0));
      const idx = Math.max(0, Number(frame?.playhead ?? frame?.stepIndex ?? 0));
      if (els.playerScrubber) {
        els.playerScrubber.max = String(Math.max(0, total - 1));
        els.playerScrubber.value = String(total > 0 ? Math.min(total - 1, idx) : 0);
        els.playerScrubber.disabled = total <= 1;
        const at = idx / Math.max(1, total - 1);
        els.playerScrubber.style.setProperty("--progress", (100 * at) + "%");
        els.playerScrubber.style.setProperty("--spacing", total > 1 && total <= 40 ? 100 / (total - 1) + "%" : "0px");
        els.playerPrevBtn.disabled = idx <= 0;
        els.playerNextBtn.disabled = idx >= total - 1;
      }
      if (els.playerClock) {
        const pbClock = pbState?.clockLabel || (total > 0 ? `Bước ${Math.min(total, idx + 1)}/${total}` : "Chưa có bước");
        const time = pbClock.match(/([\d.]+)s \/ ([\d.]+)s/);
        els.playerClock.textContent = time ? mmss(+time[1]) + " / " + mmss(+time[2]) : pbClock;
        els.playerClock.title = pbClock;
      }
      if (els.playerPlayBtn) {
        const playing = Boolean(pbState?.isPlaying || (frame.isLive && frame.isFollowingLive));
        els.playerPlayBtn.disabled = total < 2 && !frame.isLive;
        els.root.classList.toggle("rdm-paused", !playing);
        els.playerPlayBtn.setAttribute("aria-label", playing ? "Tạm dừng" : "Phát lại");
        els.playerPlayBtn.innerHTML = getArt().renderIcon(playing ? "pause" : "play", 23);
      }
      if (els.playerLiveBtn) {
        const isLive = Boolean(frame?.isFollowingLive && frame?.isLive);
        els.playerLiveBtn.hidden = !frame.isLive;
        els.playerLiveBtn.classList.toggle("is-live", isLive);
        els.playerLiveBtn.textContent = isLive ? "● Trực tiếp" : "Về trực tiếp";
      }
    }

    function renderReport(frame) {
      const el = document.getElementById("rdmReportBody");
      if (!el) return;
      const report = frame.report;
      const done = report?.available && report.text;
      const status = document.getElementById("rdmReportState");
      status.textContent = done ? "Đã có báo cáo" : frame.isTerminal ? "Đã kết thúc" : "Chờ Writer";
      const signature = JSON.stringify([frame.runId, frame.question, report, !done && frame.kpi, frame.isLive, frame.isTerminal]);
      if (state.reportSignature === signature) return;
      state.reportSignature = signature;
      const heading = `<h2>${esc(frame.question || "Báo cáo nghiên cứu")}</h2>`;
      if (done || frame.isTerminal && report?.available) {
        el.innerHTML = heading + (options.renderReport?.(report) ?? esc(report.text));
      } else {
        el.innerHTML = heading + `<p>${frame.isTerminal ? "Phiên này chưa có báo cáo." : "Báo cáo sẽ hiển thị khi Writer hoàn tất biên soạn."}</p>
          <div class="rdm-progress">${getArt().renderIcon("evidence",20)} ${frame.evidence?.length || 0} bằng chứng · ${frame.kpi?.verifiedCount || 0} đã kiểm chứng</div>`;
        if (!frame.isLive && frame.canSeekReport && frame.playhead < frame.liveHead) {
          const seek = document.createElement("button");
          seek.type = "button";
          seek.innerHTML = getArt().renderIcon("skipforward",16) + "Tua đến báo cáo hoàn chỉnh";
          seek.onclick = () => playback?.seek(frame.liveHead);
          el.appendChild(seek);
        }
      }
      el.scrollTop = 0;
    }

    function setExpanded(value) {
      getEls().root?.classList.toggle("rdm-expanded", value);
      document.getElementById("rdmExpandPdf")?.setAttribute("aria-pressed", String(value));
    }

    function renderFrame(frame) {
      state.lastFrame = frame;
      if (!state.mounted || !frame) return;
      const els = getEls();
      const handlers = buildRenderHandlers();

      const title = document.getElementById("rdmQuestion");
      if (title) title.textContent = title.title = frame.question || "Phiên nghiên cứu";
      const count = document.getElementById("rdmEvidenceCount");
      if (count) count.textContent = String(frame.evidence?.length || 0);
      const navDot = document.getElementById("rdmNavLiveDot");
      const navStep = document.getElementById("rdmNavStepBadge");
      const totalSteps = Math.max(0, Number(frame.allEventCount ?? frame.stepCount ?? 0));
      const curStepNum = totalSteps > 0 ? Math.min(totalSteps, Math.max(1, Number(frame.playhead ?? frame.stepIndex ?? 0) + 1)) : 0;
      if (navDot) {
        navDot.classList.toggle("is-live", Boolean(frame.isLive));
        navDot.classList.toggle("has-run", Boolean(!frame.isLive && totalSteps > 0));
      }
      if (navStep) {
        if (totalSteps > 0) {
          navStep.textContent = `${curStepNum}/${totalSteps}`;
          navStep.classList.add("visible");
        } else {
          navStep.textContent = "";
          navStep.classList.remove("visible");
        }
      }
      renderReport(frame);
      if (els.railList) renderAgentRail(els.railList, frame, handlers);
      const parallelFooter = document.getElementById("rdMotionParallelFooter");
      if (els.concurrencyBadge) {
        const activeCount = Number(frame.concurrency?.activeAgentCount || 0);
        const taskCount = Number(frame.runningTasks?.length || 0);
        const isReplayingStep = Boolean(!frame.isLive && frame.allEventCount > 0 && frame.playhead < frame.liveHead);
        let footerText = frame.concurrency?.label || "";
        if (!footerText) {
          if (activeCount > 1) footerText = `${activeCount} Agent chạy song song`;
          else if (activeCount === 1 || isReplayingStep) footerText = "1 Agent đang xử lý";
          else if (frame.status === "completed") footerText = "Đã hoàn tất";
          else footerText = "Chờ khởi chạy";
        }
        els.concurrencyBadge.textContent = footerText;
        els.concurrencyBadge.hidden = false;
        if (parallelFooter) {
          parallelFooter.classList.toggle("is-duo", activeCount > 1 || taskCount > 1 || isReplayingStep);
          parallelFooter.classList.toggle("is-done", frame.status === "completed" && activeCount === 0 && !isReplayingStep);
        }
      }
      const handoffOverlay = document.getElementById("rdMotionHandoffOverlay");
      if (handoffOverlay) {
        if (state.centerPane === "pdf") renderHandoffOverlay(handoffOverlay, frame);
        else { handoffOverlay.hidden = true; handoffOverlay.innerHTML = ""; }
      }
      if (els.statusChip) {
        let chipText = !frame.runId ? "Sẵn sàng" : frame.isLive ? "Đang chạy" : "Phát lại";
        let chipCls = "rdm-status-chip";
        if (frame.awaitingFinalMotion) {
          chipText = "Đang đồng bộ lượt cuối...";
          chipCls += " is-warn";
        } else if (frame.hasHistoryGap) {
          chipText = "Thiếu một phần lịch sử";
          chipCls += " is-warn";
        } else if (frame.runId && frame.historyCoverage === "step_replay") {
          chipText = "Phát lại theo bước";
        } else if (frame.status === "completed") {
          chipText = frame.timelineIncomplete ? "Hoàn tất (thiếu sự kiện cuối)" : "Hoàn tất";
          chipCls += frame.timelineIncomplete ? " is-warn" : " is-done";
        } else if (frame.status === "failed" || frame.status === "cancelled") {
          chipText = frame.status === "cancelled" ? "Đã hủy" : "Lỗi";
          chipCls += " is-err";
        }
        els.statusChip.className = chipCls;
        els.statusChip.textContent = chipText;
      }

      if (state.centerPane === "map" && els.mapV2) {
        renderOrchestrationMapV2(els.mapV2, frame, handlers);
        if (state.mapMode === "classic" && typeof options.onSyncClassicMap === "function") {
          options.onSyncClassicMap(frame);
        }
      }
      renderInspector(frame);
      renderPlayer(frame, playback && typeof playback.getState === "function" ? playback.getState() : null);
    }

    function mount() {
      if (state.mounted) return true;
      const els = getEls();
      if (!els.root || !els.centerHost) return false;

      // Move existing sections into `#rdMotionCenterHost` ONCE without duplicating any IDs!
      for (const sec of [els.motionSection, els.theatreSection]) {
        if (sec && sec.parentNode && sec.parentNode !== els.centerHost) {
          state.originalParents.set(sec, { parent: sec.parentNode, nextSibling: sec.nextSibling });
          els.centerHost.appendChild(sec);
        }
      }

      state.mounted = true;
      els.root.dataset.centerPane = state.centerPane;
      els.root.dataset.mapMode = state.mapMode;
      els.root.dataset.mobileCol = state.mobileCol;

      // Bind V2 controls
      els.root.querySelectorAll("[data-rdm-pane]").forEach((btn) => {
        bind(btn, "click", () => setCenterPane(btn.dataset.rdmPane));
      });
      els.root.querySelectorAll("[data-rdm-insp]").forEach((btn) => {
        bind(btn, "click", () => setInspectorTab(btn.dataset.rdmInsp));
      });
      els.root.querySelectorAll("[data-rdm-mobile-col]").forEach((btn) => {
        bind(btn, "click", () => setMobileCol(btn.dataset.rdmMobileCol));
      });
      els.root.querySelectorAll("[data-rdm-back-research]").forEach((btn) => {
        bind(btn, "click", () => onRequestResearchView());
      });
      els.root.querySelectorAll("[data-rdm-rollback]").forEach((btn) => {
        bind(btn, "click", () => onRollbackLegacy());
      });

      const byId = id => document.getElementById(id);
      for (const [button,key] of [["theatrePdfPrevBtn","prev"], ["theatrePdfNextBtn","next"]]) {
        const el = byId(button);
        if (el) {
          const old = el.innerHTML;
          el.innerHTML = getArt().renderIcon(key,18);
          state.listeners.push(() => { el.innerHTML = old; });
        }
      }
      els.root.querySelectorAll("[data-icon]").forEach(el => {
        el.innerHTML = getArt().renderIcon(el.dataset.icon, el.dataset.icon === "question" ? 23 : 18);
      });
      bind(byId("rdmInfo"), "click", () => { setInspectorTab("detail"); setMobileCol("inspector"); });
      bind(byId("rdmAgentDetails"), "click", () => setInspectorTab("detail"));
      bind(byId("rdmFilterClear"), "click", () => {
        session?.setSelection({ role: null, filterRole: null });
        setInspectorTab("activity");
      });
      const menu = byId("rdmDisplay");
      bind(document, "click", ev => { if (menu?.open && !menu.contains(ev.target)) menu.open = false; });
      bind(document, "keydown", ev => {
        if (ev.key === "Escape") {
          if (menu?.open) menu.open = false;
          else setExpanded(false);
        }
      });
      els.root.querySelectorAll("[data-rdm-opt]").forEach(input => {
        const key = input.dataset.rdmOpt;
        input.checked = key === "reduced" ? isReducedMotionPreferred() : true;
        try {
          const saved = localStorage.getItem("rdm." + key);
          if (saved != null) input.checked = saved === "true";
        } catch (_) {}
        const refresh = () => { els.root.dataset[key] = String(input.checked); };
        refresh();
        bind(input, "change", () => {
          refresh();
          try { localStorage.setItem("rdm." + key, String(input.checked)); } catch (_) {}
        });
      });
      bind(byId("rdmExpandPdf"), "click", () => setExpanded(!els.root.classList.contains("rdm-expanded")));
      bind(byId("rdmFullScreen"), "click", async () => {
        try {
          if (document.fullscreenElement) await document.exitFullscreen();
          else await els.root.requestFullscreen();
        } catch (_) { els.root.classList.toggle("rdm-focus"); }
      });
      bind(byId("rdmSpeed"), "change", ev => playback?.setSpeed(Number(ev.target.value)));
      bind(byId("rdmResetBtn"), "click", () => {
        options.onUserPlaybackAction?.("reset");
        playback?.seek(0);
      });
      bind(els.playerPlayBtn, "click", () => {
        if (!playback) return;
        const st = playback.getState();
        if (st.isPlaying || (state.lastFrame?.isLive && state.lastFrame?.isFollowingLive)) playback.pause();
        else {
          options.onUserPlaybackAction?.("play");
          if (st.playhead >= st.liveHead && !state.lastFrame?.isLive) playback.seek(0);
          playback.resume();
        }
      });
      bind(els.playerPrevBtn, "click", () => {
        options.onUserPlaybackAction?.("prev");
        if (playback) playback.step(-1);
      });
      bind(els.playerNextBtn, "click", () => {
        options.onUserPlaybackAction?.("next");
        if (playback) playback.step(1);
      });
      bind(els.playerScrubber, "input", () => {
        options.onUserPlaybackAction?.("scrub");
        const val = parseInt(els.playerScrubber.value, 10) || 0;
        if (playback) playback.seek(val);
        else if (session) session.setPlayhead(val, { followLive: false });
      });
      bind(els.playerLiveBtn, "click", () => {
        options.onUserPlaybackAction?.("live");
        if (playback) playback.goLive();
        else if (session) session.goLive();
      });
      if (session && typeof session.subscribe === "function") {
        state.unsubscribeSession = session.subscribe((frame) => renderFrame(frame));
      }
      if (playback && typeof playback.subscribe === "function") {
        state.unsubscribePlayback = playback.subscribe((pbState) => {
          if (state.lastFrame) renderPlayer(state.lastFrame, pbState);
        });
      }

      if (typeof ResizeObserver !== "undefined" && els.mapV2) {
        state.resizeObserver = new ResizeObserver(() => {
          if (state.mounted && state.centerPane === "map" && state.lastFrame) {
            renderOrchestrationMapV2(els.mapV2, state.lastFrame, buildRenderHandlers());
          }
        });
        state.resizeObserver.observe(els.mapV2);
      }

      // The research view stays active until a pane is explicitly requested.
      setInspectorTab(state.inspectorTab);
      const curFrame = session && typeof session.getFrame === "function" ? session.getFrame() : null;
      if (curFrame) renderFrame(curFrame);
      return true;
    }

    function unmount() {
      if (!state.mounted) return;
      state.mounted = false;
      state.reportSignature = null;
      setExpanded(false);
      if (document.fullscreenElement === getEls().root) document.exitFullscreen().catch(() => {});
      const menu = document.getElementById("rdmDisplay");
      if (menu) menu.open = false;
      if (state.unsubscribeSession) {
        try { state.unsubscribeSession(); } catch (_) {}
        state.unsubscribeSession = null;
      }
      if (state.unsubscribePlayback) {
        try { state.unsubscribePlayback(); } catch (_) {}
        state.unsubscribePlayback = null;
      }
      if (state.resizeObserver) {
        try { state.resizeObserver.disconnect(); } catch (_) {}
        state.resizeObserver = null;
      }
      while (state.listeners.length > 0) {
        const off = state.listeners.pop();
        try { off(); } catch (_) {}
      }
      // Restore moved sections cleanly to original DOM parents (rollback safety!)
      state.originalParents.forEach((orig, sec) => {
        if (!sec || !orig || !orig.parent) return;
        sec.hidden = false;
        if (orig.nextSibling && orig.nextSibling.parentNode === orig.parent) {
          orig.parent.insertBefore(sec, orig.nextSibling);
        } else {
          orig.parent.appendChild(sec);
        }
      });
      state.originalParents.clear();
      // Remove any residual flying clones
      for (const clone of Array.from(activeFlyClones)) {
        if (clone && clone.parentNode) clone.remove();
        activeFlyClones.delete(clone);
      }
    }

    function markEvidenceUnlocated(key, unlocated = true) {
      if (!key) return;
      if (unlocated) state.unlocatedKeys.add(String(key));
      else state.unlocatedKeys.delete(String(key));
      if (state.mounted && state.inspectorTab === "evidence" && state.lastFrame) {
        renderInspector(state.lastFrame);
      }
    }

    return {
      mount,
      unmount,
      setCenterPane,
      setMapMode,
      setInspectorTab,
      setMobileCol,
      renderFrame,
      markEvidenceUnlocated,
      isMounted: () => state.mounted,
      getState: () => ({
        mounted: state.mounted,
        centerPane: state.centerPane,
        mapMode: state.mapMode,
        inspectorTab: state.inspectorTab,
        mobileCol: state.mobileCol,
        listenerCount: state.listeners.length,
        hasResizeObserver: Boolean(state.resizeObserver),
      }),
    };
  }

  const exportsObj = {
    isReducedMotionPreferred,
    renderAgentRail,
    renderActivity,
    renderEvidence,
    renderAgentDetail,
    renderHandoffCard,
    renderOrchestrationMapV2,
    animateEvidenceTransfer,
    createMotionWorkspaceController,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = exportsObj;
  }
  if (globalScope) {
    globalScope.ResearchDeskMotionWorkspace = exportsObj;
  }
})(typeof window !== "undefined" ? window : globalThis);
