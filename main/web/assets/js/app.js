/**
 * ResearchDesk — Antigravity 2.0 Ultra-Minimalist Multi-Agent Client
 * With Full Chat History Persistence & Session Restoring
 */

document.addEventListener("DOMContentLoaded", () => {
  // Navigation & Sections
  const chatHistoryList = document.getElementById("chatHistoryList");
  const historyCountBadge = document.getElementById("historyCountBadge");
  const docCountBadge = document.getElementById("docCountBadge");

  // Document Vault Elements
  const docList = document.getElementById("docList");
  const docCount = document.getElementById("docCountBadge");
  const docSearchInput = document.getElementById("docSearchInput");
  const activeDocName = document.getElementById("activeDocName");
  const autoScoutToggleBtn = document.getElementById("autoScoutToggleBtn");

  // Message Canvas Elements
  const messageFeed = document.getElementById("messageFeed");
  const welcomeHero = document.getElementById("welcomeHero");
  const promptInput = document.getElementById("promptInput");
  const sendBtn = document.getElementById("sendBtn");
  const sidebar = document.getElementById("sidebar");
  const sidecar = document.getElementById("sidecar");
  const toggleSidebarBtn = document.getElementById("toggleSidebarBtn");
  const toggleSidecarBtn = document.getElementById("toggleSidecarBtn");
  const closeSidecarBtn = document.getElementById("closeSidecarBtn");
  const sidecarEvidenceList = document.getElementById("sidecarEvidenceList");
  const evidenceCountBadge = document.getElementById("evidenceCountBadge");
  const pdfFrame = document.getElementById("pdfFrame");
  const newChatBtn = document.getElementById("newChatBtn");
  const suggestionCards = document.querySelectorAll(".suggestion-card");
  const sidecarTabs = document.querySelectorAll(".tab-btn");

  // Model & Kaggle Popover Controls
  const modelDropdownBtn = document.getElementById("modelDropdownBtn");
  const agentMatrixPopover = document.getElementById("agentMatrixPopover");
  const closePopoverBtn = document.getElementById("closePopoverBtn");
  const kaggleUrlInput = document.getElementById("kaggleUrlInput");
  const saveKaggleBtn = document.getElementById("saveKaggleBtn");
  const activeModelLabel = document.getElementById("activeModelLabel");
  const kaggleStatusBadge = document.getElementById("kaggleStatusBadge");
  const uploadPdfBtn = document.getElementById("uploadPdfBtn");
  const pdfFileInput = document.getElementById("pdfFileInput");
  const autoSelectBestBtn = document.getElementById("autoSelectBestBtn");
  const quickSelectBtns = document.querySelectorAll(".quick-select-btn");
  const quickActivePill = document.getElementById("quickActivePill");
  const MODE_LABELS = {
    gemini: "Gemini API",
    cpu_min: "CPU Min",
    cpu_max: "CPU Max",
    gpu_finetune: "GPU Finetune",
    gpu_max: "GPU Max",
    kaggle_fn: "GPU Finetune",
    kaggle_max: "GPU Max",
    hybrid: "Hybrid",
  };
  const agentModelSelects = document.querySelectorAll(".agent-model-select");

  const clearAllHistoryBtn = document.getElementById("clearAllHistoryBtn");
  const deleteDocsBtn = document.getElementById("deleteDocsBtn");
  const delDocsCountBadge = document.getElementById("delDocsCountBadge");
  const docBulkBar = document.getElementById("docBulkBar");
  const selectAllDocsChk = document.getElementById("selectAllDocsChk");
  const confirmBulkDelDocsBtn = document.getElementById("confirmBulkDelDocsBtn");
  const cancelBulkDelDocsBtn = document.getElementById("cancelBulkDelDocsBtn");

  const state = {
    documents: [],
    runs: [],
    sessions: [],
    activeSessionId: localStorage.getItem("researchdesk_active_session") || null,
    selectedDocId: null,
    checkedDocIds: new Set(),
    docSelectMode: false,
    activeRunId: null,
    currentEvidence: [],
    autoScout: false,
    isKaggleOnline: false,
    isGeminiOnline: true,
    maxReflectionLoops: parseInt(localStorage.getItem("researchdesk_loops") || "2", 10),
  };

  // Close any open 3-dots menu when clicking outside
  document.addEventListener("click", (e) => {
    if (!e.target.closest(".more-dots-wrap")) {
      document.querySelectorAll(".more-dots-menu.open").forEach(m => m.classList.remove("open"));
      document.querySelectorAll(".more-dots-btn.open").forEach(b => b.classList.remove("open"));
      document.querySelectorAll(".doc-item.menu-open").forEach(d => d.classList.remove("menu-open"));
    }
  });

  // Tracking Active Polling & Timer Intervals (prevents memory leak & overlapping poll cycles)
  let activePollInterval = null;
  let activePollTimeout = null;
  let activeTimerInterval = null;
  let activeMessageCard = null;
  let activeAbortController = null;

  function clearActivePolling() {
    if (activePollTimeout) {
      clearTimeout(activePollTimeout);
      activePollTimeout = null;
    }
    if (activePollInterval) {
      clearInterval(activePollInterval);
      activePollInterval = null;
    }
  }

  function clearActiveTimer() {
    if (activeTimerInterval) {
      clearInterval(activeTimerInterval);
      activeTimerInterval = null;
    }
  }

  // ==================== 3-STATE SEND / STOP BUTTON ====================
  // Trạng thái: "idle" (chưa có gì) | "ready" (bắt đầu thực thi) | "running" (đang chạy)
  function setButtonState(btnState) {
    if (!sendBtn) return;
    const arrowIcon = sendBtn.querySelector(".btn-icon-arrow");
    const stopIcon = sendBtn.querySelector(".btn-icon-stop");
    sendBtn.classList.remove("ready", "active", "running");

    if (btnState === "running") {
      sendBtn.classList.add("running");
      sendBtn.disabled = false;
      sendBtn.title = "Dừng thực thi (Stop)";
      if (arrowIcon) arrowIcon.style.display = "none";
      if (stopIcon) stopIcon.style.display = "block";
    } else if (btnState === "ready") {
      sendBtn.classList.add("ready", "active");
      sendBtn.disabled = false;
      sendBtn.title = "Bắt đầu thực thi (Enter)";
      if (arrowIcon) arrowIcon.style.display = "block";
      if (stopIcon) stopIcon.style.display = "none";
    } else {
      // idle
      sendBtn.disabled = true;
      sendBtn.title = "Chưa có nội dung";
      if (arrowIcon) arrowIcon.style.display = "block";
      if (stopIcon) stopIcon.style.display = "none";
    }
  }

  function handleSendBtnClick() {
    if (sendBtn && sendBtn.classList.contains("running")) {
      // Đang chạy -> Bấm để Dừng (Stop)
      if (activeAbortController) {
        try { activeAbortController.abort(); } catch (e) {}
        activeAbortController = null;
      }
      clearActiveTimer();
      clearActivePolling();
      if (state.activeRunId) {
        fetch(`/api/runs/${state.activeRunId}/cancel`, { method: "POST" }).catch(() => {});
      }
      stopAllThinkingSpinners();
      if (activeMessageCard) {
        updateAgentSkeletonError(activeMessageCard, "Đã dừng quá trình thực thi theo yêu cầu người dùng.", true);
        activeMessageCard = null;
      }
      setButtonState(promptInput && promptInput.value.trim().length > 0 ? "ready" : "idle");
      return;
    }
    submitQuery();
  }


  // Vietnamese Diacritics Removal for Smart Accent-Insensitive Search
  function removeDiacritics(str) {
    return (str || "")
      .normalize("NFD")
      .replace(/[\u0300-\u036f]/g, "")
      .toLowerCase()
      .trim();
  }

  // ==================== 1. LOAD CHAT SESSIONS / ĐOẠN CHAT ====================
  async function loadChatHistory() {
    try {
      const res = await fetch("/api/sessions");
      const data = await res.json();
      state.sessions = data.sessions || [];

      if (historyCountBadge) historyCountBadge.textContent = state.sessions.length;
      renderChatHistory();
    } catch (err) {
      console.error("Failed to load chat sessions:", err);
      if (chatHistoryList) {
        chatHistoryList.innerHTML = `<div class="doc-empty-state">Lỗi nạp lịch sử</div>`;
      }
    }
  }

  function renderChatHistory() {
    if (!chatHistoryList) return;
    if (!state.sessions.length) {
      chatHistoryList.innerHTML = `<div class="doc-empty-state">Chưa có lịch sử nghiên cứu</div>`;
      return;
    }

    chatHistoryList.innerHTML = state.sessions.map(sess => {
      const isSelected = state.activeSessionId === sess.id;
      const title = sess.title || "Cuộc trò chuyện";
      return `
        <div class="history-item ${isSelected ? 'active' : ''}" data-id="${sess.id}" title="${escapeHtml(title)}">
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" class="history-item-icon">
            <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path>
          </svg>
          <span class="history-title">${escapeHtml(title)}</span>
          <div class="more-dots-wrap">
            <button class="more-dots-btn history-more-btn" data-id="${sess.id}" title="Tùy chọn">
              <svg width="13" height="13" viewBox="0 0 24 24" fill="currentColor">
                <circle cx="12" cy="5" r="2.2"></circle>
                <circle cx="12" cy="12" r="2.2"></circle>
                <circle cx="12" cy="19" r="2.2"></circle>
              </svg>
            </button>
            <div class="more-dots-menu">
              <button class="more-dots-menu-item history-rename-action" data-rename="${sess.id}">
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                  <path d="M11 4H4a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7"></path>
                  <path d="M18.5 2.5a2.121 2.121 0 0 1 3 3L12 15l-4 1 1-4 9.5-9.5z"></path>
                </svg>
                <span>Đổi tên</span>
              </button>
              <button class="more-dots-menu-item history-del-action" data-del="${sess.id}">
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                  <polyline points="3 6 5 6 21 6"></polyline>
                  <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"></path>
                </svg>
                <span>Xóa</span>
              </button>
            </div>
          </div>
        </div>
      `;
    }).join("");

    // Click to select session
    chatHistoryList.querySelectorAll(".history-item").forEach(item => {
      item.addEventListener("click", (e) => {
        if (e.target.closest(".more-dots-wrap")) return;
        const id = item.dataset.id;
        selectSession(id);
      });
    });

    // Toggle 3-dots menu on history item
    chatHistoryList.querySelectorAll(".history-more-btn").forEach(btn => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const menu = btn.parentElement.querySelector(".more-dots-menu");
        const isOpen = menu.classList.contains("open");
        document.querySelectorAll(".more-dots-menu.open").forEach(m => m.classList.remove("open"));
        document.querySelectorAll(".more-dots-btn.open").forEach(b => b.classList.remove("open"));
        if (!isOpen) {
          menu.classList.add("open");
          btn.classList.add("open");
        }
      });
    });

    // Rename chat session action
    chatHistoryList.querySelectorAll(".history-rename-action").forEach(btn => {
      btn.addEventListener("click", async (e) => {
        e.stopPropagation();
        document.querySelectorAll(".more-dots-menu.open").forEach(m => m.classList.remove("open"));
        const id = btn.dataset.rename;
        const currentSess = state.sessions.find(s => s.id === id);
        const oldTitle = currentSess ? currentSess.title : "";
        const newTitle = prompt("Nhập tên mới cho đoạn chat:", oldTitle);
        if (newTitle !== null && newTitle.trim() && newTitle.trim() !== oldTitle) {
          await renameSession(id, newTitle.trim());
        }
      });
    });

    // Delete chat session action
    chatHistoryList.querySelectorAll(".history-del-action").forEach(btn => {
      btn.addEventListener("click", async (e) => {
        e.stopPropagation();
        document.querySelectorAll(".more-dots-menu.open").forEach(m => m.classList.remove("open"));
        const id = btn.dataset.del;
        await deleteSession(id);
      });
    });
  }

  async function renameSession(sessionId, newTitle) {
    try {
      const res = await fetch(`/api/sessions/${sessionId}/rename`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: newTitle }),
      });
      if (res.ok) {
        invalidateSessionCache(sessionId);
        const sess = state.sessions.find(s => s.id === sessionId);
        if (sess) sess.title = newTitle;
        renderChatHistory();
      }
    } catch (err) {
      console.error("Failed to rename session:", err);
    }
  }

  async function deleteSession(sessionId) {
    clearActivePolling();
    try {
      await fetch(`/api/sessions/${sessionId}`, { method: "DELETE" });
      invalidateSessionCache(sessionId);
      const wasActive = state.activeSessionId === sessionId;
      state.sessions = state.sessions.filter(s => s.id !== sessionId);
      if (historyCountBadge) historyCountBadge.textContent = state.sessions.length;

      if (wasActive) {
        if (state.sessions.length > 0) {
          await selectSession(state.sessions[0].id);
        } else {
          localStorage.removeItem("researchdesk_active_session");
          resetToWelcomeScreen();
        }
      }
      renderChatHistory();
    } catch (err) {
      console.error("Failed to delete session:", err);
    }
  }

  async function clearAllHistory() {
    if (!state.sessions.length) return;
    if (!confirm(`Bạn có chắc chắn muốn xóa toàn bộ ${state.sessions.length} đoạn chat lịch sử nghiên cứu?`)) return;
    clearActivePolling();
    try {
      await fetch("/api/sessions", { method: "DELETE" });
      sessionDetailCache.clear();
      state.sessions = [];
      if (historyCountBadge) historyCountBadge.textContent = "0";
      localStorage.removeItem("researchdesk_active_session");
      resetToWelcomeScreen();
      renderChatHistory();
    } catch (err) {
      console.error("Failed to clear all history:", err);
    }
  }

  const historyMoreBtn = document.getElementById("historyMoreBtn");
  const historyDropdownMenu = document.getElementById("historyDropdownMenu");
  const docMoreBtn = document.getElementById("docMoreBtn");
  const docDropdownMenu = document.getElementById("docDropdownMenu");

  function closeAllSectionDropdowns() {
    if (historyDropdownMenu) historyDropdownMenu.classList.remove("open");
    if (docDropdownMenu) docDropdownMenu.classList.remove("open");
    if (historyMoreBtn) historyMoreBtn.classList.remove("active");
    if (docMoreBtn) docMoreBtn.classList.remove("active");
  }

  if (historyMoreBtn && historyDropdownMenu) {
    historyMoreBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      const isOpen = historyDropdownMenu.classList.contains("open");
      closeAllSectionDropdowns();
      if (!isOpen) {
        historyDropdownMenu.classList.add("open");
        historyMoreBtn.classList.add("active");
      }
    });
  }

  if (docMoreBtn && docDropdownMenu) {
    docMoreBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      const isOpen = docDropdownMenu.classList.contains("open");
      closeAllSectionDropdowns();
      if (!isOpen) {
        docDropdownMenu.classList.add("open");
        docMoreBtn.classList.add("active");
      }
    });
  }

  document.addEventListener("click", (e) => {
    if (!e.target.closest(".dropdown-anchor")) {
      closeAllSectionDropdowns();
    }
  });

  if (clearAllHistoryBtn) {
    clearAllHistoryBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      closeAllSectionDropdowns();
      clearAllHistory();
    });
  }

  const sessionDetailCache = new Map();
  const SESSION_CACHE_MAX = 30;
  let activeSessionSwitchToken = 0;
  let activeSessionAbortController = null;

  function setCachedSessionDetail(sessionId, payload) {
    if (!sessionId || !payload) return;
    if (sessionDetailCache.has(sessionId)) {
      sessionDetailCache.delete(sessionId);
    }
    sessionDetailCache.set(sessionId, payload);
    if (sessionDetailCache.size > SESSION_CACHE_MAX) {
      const oldestKey = sessionDetailCache.keys().next().value;
      if (oldestKey) sessionDetailCache.delete(oldestKey);
    }
  }

  function invalidateSessionCache(sessionId = null) {
    if (sessionId) {
      sessionDetailCache.delete(sessionId);
    } else {
      sessionDetailCache.clear();
    }
  }

  function applyDocumentSelectionState(docIds, { scrollSidebar = false } = {}) {
    const cleanIds = Array.from(new Set((docIds || []).filter(Boolean)));
    if (state.autoScout && cleanIds.length > 0) {
      state.autoScout = false;
      if (autoScoutToggleBtn) autoScoutToggleBtn.classList.remove("active");
    }
    state.checkedDocIds.clear();
    cleanIds.forEach(id => state.checkedDocIds.add(id));
    state.selectedDocId = cleanIds[0] || null;

    let firstSelectedEl = null;
    if (docList) {
      docList.querySelectorAll(".doc-item").forEach(d => {
        const id = d.dataset.id;
        const isChecked = state.checkedDocIds.has(id);
        d.classList.toggle("selected", state.selectedDocId === id || isChecked);
        const chk = d.querySelector("input[type='checkbox']");
        if (chk) chk.checked = isChecked;
        if (isChecked && !firstSelectedEl) firstSelectedEl = d;
      });
      if (scrollSidebar && firstSelectedEl) {
        try { firstSelectedEl.scrollIntoView({ block: "nearest" }); } catch (_) {}
      }
    }

    if (activeDocName && !state.autoScout) {
      if (state.selectedDocId) {
        const primaryDoc = state.documents.find(d => d.id === state.selectedDocId);
        activeDocName.textContent = cleanIds.length > 1
          ? `${primaryDoc ? primaryDoc.name : state.selectedDocId} (+${cleanIds.length - 1})`
          : (primaryDoc ? primaryDoc.name : state.selectedDocId);
      } else {
        activeDocName.textContent = "Chưa có tài liệu";
      }
    }
    updateDocDeleteUI();
  }

  function resolveSessionDocumentsAndPage(sessionObj, lastRun) {
    const rawCandidates = [];
    if (sessionObj && sessionObj.document_id) rawCandidates.push(sessionObj.document_id);
    if (lastRun && lastRun.document_id) rawCandidates.push(lastRun.document_id);
    if (lastRun && Array.isArray(lastRun.evidence)) {
      for (const ev of lastRun.evidence) {
        if (ev && (ev.document_id || ev.doc_id)) rawCandidates.push(ev.document_id || ev.doc_id);
      }
    }
    if (lastRun && Array.isArray(lastRun.citation_references)) {
      for (const ref of lastRun.citation_references) {
        if (ref && (ref.document_id || ref.doc_id)) rawCandidates.push(ref.document_id || ref.doc_id);
      }
    }
    const resolvedIds = [];
    const seen = new Set();
    for (const cand of rawCandidates) {
      const resolved = resolveTargetDocument(cand);
      if (resolved && resolved.id && !seen.has(resolved.id)) {
        seen.add(resolved.id);
        resolvedIds.push(resolved.id);
      }
    }
    let initialPage = 1;
    const primaryId = resolvedIds[0] || null;
    if (lastRun && Array.isArray(lastRun.evidence)) {
      for (const ev of lastRun.evidence) {
        const evDoc = resolveTargetDocument(ev.document_id || ev.doc_id || "");
        const p = parseInt(ev.page ?? ev.page_no, 10);
        if (p >= 1 && (!primaryId || !evDoc || evDoc.id === primaryId)) {
          initialPage = p;
          break;
        }
      }
    }
    return { docIds: resolvedIds, primaryId, initialPage };
  }

  function syncSessionDocumentsAndPdf(sessionObj, lastRun) {
    const { docIds, primaryId, initialPage } = resolveSessionDocumentsAndPage(sessionObj, lastRun);
    if (docIds.length > 0) {
      applyDocumentSelectionState(docIds, { scrollSidebar: true });
    }
    if (primaryId) {
      const docObj = state.documents.find(d => d.id === primaryId);
      const isPdf = docObj && (docObj.name?.toLowerCase().endsWith(".pdf") || docObj.doc_type === "pdf");
      if (isPdf) {
        const docUrl = `/api/documents/${encodeURIComponent(primaryId)}/file`;
        if (typeof preloadPdfDocument === "function") preloadPdfDocument(docUrl);
        const isSidecarOpen = sidecar && !sidecar.classList.contains("collapsed");
        if (isSidecarOpen && typeof viewDocumentInSidecar === "function") {
          viewDocumentInSidecar(primaryId, { preserveTab: true, openIfCollapsed: false, pageNo: initialPage });
        }
      }
    }
  }

  async function selectSession(sessionId) {
    const mySwitchToken = ++activeSessionSwitchToken;
    if (activeSessionAbortController) {
      try { activeSessionAbortController.abort(); } catch (_) {}
      activeSessionAbortController = null;
    }
    clearActivePolling();
    clearActiveTimer();
    state.activeSessionId = sessionId;
    localStorage.setItem("researchdesk_active_session", sessionId);

    if (chatHistoryList) {
      chatHistoryList.querySelectorAll(".history-item").forEach(el => {
        el.classList.toggle("active", el.dataset.id === sessionId);
      });
    }

    // Preload hinted PDF immediately from session metadata while detail JSON fetches
    const sessionHint = (state.sessions || []).find(s => s.id === sessionId) || null;
    if (sessionHint && sessionHint.document_id) {
      const hintDoc = resolveTargetDocument(sessionHint.document_id);
      if (hintDoc && hintDoc.id && (hintDoc.name?.toLowerCase().endsWith(".pdf") || hintDoc.doc_type === "pdf")) {
        if (typeof preloadPdfDocument === "function") {
          preloadPdfDocument(`/api/documents/${encodeURIComponent(hintDoc.id)}/file`);
        }
      }
    }

    try {
      let data = sessionDetailCache.get(sessionId) || null;
      if (!data) {
        const controller = new AbortController();
        activeSessionAbortController = controller;
        const res = await fetch(`/api/sessions/${sessionId}`, { signal: controller.signal });
        if (activeSessionAbortController === controller) activeSessionAbortController = null;
        if (mySwitchToken !== activeSessionSwitchToken) return;
        if (!res.ok) throw new Error("Session not found");
        data = await res.json();
        if (mySwitchToken !== activeSessionSwitchToken) return;
        const fetchedRuns = data.runs || [];
        const hasRunning = fetchedRuns.some(r => r.status === "processing" || r.status === "running");
        if (!hasRunning && fetchedRuns.length > 0) {
          setCachedSessionDetail(sessionId, data);
        }
      }
      const runs = data.runs || [];
      const sessionMeta = data.session || sessionHint;

      if (welcomeHero) welcomeHero.style.display = "none";
      messageFeed.innerHTML = "";

      if (runs.length === 0) {
        resetToWelcomeScreen(true);
        return;
      }

      const frag = document.createDocumentFragment();
      // Render TOÀN BỘ CÁC CÂU HỎI VÀ TRẢ LỜI CỦA ĐOẠN CHAT NÀY THEO THỨ TỰ
      for (let i = 0; i < runs.length; i++) {
        const run = runs[i];
        const userDiv = document.createElement("div");
        userDiv.className = "message-user";
        userDiv.innerHTML = `<div class="user-bubble">${escapeHtml(run.question || "Nội dung câu hỏi")}</div>`;
        frag.appendChild(userDiv);

        const messageCard = createAgentSkeleton();
        frag.appendChild(messageCard);

        const isLast = (i === runs.length - 1);
        if (isLast && (run.status === "processing" || run.status === "running")) {
          state.activeRunId = run.id;
          activeMessageCard = messageCard;
          setButtonState("running");
          const startTime = performance.now();
          messageCard._startTime = startTime;
          messageCard._currentStepStartTime = startTime;
          messageCard._activeStepIdx = 0;
          messageCard._stepDurations = {};
          updateThinkingTraces(messageCard, run, startTime);
          clearActiveTimer();
          activeTimerInterval = setInterval(() => {
            const now = performance.now();
            const elapsed = ((now - startTime) / 1000).toFixed(1);
            const timerEls = messageCard.querySelectorAll(".live-timer, .live-body-timer");
            timerEls.forEach(el => {
              el.textContent = `${elapsed}s`;
            });

            // Live update for the currently active step in timeline
            const activeStepTimeEl = messageCard.querySelector(".thinking-node.active .node-time");
            if (activeStepTimeEl) {
              const stepStart = messageCard._currentStepStartTime || startTime;
              const stepElapsed = Math.max(0.1, (now - stepStart) / 1000).toFixed(1);
              activeStepTimeEl.textContent = `${stepElapsed}s`;
            }
          }, 100);
          pollRunStatus(run.id, messageCard, run.question, startTime, activeTimerInterval);
        } else {
          renderFinalAnswer(messageCard, run, run.question);
        }
      }
      messageFeed.appendChild(frag);

      const lastRun = runs[runs.length - 1];
      if (lastRun) {
        state.activeRunId = lastRun.id;
      }
      syncSessionDocumentsAndPdf(sessionMeta, lastRun);

      setButtonState(promptInput && promptInput.value.trim().length > 0 ? "ready" : "idle");
      messageFeed.scrollTo({ top: messageFeed.scrollHeight, behavior: "auto" });
    } catch (err) {
      if (err && err.name === "AbortError") return;
      console.error("Failed to restore session details:", err);
      resetToWelcomeScreen(true);
    }
  }

  // Alias for legacy run selection if ever called
  async function selectRun(runId) {
    if (state.activeSessionId) {
      await selectSession(state.activeSessionId);
    }
  }

  function refreshWelcomeGreeting() {
    const el = document.getElementById("welcomeGreeting");
    if (!el) return;
    const hour = new Date().getHours();
    const period =
      hour >= 5 && hour < 11 ? "Chào buổi sáng" :
      hour >= 11 && hour < 13 ? "Chào buổi trưa" :
      hour >= 13 && hour < 18 ? "Chào buổi chiều" : "Chào buổi tối";

    const greetings = [
      `${period}. Hôm nay mình tra cứu gì?`,
      "Rất vui được gặp lại. Ta bắt đầu từ đâu?",
      `${period}. Bạn muốn kiểm chứng tài liệu nào?`,
      "Sẵn sàng cho phiên nghiên cứu mới chưa?",
      "Mọi nguồn PDF đã sẵn sàng. Bạn cần tìm gì?",
      `${period}. Có vấn đề nào cần đối soát không?`,
      "Xin chào. Hôm nay ta đi sâu vào chủ đề nào?",
      `${period}. Chúng ta bắt đầu đọc từ trang nào đây?`,
      "Bạn muốn tổng hợp hay đối chiếu dữ liệu nào?",
      `${period}. Có câu hỏi nghiên cứu nào mới không?`,
      "Hệ thống đã sẵn sàng cho tài liệu tiếp theo.",
      "Hôm nay bạn muốn kiểm tra số liệu hay tóm tắt bài báo?",
      `${period}. Đưa tài liệu vào là mình bắt đầu ngay.`,
      "Chào mừng trở lại. Nay mình khai thác mảng nào?",
      "Bạn cần trích xuất luận điểm từ bài nghiên cứu nào hôm nay?",
      `${period}. Mọi trích dẫn đều sẽ được đối soát kỹ.`,
      "Bạn đang tìm câu trả lời cho giả thuyết nào hôm nay?",
      `${period}. Hãy chọn một tài liệu để bắt đầu.`,
      "Xin chào. Mình cùng bóc tách dữ liệu nghiên cứu nhé.",
      "Hôm nay bạn cần tra nhanh hay phân tích chuyên sâu?",
      `${period}. Chủ đề tiếp theo là gì đây?`,
      "Bạn muốn đối chiếu những bài báo nào với nhau?",
      "Lại gặp nhau rồi. Nay ta đọc tài liệu gì?",
      `${period}. Mọi trang nguồn đều sẵn sàng để trích lục.`,
      "Có đoạn văn hay bảng số liệu nào cần xác thực không?",
      "Cứ đặt câu hỏi, mình sẽ tìm đúng trang gốc.",
      `${period}. Bắt đầu phiên làm việc mới nhé.`,
      "Bạn muốn tóm lược nhanh phần nào trong bộ tài liệu?",
      "Sẵn sàng hỗ trợ. Bạn đang quan tâm mảng nào?",
      `${period}. Hôm nay ta giải quyết câu hỏi nào trước?`
    ];

    const key = "researchdesk_last_greeting_idx";
    const lastIdx = parseInt(sessionStorage.getItem(key) || "-1", 10);
    let nextIdx = Math.floor(Math.random() * greetings.length);
    if (greetings.length > 1 && nextIdx === lastIdx) {
      nextIdx = (nextIdx + 1) % greetings.length;
    }
    sessionStorage.setItem(key, String(nextIdx));
    el.textContent = greetings[nextIdx];
  }

  refreshWelcomeGreeting();

  function resetToWelcomeScreen(preserveDocs = false) {
    clearActivePolling();
    clearActiveTimer();
    messageFeed.innerHTML = "";
    if (welcomeHero) {
      messageFeed.appendChild(welcomeHero);
      welcomeHero.style.display = "flex";
      refreshWelcomeGreeting();
    }
    state.activeRunId = null;
    state.activeSessionId = null;
    state.currentEvidence = [];
    if (!preserveDocs) {
      state.selectedDocId = null;
    }
    localStorage.removeItem("researchdesk_active_run");
    localStorage.removeItem("researchdesk_active_session");
    updateSidecarEvidence([]);
    if (sidecar && !sidecar.classList.contains("collapsed")) {
      sidecar.classList.add("collapsed");
      if (toggleSidecarBtn) toggleSidecarBtn.classList.remove("active");
    }
    
    // Uncheck all document checkboxes only when not preserving current document selection
    if (!preserveDocs && docList) {
      docList.querySelectorAll(".doc-item").forEach(d => {
        d.classList.remove("selected");
        const chk = d.querySelector("input[type='checkbox']");
        if (chk) chk.checked = false;
      });
    }
    if (activeDocName && !preserveDocs) {
      activeDocName.innerHTML = state.autoScout ? '<span style="color:#1d4ed8; font-weight:600">Auto-Scout (ArXiv Toàn Cầu)</span>' : 'Chưa chọn tài liệu';
    }
    if (chatHistoryList) {
      chatHistoryList.querySelectorAll(".history-item").forEach(el => el.classList.remove("active"));
    }
    if (promptInput) {
      promptInput.value = "";
      promptInput.style.height = "48px";
      setButtonState("idle");
      promptInput.focus();
    }
  }

  function formatRunTime(isoStr) {
    if (!isoStr) return "";
    try {
      const d = new Date(isoStr);
      const now = new Date();
      const diffMs = now - d;
      const diffMins = Math.floor(diffMs / (1000 * 60));
      const diffHours = Math.floor(diffMs / (1000 * 60 * 60));
      const diffDays = Math.floor(diffMs / (1000 * 60 * 60 * 24));

      if (diffMins < 5) return "V\xc3\xb9a xong";
      if (diffMins < 60) return `${diffMins} ph\xc3\xba t tr\xc6\xb0\xe1\xbb\x9bc`;
      if (diffHours < 24) return `${diffHours} gi\xe1\xbb\x9d tr\xc6\xb0\xe1\xbb\x9bc`;
      if (diffDays === 1) return "H\xc3\xb4m qua";
      return `${d.getDate()}/${d.getMonth() + 1}`;
    } catch (e) {
      return "";
    }
  }

  // ==================== 3. LOAD DOCUMENTS ====================
  async function loadDocuments() {
    try {
      const res = await fetch("/api/documents");
      const data = await res.json();
      state.documents = data.documents || [];
      if (docCount) docCount.textContent = state.documents.length;
      if (docCountBadge) docCountBadge.textContent = state.documents.length;
      renderDocuments();
      if (state.documents.length > 0 && !state.selectedDocId && state.checkedDocIds.size === 0 && !state.autoScout) {
        selectDocument(state.documents[0].id, false);
      }
    } catch (err) {
      console.error("Failed to load documents:", err);
      docList.innerHTML = `<div class="doc-empty-state">Lỗi nạp kho tài liệu</div>`;
    }
  }

  function updateDocDeleteUI() {
    const count = state.checkedDocIds.size;
    if (delDocsCountBadge) {
      if (count > 0) {
        delDocsCountBadge.style.display = "inline";
        delDocsCountBadge.textContent = String(count);
      } else {
        delDocsCountBadge.style.display = "none";
      }
    }
    const dot = document.getElementById("docMoreDot");
    if (dot) {
      dot.style.display = count > 0 ? "block" : "none";
    }
    const label = document.getElementById("deleteDocsBtnLabel");
    if (label) {
      label.textContent = count > 0 ? `Xóa (${count}) tài liệu đã chọn` : "Xóa tài liệu đã chọn";
    }
    if (deleteDocsBtn) {
      deleteDocsBtn.classList.toggle("has-selection", count > 0 || state.docSelectMode);
      deleteDocsBtn.title = count > 0
        ? `Xóa ${count} tài liệu đã tích chọn`
        : "Chọn nhiều hoặc ít tài liệu để xóa";
    }
    if (docBulkBar) {
      docBulkBar.style.display = (state.docSelectMode || count > 1) ? "flex" : "none";
    }
    if (confirmBulkDelDocsBtn) {
      confirmBulkDelDocsBtn.textContent = count > 0 ? `Xóa (${count})` : "Xóa";
    }
    if (selectAllDocsChk) {
      selectAllDocsChk.checked = state.documents.length > 0 && count === state.documents.length;
    }
  }

  function renderDocuments() {
    if (!docList) return;
    if (!state.documents.length) {
      docList.innerHTML = `<div class="doc-empty-state">Kho tài liệu trống</div>`;
      if (activeDocName && !state.autoScout) activeDocName.textContent = "Chưa có tài liệu";
      state.checkedDocIds.clear();
      updateDocDeleteUI();
      return;
    }

    // Keep checkedDocIds only for existing documents
    const validIds = new Set(state.documents.map(d => d.id));
    Array.from(state.checkedDocIds).forEach(id => {
      if (!validIds.has(id)) state.checkedDocIds.delete(id);
    });

    docList.innerHTML = state.documents.map((doc) => {
      const isChecked = state.checkedDocIds.has(doc.id);
      const isSelected = state.selectedDocId === doc.id || isChecked;
      return `
        <div class="doc-item ${isSelected ? 'selected' : ''}" data-id="${doc.id}">
          <input type="checkbox" ${isChecked ? 'checked' : ''} title="Tích chọn tài liệu">
          <span class="doc-name" title="${escapeHtml(doc.name)}">${escapeHtml(doc.name)}</span>
          <div class="more-dots-wrap doc-more-dots-wrap">
            <button class="more-dots-btn doc-more-dots-btn" data-id="${doc.id}" title="Tùy chọn tài liệu" aria-label="Tùy chọn">
              <svg width="13" height="13" viewBox="0 0 24 24" fill="currentColor">
                <circle cx="12" cy="5" r="2.2"></circle>
                <circle cx="12" cy="12" r="2.2"></circle>
                <circle cx="12" cy="19" r="2.2"></circle>
              </svg>
            </button>
            <div class="more-dots-menu doc-dots-menu">
              <button class="more-dots-menu-item doc-view-action" data-id="${doc.id}" title="Mở hiển thị tài liệu này">
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                  <path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7Z"></path>
                  <circle cx="12" cy="12" r="3"></circle>
                </svg>
                <span>Xem tài liệu</span>
              </button>
              <button class="more-dots-menu-item doc-delete-action" data-id="${doc.id}" title="Xóa tài liệu khỏi kho" style="color: #ef4444;">
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                  <polyline points="3 6 5 6 21 6"></polyline>
                  <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"></path>
                  <line x1="10" y1="11" x2="10" y2="17"></line>
                  <line x1="14" y1="11" x2="14" y2="17"></line>
                </svg>
                <span>Xóa</span>
              </button>
            </div>
          </div>
        </div>
      `;
    }).join("");

    if (!state.selectedDocId && activeDocName && !state.autoScout) {
      activeDocName.textContent = "Chưa chọn tài liệu";
    }

    docList.querySelectorAll(".doc-item").forEach(item => {
      const docId = item.dataset.id;
      const chk = item.querySelector("input[type='checkbox']");

      // Clicking the checkbox toggles multi-select without forcing open the paper tab
      if (chk) {
        chk.addEventListener("click", (e) => {
          e.stopPropagation();
          toggleDocCheckbox(docId, chk.checked, false);
        });
      }

      // Clicking the row: select only this document without forcing open the paper tab
      item.addEventListener("click", (e) => {
        if (e.target.closest(".doc-more-dots-wrap") || e.target.closest("input[type='checkbox']")) {
          return;
        }
        selectDocument(docId, false);
      });
    });

    // Toggle 3-dots menu on document item
    docList.querySelectorAll(".doc-more-dots-btn").forEach(btn => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const menu = btn.parentElement.querySelector(".doc-dots-menu");
        const isOpen = menu && menu.classList.contains("open");
        document.querySelectorAll(".more-dots-menu.open").forEach(m => m.classList.remove("open"));
        document.querySelectorAll(".more-dots-btn.open").forEach(b => b.classList.remove("open"));
        document.querySelectorAll(".doc-item.menu-open").forEach(d => d.classList.remove("menu-open"));
        if (!isOpen && menu) {
          menu.classList.add("open");
          btn.classList.add("open");
          const row = btn.closest(".doc-item");
          if (row) row.classList.add("menu-open");

          // Smart positioning to avoid clipping at the bottom of document list
          const rect = menu.getBoundingClientRect();
          const listRect = docList.getBoundingClientRect();
          if (rect.bottom > listRect.bottom + 15 && rect.top - rect.height > listRect.top) {
            menu.style.top = "auto";
            menu.style.bottom = "calc(100% + 2px)";
          } else {
            menu.style.top = "calc(100% + 2px)";
            menu.style.bottom = "auto";
          }
        }
      });
    });

    // Action: Xem tài liệu
    docList.querySelectorAll(".doc-view-action").forEach(btn => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        document.querySelectorAll(".more-dots-menu.open").forEach(m => m.classList.remove("open"));
        document.querySelectorAll(".more-dots-btn.open").forEach(b => b.classList.remove("open"));
        const docId = btn.dataset.id;
        selectDocument(docId, false);
        viewDocumentInSidecar(docId);
      });
    });

    // Action: Xóa tài liệu
    docList.querySelectorAll(".doc-delete-action").forEach(btn => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        document.querySelectorAll(".more-dots-menu.open").forEach(m => m.classList.remove("open"));
        document.querySelectorAll(".more-dots-btn.open").forEach(b => b.classList.remove("open"));
        const docId = btn.dataset.id;
        deleteSingleDocument(docId);
      });
    });

    updateDocDeleteUI();
    applyDocSearchFilter();
  }

  function toggleDocCheckbox(docId, isChecked, updatePdf = true) {
    if (state.autoScout && isChecked) {
      state.autoScout = false;
      if (autoScoutToggleBtn) autoScoutToggleBtn.classList.remove("active");
    }

    if (isChecked) {
      state.checkedDocIds.add(docId);
      state.selectedDocId = docId;
    } else {
      state.checkedDocIds.delete(docId);
      if (state.selectedDocId === docId) {
        const remaining = Array.from(state.checkedDocIds);
        state.selectedDocId = remaining.length > 0 ? remaining[remaining.length - 1] : null;
      }
    }

    if (docList) {
      docList.querySelectorAll(".doc-item").forEach(d => {
        const id = d.dataset.id;
        const checked = state.checkedDocIds.has(id);
        d.classList.toggle("selected", checked || state.selectedDocId === id);
        const chk = d.querySelector("input[type='checkbox']");
        if (chk) chk.checked = checked;
      });
    }

    if (state.selectedDocId) {
      const doc = state.documents.find(d => d.id === state.selectedDocId);
      if (doc && activeDocName) {
        activeDocName.textContent = state.checkedDocIds.size > 1
          ? `${doc.name} (+${state.checkedDocIds.size - 1})`
          : doc.name;
        if (updatePdf) {
          viewDocumentInSidecar(doc.id);
        }
      }
    } else if (activeDocName && !state.autoScout) {
      activeDocName.textContent = "Chưa chọn tài liệu";
    }

    updateDocDeleteUI();
    applyDocSearchFilter();
  }

  function selectDocument(docId, updatePdf = true) {
    const prevDocId = state.selectedDocId;
    if (state.autoScout) {
      state.autoScout = false;
      if (autoScoutToggleBtn) autoScoutToggleBtn.classList.remove("active");
    }
    state.checkedDocIds.clear();
    if (docId) {
      state.checkedDocIds.add(docId);
      state.selectedDocId = docId;
    } else {
      state.selectedDocId = null;
    }
    if (prevDocId && prevDocId !== docId) {
      const reportPane = document.getElementById("sidecarReportPane");
      if (reportPane) {
        reportPane.innerHTML = `<div class="empty-sidecar"><svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" class="empty-icon"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path><polyline points="14 2 14 8 20 8"></polyline></svg><p>Chưa có báo cáo nào được tạo cho tài liệu này. Hãy gửi câu hỏi nghiên cứu để đọc báo cáo khoa học hoàn chỉnh tại đây.</p></div>`;
      }
    }
    if (docList) {
      docList.querySelectorAll(".doc-item").forEach(d => {
        const match = d.dataset.id === docId;
        d.classList.toggle("selected", match);
        const chk = d.querySelector("input[type='checkbox']");
        if (chk) chk.checked = match;
      });
    }
    const doc = state.documents.find(d => d.id === docId);
    if (doc && activeDocName) {
      activeDocName.textContent = doc.name;
      if (updatePdf) {
        viewDocumentInSidecar(doc.id);
      }
    }
    updateDocDeleteUI();
    applyDocSearchFilter();
  }

  async function deleteSingleDocument(docId) {
    const doc = state.documents.find(d => d.id === docId);
    const docName = doc ? (doc.name || doc.title || docId) : docId;
    if (!confirm(`Bạn có chắc chắn muốn xóa tài liệu "${docName}" khỏi Kho Tài Liệu?`)) {
      return;
    }

    try {
      const res = await fetch(`/api/documents/${encodeURIComponent(docId)}`, { method: "DELETE" });
      if (!res.ok) {
        await fetch("/api/documents/batch-delete", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ doc_ids: [docId] }),
        });
      }
      state.checkedDocIds.delete(docId);
      if (state.selectedDocId === docId) {
        state.selectedDocId = null;
        if (activeDocName && !state.autoScout) {
          activeDocName.textContent = "Chưa chọn tài liệu";
        }
        if (pdfFrame) {
          pdfFrame.src = "about:blank";
        }
        const sidecarDocTitle = document.getElementById("sidecarDocTitle");
        if (sidecarDocTitle) {
          sidecarDocTitle.textContent = "Chưa có tài liệu được chọn";
        }
      }
      await loadDocuments();
      updateDocDeleteUI();
    } catch (err) {
      console.error("Failed to delete document:", err);
      alert("Không thể xóa tài liệu. Vui lòng thử lại!");
    }
  }

  async function deleteCheckedDocuments() {
    const idsToDelete = Array.from(state.checkedDocIds);
    if (!idsToDelete.length) {
      // Toggle bulk selection bar so user can tick 1 or many documents
      state.docSelectMode = !state.docSelectMode;
      updateDocDeleteUI();
      return;
    }

    if (!confirm(`Bạn có chắc chắn muốn xóa ${idsToDelete.length} tài liệu đã chọn khỏi Kho Tài Liệu?`)) {
      return;
    }

    try {
      const res = await fetch("/api/documents/batch-delete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ doc_ids: idsToDelete }),
      });
      if (!res.ok) {
        for (const id of idsToDelete) {
          await fetch(`/api/documents/${encodeURIComponent(id)}`, { method: "DELETE" });
        }
      }
      state.checkedDocIds.clear();
      if (idsToDelete.includes(state.selectedDocId)) {
        state.selectedDocId = null;
      }
      state.docSelectMode = false;
      await loadDocuments();
      updateDocDeleteUI();
    } catch (err) {
      console.error("Failed to delete documents:", err);
    }
  }

  const toggleDocSelectModeBtn = document.getElementById("toggleDocSelectModeBtn");
  if (toggleDocSelectModeBtn) {
    toggleDocSelectModeBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      closeAllSectionDropdowns();
      state.docSelectMode = !state.docSelectMode;
      updateDocDeleteUI();
      renderDocuments(state.documents);
    });
  }

  if (deleteDocsBtn) {
    deleteDocsBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      closeAllSectionDropdowns();
      deleteCheckedDocuments();
    });
  }

  if (selectAllDocsChk) {
    selectAllDocsChk.addEventListener("change", () => {
      if (selectAllDocsChk.checked) {
        state.documents.forEach(d => state.checkedDocIds.add(d.id));
        if (!state.selectedDocId && state.documents.length > 0) {
          state.selectedDocId = state.documents[0].id;
        }
      } else {
        state.checkedDocIds.clear();
        state.selectedDocId = null;
      }
      renderDocuments();
    });
  }

  if (confirmBulkDelDocsBtn) {
    confirmBulkDelDocsBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      if (state.checkedDocIds.size === 0) {
        alert("Vui lòng tích chọn ít nhất 1 tài liệu để xóa.");
        return;
      }
      deleteCheckedDocuments();
    });
  }

  if (cancelBulkDelDocsBtn) {
    cancelBulkDelDocsBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      state.checkedDocIds.clear();
      state.selectedDocId = null;
      state.docSelectMode = false;
      renderDocuments();
    });
  }

  // Auto-Scout Toggle Functionality (Agent 0 - Global ArXiv Discovery)
  function toggleAutoScout(forceState) {
    state.autoScout = typeof forceState === "boolean" ? forceState : !state.autoScout;

    if (state.autoScout) {
      // 1. Chuyển nút sang màu xanh nhẹ
      if (autoScoutToggleBtn) autoScoutToggleBtn.classList.add("active");

      // 2. Bỏ tích TẤT CẢ các bài báo trong kho
      state.selectedDocId = null;
      if (docList) {
        docList.querySelectorAll(".doc-item").forEach(d => {
          d.classList.remove("selected");
          const chk = d.querySelector("input[type='checkbox']");
          if (chk) chk.checked = false;
        });
      }

      // 3. Cập nhật nhãn phạm vi trên thanh Canvas Header
      if (activeDocName) {
        activeDocName.innerHTML = `<span style="color:#1d4ed8; font-weight:600">Auto-Scout (ArXiv Toàn Cầu)</span>`;
      }
    } else {
      // Tắt chế độ Auto-Scout
      if (autoScoutToggleBtn) autoScoutToggleBtn.classList.remove("active");
      if (activeDocName) {
        activeDocName.textContent = "Chưa chọn tài liệu";
      }
    }
  }

  if (autoScoutToggleBtn) {
    autoScoutToggleBtn.addEventListener("click", () => {
      toggleAutoScout();
    });
  }

  // Quick Search Filter with Diacritics Removal
  function applyDocSearchFilter() {
    if (!docSearchInput || !docList) return;
    const term = removeDiacritics(docSearchInput.value);
    docList.querySelectorAll(".doc-item").forEach(item => {
      const nameEl = item.querySelector(".doc-name");
      const text = removeDiacritics(nameEl ? nameEl.textContent : "");
      item.style.display = text.includes(term) ? "flex" : "none";
    });
  }

  if (docSearchInput) {
    docSearchInput.addEventListener("input", applyDocSearchFilter);
  }

  // ==================== 4. SUBMIT QUERY ====================
  
  function getRecentChatHistory(maxTurns = 3) {
    const history = [];
    const cards = Array.from(document.querySelectorAll("#messageFeed .message-card"));
    for (const card of cards) {
      const userBubble = card.querySelector(".user-query-bubble");
      if (userBubble) {
        history.push({ role: "user", content: userBubble.textContent.trim() });
      }
      const ansBlock = card.querySelector(".direct-qa-view") || card.querySelector(".report-markdown-view");
      if (ansBlock) {
        history.push({ role: "assistant", content: ansBlock.textContent.slice(0, 250).trim() });
      }
    }
    return history.slice(-maxTurns * 2);
  }

  async function submitQuery(queryText) {
    if (sendBtn && sendBtn.classList.contains("running")) {
      console.warn("Một tác vụ đang được thực thi. Vui lòng đợi hoặc bấm nút Dừng màu đỏ trước khi gửi câu hỏi mới.");
      return;
    }
    const text = (queryText || promptInput.value || "").trim();
    if (!text) return;
    document.querySelectorAll(".slash-command-popup").forEach(el => { el.style.display = "none"; });

    clearActivePolling();
    promptInput.value = "";
    promptInput.style.height = "48px";
    setButtonState("running");

    if (welcomeHero) welcomeHero.style.display = "none";
    const userMsgCard = appendUserMessage(text);

    // KIỂM TRA KẾT NỐI MÔ HÌNH: Nếu người dùng chọn mô hình chưa kết nối (VD: Kaggle FN / Kaggle Max chưa kết nối)
    const hasUnconnectedModel = Array.from(document.querySelectorAll(".agent-model-select")).some(select => {
      const val = select.value || "";
      const selectedOpt = select.options[select.selectedIndex];
      const optText = selectedOpt ? selectedOpt.textContent : "";
      if (optText.includes("Chưa kết nối") || (selectedOpt && selectedOpt.dataset.connected === "false")) {
        return true;
      }
      if ((val.startsWith("kaggle") || val.startsWith("gpu")) && !state.isKaggleOnline) {
        return true;
      }
      if (val === "gemini" && !state.isGeminiOnline) {
        return true;
      }
      return false;
    });

    if (hasUnconnectedModel) {
      const errCard = document.createElement("div");
      errCard.className = "message-card";
      errCard.innerHTML = `
        <div class="agent-response-container">
          <div class="agent-output-block" style="padding: 14px 18px; border-left: 3px solid #ef4444; background: #fef2f2; border-radius: 8px;">
            <div style="font-size: 13.5px; color: #991b1b; font-weight: 500; line-height: 1.6;">
              Chưa kết nối được hãy kết nối lại.
            </div>
          </div>
        </div>
      `;
      messageFeed.appendChild(errCard);
      messageFeed.scrollTo({ top: messageFeed.scrollHeight, behavior: "smooth" });
      setButtonState("idle");
      return;
    }

    const checkedList = Array.from(state.checkedDocIds || []);
    const docIds = checkedList.length > 0 
      ? checkedList 
      : (state.selectedDocId ? [state.selectedDocId] : []);

    // KIỂM TRA ĐIỀU KIỆN BẮT BUỘC: Chưa chọn tài liệu VÀ Chưa bật Auto-Scout
    if (docIds.length === 0 && !state.autoScout) {
      const promptCard = document.createElement("div");
      promptCard.className = "message-card";
      promptCard.innerHTML = `
        <div class="agent-response-container">
          <div class="agent-output-block" style="padding: 16px 20px; border-left: 4px solid #2563eb; background: #f8fafc; border-radius: 8px;">
            <div style="font-size: 14px; color: #1e293b; line-height: 1.6; font-weight: 500;">
              ℹ️ Vui lòng <b>chọn một tài liệu</b> trong kho hoặc bật <b>Auto-Scout</b> để bắt đầu nghiên cứu.
            </div>
            <div style="font-size: 12.5px; color: #64748b; margin-top: 6px; line-height: 1.5;">
              • Bấm vào tên bài báo (ví dụ: <i>Vaswani_2017_Attention.pdf</i>) ở cột bên trái để chọn.<br>
              • Hoặc gạt bật nút <b>Auto-Scout</b> ở phía trên để AI tự động tìm kiếm bài báo khoa học.
            </div>
          </div>
        </div>
      `;
      messageFeed.appendChild(promptCard);
      messageFeed.scrollTo({ top: messageFeed.scrollHeight, behavior: "smooth" });
      setButtonState(promptInput.value.trim().length > 0 ? "ready" : "idle");
      return;
    }

    // KIỂM TRA TÓM TẮT NHIỀU BÀI BÁO: Nếu tích chọn >= 2 bài báo mà yêu cầu tóm tắt -> nhắc chỉ chọn 1 bài báo
    const lowQueryText = text.toLowerCase();
    const isCompareIntent = ["/so-sanh", "/so_sanh", "so sánh", "so sanh", "đối chiếu", "doi chieu", "khác biệt", "giống nhau", "compare"].some((kw) => lowQueryText.includes(kw));
    const isSummaryIntent =
      lowQueryText.startsWith("/tom-tat") ||
      lowQueryText.startsWith("/tom_tat") ||
      lowQueryText.startsWith("/summary") ||
      lowQueryText.startsWith("/summarize") ||
      (!isCompareIntent && ["tóm tắt", "tom tat", "summarize", "summary"].some((kw) => lowQueryText.includes(kw)));

    if (docIds.length > 1 && isSummaryIntent) {
      const multiDocCard = document.createElement("div");
      multiDocCard.className = "message-card";
      multiDocCard.innerHTML = `
        <div class="agent-response-container">
          <div class="agent-output-block" style="padding: 16px 20px; border-left: 4px solid #f59e0b; background: #fffbeb; border-radius: 8px;">
            <div style="font-size: 14px; color: #92400e; line-height: 1.6; font-weight: 500;">
              ⚠️ Bạn đang tích chọn <b>${docIds.length} bài báo/tài liệu</b>. Hãy <b>chỉ chọn 1 bài báo</b> để tóm tắt.
            </div>
            <div style="font-size: 12.5px; color: #78350f; margin-top: 6px; line-height: 1.5;">
              • Bỏ tích bớt ở cột bên trái để chỉ giữ lại <b>1 bài báo</b> cần tóm tắt.<br>
              • Hoặc sử dụng lệnh <code>/so-sanh</code> nếu bạn muốn đối chiếu nội dung giữa nhiều tài liệu.
            </div>
          </div>
        </div>
      `;
      messageFeed.appendChild(multiDocCard);
      messageFeed.scrollTo({ top: messageFeed.scrollHeight, behavior: "smooth" });
      setButtonState(promptInput.value.trim().length > 0 ? "ready" : "idle");
      return;
    }

    const isAutoScout = state.autoScout;
    const initialTask = isAutoScout ? "Agent 0 đang trinh sát ArXiv & CrossRef" : "Đang đọc hiểu tài liệu và đối soát";
    const messageCard = createAgentSkeleton(initialTask);
    activeMessageCard = messageCard;
    messageFeed.appendChild(messageCard);

    // Cuộn câu hỏi lên ngang tầm giữa màn hình (center) để nội dung bên dưới rộng rãi, không bị thanh chat che
    setTimeout(() => {
      if (userMsgCard) {
        userMsgCard.scrollIntoView({ behavior: "smooth", block: "center" });
      } else {
        messageCard.scrollIntoView({ behavior: "smooth", block: "center" });
      }
    }, 60);

    // Live Stopwatch Timer
    const startTime = performance.now();
    messageCard._startTime = startTime;
    messageCard._currentStepStartTime = startTime;
    messageCard._activeStepIdx = 0;
    messageCard._stepDurations = {};
    clearActiveTimer();
    const timerInterval = setInterval(() => {
      const now = performance.now();
      const elapsed = ((now - startTime) / 1000).toFixed(1);
      const timerEls = messageCard.querySelectorAll(".live-timer, .live-body-timer");
      timerEls.forEach(el => {
        el.textContent = `${elapsed}s`;
      });

      // Live update for the currently active step in timeline
      const activeStepTimeEl = messageCard.querySelector(".thinking-node.active .node-time");
      if (activeStepTimeEl) {
        const stepStart = messageCard._currentStepStartTime || startTime;
        const stepElapsed = Math.max(0.1, (now - stepStart) / 1000).toFixed(1);
        activeStepTimeEl.textContent = `${stepElapsed}s`;
      }
    }, 100);
    activeTimerInterval = timerInterval;

    if (activeAbortController) {
      try { activeAbortController.abort(); } catch (e) {}
    }
    activeAbortController = new AbortController();

    try {
      // NẾU BẬT CHẾ ĐỘ AUTO-SCOUT: CHẠY RIÊNG BIỆT AGENT 0 (ĐƠN NHIỆM TRINH SÁT)
      if (state.autoScout) {
        const taskText = messageCard.querySelector(".live-task-text");
        if (taskText) taskText.textContent = "Agent 0 đang trinh sát ArXiv & CrossRef";

        const scoutRes = await fetch("/api/scout", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query: text, max_results: 3, session_id: state.activeSessionId || null }),
          signal: activeAbortController.signal,
        });

        clearActiveTimer();
        const finalElapsed = ((performance.now() - startTime) / 1000).toFixed(1);

        if (!scoutRes.ok) throw new Error("HTTP " + scoutRes.status);
        const scoutData = await scoutRes.json();

        if (scoutData.session_id) {
          state.activeSessionId = scoutData.session_id;
          localStorage.setItem("researchdesk_active_session", scoutData.session_id);
        }

        // Tự động làm mới Kho Tài Liệu ở Sidebar bên trái
        await loadDocuments();
        // Tự động cập nhật ngay Lịch Sử Nghiên Cứu để đoạn tin nhắn tìm kiếm mới nhất xếp ngay đầu danh sách
        await loadChatHistory();

        // Hiển thị danh thiếp các bài báo tìm được
        renderScoutResults(messageCard, scoutData, text, finalElapsed);
        activeMessageCard = null;
        updateGeminiUsageBadge();
        setButtonState(promptInput.value.trim().length > 0 ? "ready" : "idle");
        return;
      }

      // NẾU TẮT AUTO-SCOUT: CHẠY QUY TRÌNH THẨM ĐỊNH 5 AGENT CŨ TRÊN TÀI LIỆU ĐÃ CHỌN
      const currentMode = getCurrentSelectedMode();
      const payload = {
        query: text,
        document_ids: docIds,
        mode: currentMode,
        model: currentMode,
        max_iterations: state.maxReflectionLoops || 2,
        chat_history: getRecentChatHistory(3),
        session_id: state.activeSessionId || null,
      };

      const res = await fetch("/api/runs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: activeAbortController.signal,
      });

      if (!res.ok) {
        clearActiveTimer();
        throw new Error("HTTP " + res.status);
      }
      const data = await res.json();
      state.activeRunId = data.id;
      if (data.session_id) {
        state.activeSessionId = data.session_id;
        localStorage.setItem("researchdesk_active_session", data.session_id);
      }
      setButtonState("running");
      await loadChatHistory();

      pollRunStatus(data.id, messageCard, text, startTime, timerInterval);
    } catch (err) {
      if (err && err.name === "AbortError") {
        return;
      }
      clearActiveTimer();
      console.error("Submission failed:", err);
      updateAgentSkeletonError(messageCard, "Không thể kết nối đến máy chủ.");
      activeMessageCard = null;
      setButtonState(promptInput.value.trim().length > 0 ? "ready" : "idle");
    }
  }

  // ==================== 5. POLLING STATUS ====================
  function pollRunStatus(runId, messageCard, query, startTime, timerInterval) {
    const maxPolls = 800; // Cho phép tối đa ~6 phút cho chu trình 5 Multi-Agent chuyên sâu trên GPU Kaggle
    let polls = 0;
    let consecutiveErrors = 0;
    let isStopped = false;

    clearActivePolling();
    setButtonState("running");

    async function pollStep() {
      if (isStopped) return;
      polls++;
      try {
        const res = await fetch(`/api/runs/${runId}`);
        if (!res.ok) throw new Error("HTTP " + res.status);
        const data = await res.json();
        consecutiveErrors = 0;

        updateThinkingTraces(messageCard, data, startTime);

        if (data.status === "processing" && data.partial_answer) {
          updateStreamingPreview(messageCard, data.partial_answer);
        }

        if (data.status === "completed") {
          isStopped = true;
          if (timerInterval) clearInterval(timerInterval);
          clearActiveTimer();
          clearActivePolling();
          activeMessageCard = null;
          const finalElapsed = startTime ? ((performance.now() - startTime) / 1000).toFixed(1) : null;
          updateThinkingTraces(messageCard, data, startTime, true, finalElapsed);
          renderFinalAnswer(messageCard, data, query, finalElapsed);
          await loadChatHistory();
          updateGeminiUsageBadge();
          setButtonState(promptInput.value.trim().length > 0 ? "ready" : "idle");
          return;
        } else if (data.status === "failed" || data.status === "cancelled") {
          isStopped = true;
          if (timerInterval) clearInterval(timerInterval);
          clearActiveTimer();
          clearActivePolling();
          activeMessageCard = null;
          updateThinkingTraces(messageCard, data, startTime, true);
          const errMsg = data.status === "cancelled"
            ? "Đã dừng quá trình thực thi theo yêu cầu người dùng."
            : (data.error || "Quá trình nghiên cứu và đối soát tài liệu thất bại.");
          updateAgentSkeletonError(messageCard, errMsg);
          await loadChatHistory();
          updateGeminiUsageBadge();
          setButtonState(promptInput.value.trim().length > 0 ? "ready" : "idle");
          return;
        } else if (polls >= maxPolls) {
          isStopped = true;
          if (timerInterval) clearInterval(timerInterval);
          clearActiveTimer();
          clearActivePolling();
          activeMessageCard = null;
          const finalElapsed = startTime ? ((performance.now() - startTime) / 1000).toFixed(1) : null;
          updateThinkingTraces(messageCard, data, startTime, true, finalElapsed);
          if (data && (data.final_report || data.answer)) {
            renderFinalAnswer(messageCard, data, query, finalElapsed);
          } else {
            updateAgentSkeletonError(messageCard, "Quá thời gian xử lý yêu cầu (timeout). Vui lòng thử lại hoặc giảm độ phức tạp truy vấn.");
          }
          await loadChatHistory();
          updateGeminiUsageBadge();
          setButtonState(promptInput.value.trim().length > 0 ? "ready" : "idle");
          return;
        } else {
          setButtonState("running");
          if (polls % 2 === 0) {
            updateGeminiUsageBadge();
          }
        }
      } catch (e) {
        console.error("Polling error:", e);
        consecutiveErrors++;
        if (consecutiveErrors >= 10) {
          isStopped = true;
          if (timerInterval) clearInterval(timerInterval);
          clearActiveTimer();
          clearActivePolling();
          activeMessageCard = null;
          updateAgentSkeletonError(messageCard, "Mất kết nối với máy chủ khi đang theo dõi tiến trình (Network error).");
          setButtonState(promptInput.value.trim().length > 0 ? "ready" : "idle");
          return;
        }
      }

      if (!isStopped) {
        const delay = consecutiveErrors > 0 ? Math.min(1000 * Math.pow(1.5, consecutiveErrors), 5000) : 450;
        activePollTimeout = setTimeout(pollStep, delay);
      }
    }

    activePollTimeout = setTimeout(pollStep, 100);
  }

  function appendUserMessage(text) {
    const div = document.createElement("div");
    div.className = "message-card user-message-card";
    div.innerHTML = `
      <div class="user-query-row">
        <div class="user-query-bubble">${escapeHtml(text)}</div>
      </div>
    `;
    messageFeed.appendChild(div);
    return div;
  }

  function createAgentSkeleton(initialTask = "Đang đọc hiểu tài liệu và đối soát") {
    const div = document.createElement("div");
    div.className = "message-card";
    div.innerHTML = `
      <div class="agent-response-container">
        <div class="thinking-accordion open">
          <div class="thinking-header">
            <div class="thinking-title">
              <span class="thinking-sparkle">
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                  <path d="M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4M4.93 19.07l2.83-2.83M16.24 7.76l2.83-2.83"/>
                </svg>
              </span>
              <span class="thinking-label thinking-shimmer">Thinking</span>
              <span class="thinking-dots-anim"><span>.</span><span>.</span><span>.</span></span>
              <span class="thinking-timer live-timer">0.0s</span>
              <span class="thinking-task-sep">•</span>
              <span class="thinking-task-text live-task-text">${escapeHtml(initialTask)}</span>
            </div>
            <div class="thinking-chevron-wrap">
              <svg class="thinking-chevron" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                <polyline points="6 9 12 15 18 9"></polyline>
              </svg>
            </div>
          </div>
          <div class="thinking-collapsible-wrapper">
            <div class="thinking-body" id="liveTraces">
              <div class="thinking-timeline" id="tracesContent">
                <div class="thinking-node active">
                  <div class="node-rail">
                    <span class="node-status-icon active" title="Đang thực thi">
                      <svg class="node-spinner" width="13" height="13" viewBox="0 0 24 24" fill="none">
                        <circle cx="12" cy="12" r="9" stroke="#e4e4e7" stroke-width="2.5"></circle>
                        <path d="M12 3a9 9 0 0 1 9 9" stroke="#18181b" stroke-width="2.5" stroke-linecap="round"></path>
                      </svg>
                    </span>
                  </div>
                  <div class="node-content">
                    <span class="node-badge">SUPERVISOR</span>
                    <span class="node-text">Đang phân rã câu hỏi theo các góc nhìn nghiên cứu...</span>
                  </div>
                  <div class="node-time live-step-timer">0.1s</div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    `;

    const header = div.querySelector(".thinking-header");
    const acc = div.querySelector(".thinking-accordion");
    header.addEventListener("click", () => acc.classList.toggle("open"));
    return div;
  }

  function formatAgentBadge(rawBadge) {
    if (!rawBadge) return "SYSTEM";
    const s = String(rawBadge).toLowerCase().trim();
    if (s.includes("supervisor") || s.includes("plan")) return "SUPERVISOR";
    if (s.includes("scout")) return "SCOUT";
    if (s.includes("retrieval") || s.includes("retriever")) return "RETRIEVAL";
    if (s.includes("reader")) return "READER";
    if (s.includes("summarizer")) return "SUMMARIZER";
    if (s.includes("fact") || s.includes("check") || s.includes("nli")) return "FACT-CHECK";
    if (s.includes("writer")) return "WRITER";
    if (s.includes("critic")) return "CRITIC";
    return rawBadge.replace(/^(cpu_min_|cpumin_|cpu_max_|cpumax_|hybrid_|gemini_|gpu_finetune_|gpu_max_|gpufinetune_|gpumax_|kaggle_fn_|kaggle_max_)/i, "").replace(/agent$/i, "").toUpperCase();
  }

  function formatActionText(rawAction) {
    if (!rawAction) return "Đang xử lý...";
    const text = String(rawAction).trim();
    const actionMap = {
      "bypass_discovery": "Bỏ qua trinh sát (tài liệu đã có sẵn trong kho)",
      "gpu_finetune_retrieval_completed": "Truy hồi tài liệu khoa học hoàn tất",
      "gpu_finetune_reading_completed": "Đọc hiểu cấu trúc văn bản & BBox hoàn tất",
      "gpu_finetune_page_summary_completed": "Tổng hợp trích đoạn & luận điểm hoàn tất",
      "gpu_finetune_summarization_completed": "Tổng hợp trích đoạn & luận điểm hoàn tất",
      "gpu_finetune_fact_check_completed": "Thẩm định đối soát luận điểm hoàn tất",
      "gpu_finetune_report_written": "Biên soạn báo cáo học thuật hoàn tất",
      "gpu_max_retrieval_completed": "Truy hồi đa tầng FTS5 + BM25 hoàn tất",
      "gpu_max_reading_completed": "Bóc tách layout PDF & bảng biểu hoàn tất",
      "gpu_max_page_summary_completed": "Tổng hợp trích dẫn sâu hoàn tất",
      "gpu_max_summarization_completed": "Tổng hợp trích dẫn sâu hoàn tất",
      "gpu_max_fact_check_completed": "Kiểm chứng MiniCheck NLI hoàn tất",
      "gpu_max_report_written": "Biên tập báo cáo chuẩn học thuật hoàn tất",
      "kaggle_fn_retrieval_completed": "Truy hồi tài liệu khoa học hoàn tất",
      "kaggle_fn_reading_completed": "Đọc hiểu cấu trúc văn bản & BBox hoàn tất",
      "kaggle_fn_summarization_completed": "Tổng hợp trích đoạn & luận điểm hoàn tất",
      "kaggle_fn_fact_check_completed": "Thẩm định đối soát luận điểm hoàn tất",
      "kaggle_fn_report_written": "Biên soạn báo cáo học thuật hoàn tất",
      "kaggle_max_retrieval_completed": "Truy hồi đa tầng FTS5 + BM25 hoàn tất",
      "kaggle_max_reading_completed": "Bóc tách layout PDF & bảng biểu hoàn tất",
      "kaggle_max_summarization_completed": "Tổng hợp trích dẫn sâu hoàn tất",
      "kaggle_max_fact_check_completed": "Kiểm chứng MiniCheck NLI hoàn tất",
      "kaggle_max_report_written": "Biên tập báo cáo chuẩn học thuật hoàn tất",
      "cpu_min_agentic_retrieval_completed": "Truy hồi tài liệu khoa học hoàn tất",
      "cpu_min_reading_completed": "Đọc hiểu cấu trúc văn bản & BBox hoàn tất",
      "cpu_min_page_summary_completed": "Tổng hợp trích đoạn & luận điểm hoàn tất",
      "cpu_min_fact_check_completed": "Thẩm định đối soát luận điểm hoàn tất",
      "cpu_min_report_written": "Biên soạn báo cáo học thuật hoàn tất",
      "cpu_max_agentic_retrieval_completed": "Truy hồi đa tầng FTS5 + BM25 hoàn tất",
      "cpu_max_reading_completed": "Bóc tách layout PDF & bảng biểu hoàn tất",
      "cpu_max_page_summary_completed": "Tổng hợp trích dẫn sâu hoàn tất",
      "cpu_max_fact_check_completed": "Kiểm chứng MiniCheck NLI hoàn tất",
      "cpu_max_report_written": "Biên tập báo cáo chuẩn học thuật hoàn tất",
      "gemini_retrieval_completed": "Truy hồi tài liệu khoa học hoàn tất",
      "gemini_reading_completed": "Đọc hiểu cấu trúc văn bản PDF hoàn tất",
      "gemini_summarization_completed": "Tổng hợp luận điểm khoa học & trích dẫn sâu hoàn tất",
      "gemini_fact_check_completed": "Thẩm định đối soát luận điểm & chống ảo giác hoàn tất",
      "gemini_report_written": "Biên soạn báo cáo khoa học hoàn tất",
      "hybrid_retrieval_completed": "Truy hồi tài liệu đa tầng hoàn tất",
      "hybrid_reading_completed": "Đọc hiểu cấu trúc văn bản hoàn tất",
      "hybrid_summarization_completed": "Tổng hợp trích dẫn sâu hoàn tất",
      "hybrid_fact_check_completed": "Kiểm chứng đối kháng NLI hoàn tất",
      "hybrid_report_written": "Biên soạn báo cáo học thuật hoàn tất"
    };
    const cleanKey = text.toLowerCase().replace(/\s+/g, "_");
    if (actionMap[cleanKey]) return actionMap[cleanKey];
    if (actionMap[text]) return actionMap[text];
    return text.replace(/_/g, " ");
  }

  function getNextActiveAgent(lastTrace) {
    if (!lastTrace) {
      return { badge: "SUPERVISOR", text: "Đang phân tích mục tiêu & phân rã câu hỏi nghiên cứu..." };
    }
    const action = (lastTrace.action || "").toLowerCase();
    const agent = (lastTrace.agent || lastTrace.node || "").toLowerCase();
    const s = `${action} ${agent}`;

    if (s.includes("supervisor") || s.includes("phân tích mục tiêu") || s.includes("router")) {
      return { badge: "RETRIEVAL", text: "Đang truy hồi tài liệu khoa học đa tầng (FTS5 + BM25)..." };
    }
    if (s.includes("scout") || s.includes("trinh sát")) {
      return { badge: "RETRIEVAL", text: "Đang truy hồi tài liệu khoa học đa tầng (FTS5 + BM25)..." };
    }
    if (s.includes("retrieval") || s.includes("truy hồi")) {
      return { badge: "READER", text: "Đang đọc hiểu cấu trúc văn bản PDF, bảng biểu & BBox..." };
    }
    if (s.includes("reading") || s.includes("reader") || s.includes("đọc hiểu")) {
      return { badge: "SUMMARIZER", text: "Đang tổng hợp luận điểm khoa học & trích dẫn sâu..." };
    }
    if (s.includes("summariz") || s.includes("tổng hợp")) {
      return { badge: "FACT-CHECK", text: "Đang thẩm định đối soát luận điểm & kiểm chứng NLI..." };
    }
    if (s.includes("fact") || s.includes("check") || s.includes("thẩm định")) {
      return { badge: "WRITER", text: "Đang biên tập báo cáo khoa học theo chuẩn học thuật..." };
    }
    return null;
  }

  function updateThinkingTraces(messageCard, data, startTime = null, isCompleted = false, finalElapsed = null) {
    const traceBox = messageCard.querySelector("#tracesContent");
    if (!traceBox) return;

    const traces = (data && data.reasoning_trace) ? data.reasoning_trace : [];
    const runIsDone = isCompleted || (data && (data.status === "completed" || data.status === "failed"));
    const now = performance.now();
    const baseStart = startTime || messageCard._startTime || now;
    if (!messageCard._startTime && startTime) {
      messageCard._startTime = startTime;
    }

    if (messageCard._prevTraceCount === undefined) {
      messageCard._prevTraceCount = 0;
      messageCard._currentStepStartTime = baseStart;
    }

    if (traces.length > messageCard._prevTraceCount) {
      messageCard._prevTraceCount = traces.length;
      messageCard._currentStepStartTime = now;
    }

    let html = "";

    // 1. Render all COMPLETED steps from traces (with checkmark and real duration)
    traces.forEach((t, idx) => {
      const rawAction = t.action || "Đang xử lý...";
      const action = formatActionText(rawAction);
      let badge = "SUPERVISOR";

      if (rawAction.includes("Phân tích") || rawAction.includes("mục tiêu") || t.stage === "Thought") {
        badge = "SUPERVISOR";
      } else if (rawAction.includes("Truy hồi") || rawAction.includes("FTS5") || rawAction.includes("STORM") || t.stage === "Action") {
        badge = "RETRIEVAL";
      } else if (rawAction.includes("PyMuPDF") || rawAction.includes("BBox") || t.stage === "Observation") {
        badge = "READER";
      } else if (rawAction.includes("vòng tự sửa sai") || rawAction.includes("bù khuyết") || rawAction.includes("Critic") || t.stage === "Reflection") {
        badge = "INNER CRITIC";
      } else if (rawAction.includes("Đối soát") || rawAction.includes("Adversarial") || rawAction.includes("NLI")) {
        badge = "CROSS-NLI";
      } else if (rawAction.includes("Ký duyệt") || rawAction.includes("báo cáo") || t.stage === "Decision") {
        badge = "WRITER";
      } else if (t.agent) {
        badge = formatAgentBadge(t.agent);
      }

      let durationStr = t.duration || "0.1s";
      if (!t.duration && t.timestamp && idx > 0 && traces[idx - 1].timestamp) {
        const diff = Math.max(0.1, t.timestamp - traces[idx - 1].timestamp);
        durationStr = `${diff.toFixed(1)}s`;
      }

      html += `
        <div class="thinking-node completed">
          <div class="node-rail">
            <span class="node-status-icon completed" title="Hoàn tất">
              <svg class="node-check" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#18181b" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                <polyline points="20 6 9 17 4 12"></polyline>
              </svg>
            </span>
          </div>
          <div class="node-content">
            <span class="node-badge">${escapeHtml(badge)}</span>
            <span class="node-text">${escapeHtml(action)}</span>
          </div>
          <div class="node-time">${durationStr}</div>
        </div>
      `;
    });

    // 2. If the run is STILL PROCESSING, append the NEXT CURRENTLY RUNNING agent!
    if (!runIsDone) {
      const lastTrace = traces.length > 0 ? traces[traces.length - 1] : null;
      const nextActive = getNextActiveAgent(lastTrace);

      if (nextActive) {
        const stepStart = messageCard._currentStepStartTime || baseStart;
        const activeElapsed = Math.max(0.1, (now - stepStart) / 1000).toFixed(1);

        html += `
          <div class="thinking-node active">
            <div class="node-rail">
              <span class="node-status-icon active" title="Đang thực thi">
                <svg class="node-spinner" width="13" height="13" viewBox="0 0 24 24" fill="none">
                  <circle cx="12" cy="12" r="9" stroke="#e4e4e7" stroke-width="2.5"></circle>
                  <path d="M12 3a9 9 0 0 1 9 9" stroke="#18181b" stroke-width="2.5" stroke-linecap="round"></path>
                </svg>
              </span>
            </div>
            <div class="node-content">
              <span class="node-badge">${escapeHtml(nextActive.badge)}</span>
              <span class="node-text">${escapeHtml(nextActive.text)}</span>
            </div>
            <div class="node-time">${activeElapsed}s</div>
          </div>
        `;

        const taskText = messageCard.querySelector(".live-task-text");
        if (taskText) {
          taskText.textContent = nextActive.text;
        }
      }
    }

    traceBox.innerHTML = html;
  }

  function stopAllThinkingSpinners() {
    document.querySelectorAll(".thinking-node.active").forEach(node => {
      node.remove();
    });
    document.querySelectorAll(".thinking-accordion").forEach(acc => {
      const sparkle = acc.querySelector(".thinking-sparkle");
      if (sparkle) {
        sparkle.classList.add("completed");
        const svg = sparkle.querySelector("svg");
        if (svg) svg.style.animation = "none";
      }
      const dots = acc.querySelector(".thinking-dots-anim");
      if (dots) {
        dots.style.display = "none";
      }
      const shimmer = acc.querySelector(".thinking-shimmer");
      if (shimmer) {
        shimmer.classList.remove("thinking-shimmer");
        shimmer.classList.add("thinking-label-completed");
      }
    });
  }

  function updateAgentSkeletonError(messageCard, errorMsg, isCancelled = false) {
    if (!messageCard) return;
    const acc = messageCard.querySelector(".thinking-accordion");
    if (acc) {
      acc.classList.remove("open");
      const titleDiv = acc.querySelector(".thinking-title");
      if (titleDiv) {
        const timerEl = acc.querySelector(".live-timer");
        const elapsed = timerEl ? timerEl.textContent : "";
        const label = isCancelled ? "Đã dừng" : "Lỗi thực thi";
        titleDiv.innerHTML = `
          <span class="thinking-sparkle ${isCancelled ? 'cancelled' : 'failed'}">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
              <circle cx="12" cy="12" r="10"></circle>
              <line x1="15" y1="9" x2="9" y2="15"></line>
              <line x1="9" y1="9" x2="15" y2="15"></line>
            </svg>
          </span>
          <span class="thinking-label-completed">${label}</span>
          ${elapsed ? `<span class="thinking-timer">${elapsed}</span>` : ""}
          <span class="thinking-task-sep">•</span>
          <span class="thinking-task-text">${escapeHtml(errorMsg)}</span>
        `;
      }
      const activeNode = acc.querySelector(".thinking-node.active");
      if (activeNode) {
        activeNode.remove();
      }
      const dots = acc.querySelector(".thinking-dots-anim");
      if (dots) dots.style.display = "none";
      const sparkle = acc.querySelector(".thinking-sparkle");
      if (sparkle) {
        sparkle.classList.add("completed");
        const svg = sparkle.querySelector("svg");
        if (svg) svg.style.animation = "none";
      }
    }

    const container = messageCard.querySelector(".agent-response-container");
    if (container) {
      let statusBox = container.querySelector(".agent-status-box");
      if (!statusBox) {
        statusBox = document.createElement("div");
        statusBox.className = "agent-status-box agent-output-block";
        statusBox.style.marginTop = "10px";
        container.appendChild(statusBox);
      }
      statusBox.innerHTML = `
        <div class="direct-qa-view" style="padding: 12px 16px; background: ${isCancelled ? '#f8fafc' : '#fef2f2'}; border-left: 3px solid ${isCancelled ? '#94a3b8' : '#ef4444'}; border-radius: 8px;">
          <p class="text-sm ${isCancelled ? 'text-neutral-500' : 'text-red-700'}" style="margin: 0; font-size: 13px; font-weight: 500;">${escapeHtml(errorMsg)}</p>
        </div>
      `;
    }
  }

  // ==================== 5.5 RENDER SCOUT RESULTS (AGENT 0 STANDALONE) ====================
  function renderScoutResults(messageCard, data, query, finalElapsed = null) {
    const container = messageCard.querySelector(".agent-response-container");
    const acc = messageCard.querySelector(".thinking-accordion");
    if (acc) {
      acc.classList.remove("open");
      try { updateThinkingTraces(messageCard, data, null, true, finalElapsed); } catch (e) {}
      const titleDiv = acc.querySelector(".thinking-title");
      if (titleDiv) {
        const papersCount = data.total_discovered || (data.papers && data.papers.length) || 0;
        const timeStr = finalElapsed ? `${finalElapsed}s` : "";
        titleDiv.innerHTML = `
          <span class="thinking-sparkle completed">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
              <polyline points="20 6 9 17 4 12"></polyline>
            </svg>
          </span>
          <span class="thinking-label-completed">Trinh sát hoàn tất</span>
          ${timeStr ? `<span class="thinking-timer">${timeStr}</span>` : ""}
          <span class="thinking-task-sep">•</span>
          <span class="thinking-task-text">${papersCount} tài liệu khoa học được định vị</span>
        `;
      }
    }

    const papers = data.papers || [];

    if (data.decision === "reject" || data.decision === "clarify" || data.decision === "no_relevant_papers" || papers.length === 0) {
      const bannerTitle = data.decision === "clarify" 
        ? "Cần làm rõ chủ đề nghiên cứu" 
        : (data.decision === "reject" ? "Chủ đề nằm ngoài danh mục STEM của ArXiv" : "Không tìm thấy bài báo phù hợp");
      const bannerMsg = data.message || "Hệ thống không tìm thấy tài liệu phù hợp trên ArXiv cho chủ đề này.";
      
      // Agent Autonomy & Provenance Banner
      const loopsNum = state.maxReflectionLoops || 2;
      const autonomyBannerHtml = `
        <div class="agent-autonomy-banner">
          <span class="autonomy-icon">🤖</span>
          <span class="autonomy-text"><b>Hybrid Autonomous Agent</b> • Điều phối Đa Tác tử L4 • ${loopsNum} Vòng Tự Phản Biện • Đối Soát Trích Dẫn 100%</span>
        </div>
      `;

      const card = document.createElement("div");
      card.className = "agent-output-block scout-results-block";
      card.innerHTML = `
        <div class="scout-banner" style="border-left: 4px solid #0f172a;">
          <div class="scout-banner-title">
            <span><b>Agent 0 (Literature Scout):</b> ${escapeHtml(bannerTitle)}</span>
          </div>
          <p class="scout-banner-subtitle" style="margin-top: 8px; color: #334155; line-height: 1.6;">${escapeHtml(bannerMsg)}</p>
          <div style="margin-top: 14px; padding-top: 12px; border-top: 1px dashed #cbd5e1; font-size: 13px; color: #64748b;">
            Gợi ý: Bạn có thể tải trực tiếp tệp PDF vào <b>Kho Tài Liệu</b> bên trái để 5 Agent chuyên sâu phân tích, hoặc thử lại với các từ khóa công nghệ/khoa học kỹ thuật.
          </div>
        </div>
      `;
      container.innerHTML = "";
      container.appendChild(card);
      return;
    }

    let papersHtml = "";

    papers.forEach((p, idx) => {
      const title = p.title || "Tài liệu học thuật";
      const year = p.year || 2024;
      const authors = (p.authors && p.authors.length) ? p.authors.join(", ") : "Nhiều tác giả";
      const arxivId = p.arxiv_id || "";
      const docId = p.doc_id || p.id || "";
      const abstract = (p.abstract || "").trim();
      
      const hasPdf = Boolean(p.has_pdf !== undefined ? p.has_pdf : (p.doc_type === "pdf" || (p.local_pdf_path && p.local_pdf_path.endsWith(".pdf"))));
      const sourceUrl = p.source_url || (arxivId ? `https://arxiv.org/abs/${arxivId}` : "");
      const sourceName = p.source || (arxivId ? "arXiv" : "Tạp chí Học thuật");

      let badgeText = "";
      let actionButtonsHtml = "";

      if (hasPdf) {
        badgeText = arxivId && !arxivId.startsWith("SCHOLAR-") && !arxivId.startsWith("ACAD-")
          ? `arXiv: ${arxivId} • ${year}`
          : `PDF Bản Gốc • ${year}`;

        actionButtonsHtml = `
          <button type="button" class="scout-action-btn ghost view-scout-doc-btn" data-doc-id="${escapeHtml(docId)}" title="Mở bản PDF song song bên cạnh (Chia đôi 2 tab: 1 tab chat, 1 tab bài báo)">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <rect x="3" y="3" width="18" height="18" rx="2" ry="2"/>
              <line x1="14" y1="3" x2="14" y2="21"/>
            </svg>
            <span>Xem PDF Song Song</span>
          </button>
          <button class="scout-action-btn primary deep-dive-btn" data-doc-id="${escapeHtml(docId)}" data-title="${escapeHtml(title)}">
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polygon points="5 3 19 12 5 21 5 3"></polygon></svg>
            <span>Đọc &amp; Phân tích chuyên sâu bài này</span>
          </button>
        `;
      } else {
        badgeText = `Tham Chiếu Gốc • ${escapeHtml(sourceName)} • ${year}`;

        actionButtonsHtml = `
          ${sourceUrl ? `
            <a href="${escapeHtml(sourceUrl)}" target="_blank" rel="noopener noreferrer" class="scout-action-btn ghost scout-ext-link" title="Mở trang bài báo gốc tại ${escapeHtml(sourceName)} (Trang ngoài)">
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/>
                <polyline points="15 3 21 3 21 9"/>
                <line x1="10" y1="14" x2="21" y2="3"/>
              </svg>
              <span>Mở Bài Báo Gốc ↗</span>
            </a>
          ` : ""}
          <button type="button" class="scout-action-btn ghost view-scout-doc-btn" data-doc-id="${escapeHtml(docId)}" title="Xem hồ sơ trích dẫn và tóm tắt bài báo ở tab bên cạnh">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <rect x="3" y="3" width="18" height="18" rx="2" ry="2"/>
              <line x1="14" y1="3" x2="14" y2="21"/>
            </svg>
            <span>Xem Tóm Tắt &amp; Chi Tiết</span>
          </button>
          <button class="scout-action-btn primary deep-dive-btn" data-doc-id="${escapeHtml(docId)}" data-title="${escapeHtml(title)}">
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polygon points="5 3 19 12 5 21 5 3"></polygon></svg>
            <span>Phân tích bài này</span>
          </button>
        `;
      }

      papersHtml += `
        <div class="scout-paper-card" data-doc-id="${escapeHtml(docId)}">
          <div class="scout-card-header">
            <span class="scout-card-badge">${escapeHtml(badgeText)}</span>
            <span class="scout-card-source">${hasPdf ? "Đã tải PDF vào kho" : "Đã lưu tham chiếu"}</span>
          </div>
          <h4 class="scout-card-title">${escapeHtml(title)}</h4>
          <div class="scout-card-authors">Tác giả: ${escapeHtml(authors)}</div>
          <p class="scout-card-abstract">${escapeHtml(abstract.slice(0, 220))}...</p>
          <div class="scout-card-actions">
            ${actionButtonsHtml}
          </div>
        </div>
      `;
    });

    const card = document.createElement("div");
    card.className = "agent-output-block scout-results-block";
    card.innerHTML = `
      <div class="scout-banner">
        <div class="scout-banner-title">
          
          <span><b>Agent 0 (Literature Scout):</b> Đã phát hiện <b>${papers.length}</b> bài báo quốc tế tiêu biểu về <i>"${escapeHtml(query)}"</i></span>
        </div>
        <p class="scout-banner-subtitle">Tất cả các bài báo đã được tự động tải về và đăng ký trong <b>Kho Tài Liệu</b> bên trái. Hãy chọn bài bạn muốn thẩm định chuyên sâu:</p>
      </div>
      <div class="scout-papers-grid">
        ${papersHtml}
      </div>
    `;

    container.innerHTML = "";
    container.appendChild(card);

    const evidence = (data && Array.isArray(data.evidence) ? data.evidence : []) || [];

    // Sync sidecar evidence when clicking on the message card or its citations
    card.addEventListener("click", () => {
      if (evidence && evidence.length) {
        state.currentEvidence = evidence;
        updateSidecarEvidence(evidence);
      }
    });

    // Inline citation badges are delegated centrally on messageFeed to prevent double-firing race conditions.
    if (evidence) {
      state.currentEvidence = evidence;
    }

    // Bind event for view document buttons (open side-by-side in sidecar)
    card.querySelectorAll(".view-scout-doc-btn").forEach(btn => {
      btn.addEventListener("click", async (e) => {
        e.preventDefault();
        e.stopPropagation();
        const docId = btn.dataset.docId;
        if (docId) {
          await viewDocumentInSidecar(docId);
        }
      });
    });

    // Also allow clicking paper title to open side-by-side
    card.querySelectorAll(".scout-card-title").forEach(titleEl => {
      titleEl.style.cursor = "pointer";
      titleEl.title = "Bấm để mở xem bài báo song song bên cạnh chat";
      titleEl.addEventListener("click", async (e) => {
        e.preventDefault();
        e.stopPropagation();
        const cardEl = titleEl.closest(".scout-paper-card");
        const docId = cardEl ? cardEl.dataset.docId : null;
        if (docId) {
          await viewDocumentInSidecar(docId);
        }
      });
    });

    // Bind event for deep dive buttons
    card.querySelectorAll(".deep-dive-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        const docId = btn.dataset.docId;
        const title = btn.dataset.title;
        triggerDeepDiveOnPaper(docId, title);
      });
    });
  }

  async function triggerDeepDiveOnPaper(docId, paperTitle) {
    toggleAutoScout(false);
    selectDocument(docId);
    await submitQuery(`Phân tích chuyên sâu và thẩm định học thuật bài báo: ${paperTitle}`);
  }

  // ==================== 5B. STREAMING PREVIEW (disabled per user preference) ====================
  function updateStreamingPreview(messageCard, _rawText) {
    if (!messageCard) return;
    const existing = messageCard.querySelector(".streaming-answer-preview");
    if (existing) existing.remove();
    return;

    let preview = container.querySelector(".streaming-answer-preview");
    if (!preview) {
      preview = document.createElement("div");
      preview.className = "streaming-answer-preview";
      preview.style.cssText =
        "margin-top: 12px; padding: 12px 14px; border-radius: 10px; " +
        "border: 1px dashed rgba(99, 102, 241, 0.35); background: rgba(99, 102, 241, 0.04); " +
        "font-size: 0.94rem; line-height: 1.6;";
      container.appendChild(preview);
    }

    const text = String(rawText);
    if (preview.dataset.lastLen === String(text.length) && preview.dataset.lastHead === text.slice(0, 64)) {
      return;
    }
    preview.dataset.lastLen = String(text.length);
    preview.dataset.lastHead = text.slice(0, 64);

    if (typeof marked !== "undefined" && typeof marked.parse === "function") {
      let html = marked.parse(text, { gfm: true, breaks: true });
      if (typeof DOMPurify !== "undefined" && typeof DOMPurify.sanitize === "function") {
        html = DOMPurify.sanitize(html, { FORBID_TAGS: ["script", "iframe", "object", "embed"] });
      }
      preview.innerHTML =
        `<div style="font-size:0.78rem;color:#6366f1;font-weight:600;margin-bottom:6px;">Đang tổng hợp câu trả lời...</div>` +
        `<div class="markdown-body">${html}</div>`;
    } else {
      preview.textContent = text;
    }
  }

  // ==================== 6. RENDER FINAL ANSWER ====================
  function renderFinalAnswer(messageCard, data, query, finalElapsed = null) {
    if (!messageCard) return;
    if (state.activeSessionId) {
      invalidateSessionCache(state.activeSessionId);
    }
    const container = messageCard.querySelector(".agent-response-container");
    if (!container) return;

    const existingPreview = container.querySelector(".streaming-answer-preview");
    if (existingPreview) existingPreview.remove();

    try {
      const acc = messageCard.querySelector(".thinking-accordion");
      if (acc) {
        acc.classList.remove("open");
        try { updateThinkingTraces(messageCard, data, null, true, finalElapsed); } catch (e) {}
        const titleDiv = acc.querySelector(".thinking-title");
        if (titleDiv) {
          const traces = (data && data.reasoning_trace) ? data.reasoning_trace : [];
          const serverTotalSec = traces.reduce((sum, t) => {
            const d = Number(t.duration_s ?? t.elapsed_s ?? (t.duration_ms ? t.duration_ms / 1000 : 0));
            return sum + (Number.isFinite(d) && d > 0 ? d : 0);
          }, 0);
          const traceSpanSec = (traces.length >= 2 && Number.isFinite(Number(traces[traces.length - 1].timestamp)) && Number.isFinite(Number(traces[0].timestamp)))
            ? Math.max(0, Number(traces[traces.length - 1].timestamp) - Number(traces[0].timestamp))
            : 0;
          const runTotalSec = Number((data && (data.duration_s ?? data.elapsed_s ?? (data.duration_ms ? data.duration_ms / 1000 : 0))) || 0);
          const bestServerSec = Math.max(serverTotalSec, traceSpanSec, Number.isFinite(runTotalSec) ? runTotalSec : 0);
          const displayElapsed = bestServerSec > 0
            ? Math.max(Number(finalElapsed || 0), bestServerSec).toFixed(1)
            : finalElapsed;
          const timeStr = displayElapsed ? `${displayElapsed}s` : "";
          const runMode = (data && (data.execution_mode || data.mode)) || getCurrentSelectedMode();
          const modeLabel = MODE_LABELS[runMode] || (runMode ? runMode.toUpperCase() : "");
          const modeSuffix = modeLabel ? ` • <strong>${modeLabel}</strong>` : "";
          titleDiv.innerHTML = `
            <span class="thinking-sparkle completed">
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                <polyline points="20 6 9 17 4 12"></polyline>
              </svg>
            </span>
            <span class="thinking-label-completed">Thought for</span>
            ${timeStr ? `<span class="thinking-timer">${timeStr}</span>` : ""}
            ${modeSuffix ? `<span class="thinking-task-sep">•</span><span class="thinking-task-text">${modeSuffix.replace(/^\s*•\s*/, "")}</span>` : ""}
          `;
        }
      }

      const evidence = (data && data.evidence && data.evidence.length ? data.evidence : null) || (data && data.result && data.result.evidence) || (data && data.evidence_spans) || [];
      state.currentEvidence = evidence;
      try { updateSidecarEvidence(evidence); } catch (e) { console.warn("updateSidecarEvidence:", e); }

      const report = (data && (data.report || data.final_report || (data.result && data.result.report))) || "";
      if (report) {
        const reportPane = document.getElementById("sidecarReportPane");
        if (reportPane) {
          try {
            const cleanReportForSidecar = report
              .split("<!-- DUAL_REPORT_SPLIT -->")[0]
              .replace(/^###\s*Câu trả lời Trực tiếp\s*$/gim, "")
              .replace(/^>\s*\*\*Câu trả lời (?:trực tiếp|Trực tiếp):\*\*\s*/gim, "")
              .trim();
            reportPane.innerHTML = `
              <div class="sidecar-report-content report-markdown-view">
                ${renderMarkdown(cleanReportForSidecar, evidence)}
              </div>
            `;
            reportPane.querySelectorAll(".inline-citation-badge").forEach(btn => {
              btn.addEventListener("click", (e) => {
                e.preventDefault();
                e.stopPropagation();
                const evIdx = parseInt(btn.dataset.ev, 10);
                const ev = (!isNaN(evIdx) && evidence && evidence[evIdx]) ? evidence[evIdx] : null;
                const pageNo = (ev && (ev.page || ev.page_no)) || btn.dataset.page || 1;
                const targetDocId = btn.dataset.doc || (ev && (ev.doc_id || ev.document_id)) || state.selectedDocId;
                const quote = (ev && (ev.quote || ev.text)) || btn.title || "";
                const regs = (ev && Array.isArray(ev.regions) && ev.regions.length) ? ev.regions : (ev && Array.isArray(ev.bbox) && ev.bbox.length >= 4 ? [{ page: pageNo, bbox: ev.bbox }] : null);
                jumpToPdfPage(pageNo, targetDocId, quote, regs);
              });
            });
            const respFigures = (data && data.result && Array.isArray(data.result.figures) ? data.result.figures : (data && Array.isArray(data.figures) ? data.figures : []));
            if (respFigures.length > 0) {
              const figGallery = buildFiguresGalleryElement(respFigures);
              if (figGallery) reportPane.appendChild(figGallery);
            }
          } catch (e) { console.warn("sidecarReportPane render:", e); }
        }
      }

      function buildFiguresGalleryElement(figuresList) {
        if (!Array.isArray(figuresList) || figuresList.length === 0) return null;
        const wrap = document.createElement("div");
        wrap.className = "clean-figures-wrap";
        wrap.style.cssText = "display:flex; flex-direction:column; align-items:center; gap:14px; margin:8px 0 16px 0; width:100%;";
        wrap.innerHTML = figuresList.map((f, idx) => {
          const cap = f.caption || f.label || "";
          return `
            <div class="clean-figure-item" data-fidx="${idx}" title="Nhấn để xem trên PDF" style="display:flex; flex-direction:column; align-items:center; width:100%; cursor:pointer;">
              ${(f.image_url || f.url) ? `<img src="${escapeHtml(f.image_url || f.url)}" alt="${escapeHtml(f.label || "Figure")}" loading="lazy" style="max-width:min(100%, 480px); max-height:360px; object-fit:contain; display:block; margin:0 auto; border-radius:6px;" />` : ""}
              ${cap ? `<div style="margin-top:6px; font-style:italic; font-size:13px; color:#52525b; text-align:center; max-width:90%;">${escapeHtml(cap)}</div>` : ""}
            </div>
          `;
        }).join("");
        wrap.querySelectorAll(".clean-figure-item").forEach(itemCard => {
          itemCard.addEventListener("click", () => {
            const fig = figuresList[parseInt(itemCard.dataset.fidx, 10)];
            if (!fig) return;
            const idPageMatch = String(fig.figure_id || fig.image_url || "").match(/-p(\d+)-f\d+/);
            const pNo = parseInt(fig.page || fig.page_no || (idPageMatch ? idPageMatch[1] : 1), 10) || 1;
            const dId = fig.document_id || state.selectedDocId;
            const regs = fig.pdfjs_region
              ? [fig.pdfjs_region]
              : (Array.isArray(fig.bbox) && fig.bbox.length >= 4 ? [{ page: pNo, bbox: fig.bbox }] : null);
            jumpToPdfPage(pNo, dId, fig.caption || fig.label || "", regs);
          });
        });
        return wrap;
      }

      function stripCitationsForCleanView(text) {
        let s = String(text || "");
        s = s
          .replace(/(?:^|\n)\s*---\s*\n+\s*(?:\*\*|#{1,4}\s*)?(?:Nguồn trích dẫn(?:\s*PDF)?|Trích dẫn từ tài liệu nguồn|Danh mục Tài liệu Trích dẫn|Evidence References|References)[\s\S]*$/i, "")
          .replace(/(?:^|\n)\s*(?:\*\*|#{1,4}\s*)?(?:Nguồn trích dẫn(?:\s*PDF)?|Trích dẫn từ tài liệu nguồn|Danh mục Tài liệu Trích dẫn|Evidence References|References)(?:\*\*)?[\s:]*[\s\S]*$/i, "")
          .replace(/(?:^|\n)\s*Trích dẫn\s+\[\d+\][\s\S]*$/i, "")
          .replace(/(?:^|\n)\s*Trích dẫn\s*:[\s\S]*$/i, "")
          .replace(/(?:^|\n)\s*(?:>\s*)?(?:\*\*|#{1,4}\s*)?Hình ảnh trích xuất:(?:\*\*)?[^\n]*\n*/gi, "\n")
          .replace(/,?\s*(?:như|theo)\s+mô tả trong[^.\n]*?\bcủa\s+\[\d+\](?:\s*(?:,|và|hoặc)\s*\[\d+\])*\s*/gi, "")
          .replace(/\s*\b(?:của|tại|trong|xem|theo)\s+\[\d+\](?:\s*(?:,|và|hoặc)\s*\[\d+\])*/gi, "")
          .replace(/\s*\b(?:hoặc|và)\s+\[\d+\](?:\s*(?:,|và|hoặc)\s*\[\d+\])*(?=\s*[.,;:!?]|$)/gi, "")
          .replace(/(?<![=a-zA-Z0-9])\s*\[(?:\d{1,2}(?:\s*,\s*\d{1,2})*)\](?:\s*(?:,|và|hoặc)\s*\[(?:\d{1,2}(?:\s*,\s*\d{1,2})*)\])*/g, "")
          .replace(/\[\s*Nguồn\s*:\s*\]/gi, "")
          .replace(/\(\s*Nguồn\s*:\s*\)/gi, "")
          .replace(/[ \t]{2,}/g, " ")
          .replace(/[ \t]+([.,;:!?])/g, "$1")
          .replace(/,\s*(?:,\s*)+/g, ", ")
          .replace(/[,;:]+\s*\./g, ".")
          .replace(/\b(?:hoặc|và)\s*\./gi, ".")
          .replace(/\n{3,}/g, "\n\n")
          .trim();
        return s;
      }

      // 1. Extract the direct conversational AI answer
      let mainAnswer = "";
      
      const execMatch = report.match(/## 1\.\s*(?:Tóm\s*tắt\s*Tổng\s*quan|Executive\s*Summary)[\s\S]*?\n([\s\S]*?)(?=\n## [2-9]\.|\n# (?:Báo cáo|Sổ cái|Danh mục)|\n<!--|$)/i);
      const directAnsMatch = report.match(/(?:> \*\*Câu trả lời Trực tiếp:\*\*|### Câu trả lời Trực tiếp)[\s\*]*([\s\S]*?)(?=\n---|## 1|$)/i);

      if (execMatch && execMatch[1].trim() && !execMatch[1].includes("Thông tin nghiên cứu học thuật xác thực liên quan đến: tóm tắt.")) {
        mainAnswer = execMatch[1].trim();
      } else if (directAnsMatch && directAnsMatch[1].trim()) {
        mainAnswer = directAnsMatch[1].trim();
      } else if (data && data.answer && data.answer.trim()) {
        mainAnswer = data.answer.trim();
      } else {
        const findingsMatch = report.match(/## 2\.\s*(?:Kết quả Nghiên cứu|Các Luận Điểm)[\s\S]*?\n([\s\S]*?)(?=\n## [3-9]|\n# [A-ZÀ-Ỹ0-9]|\n<!--|$)/i);
        if (findingsMatch && findingsMatch[1].trim()) {
          mainAnswer = findingsMatch[1].trim();
        } else if (report && report.trim()) {
          mainAnswer = report.trim();
        } else {
          const claims = (data && data.verified_claims) || [];
          if (claims.length > 0) {
            mainAnswer = claims.map((c, i) => `${i + 1}. ${c.claim || c.text || c.evidence}`).join("\n\n");
          } else {
            mainAnswer = "Đã thẩm định và hoàn tất quy trình nghiên cứu.";
          }
        }
      }

      // Strip trailing citation/bibliography blocks from mainAnswer so the chat bubble stays clean like ChatGPT
      mainAnswer = (mainAnswer || "")
        .replace(/\n---\s*\n\*\*Nguồn trích dẫn:\*\*[\s\S]*$/i, "")
        .replace(/\n##\s*4\.\s*Danh mục Tài liệu Trích dẫn[\s\S]*$/i, "")
        .replace(/\nTrích dẫn:\s*(?:\[\d+\][\s,]*)+$/i, "")
        .trim();

      // Helper to sanitize document names
      function cleanTitle(str) {
        if (!str) return "Tài liệu";
        return str.replace(/^(?:gemini|doc)_[a-f0-9]+_/i, "")
                  .replace(/^(?:gemini|doc)_/i, "")
                  .replace(/\.(?:pdf|md|txt)$/i, "")
                  .replace(/_/g, " ").trim();
      }

      const runDocId = (data && (data.document_id || data.doc_id)) || state.selectedDocId;
      const docObj = (state.documents && state.documents.find(d => d.id === runDocId)) || (state.documents && state.documents[0]);
      const rawDocName = docObj ? (docObj.name || docObj.title || docObj.id) : "Tài liệu";
      const cleanDoc = cleanTitle(rawDocName);
      const shortDocName = cleanDoc.length > 22 ? cleanDoc.slice(0, 20) + "..." : cleanDoc;

      // Build bottom inline citation list if evidence spans exist (deduplicated by doc + page)
      let citationBadgesHtml = "";
      if (evidence && evidence.length > 0) {
        const seenBadgeKeys = new Set();
        const uniqueBadges = [];
        for (let i = 0; i < evidence.length; i++) {
          const ev = evidence[i];
          const pNum = ev.page || ev.page_no || 1;
          const evDocId = ev.document_id || ev.doc_id;
          const matchedDoc = state.documents && state.documents.find(d => d.id === evDocId);
          const rawEvDocId = (matchedDoc && (matchedDoc.name || matchedDoc.title)) || ev.filename || (evDocId && !/^doc_\d+$/i.test(evDocId) ? evDocId : "") || rawDocName;
          const evDocClean = cleanTitle(rawEvDocId) || shortDocName;
          const badgeLabel = evDocClean.length > 18 ? evDocClean.slice(0, 16) + "..." : evDocClean;
          const targetDocAttr = (matchedDoc && matchedDoc.id) || (evDocId && !/^doc_\d+$/i.test(evDocId) ? evDocId : runDocId) || "";
          const dedupKey = `${targetDocAttr}::${pNum}`;
          if (seenBadgeKeys.has(dedupKey)) continue;
          seenBadgeKeys.add(dedupKey);
          uniqueBadges.push(`<button class="inline-citation-badge" data-ev="${i}" data-page="${pNum}" data-doc="${escapeHtml(targetDocAttr)}" title="${escapeHtml(ev.quote || '')}">${escapeHtml(badgeLabel)} • Trang ${pNum}</button>`);
          if (uniqueBadges.length >= 6) break;
        }
        citationBadgesHtml = uniqueBadges.join(" ");
      }

      // Split dual reports (Academic Report & Audit Ledger)
      let academicReportMd = report;
      let auditLedgerMd = "";
      if (report && report.includes("<!-- DUAL_REPORT_SPLIT -->")) {
        const parts = report.split("<!-- DUAL_REPORT_SPLIT -->");
        academicReportMd = parts[0].trim();
        auditLedgerMd = parts[1].trim();
      } else if (report) {
        const splitIdx = report.search(/\n## 3\.\s*Đánh giá Bình duyệt/i);
        if (splitIdx !== -1) {
          academicReportMd = report.slice(0, splitIdx).trim();
          auditLedgerMd = "# Sổ cái Thẩm định & Đối soát Bằng chứng (Audit & Verification Ledger)\n\n" + report.slice(splitIdx).trim();
        } else {
          academicReportMd = report;
          auditLedgerMd = report;
        }
      }

      // Clean ChatGPT-style answer (no inline [n] pills or citation footer) by default
      const cleanMainAnswer = stripCitationsForCleanView(mainAnswer);
      const chatFigures = (data && data.result && Array.isArray(data.result.figures) ? data.result.figures : (data && Array.isArray(data.figures) ? data.figures : []));

      const card = document.createElement("div");
      card.className = "agent-output-block";
      card.innerHTML = `
        <!-- Chatbot AI Primary Answer -->
        <div class="chatbot-answer-container" style="display:flex; flex-direction:column; width:100%;">
          <div class="chat-figures-slot"></div>
          <div class="chatbot-answer-body" style="font-size:14.5px; line-height:1.7; color:#18181b;">
            ${renderMarkdown(cleanMainAnswer, [])}
          </div>

          <!-- Chatbot Action Toolbar -->
          <div class="chat-action-bar" style="display:flex; justify-content:space-between; align-items:center; margin-top:12px; padding-top:8px; border-top:1px solid #f4f4f5;">
            <div class="chat-action-left" style="display:flex; gap:6px; align-items:center; position:relative;">
              <button class="chat-act-btn" id="likeBtn" title="Hữu ích">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 9V5a3 3 0 0 0-3-3l-4 9v11h11.28a2 2 0 0 0 2-1.7l1.38-9a2 2 0 0 0-2-2.3zM7 22H4a2 2 0 0 1-2-2v-7a2 2 0 0 1 2-2h3"></path></svg>
              </button>
              <button class="chat-act-btn" id="dislikeBtn" title="Chưa chuẩn">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M10 15v4a3 3 0 0 0 3 3l4-9V2H5.72a2 2 0 0 0-2 1.7l-1.38 9a2 2 0 0 0 2 2.3zm7-13h3a2 2 0 0 1 2 2v7a2 2 0 0 1-2 2h-3"></path></svg>
              </button>
              <button class="chat-act-btn" id="reloadBtn" title="Tạo lại câu trả lời">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="23 4 23 10 17 10"></polyline><polyline points="1 20 1 14 7 14"></polyline><path d="M3.51 9a9 9 0 0 1 14.85-3.36L23 10M1 14l4.64 4.36A9 9 0 0 0 20.49 15"></path></svg>
              </button>
              <button class="chat-act-btn" id="copyBtn" title="Sao chép câu trả lời">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path></svg>
              </button>
              <button class="chat-act-btn chat-more-btn" id="moreMenuBtn" title="Thêm tùy chọn (Nguồn trích dẫn, Báo cáo...)">
                <svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor"><circle cx="5" cy="12" r="2"/><circle cx="12" cy="12" r="2"/><circle cx="19" cy="12" r="2"/></svg>
              </button>
              <div class="chat-more-dropdown" id="moreMenuDropdown" style="display:none;">
                ${citationBadgesHtml ? `<button class="chat-more-item" data-action="toggle-sources">Nguồn trích dẫn (${evidence ? evidence.length : 0})</button>` : ""}
                <button class="chat-more-item" data-action="toggle-report">Báo cáo Học thuật &amp; Sổ cái</button>
                <button class="chat-more-item" data-action="export-md">Xuất file Markdown (.md)</button>
                <button class="chat-more-item" data-action="export-pdf">Xuất file PDF (.pdf)</button>
              </div>
            </div>
            <div class="chat-action-right">
              ${citationBadgesHtml ? `<button type="button" class="toggle-cited-view-btn" id="toggleCitedViewBtn" style="font-size:11.5px; font-weight:500; color:#18181b; background:#ffffff; border:1px solid #d4d4d8; padding:4px 10px; border-radius:14px; cursor:pointer; transition:all 0.15s; white-space:nowrap; flex-shrink:0;">Xem câu trả lời cùng nguồn</button>` : ""}
            </div>
          </div>

          ${citationBadgesHtml ? `
          <div class="chatbot-sources-row" id="sourcesRowSection" style="display:none; margin-top:10px;">
            <span class="sources-label" style="font-size:12px; font-weight:600; color:#71717a; margin-right:8px;">Nguồn trích dẫn:</span>
            ${citationBadgesHtml}
          </div>` : ''}

          <!-- Collapsible Dual Academic Report & Audit Ledger (Hidden until clicked from 3-dots menu) -->
          <div class="academic-report-collapsible" id="academicReportSection" style="display:none;">
            <div class="academic-collapse-header">
              <button class="academic-collapse-toggle" id="academicToggleBtn" title="Bấm để mở hoặc đóng báo cáo">
                <svg class="toggle-arrow" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polyline points="9 18 15 12 9 6"></polyline></svg>
                <span class="toggle-main-title">Báo cáo Học thuật &amp; Sổ cái Đối soát</span>
                <span class="toggle-status-badge">100% Verified</span>
              </button>

              <div class="academic-actions-toolbar">
                <span class="evidence-count-badge">${evidence ? evidence.length : 0} trích dẫn</span>
                <button class="academic-action-icon-btn" id="exportMdBtn" title="Xuất file Markdown (.md)">
                  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path><polyline points="14 2 14 8 20 8"></polyline><line x1="16" y1="13" x2="8" y2="13"></line><line x1="16" y1="17" x2="8" y2="17"></line></svg>
                  <span class="action-btn-label">MD</span>
                </button>
                <button class="academic-action-icon-btn" id="exportPdfBtn" title="Xuất file PDF (.pdf)">
                  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M6 9V2h12v7"></path><path d="M6 18H4a2 2 0 0 1-2-2v-5a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2h-2"></path><rect x="6" y="14" width="12" height="8"></rect></svg>
                  <span class="action-btn-label">PDF</span>
                </button>
                <button class="academic-action-icon-btn" id="copyReportBtn" title="Sao chép nội dung">
                  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path></svg>
                </button>
              </div>
            </div>

            <div class="academic-collapse-content" id="academicContent" style="display:none;">
              <!-- Minimalist Segmented Tabs -->
              <div class="report-segmented-control">
                <button class="report-segment-tab active" data-target="paneAcademicReport">Báo cáo Hoàn chỉnh</button>
                <button class="report-segment-tab" data-target="paneAuditLedger">Sổ cái Kiểm chứng</button>
              </div>

              <!-- Tab Pane 1: Full Academic Report -->
              <div class="report-pane-container" id="paneAcademicReport" style="display:block;">
                <div class="academic-content-inner report-markdown-view">
                  ${renderMarkdown(academicReportMd, evidence)}
                </div>
              </div>

              <!-- Tab Pane 2: Audit Ledger -->
              <div class="report-pane-container" id="paneAuditLedger" style="display:none;">
                <div class="academic-content-inner report-markdown-view">
                  ${renderMarkdown(auditLedgerMd, evidence)}
                </div>
              </div>
            </div>
          </div>
        </div>
      `;

      function renderKatexOn(el) {
        if (!el || typeof renderMathInElement !== "function") return;
        try {
          renderMathInElement(el, {
            delimiters: [
              { left: "$$", right: "$$", display: true },
              { left: "$", right: "$", display: false },
              { left: "\\(", right: "\\)", display: false },
              { left: "\\[", right: "\\]", display: true },
            ],
            throwOnError: false,
          });
        } catch (e) {
          console.warn("KaTeX render error:", e);
        }
      }

      // Render extracted figures/diagrams directly inside the chat bubble
      function placeFiguresInline(bodyEl, fallbackSlot, figuresList) {
        if (!Array.isArray(figuresList) || figuresList.length === 0) return;
        const gallery = buildFiguresGalleryElement(figuresList);
        if (!gallery) return;
        if (fallbackSlot) fallbackSlot.innerHTML = "";
        if (!bodyEl) {
          if (fallbackSlot) fallbackSlot.appendChild(gallery);
          return;
        }
        const blocks = Array.from(bodyEl.children).filter(el => !el.classList.contains("clean-figures-wrap"));
        if (blocks.length === 0) {
          if (fallbackSlot) fallbackSlot.appendChild(gallery);
          return;
        }
        // 1. Place right after "Lời giải" heading, or right before "Giai đoạn 1"
        let anchor = null;
        let insertBeforeAnchor = false;
        for (const el of blocks) {
          const txt = (el.textContent || "").trim();
          if (/^(?:lời giải(?:\s*&\s*đáp án)?|đáp án|phương pháp giải)\s*:?$/i.test(txt)) {
            anchor = el;
            insertBeforeAnchor = false;
            break;
          }
          if (/^(?:giai đoạn\s*1|bước\s*1)\b/i.test(txt)) {
            anchor = el;
            insertBeforeAnchor = true;
            break;
          }
        }
        // 2. Otherwise place right after the first block referencing a figure/diagram
        if (!anchor) {
          for (const el of blocks) {
            const txt = (el.textContent || "").trim();
            if (/\b(?:hình\s*\d+|figure\s*\d+|fig\.?\s*\d+|hình vẽ|như hình|sơ đồ|biểu đồ|minh họa)\b/i.test(txt)) {
              anchor = el;
              insertBeforeAnchor = false;
              break;
            }
          }
        }
        // 3. Fallback: after the first paragraph/block (never blindly at the very top)
        if (!anchor) {
          anchor = blocks[0];
          insertBeforeAnchor = false;
        }
        if (insertBeforeAnchor) {
          anchor.parentNode.insertBefore(gallery, anchor);
        } else {
          anchor.parentNode.insertBefore(gallery, anchor.nextSibling);
        }

        // 4. Relocate any trailing "Hình vẽ minh họa / Giải thích hình vẽ" section directly below the figure
        const updatedBlocks = Array.from(bodyEl.children);
        const figHeadingRe = /^(?:hình vẽ minh họa|giải thích hình vẽ|mô tả hình vẽ|chú thích hình vẽ|hình vẽ)\s*:?$/i;
        for (let i = 0; i < updatedBlocks.length; i++) {
          const el = updatedBlocks[i];
          if (el === gallery || el.classList.contains("clean-figures-wrap")) continue;
          const txt = (el.textContent || "").trim();
          if (figHeadingRe.test(txt) || /^(?:hình vẽ minh họa|giải thích hình vẽ|mô tả hình vẽ)\s+(?:sẽ\s+)?(?:bao gồm|như sau|cho thấy)\s*:?/i.test(txt)) {
            const toMove = [el];
            for (let j = i + 1; j < updatedBlocks.length; j++) {
              const nxt = updatedBlocks[j];
              if (nxt === gallery || /^H[1-6]$/.test(nxt.tagName)) break;
              const nTxt = (nxt.textContent || "").trim();
              if (/^(?:kết luận|tóm lại|trích dẫn|giai đoạn\s*\d+|lời giải|đáp án)\b/i.test(nTxt)) break;
              toMove.push(nxt);
              if (nxt.tagName === "UL" || nxt.tagName === "OL" || toMove.length >= 3) break;
            }
            let cursor = gallery;
            for (const node of toMove) {
              if (node !== cursor.nextSibling) {
                gallery.parentNode.insertBefore(node, cursor.nextSibling);
              }
              cursor = node;
            }
            break;
          }
        }
      }

      const chatFiguresSlot = card.querySelector(".chat-figures-slot");
      const answerBodyEl = card.querySelector(".chatbot-answer-body");
      placeFiguresInline(answerBodyEl, chatFiguresSlot, chatFigures);

      // Render LaTeX math with KaTeX if loaded
      renderKatexOn(card);

      // Toggle between clean ChatGPT answer and cited answer with clickable PDF page pills
      const toggleCitedBtn = card.querySelector("#toggleCitedViewBtn");
      let showingCitedView = false;
      if (toggleCitedBtn && answerBodyEl) {
        toggleCitedBtn.addEventListener("click", () => {
          showingCitedView = !showingCitedView;
          answerBodyEl.innerHTML = showingCitedView
            ? renderMarkdown(mainAnswer, evidence)
            : renderMarkdown(cleanMainAnswer, []);
          placeFiguresInline(answerBodyEl, chatFiguresSlot, chatFigures);
          renderKatexOn(answerBodyEl);
          if (sourcesSection) {
            sourcesSection.style.display = (showingCitedView && citationBadgesHtml) ? "block" : "none";
          }
          toggleCitedBtn.textContent = showingCitedView
            ? "Ẩn nguồn trích dẫn"
            : "Xem câu trả lời cùng nguồn";
          toggleCitedBtn.style.background = showingCitedView ? "#18181b" : "#ffffff";
          toggleCitedBtn.style.color = showingCitedView ? "#ffffff" : "#18181b";
          toggleCitedBtn.style.borderColor = showingCitedView ? "#18181b" : "#d4d4d8";
        });
      }

      // Collapsible toggle handler & 3-dots menu handler
      const toggleBtn = card.querySelector("#academicToggleBtn");
      const contentDiv = card.querySelector("#academicContent");
      const arrowSvg = card.querySelector(".toggle-arrow");
      const reportSection = card.querySelector("#academicReportSection");
      const sourcesSection = card.querySelector("#sourcesRowSection");
      const moreBtn = card.querySelector("#moreMenuBtn");
      const moreDropdown = card.querySelector("#moreMenuDropdown");

      if (moreBtn && moreDropdown) {
        moreBtn.addEventListener("click", (e) => {
          e.stopPropagation();
          const isOpen = moreDropdown.style.display !== "none";
          moreDropdown.style.display = isOpen ? "none" : "flex";
        });
        document.addEventListener("click", () => {
          moreDropdown.style.display = "none";
        });
        moreDropdown.querySelectorAll(".chat-more-item").forEach(item => {
          item.addEventListener("click", (e) => {
            e.stopPropagation();
            const act = item.dataset.action;
            moreDropdown.style.display = "none";
            if (act === "toggle-sources" && sourcesSection) {
              const show = sourcesSection.style.display === "none";
              sourcesSection.style.display = show ? "block" : "none";
            } else if (act === "toggle-report" && reportSection) {
              const show = reportSection.style.display === "none";
              reportSection.style.display = show ? "block" : "none";
              if (contentDiv) {
                contentDiv.style.display = show ? "block" : "none";
              }
              if (arrowSvg) {
                arrowSvg.style.transform = show ? "rotate(90deg)" : "rotate(0deg)";
              }
            } else if (act === "export-md") {
              const btn = card.querySelector("#exportMdBtn");
              if (btn) btn.click();
            } else if (act === "export-pdf") {
              const btn = card.querySelector("#exportPdfBtn");
              if (btn) btn.click();
            }
          });
        });
      }

      if (toggleBtn && contentDiv) {
        toggleBtn.addEventListener("click", () => {
          const isOpen = contentDiv.style.display !== "none";
          contentDiv.style.display = isOpen ? "none" : "block";
          if (arrowSvg) {
            arrowSvg.style.transform = isOpen ? "rotate(0deg)" : "rotate(90deg)";
          }
        });
      }

      // Tab switcher handler
      const tabBtns = card.querySelectorAll(".report-segment-tab");
      tabBtns.forEach(tab => {
        tab.addEventListener("click", () => {
          tabBtns.forEach(t => t.classList.remove("active"));
          tab.classList.add("active");
          const targetId = tab.dataset.target;
          const p1 = card.querySelector("#paneAcademicReport");
          const p2 = card.querySelector("#paneAuditLedger");
          if (p1 && p2) {
            p1.style.display = targetId === "paneAcademicReport" ? "block" : "none";
            p2.style.display = targetId === "paneAuditLedger" ? "block" : "none";
          }
        });
      });

      // Export Markdown button
      const exportMdBtn = card.querySelector("#exportMdBtn");
      if (exportMdBtn) {
        exportMdBtn.addEventListener("click", (e) => {
          e.stopPropagation();
          const activeTab = card.querySelector(".report-segment-tab.active");
          const isAudit = activeTab && activeTab.dataset.target === "paneAuditLedger";
          const contentToExport = isAudit ? auditLedgerMd : academicReportMd;
          const fileSuffix = isAudit ? "kiem_chung" : "bao_cao";
          const blob = new Blob([contentToExport || report], { type: "text/markdown;charset=utf-8" });
          const link = document.createElement("a");
          link.href = URL.createObjectURL(blob);
          link.download = `nghien_cuu_${fileSuffix}_${new Date().toISOString().slice(0, 10)}.md`;
          document.body.appendChild(link);
          link.click();
          document.body.removeChild(link);
          URL.revokeObjectURL(link.href);
        });
      }

      // Export PDF button (Print layout)
      const exportPdfBtn = card.querySelector("#exportPdfBtn");
      if (exportPdfBtn) {
        exportPdfBtn.addEventListener("click", (e) => {
          e.stopPropagation();
          const activeTab = card.querySelector(".report-segment-tab.active");
          const isAudit = activeTab && activeTab.dataset.target === "paneAuditLedger";
          const pane = card.querySelector(isAudit ? "#paneAuditLedger" : "#paneAcademicReport");
          const rawHtml = pane ? pane.innerHTML : "";
          const docTitle = isAudit ? "Sổ cái Thẩm định & Đối soát Bằng chứng" : "Báo cáo Nghiên cứu Khoa học";
          const safeTitle = escapeHtml(docTitle);
          const sanitizedHtml = (typeof DOMPurify !== "undefined" && DOMPurify.sanitize)
            ? DOMPurify.sanitize(rawHtml, { FORBID_TAGS: ["script", "iframe", "object", "embed"] })
            : rawHtml.replace(/<script\b[^<]*(?:(?!<\/script>)<[^<]*)*<\/script>/gi, "")
                     .replace(/<iframe\b[^<]*(?:(?!<\/iframe>)<[^<]*)*<\/iframe>/gi, "");

          const printWin = window.open("", "_blank", "width=850,height=900");
          if (printWin) {
            printWin.document.write(`
              <!DOCTYPE html>
              <html>
              <head>
                <meta charset="utf-8">
                <title>${safeTitle}</title>
                <style>
                  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; padding: 40px; color: #18181b; line-height: 1.6; font-size: 11pt; }
                  h1 { font-size: 18pt; border-bottom: 2px solid #e4e4e7; padding-bottom: 8px; margin-bottom: 16px; color: #09090b; }
                  h2 { font-size: 14pt; margin-top: 24px; color: #18181b; border-bottom: 1px solid #f4f4f5; padding-bottom: 4px; }
                  h3 { font-size: 12pt; margin-top: 18px; color: #27272a; }
                  p, li { line-height: 1.6; color: #27272a; }
                  table { width: 100%; border-collapse: collapse; margin: 16px 0; font-size: 10pt; }
                  th, td { border: 1px solid #d4d4d8; padding: 7px 10px; text-align: left; }
                  th { background: #f4f4f5; font-weight: 600; color: #09090b; }
                  tr:nth-child(even) { background: #fafafa; }
                  blockquote { border-left: 3px solid #71717a; margin: 16px 0; padding: 8px 16px; background: #f8fafc; font-style: italic; color: #3f3f46; }
                  code { font-family: ui-monospace, SFMono-Regular, Consolas, monospace; background: #f1f5f9; padding: 2px 4px; font-size: 9.5pt; border-radius: 3px; }
                  @media print { body { padding: 0; } @page { margin: 1.5cm; } }
                </style>
              </head>
              <body>
                ${sanitizedHtml}
                <script>
                  window.onload = function() {
                    setTimeout(() => { window.print(); }, 250);
                  };
                </script>
              </body>
              </html>
            `);
            printWin.document.close();
          }
        });
      }

      // Copy report button
      const copyReportBtn = card.querySelector("#copyReportBtn");
      if (copyReportBtn) {
        copyReportBtn.addEventListener("click", (e) => {
          e.stopPropagation();
          const activeTab = card.querySelector(".report-segment-tab.active");
          const isAudit = activeTab && activeTab.dataset.target === "paneAuditLedger";
          const textToCopy = isAudit ? auditLedgerMd : academicReportMd;
          navigator.clipboard.writeText(textToCopy || report);
          copyReportBtn.classList.add("copied");
          setTimeout(() => copyReportBtn.classList.remove("copied"), 1500);
        });
      }

      // Copy button with feedback
      const copyBtn = card.querySelector("#copyBtn");
      if (copyBtn) {
        copyBtn.addEventListener("click", () => {
          navigator.clipboard.writeText(mainAnswer);
          copyBtn.title = "Đã sao chép";
          copyBtn.style.color = "#09090b";
          setTimeout(() => {
            copyBtn.title = "Sao chép câu trả lời";
            copyBtn.style.color = "";
          }, 1800);
        });
      }

      // State & sidecar evidence update (clicks are delegated globally on messageFeed)
      if (evidence) {
        state.currentEvidence = evidence;
        try { updateSidecarEvidence(evidence); } catch (_) {}
      }

      container.appendChild(card);
      card.scrollIntoView({ behavior: "smooth", block: "nearest" });
    } catch (err) {
      console.error("[ResearchDesk] Critical error in renderFinalAnswer:", err);
      const fallbackCard = document.createElement("div");
      fallbackCard.className = "agent-output-block";
      const fallbackText = (data && (data.final_report || data.report || data.answer)) || "Đã thẩm định và hoàn tất nghiên cứu.";
      fallbackCard.innerHTML = `
        <div class="chatbot-answer-container" style="padding:14px; background:#ffffff; border-radius:8px; line-height:1.6;">
          <div class="chatbot-answer-body">
            ${renderMarkdown(fallbackText, [])}
          </div>
        </div>
      `;
      container.appendChild(fallbackCard);
      fallbackCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }

  // ==================== 7. UPDATE SIDECAR EVIDENCE ====================
  function updateSidecarEvidence(evidence) {
    evidenceCountBadge.textContent = `${evidence.length} trích dẫn`;
    if (!evidence.length) {
      sidecarEvidenceList.innerHTML = `
        <div class="empty-sidecar">
          <p>Không có trích dẫn trực tiếp nào cho câu hỏi này.</p>
        </div>
      `;
      return;
    }

    sidecarEvidenceList.innerHTML = evidence.map((ev, idx) => {
      const pageNum = ev.page || ev.page_no || 1;
      const quoteStr = ev.quote || ev.text || '';
      let matchScore = 100;
      if (typeof ev.score === 'number' && !isNaN(ev.score)) {
        matchScore = Math.max(10, Math.min(100, Math.round(ev.score > 1 ? ev.score : ev.score * 100)));
      } else if (typeof ev.confidence_score === 'number' && !isNaN(ev.confidence_score)) {
        matchScore = Math.max(10, Math.min(100, Math.round(ev.confidence_score > 1 ? ev.confidence_score : ev.confidence_score * 100)));
      }
      return `
        <div class="evidence-card-mono" data-idx="${idx}">
          <div class="ev-header">
            <span class="ev-badge-mono">${matchScore}% Khớp</span>
            <span class="ev-page">Trang ${pageNum}</span>
          </div>
          <div class="ev-quote">“${escapeHtml(quoteStr)}”</div>
        </div>
      `;
    }).join("");

    sidecarEvidenceList.querySelectorAll(".evidence-card-mono").forEach(card => {
      card.addEventListener("click", () => {
        const idx = card.dataset.idx;
        const ev = evidence[idx];
        const pageNum = ev ? (ev.page || ev.page_no || 1) : 1;
        const docId = ev ? (ev.doc_id || ev.document_id || state.selectedDocId) : state.selectedDocId;
        const quote = ev ? (ev.quote || ev.text || "") : "";
        const regs = (ev && Array.isArray(ev.regions) && ev.regions.length) ? ev.regions : (ev && Array.isArray(ev.bbox) && ev.bbox.length >= 4 ? [{ page: pageNum, bbox: ev.bbox }] : null);
        jumpToPdfPage(pageNum, docId, quote, regs);
      });
    });
  }

  function switchSidecarTab(targetTab) {
    document.querySelectorAll(".sidecar-tabs .tab-btn").forEach(t => {
      t.classList.toggle("active", t.dataset.tab === targetTab);
    });
    ["evidenceTab", "pdfViewerTab", "reportViewTab"].forEach(id => {
      const el = document.getElementById(id);
      if (el) {
        const isActive = (id === targetTab);
        el.classList.toggle("active", isActive);
        el.style.display = isActive ? "flex" : "none";
      }
    });
  }

  // ==================== PDF.JS TEXT LAYER & EXACT CITATION HIGHLIGHT OVERLAY ====================
  let currentPdfDoc = null;
  let currentPdfUrl = null;
  let currentPdfPage = 1;
  let currentPdfScale = 1.0;
  let userZoomOverride = false;
  let suppressPdfScrollSyncUntil = 0;
  let currentHighlightPhrase = null;
  let isPdfjsRendering = false;
  let pdfRenderJobCounter = 0;
  let activePdfCanvasTask = null;
  let activePdfLoadingTask = null;
  let activePdfLoadingUrl = null;
  let renderedPdfUrl = null;
  let renderedPdfScale = null;
  let highlightedPdfPage = null;

  const pdfPageSlots = new Map();
  const activePageRenderTasks = new Map();
  let pdfPageObserver = null;
  let pdfScrollListenerBound = false;
  let pdfScrollRafId = null;

  // Client-side LRU cache of parsed PDFDocumentProxy instances
  const pdfDocCache = new Map();
  const pdfPreloadTasks = new Map();
  const PDF_DOC_CACHE_MAX = 8;

  function cancelAllPdfPageRenders() {
    if (pdfPageObserver) {
      try { pdfPageObserver.disconnect(); } catch (_) {}
      pdfPageObserver = null;
    }
    if (activePdfCanvasTask && typeof activePdfCanvasTask.cancel === "function") {
      try { activePdfCanvasTask.cancel(); } catch (_) {}
      activePdfCanvasTask = null;
    }
    for (const task of activePageRenderTasks.values()) {
      if (task && typeof task.cancel === "function") {
        try { task.cancel(); } catch (_) {}
      }
    }
    activePageRenderTasks.clear();
  }

  function cachePdfDocument(docFileUrl, pdfDoc) {
    if (!docFileUrl || !pdfDoc) return;
    if (pdfDocCache.has(docFileUrl)) pdfDocCache.delete(docFileUrl);
    pdfDocCache.set(docFileUrl, pdfDoc);
    while (pdfDocCache.size > PDF_DOC_CACHE_MAX) {
      let evicted = false;
      for (const [key, docObj] of pdfDocCache.entries()) {
        if (key !== currentPdfUrl && key !== docFileUrl) {
          pdfDocCache.delete(key);
          try { if (docObj && typeof docObj.destroy === "function") docObj.destroy(); } catch (_) {}
          evicted = true;
          break;
        }
      }
      if (!evicted) break;
    }
  }

  function preloadPdfDocument(docFileUrl) {
    if (!docFileUrl || typeof window.pdfjsLib === "undefined") return;
    if (pdfDocCache.has(docFileUrl) || pdfPreloadTasks.has(docFileUrl) || activePdfLoadingUrl === docFileUrl) return;
    try {
      window.pdfjsLib.GlobalWorkerOptions.workerSrc = "assets/vendor/pdf.worker.min.js";
      const task = window.pdfjsLib.getDocument(docFileUrl);
      pdfPreloadTasks.set(docFileUrl, task);
      task.promise.then((doc) => {
        pdfPreloadTasks.delete(docFileUrl);
        cachePdfDocument(docFileUrl, doc);
      }).catch(() => {
        pdfPreloadTasks.delete(docFileUrl);
      });
    } catch (_) {}
  }

  async function getOrLoadPdfDocument(docFileUrl) {
    if (pdfDocCache.has(docFileUrl)) {
      const cached = pdfDocCache.get(docFileUrl);
      pdfDocCache.delete(docFileUrl);
      pdfDocCache.set(docFileUrl, cached);
      return cached;
    }
    if (pdfPreloadTasks.has(docFileUrl)) {
      const existingPreload = pdfPreloadTasks.get(docFileUrl);
      const loadedDoc = await existingPreload.promise;
      pdfPreloadTasks.delete(docFileUrl);
      cachePdfDocument(docFileUrl, loadedDoc);
      return loadedDoc;
    }
    if (activePdfLoadingTask && activePdfLoadingUrl !== docFileUrl) {
      try { if (typeof activePdfLoadingTask.destroy === "function") activePdfLoadingTask.destroy(); } catch (_) {}
      activePdfLoadingTask = null;
      activePdfLoadingUrl = null;
    }
    const loadingTask = window.pdfjsLib.getDocument(docFileUrl);
    activePdfLoadingTask = loadingTask;
    activePdfLoadingUrl = docFileUrl;
    try {
      const loadedDoc = await loadingTask.promise;
      cachePdfDocument(docFileUrl, loadedDoc);
      return loadedDoc;
    } finally {
      if (activePdfLoadingTask === loadingTask) {
        activePdfLoadingTask = null;
        activePdfLoadingUrl = null;
      }
    }
  }

  function updateVisiblePdfPageIndicator() {
    if (Date.now() < suppressPdfScrollSyncUntil) return;
    if (!currentPdfDoc || pdfPageSlots.size === 0) return;
    const pdfjsContainer = document.getElementById("pdfjsContainer");
    if (!pdfjsContainer || pdfjsContainer.style.display === "none") return;
    const viewMid = pdfjsContainer.scrollTop + pdfjsContainer.clientHeight * 0.35;
    let bestPage = currentPdfPage || 1;
    let bestDist = Infinity;
    for (const [pNo, slot] of pdfPageSlots.entries()) {
      const top = slot.wrapper.offsetTop;
      const bottom = top + slot.wrapper.offsetHeight;
      if (viewMid >= top && viewMid <= bottom) {
        bestPage = pNo;
        break;
      }
      const dist = Math.min(Math.abs(viewMid - top), Math.abs(viewMid - bottom));
      if (dist < bestDist) {
        bestDist = dist;
        bestPage = pNo;
      }
    }
    if (bestPage !== currentPdfPage) {
      currentPdfPage = bestPage;
      const pageInd = document.getElementById("pdfPageIndicator");
      if (pageInd) pageInd.textContent = `Trang ${currentPdfPage} / ${currentPdfDoc.numPages}`;
    }
  }

  function bindPdfContainerScrollTracker() {
    if (pdfScrollListenerBound) return;
    const pdfjsContainer = document.getElementById("pdfjsContainer");
    if (!pdfjsContainer) return;
    pdfScrollListenerBound = true;
    pdfjsContainer.addEventListener("scroll", () => {
      if (pdfScrollRafId !== null) return;
      pdfScrollRafId = requestAnimationFrame(() => {
        pdfScrollRafId = null;
        updateVisiblePdfPageIndicator();
      });
    }, { passive: true });
  }

  function clearActivePdfHighlights() {
    for (const slot of pdfPageSlots.values()) {
      if (slot && slot.wrapper) {
        slot.wrapper.querySelectorAll(".pdf-bbox-highlight").forEach(el => el.remove());
      }
      if (slot && slot.textLayer) {
        slot.textLayer.querySelectorAll(".pdf-highlight-match").forEach(el => el.classList.remove("pdf-highlight-match"));
      }
    }
    highlightedPdfPage = null;
  }

  function applyHighlightsOnSlot(slot, pageNo, highlightText, regions) {
    if (!slot || !slot.wrapper || !slot.textLayer || !slot.viewport) {
      return { firstBoxEl: null, firstMatchedSpan: null };
    }
    slot.wrapper.querySelectorAll(".pdf-bbox-highlight").forEach(el => el.remove());
    slot.textLayer.querySelectorAll(".pdf-highlight-match").forEach(el => el.classList.remove("pdf-highlight-match"));

    if (highlightText) {
      applyBlueHighlightOnTextLayer(slot.textLayer, highlightText);
    }

    let firstBoxEl = null;
    if (Array.isArray(regions) && regions.length > 0) {
      for (const reg of regions) {
        const regPage = parseInt(reg.page || reg.page_no || pageNo, 10);
        if (regPage !== pageNo || !Array.isArray(reg.bbox) || reg.bbox.length < 4) continue;
        const [x0, y0, x1, y1] = reg.bbox.map(Number);
        if ([x0, y0, x1, y1].some(Number.isNaN) || x1 <= x0 || y1 <= y0) continue;
        const box = document.createElement("div");
        box.className = "pdf-bbox-highlight";
        box.style.left = `${x0 * slot.viewport.scale}px`;
        box.style.top = `${y0 * slot.viewport.scale}px`;
        box.style.width = `${(x1 - x0) * slot.viewport.scale}px`;
        box.style.height = `${(y1 - y0) * slot.viewport.scale}px`;
        slot.wrapper.appendChild(box);
        if (!firstBoxEl) firstBoxEl = box;
      }
    }
    const firstMatchedSpan = slot.textLayer.querySelector(".pdf-highlight-match");
    return { firstBoxEl, firstMatchedSpan };
  }

  async function ensurePdfPageRendered(pageNo, expectedJobId) {
    const slot = pdfPageSlots.get(pageNo);
    if (!slot || !currentPdfDoc) return null;
    if (slot.rendered) return slot;
    if (slot.renderPromise) return slot.renderPromise;

    const runRender = async () => {
      try {
        const page = await currentPdfDoc.getPage(pageNo);
        if (expectedJobId !== pdfRenderJobCounter || !pdfPageSlots.has(pageNo)) return null;

        const viewport = page.getViewport({ scale: currentPdfScale });
        const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
        const canvas = slot.canvas;
        const ctx = canvas.getContext("2d");
        canvas.width = Math.floor(viewport.width * dpr);
        canvas.height = Math.floor(viewport.height * dpr);
        canvas.style.width = `${viewport.width}px`;
        canvas.style.height = `${viewport.height}px`;
        if (ctx) {
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        }

        slot.wrapper.style.width = `${viewport.width}px`;
        slot.wrapper.style.height = `${viewport.height}px`;
        slot.wrapper.style.setProperty("--scale-factor", String(viewport.scale));
        slot.textLayer.style.width = `${viewport.width}px`;
        slot.textLayer.style.height = `${viewport.height}px`;
        slot.textLayer.style.setProperty("--scale-factor", String(viewport.scale));

        const renderTask = page.render({ canvasContext: ctx, viewport });
        activePageRenderTasks.set(pageNo, renderTask);
        activePdfCanvasTask = renderTask;
        await renderTask.promise;
        activePageRenderTasks.delete(pageNo);
        if (activePdfCanvasTask === renderTask) activePdfCanvasTask = null;
        if (expectedJobId !== pdfRenderJobCounter) return null;

        const textContent = await page.getTextContent();
        if (expectedJobId !== pdfRenderJobCounter) return null;

        slot.textLayer.innerHTML = "";
        if (window.pdfjsLib.renderTextLayer) {
          await window.pdfjsLib.renderTextLayer({
            textContentSource: textContent,
            container: slot.textLayer,
            viewport: viewport,
            textDivs: [],
          }).promise;
        }
        if (expectedJobId !== pdfRenderJobCounter) return null;

        if (slot.placeholderEl) {
          slot.placeholderEl.style.display = "none";
        }
        slot.viewport = viewport;
        slot.rendered = true;
        return slot;
      } catch (err) {
        if (err && err.name === "RenderingCancelledException") {
          return null;
        }
        console.warn(`Failed to render PDF page ${pageNo}:`, err);
        return null;
      } finally {
        activePageRenderTasks.delete(pageNo);
        slot.renderPromise = null;
      }
    };

    slot.renderPromise = runRender();
    return slot.renderPromise;
  }

  async function buildPdfPagesStack(pdfDoc, docFileUrl, scale, myJobId) {
    const pagesStack = document.getElementById("pdfPagesStack");
    const page1Wrapper = document.getElementById("pdfPageWrapper");
    const page1Canvas = document.getElementById("pdfCanvas");
    const page1Text = document.getElementById("pdfTextLayer");
    const pdfjsContainer = document.getElementById("pdfjsContainer");
    if (!pagesStack || !page1Wrapper || !page1Canvas || !page1Text) return false;

    const firstPage = await pdfDoc.getPage(1);
    if (myJobId !== pdfRenderJobCounter) return false;
    const baseViewport = firstPage.getViewport({ scale });

    cancelAllPdfPageRenders();
    pdfPageSlots.clear();

    Array.from(pagesStack.children).forEach(child => {
      if (child !== page1Wrapper) child.remove();
    });

    const initW = `${baseViewport.width}px`;
    const initH = `${baseViewport.height}px`;
    const scaleStr = String(baseViewport.scale);

    page1Wrapper.className = "pdf-page-wrapper";
    page1Wrapper.dataset.page = "1";
    page1Wrapper.style.width = initW;
    page1Wrapper.style.height = initH;
    page1Wrapper.style.setProperty("--scale-factor", scaleStr);
    page1Wrapper.querySelectorAll(".pdf-bbox-highlight").forEach(el => el.remove());

    const p1Ctx = page1Canvas.getContext("2d");
    if (p1Ctx) p1Ctx.clearRect(0, 0, page1Canvas.width, page1Canvas.height);
    page1Canvas.style.width = initW;
    page1Canvas.style.height = initH;

    page1Text.innerHTML = "";
    page1Text.style.width = initW;
    page1Text.style.height = initH;
    page1Text.style.setProperty("--scale-factor", scaleStr);

    let p1Placeholder = page1Wrapper.querySelector(".pdf-page-placeholder-label");
    if (!p1Placeholder) {
      p1Placeholder = document.createElement("div");
      p1Placeholder.className = "pdf-page-placeholder-label";
      page1Wrapper.appendChild(p1Placeholder);
    }
    p1Placeholder.textContent = "Trang 1";
    p1Placeholder.style.display = "flex";

    pdfPageSlots.set(1, {
      pageNo: 1,
      wrapper: page1Wrapper,
      canvas: page1Canvas,
      textLayer: page1Text,
      placeholderEl: p1Placeholder,
      rendered: false,
      renderPromise: null,
      viewport: null,
    });

    const frag = document.createDocumentFragment();
    for (let p = 2; p <= pdfDoc.numPages; p++) {
      const wrapper = document.createElement("div");
      wrapper.className = "pdf-page-wrapper";
      wrapper.dataset.page = String(p);
      wrapper.style.width = initW;
      wrapper.style.height = initH;
      wrapper.style.setProperty("--scale-factor", scaleStr);

      const canvas = document.createElement("canvas");
      canvas.className = "pdf-page-canvas";
      canvas.style.width = initW;
      canvas.style.height = initH;

      const textLayer = document.createElement("div");
      textLayer.className = "textLayer pdf-text-layer";
      textLayer.style.width = initW;
      textLayer.style.height = initH;
      textLayer.style.setProperty("--scale-factor", scaleStr);

      const placeholderEl = document.createElement("div");
      placeholderEl.className = "pdf-page-placeholder-label";
      placeholderEl.textContent = `Trang ${p}`;

      wrapper.appendChild(canvas);
      wrapper.appendChild(textLayer);
      wrapper.appendChild(placeholderEl);
      frag.appendChild(wrapper);

      pdfPageSlots.set(p, {
        pageNo: p,
        wrapper,
        canvas,
        textLayer,
        placeholderEl,
        rendered: false,
        renderPromise: null,
        viewport: null,
      });
    }
    pagesStack.appendChild(frag);

    renderedPdfUrl = docFileUrl;
    renderedPdfScale = scale;
    bindPdfContainerScrollTracker();

    if (typeof IntersectionObserver !== "undefined" && pdfjsContainer) {
      pdfPageObserver = new IntersectionObserver(
        (entries) => {
          if (myJobId !== pdfRenderJobCounter) return;
          for (const entry of entries) {
            if (!entry.isIntersecting) continue;
            const pNo = parseInt(entry.target.dataset.page || "", 10);
            if (Number.isSafeInteger(pNo) && pNo >= 1) {
              ensurePdfPageRendered(pNo, myJobId);
            }
          }
        },
        { root: pdfjsContainer, rootMargin: "650px 0px", threshold: 0.01 }
      );
      for (const slot of pdfPageSlots.values()) {
        pdfPageObserver.observe(slot.wrapper);
      }
    }
    return true;
  }

  function scrollToPdfPage(pageNo, { smooth = true } = {}) {
    if (!currentPdfDoc) return;
    const targetPage = Math.min(Math.max(1, parseInt(pageNo, 10) || 1), currentPdfDoc.numPages);
    const pdfjsContainer = document.getElementById("pdfjsContainer");
    const slot = pdfPageSlots.get(targetPage);
    if (!pdfjsContainer || !slot) return;

    currentPdfPage = targetPage;
    const pageInd = document.getElementById("pdfPageIndicator");
    if (pageInd) pageInd.textContent = `Trang ${currentPdfPage} / ${currentPdfDoc.numPages}`;

    const targetTop = Math.max(0, slot.wrapper.offsetTop - 12);
    if (smooth && typeof pdfjsContainer.scrollTo === "function") {
      pdfjsContainer.scrollTo({ top: targetTop, behavior: "smooth" });
    } else {
      pdfjsContainer.scrollTop = targetTop;
    }
    ensurePdfPageRendered(targetPage, pdfRenderJobCounter);
    if (targetPage + 1 <= currentPdfDoc.numPages) {
      ensurePdfPageRendered(targetPage + 1, pdfRenderJobCounter);
    }
  }

  function normalizeDocLookupKey(str) {
    if (!str) return "";
    return String(str)
      .replace(/^(?:gemini|doc)_corpus_[a-f0-9]+_/i, "")
      .replace(/^(?:gemini|doc)_[a-f0-9]+_/i, "")
      .replace(/^(?:gemini|doc)_/i, "")
      .replace(/\.(?:pdf|md|txt)$/i, "")
      .replace(/[_\s-]+/g, " ")
      .trim()
      .toLowerCase();
  }

  function resolveTargetDocument(docId) {
    const docs = state.documents || [];
    if (docId) {
      const rawId = String(docId).trim();
      const normKey = normalizeDocLookupKey(rawId);
      // 1. Exact ID or name match
      let found = docs.find(d => d.id === rawId || d.doc_id === rawId || d.name === rawId);
      if (found) return found;
      // 2. Normalized title/filename match
      if (normKey) {
        found = docs.find(d => {
          const dNormId = normalizeDocLookupKey(d.id || "");
          const dNormName = normalizeDocLookupKey(d.name || d.title || "");
          return dNormId === normKey || dNormName === normKey ||
                 (dNormId && (dNormId.includes(normKey) || normKey.includes(dNormId))) ||
                 (dNormName && (dNormName.includes(normKey) || normKey.includes(dNormName)));
        });
        if (found) return found;
      }
    }
    if (state.selectedDocId) {
      const sel = docs.find(d => d.id === state.selectedDocId);
      if (sel) return sel;
    }
    return docs[0] || null;
  }

  let currentHighlightRegions = null;

  async function renderPdfWithHighlight(docFileUrl, pageNo, highlightText = null, regions = null, options = {}) {
    const pdfjsContainer = document.getElementById("pdfjsContainer");
    const pdfjsToolbar = document.getElementById("pdfjsToolbar");
    const pdfWrapper = document.getElementById("pdfFrameWrapper");
    const mdViewer = document.getElementById("docMdViewer");
    const canvas = document.getElementById("pdfCanvas");
    const pageWrapper = document.getElementById("pdfPageWrapper");
    const textLayerDiv = document.getElementById("pdfTextLayer");

    if (typeof window.pdfjsLib === "undefined" || !canvas || !textLayerDiv) {
      console.warn("PDF.js library not ready, falling back to native iframe");
      if (pdfjsContainer) pdfjsContainer.style.display = "none";
      if (pdfjsToolbar) pdfjsToolbar.style.display = "none";
      if (pdfWrapper) pdfWrapper.style.display = "block";
      return false;
    }

    const myJobId = ++pdfRenderJobCounter;
    cancelAllPdfPageRenders();

    try {
      isPdfjsRendering = true;
      window.pdfjsLib.GlobalWorkerOptions.workerSrc = "assets/vendor/pdf.worker.min.js";

      // Immediately hide native iframe & markdown viewer so two viewers never stack
      if (pdfWrapper) {
        pdfWrapper.style.display = "none";
        if (pdfFrame && pdfFrame.src !== "about:blank") {
          pdfFrame.src = "about:blank";
        }
      }
      if (mdViewer) mdViewer.style.display = "none";

      let pdfDocToUse = currentPdfUrl === docFileUrl ? currentPdfDoc : null;
      if (!pdfDocToUse) {
        const pageIndLoading = document.getElementById("pdfPageIndicator");
        if (pageIndLoading) pageIndLoading.textContent = "Đang tải...";
        const pagesStack = document.getElementById("pdfPagesStack");
        if (pagesStack && pageWrapper) {
          Array.from(pagesStack.children).forEach(child => {
            if (child !== pageWrapper) child.remove();
          });
        }
        const initCtx = canvas.getContext("2d");
        if (initCtx) initCtx.clearRect(0, 0, canvas.width, canvas.height);
        textLayerDiv.innerHTML = "";
        currentPdfDoc = null;
        userZoomOverride = false;
        pdfDocToUse = await getOrLoadPdfDocument(docFileUrl);
        if (myJobId !== pdfRenderJobCounter) return true;
        currentPdfUrl = docFileUrl;
        currentPdfDoc = pdfDocToUse;
      }

      // Show PDF.js view before measuring container width for auto-fit
      if (pdfWrapper) pdfWrapper.style.display = "none";
      if (pdfjsContainer) pdfjsContainer.style.display = "block";
      if (pdfjsToolbar) pdfjsToolbar.style.display = "flex";

      if (!userZoomOverride && pdfjsContainer && pdfjsContainer.clientWidth > 0) {
        try {
          const firstPage = await pdfDocToUse.getPage(1);
          if (myJobId !== pdfRenderJobCounter) return true;
          const baseVp = firstPage.getViewport({ scale: 1 });
          const availW = Math.max(240, pdfjsContainer.clientWidth - 28);
          const fitScale = Math.round((availW / baseVp.width) * 100) / 100;
          currentPdfScale = Math.min(1.35, Math.max(0.5, fitScale));
        } catch (_) {}
      }

      const needStackBuild = Boolean(options.forceRebuild)
        || renderedPdfUrl !== docFileUrl
        || renderedPdfScale !== currentPdfScale
        || pdfPageSlots.size !== pdfDocToUse.numPages;

      if (needStackBuild) {
        const built = await buildPdfPagesStack(pdfDocToUse, docFileUrl, currentPdfScale, myJobId);
        if (!built || myJobId !== pdfRenderJobCounter) return true;
      }

      // Show PDF.js view and ensure native iframe stays hidden
      if (pdfWrapper) pdfWrapper.style.display = "none";
      if (pdfjsContainer) pdfjsContainer.style.display = "block";
      if (pdfjsToolbar) pdfjsToolbar.style.display = "flex";

      const targetPage = Math.min(Math.max(1, parseInt(pageNo, 10) || 1), pdfDocToUse.numPages);
      currentPdfPage = targetPage;
      currentHighlightPhrase = highlightText;
      if (regions !== null) currentHighlightRegions = Array.isArray(regions) ? regions : null;

      clearActivePdfHighlights();

      const targetSlot = await ensurePdfPageRendered(targetPage, myJobId);
      if (!targetSlot || myJobId !== pdfRenderJobCounter) return true;

      const { firstBoxEl, firstMatchedSpan } = applyHighlightsOnSlot(
        targetSlot,
        targetPage,
        highlightText,
        currentHighlightRegions
      );
      highlightedPdfPage = targetPage;

      // Update toolbar page & zoom indicator
      const pageInd = document.getElementById("pdfPageIndicator");
      if (pageInd) pageInd.textContent = `Trang ${currentPdfPage} / ${pdfDocToUse.numPages}`;
      const zoomInd = document.getElementById("pdfZoomIndicator");
      if (zoomInd) zoomInd.textContent = `${Math.round(currentPdfScale * 100)}%`;

      // Scroll ONLY #pdfjsContainer to highlight box/span (never shift outer page scroll)
      suppressPdfScrollSyncUntil = Date.now() + 1800;
      const scrollTarget = firstBoxEl || firstMatchedSpan;
      if (scrollTarget) {
        setTimeout(() => {
          if (myJobId !== pdfRenderJobCounter) return;
          try {
            if (pdfjsContainer) {
              const cRect = pdfjsContainer.getBoundingClientRect();
              const tRect = scrollTarget.getBoundingClientRect();
              const rawTop = pdfjsContainer.scrollTop + (tRect.top - cRect.top) - (pdfjsContainer.clientHeight / 2) + (tRect.height / 2);
              const minPageTop = Math.max(0, targetSlot.wrapper.offsetTop);
              pdfjsContainer.scrollTo({ top: Math.max(minPageTop, rawTop), behavior: "auto" });
            } else {
              scrollTarget.scrollIntoView({ behavior: "auto", block: "center", inline: "nearest" });
            }
          } catch (_) {}
        }, 60);
      } else {
        scrollToPdfPage(targetPage, { smooth: false });
      }

      // Pre-render adjacent page for instant scroll
      if (targetPage + 1 <= pdfDocToUse.numPages) {
        ensurePdfPageRendered(targetPage + 1, myJobId);
      }

      isPdfjsRendering = false;
      return true;
    } catch (err) {
      if (err && err.name === "RenderingCancelledException") {
        return true;
      }
      if (myJobId !== pdfRenderJobCounter) {
        return true;
      }
      console.warn("Failed to render page with PDF.js:", err);
      isPdfjsRendering = false;
      if (pdfjsContainer) pdfjsContainer.style.display = "none";
      if (pdfjsToolbar) pdfjsToolbar.style.display = "none";
      if (pdfWrapper) pdfWrapper.style.display = "block";
      return false;
    }
  }

  function applyBlueHighlightOnTextLayer(textLayerDiv, highlightText) {
    if (!highlightText || !textLayerDiv) return;

    let cleanTarget = highlightText.replace(/[\r\n\t]+/g, " ").trim();
    const sentences = cleanTarget.split(/(?<=[.!?])\s+/);
    if (sentences.length > 1 && cleanTarget.length > 160) {
      cleanTarget = sentences.slice(0, 2).join(" ");
    }

    const normFn = typeof removeDiacritics === "function"
      ? (s) => removeDiacritics(s).toLowerCase()
      : (s) => s.toLowerCase();

    const normTarget = normFn(cleanTarget).replace(/\s+/g, " ").trim();
    const stopWords = new Set([
      "cua", "cho", "cac", "khi", "voi", "mot", "nhu", "nay", "nhung", "trong", "duoc",
      "theo", "tren", "duoi", "hoac", "nhieu", "hon", "cung", "can", "the", "and", "for", "with", "that", "this", "from"
    ]);
    const targetTokens = normTarget
      .split(/[^a-z0-9_$-]+/)
      .filter(w => w.length >= 4 && !stopWords.has(w));
    if (!targetTokens.length) return;
    const targetTokenSet = new Set(targetTokens);

    const spans = Array.from(textLayerDiv.querySelectorAll("span"));
    if (!spans.length) return;

    let firstMatchedSpan = null;

    spans.forEach(span => {
      const spanTxt = (span.textContent || "").trim();
      if (!spanTxt || spanTxt.length < 4) return;
      const spanNorm = normFn(spanTxt).replace(/\s+/g, " ").trim();
      if (!spanNorm) return;

      // Exact phrase containment for longer spans
      if (spanNorm.length >= 14 && normTarget.includes(spanNorm)) {
        span.classList.add("pdf-highlight-match");
        if (!firstMatchedSpan) firstMatchedSpan = span;
        return;
      }

      const spanTokens = spanNorm
        .split(/[^a-z0-9_$-]+/)
        .filter(w => w.length >= 4 && !stopWords.has(w));
      if (!spanTokens.length) return;

      const matchedTokens = spanTokens.filter(st => targetTokenSet.has(st));
      const overlapRatio = matchedTokens.length / spanTokens.length;
      if ((matchedTokens.length >= 2 && overlapRatio >= 0.6) || (spanTokens.length === 1 && matchedTokens.length === 1 && spanTokens[0].length >= 6)) {
        span.classList.add("pdf-highlight-match");
        if (!firstMatchedSpan) firstMatchedSpan = span;
      }
    });

    if (firstMatchedSpan) {
      setTimeout(() => {
        firstMatchedSpan.scrollIntoView({ behavior: "smooth", block: "center" });
      }, 90);
    }
  }

  // Bind PDF.js Toolbar Controls
  const prevBtn = document.getElementById("pdfPrevPageBtn");
  if (prevBtn) {
    prevBtn.addEventListener("click", () => {
      if (currentPdfDoc && currentPdfPage > 1) {
        scrollToPdfPage(currentPdfPage - 1, { smooth: true });
      }
    });
  }
  const nextBtn = document.getElementById("pdfNextPageBtn");
  if (nextBtn) {
    nextBtn.addEventListener("click", () => {
      if (currentPdfDoc && currentPdfPage < currentPdfDoc.numPages) {
        scrollToPdfPage(currentPdfPage + 1, { smooth: true });
      }
    });
  }
  const zoomInBtn = document.getElementById("pdfZoomInBtn");
  if (zoomInBtn) {
    zoomInBtn.addEventListener("click", () => {
      if (currentPdfDoc && currentPdfScale < 2.5) {
        userZoomOverride = true;
        currentPdfScale = Math.min(2.5, Math.round((currentPdfScale + 0.2) * 100) / 100);
        const hasActiveHighlight = Boolean(currentHighlightPhrase || (currentHighlightRegions && currentHighlightRegions.length));
        const targetPage = hasActiveHighlight ? (highlightedPdfPage || currentPdfPage) : currentPdfPage;
        renderPdfWithHighlight(currentPdfUrl, targetPage, currentHighlightPhrase, null, { forceRebuild: true });
      }
    });
  }
  const zoomOutBtn = document.getElementById("pdfZoomOutBtn");
  if (zoomOutBtn) {
    zoomOutBtn.addEventListener("click", () => {
      if (currentPdfDoc && currentPdfScale > 0.5) {
        userZoomOverride = true;
        currentPdfScale = Math.max(0.5, Math.round((currentPdfScale - 0.2) * 100) / 100);
        const hasActiveHighlight = Boolean(currentHighlightPhrase || (currentHighlightRegions && currentHighlightRegions.length));
        const targetPage = hasActiveHighlight ? (highlightedPdfPage || currentPdfPage) : currentPdfPage;
        renderPdfWithHighlight(currentPdfUrl, targetPage, currentHighlightPhrase, null, { forceRebuild: true });
      }
    });
  }

  // ==================== JUMP TO EXACT PDF PAGE ====================
  async function jumpToPdfPage(pageNo = 1, docId = null, highlightText = null, regions = null) {
    openSidecar();
    switchSidecarTab("pdfViewerTab");

    const targetDoc = resolveTargetDocument(docId);
    if (!targetDoc) return;

    state.selectedDocId = targetDoc.id;
    const p = Math.max(1, parseInt(pageNo, 10) || 1);

    // Update sidecar title and pop-out URL
    const sidecarDocTitle = document.getElementById("sidecarDocTitle");
    if (sidecarDocTitle) {
      const displayTitle = targetDoc.title || targetDoc.name || "Tài liệu học thuật";
      sidecarDocTitle.textContent = `${displayTitle} • Trang ${p}`;
      sidecarDocTitle.title = `${displayTitle} (Đang xem trang ${p})`;
    }

    const docFileUrl = `/api/documents/${encodeURIComponent(targetDoc.id)}/file`;
    const openExtBtn = document.getElementById("openExternalPdfBtn");
    if (openExtBtn) {
      openExtBtn.href = `${targetDoc.source_url || docFileUrl}#page=${p}`;
      openExtBtn.title = `Mở tài liệu tại Trang ${p} trong tab mới`;
      openExtBtn.style.display = "inline-flex";
    }

    const downloadBtn = document.getElementById("downloadDocBtn");
    if (downloadBtn) {
      downloadBtn.href = docFileUrl;
      downloadBtn.download = targetDoc.name || "academic_paper.pdf";
      downloadBtn.style.display = "inline-flex";
    }

    const mdViewer = document.getElementById("docMdViewer");
    if (mdViewer) mdViewer.style.display = "none";

    // Attempt interactive PDF.js rendering with Blue Highlight & BBox Overlay
    const renderedPdfjs = await renderPdfWithHighlight(docFileUrl, p, highlightText, regions);
    if (renderedPdfjs) {
      const pdfWrapper = document.getElementById("pdfFrameWrapper");
      if (pdfWrapper) pdfWrapper.style.display = "none";
      if (pdfFrame && pdfFrame.src !== "about:blank") pdfFrame.src = "about:blank";
      return;
    }

    // Fallback to Native Chromium iframe ONLY if PDF.js is unavailable
    const pdfjsContainer = document.getElementById("pdfjsContainer");
    const pdfjsToolbar = document.getElementById("pdfjsToolbar");
    if (pdfjsContainer) pdfjsContainer.style.display = "none";
    if (pdfjsToolbar) pdfjsToolbar.style.display = "none";

    const pdfWrapper = document.getElementById("pdfFrameWrapper");
    if (pdfWrapper) pdfWrapper.style.display = "block";
    const targetUrl = `${docFileUrl}#page=${p}&zoom=page-fit`;

    try {
      const currentSrc = pdfFrame.src || "";
      if (currentSrc.includes(`/api/documents/${encodeURIComponent(targetDoc.id)}/file`)) {
        pdfFrame.src = "about:blank";
        setTimeout(() => {
          pdfFrame.src = targetUrl;
        }, 40);
      } else {
        pdfFrame.src = targetUrl;
      }
    } catch (e) {
      pdfFrame.src = targetUrl;
    }
  }

  async function viewDocumentInSidecar(docId, options = {}) {
    const { preserveTab = false, openIfCollapsed = true, pageNo = 1 } = options || {};
    const requestedPage = Math.max(1, parseInt(pageNo, 10) || 1);
    let doc = resolveTargetDocument(docId);
    if (!doc) {
      doc = { id: docId, name: docId };
    }
    state.selectedDocId = doc.id;

    const sidecarDocTitle = document.getElementById("sidecarDocTitle");
    if (sidecarDocTitle) {
      const displayTitle = doc.title || doc.name || "Tài liệu học thuật";
      sidecarDocTitle.textContent = requestedPage > 1 ? `${displayTitle} • Trang ${requestedPage}` : displayTitle;
      sidecarDocTitle.title = requestedPage > 1 ? `${displayTitle} (Đang xem trang ${requestedPage})` : displayTitle;
    }

    const docFileUrl = `/api/documents/${encodeURIComponent(doc.id)}/file`;
    const docNameLow = (doc.name || "").toLowerCase();
    const docPathLow = (doc.path || "").toLowerCase();
    const hasPdf = Boolean(doc.has_pdf || doc.doc_type === "pdf" || docNameLow.endsWith(".pdf") || docPathLow.endsWith(".pdf"));
    const isMdFile = docNameLow.endsWith(".md") || docNameLow.endsWith(".markdown") || docPathLow.endsWith(".md") || docPathLow.endsWith(".markdown");
    const isTextFile = !hasPdf && (isMdFile || docNameLow.endsWith(".txt") || docNameLow.endsWith(".log") || docNameLow.endsWith(".csv") || docNameLow.endsWith(".json") || (doc.doc_type === "text" && !doc.source_url));

    // Download button: show for local PDF and uploaded text/markdown files
    const downloadBtn = document.getElementById("downloadDocBtn");
    if (downloadBtn) {
      if (hasPdf || isTextFile) {
        downloadBtn.href = docFileUrl;
        downloadBtn.download = doc.name || (isMdFile ? "document.md" : "academic_paper.pdf");
        downloadBtn.style.display = "inline-flex";
      } else {
        downloadBtn.style.display = "none";
      }
    }

    // Open in new tab button
    const openExtBtn = document.getElementById("openExternalPdfBtn");
    if (openExtBtn) {
      const extTarget = doc.source_url || docFileUrl;
      openExtBtn.href = extTarget;
      openExtBtn.title = doc.source_url ? "Mở bài báo gốc tại trang xuất bản" : "Mở tệp trong tab mới";
      openExtBtn.style.display = "inline-flex";
    }

    // Update Tab 1 Label
    const tabPdfLabel = document.getElementById("tabPdfLabel");
    if (tabPdfLabel) {
      tabPdfLabel.textContent = hasPdf ? "Bài Báo PDF Gốc" : (isMdFile ? "Tài Liệu Markdown" : (isTextFile ? "Nội Dung Tài Liệu" : "Hồ Sơ & Tham Chiếu Gốc"));
    }

    const pdfWrapper = document.getElementById("pdfFrameWrapper");
    const mdViewer = document.getElementById("docMdViewer");
    const pdfjsContainer = document.getElementById("pdfjsContainer");
    const pdfjsToolbar = document.getElementById("pdfjsToolbar");

    // Increment render job counter to cancel any in-flight PDF.js highlight render
    pdfRenderJobCounter++;
    cancelAllPdfPageRenders();

    if (hasPdf) {
      if (mdViewer) mdViewer.style.display = "none";
      const renderedPdfjs = await renderPdfWithHighlight(docFileUrl, requestedPage, null, []);
      if (renderedPdfjs) {
        if (pdfWrapper) pdfWrapper.style.display = "none";
        if (pdfFrame && pdfFrame.src !== "about:blank") pdfFrame.src = "about:blank";
      } else {
        if (pdfjsContainer) pdfjsContainer.style.display = "none";
        if (pdfjsToolbar) pdfjsToolbar.style.display = "none";
        if (pdfWrapper) pdfWrapper.style.display = "block";
        if (pdfFrame) {
          pdfFrame.src = `${docFileUrl}#page=${requestedPage}`;
        }
      }
    } else {
      if (pdfWrapper) pdfWrapper.style.display = "none";
      if (mdViewer) {
        mdViewer.style.display = "block";
        const titleStr = doc.title || doc.name || "Tài liệu học thuật";
        const authorsStr = (doc.authors && doc.authors.length) ? (Array.isArray(doc.authors) ? doc.authors.join(", ") : doc.authors) : "Nhóm nghiên cứu";
        const sourceStr = doc.source || "Kho Lưu Trữ Học Thuật Quốc Tế";
        const sourceUrl = doc.source_url || "";
        const yearStr = doc.year || 2024;
        const abstractStr = doc.abstract || "";
        const currentRenderJob = pdfRenderJobCounter;

        if (isTextFile) {
          mdViewer.innerHTML = `
            <div style="padding: 24px 28px; max-width: 860px; margin: 0 auto; color: #52525b; font-size: 13.5px;">
              Đang tải nội dung tệp <b>${escapeHtml(doc.name || titleStr)}</b>...
            </div>
          `;
          fetch(docFileUrl)
            .then((res) => {
              if (!res.ok) throw new Error(`HTTP ${res.status}`);
              return res.text();
            })
            .then((rawText) => {
              if (currentRenderJob !== pdfRenderJobCounter) return;
              const bodyHtml = isMdFile
                ? `<div class="markdown-body">${renderMarkdown(rawText, [])}</div>`
                : `<pre style="white-space: pre-wrap; word-break: break-word; font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 13px; line-height: 1.65; color: #18181b; margin: 0;">${escapeHtml(rawText)}</pre>`;
              mdViewer.innerHTML = `
                <div class="doc-text-viewer" style="padding: 24px 28px; max-width: 880px; margin: 0 auto; color: #18181b;">
                  <div style="display: flex; align-items: center; justify-content: space-between; gap: 12px; padding-bottom: 12px; margin-bottom: 18px; border-bottom: 1px solid #e4e4e7;">
                    <span style="display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px; background: #f4f4f5; border: 1px solid #e4e4e7; border-radius: 4px; font-size: 11.5px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; color: #52525b;">
                      ${isMdFile ? "Markdown" : "Văn Bản"} • ${escapeHtml(doc.name || titleStr)}
                    </span>
                    <span style="font-size: 12px; color: #71717a;">
                      ${doc.page_count ? `${doc.page_count} phần` : ""} ${doc.chunk_count ? `• ${doc.chunk_count} đoạn` : ""}
                    </span>
                  </div>
                  ${bodyHtml}
                </div>
              `;
            })
            .catch((err) => {
              if (currentRenderJob !== pdfRenderJobCounter) return;
              mdViewer.innerHTML = `
                <div class="academic-ref-profile" style="padding: 24px 28px; max-width: 800px; margin: 0 auto; color: #18181b;">
                  <h2 style="font-size: 20px; font-weight: 700; margin: 0 0 12px 0;">${escapeHtml(titleStr)}</h2>
                  <p style="color: #b91c1c; font-size: 13px;">Không tải được nội dung tệp gốc (${escapeHtml(err.message)}).</p>
                  <div class="markdown-body">${renderMarkdown(abstractStr || "", [])}</div>
                </div>
              `;
            });
        } else {
          mdViewer.innerHTML = `
            <div class="academic-ref-profile" style="padding: 24px 28px; max-width: 800px; margin: 0 auto; color: #18181b;">
              <div style="display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; background: #f4f4f5; border: 1px solid #e4e4e7; border-radius: 4px; font-size: 11.5px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; color: #52525b; margin-bottom: 14px;">
                <span>Tham chiếu bài báo gốc</span>
                <span>•</span>
                <span>Xuất bản ${escapeHtml(String(yearStr))}</span>
              </div>
              
              <h2 style="font-size: 20px; font-weight: 700; line-height: 1.4; margin: 0 0 12px 0; color: #09090b;">
                ${escapeHtml(titleStr)}
              </h2>
              
              <div style="font-size: 13.5px; color: #52525b; margin-bottom: 8px;">
                <b>Tác giả:</b> ${escapeHtml(authorsStr)}
              </div>
              <div style="font-size: 13.5px; color: #52525b; margin-bottom: 18px;">
                <b>Nguồn xuất bản:</b> ${escapeHtml(sourceStr)}
              </div>

              ${sourceUrl ? `
                <div style="margin: 18px 0 24px 0; padding: 16px; background: #fafafa; border: 1px solid #e4e4e7; border-radius: 8px;">
                  <div style="font-size: 12.5px; color: #71717a; margin-bottom: 10px;">
                    Tài liệu này được công bố chính thức trên trang của nhà xuất bản / cơ sở dữ liệu học thuật. Nhấn nút bên dưới để truy cập trực tiếp bài báo gốc:
                  </div>
                  <a href="${escapeHtml(sourceUrl)}" target="_blank" rel="noopener noreferrer" style="display: inline-flex; align-items: center; gap: 8px; padding: 10px 20px; background: #18181b; color: #ffffff; text-decoration: none; border-radius: 6px; font-size: 13.5px; font-weight: 600; transition: background 0.15s ease;">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                      <path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/>
                      <polyline points="15 3 21 3 21 9"/>
                      <line x1="10" y1="14" x2="21" y2="3"/>
                    </svg>
                    <span>Truy Cập Bài Báo Gốc Tại Nhà Xuất Bản ↗</span>
                  </a>
                </div>
              ` : ""}

              <div style="margin-top: 20px; padding-top: 18px; border-top: 1px solid #e4e4e7;">
                <h3 style="font-size: 14.5px; font-weight: 700; margin: 0 0 10px 0; text-transform: uppercase; letter-spacing: 0.03em; color: #18181b;">
                  Tóm Tắt Nội Dung Nghiên Cứu (Abstract)
                </h3>
                <p style="font-size: 14px; line-height: 1.75; color: #3f3f46; white-space: pre-wrap; margin: 0;">
                  ${escapeHtml(abstractStr || "Đang cập nhật tóm tắt từ hệ thống...")}
                </p>
              </div>
            </div>
          `;
        }
      }
    }

    if (openIfCollapsed) {
      openSidecar();
    }
    if (!preserveTab) {
      switchSidecarTab("pdfViewerTab");
    }
  }

  function openSidecar() {
    if (sidecar) {
      sidecar.classList.remove("collapsed");
      if (toggleSidecarBtn) toggleSidecarBtn.classList.add("active");
    }
  }

  function toggleSidecar() {
    if (!sidecar) return;
    const isNowCollapsed = sidecar.classList.toggle("collapsed");
    if (toggleSidecarBtn) {
      toggleSidecarBtn.classList.toggle("active", !isNowCollapsed);
    }
    if (!isNowCollapsed) {
      if (state.selectedDocId) {
        viewDocumentInSidecar(state.selectedDocId, { preserveTab: true, pageNo: currentPdfPage || 1 });
      } else if (state.documents.length > 0) {
        viewDocumentInSidecar(state.documents[0].id, { preserveTab: true, pageNo: currentPdfPage || 1 });
      }
    } else if (pdfFrame && pdfFrame.src !== "about:blank") {
      pdfFrame.src = "about:blank";
    }
  }

  function toggleSidebar() {
    if (sidebar) {
      const isNowCollapsed = sidebar.classList.toggle("collapsed");
      if (toggleSidebarBtn) {
        toggleSidebarBtn.classList.toggle("active", !isNowCollapsed);
      }
    }
  }

  // Initial sync for panel buttons & auto-collapse sidebar on narrow viewports (<= 1024px)
  function syncResponsiveSidebar() {
    if (sidebar && window.innerWidth <= 1024 && !sidebar.classList.contains("collapsed")) {
      sidebar.classList.add("collapsed");
      if (toggleSidebarBtn) toggleSidebarBtn.classList.remove("active");
    }
  }
  syncResponsiveSidebar();
  let _lastNarrowState = window.innerWidth <= 1024;
  window.addEventListener("resize", () => {
    const isNowNarrow = window.innerWidth <= 1024;
    if (isNowNarrow && !_lastNarrowState) {
      syncResponsiveSidebar();
    }
    _lastNarrowState = isNowNarrow;
  });

  if (sidebar && toggleSidebarBtn) {
    toggleSidebarBtn.classList.toggle("active", !sidebar.classList.contains("collapsed"));
  }
  if (sidecar && toggleSidecarBtn) {
    toggleSidecarBtn.classList.toggle("active", !sidecar.classList.contains("collapsed"));
  }

  if (toggleSidebarBtn) toggleSidebarBtn.addEventListener("click", toggleSidebar);
  if (toggleSidecarBtn) toggleSidecarBtn.addEventListener("click", toggleSidecar);
  if (closeSidecarBtn) {
    closeSidecarBtn.addEventListener("click", () => {
      if (sidecar) sidecar.classList.add("collapsed");
      if (toggleSidecarBtn) toggleSidecarBtn.classList.remove("active");
      if (pdfFrame && pdfFrame.src !== "about:blank") {
        pdfFrame.src = "about:blank";
      }
    });
  }

  // ==================== DRAGGABLE PANEL RESIZERS ====================
  (function initPanelResizers() {
    const rootStyle = document.documentElement.style;
    const sidebarResizer = document.getElementById("sidebarResizer");
    const sidecarResizer = document.getElementById("sidecarResizer");

    const savedSidebarW = parseFloat(localStorage.getItem("researchdesk_sidebar_w") || "");
    if (Number.isFinite(savedSidebarW) && savedSidebarW >= 200 && savedSidebarW <= 480) {
      rootStyle.setProperty("--sidebar-w", `${Math.round(savedSidebarW)}px`);
    }
    const savedSidecarW = parseFloat(localStorage.getItem("researchdesk_sidecar_w") || "");
    if (Number.isFinite(savedSidecarW) && savedSidecarW >= 280 && savedSidecarW <= 1000) {
      rootStyle.setProperty("--sidecar-w", `${Math.round(savedSidecarW)}px`);
    }

    function attachResizer(resizerEl, { computeWidth, cssVar, storageKey }) {
      if (!resizerEl) return;
      resizerEl.addEventListener("mousedown", (e) => {
        if (e.button !== 0) return;
        e.preventDefault();
        resizerEl.classList.add("resizing");
        document.body.classList.add("is-resizing-panels");
        let lastW = null;

        const onMouseMove = (moveEvent) => {
          const w = Math.round(computeWidth(moveEvent));
          lastW = w;
          rootStyle.setProperty(cssVar, `${w}px`);
        };

        const onMouseUp = () => {
          window.removeEventListener("mousemove", onMouseMove);
          window.removeEventListener("mouseup", onMouseUp);
          resizerEl.classList.remove("resizing");
          document.body.classList.remove("is-resizing-panels");
          if (lastW !== null) {
            try { localStorage.setItem(storageKey, String(lastW)); } catch (_) {}
          }
        };

        window.addEventListener("mousemove", onMouseMove);
        window.addEventListener("mouseup", onMouseUp);
      });

      resizerEl.addEventListener("dblclick", () => {
        rootStyle.removeProperty(cssVar);
        try { localStorage.removeItem(storageKey); } catch (_) {}
      });
    }

    attachResizer(sidebarResizer, {
      cssVar: "--sidebar-w",
      storageKey: "researchdesk_sidebar_w",
      computeWidth: (ev) => Math.min(Math.max(200, ev.clientX), Math.min(480, window.innerWidth * 0.42)),
    });

    attachResizer(sidecarResizer, {
      cssVar: "--sidecar-w",
      storageKey: "researchdesk_sidecar_w",
      computeWidth: (ev) => Math.min(Math.max(280, window.innerWidth - ev.clientX), Math.min(980, window.innerWidth * 0.72)),
    });
  })();

  // Click "Mới" Button -> Reset session & clear active run (preserve selected document checkboxes)
  if (newChatBtn) {
    newChatBtn.addEventListener("click", () => {
      state.activeSessionId = null;
      state.activeRunId = null;
      localStorage.removeItem("researchdesk_active_run");
      localStorage.removeItem("researchdesk_active_session");
      renderDocuments();
      resetToWelcomeScreen(true);
    });
  }

  if (sendBtn) {
    let _lastSendTriggerTs = 0;
    const triggerSendAction = (e) => {
      e.preventDefault();
      e.stopPropagation();
      const now = Date.now();
      if (now - _lastSendTriggerTs < 250) return;
      _lastSendTriggerTs = now;
      handleSendBtnClick();
    };
    sendBtn.addEventListener("click", triggerSendAction);
  }

  if (promptInput) {
    promptInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        if (e.isComposing || e.keyCode === 229) return;
        e.preventDefault();
        if (sendBtn && sendBtn.classList.contains("running")) {
          return;
        }
        submitQuery();
      }
    });

    // Dynamic Send Button State
    promptInput.addEventListener("input", () => {
      promptInput.style.height = "48px";
      promptInput.style.height = Math.min(promptInput.scrollHeight, 140) + "px";
      if (!sendBtn.classList.contains("running")) {
        const hasVal = promptInput.value.trim().length > 0;
        setButtonState(hasVal ? "ready" : "idle");
      }
    });
  }

  suggestionCards.forEach(card => {
    card.addEventListener("click", () => {
      submitQuery(card.dataset.query);
    });
  });

  document.querySelectorAll(".sidecar-tabs .tab-btn").forEach(tab => {
    tab.addEventListener("click", () => {
      switchSidecarTab(tab.dataset.tab);
    });
  });

  // ==================== 8. PDF UPLOAD ====================
  if (uploadPdfBtn && pdfFileInput) {
    uploadPdfBtn.addEventListener("click", () => {
      pdfFileInput.click();
    });

    pdfFileInput.addEventListener("change", async () => {
      const file = pdfFileInput.files[0];
      if (!file) return;

      const originalBtnHtml = uploadPdfBtn.innerHTML;
      uploadPdfBtn.innerHTML = `
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" class="animate-spin"><circle cx="12" cy="12" r="10"></circle></svg>
      `;
      uploadPdfBtn.style.opacity = "0.7";

      uploadPdfBtn.disabled = true;

      try {
        const formData = new FormData();
        formData.append("file", file);

        const res = await fetch("/api/documents/upload", {
          method: "POST",
          body: formData,
        });

        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        
        await loadDocuments();
        
        if (data.document && data.document.id) {
          state.selectedDocId = data.document.id;
          activeDocName.textContent = data.document.name;
          renderDocuments();
        }
      } catch (err) {
        console.error("PDF Upload Error:", err);
        alert("Lỗi khi tải tệp lên: " + err.message);
      } finally {
        uploadPdfBtn.innerHTML = originalBtnHtml;
        uploadPdfBtn.style.opacity = "1";
        uploadPdfBtn.disabled = false;
        pdfFileInput.value = "";
      }
    });
  }

  // ==================== 9. MODEL POPOVER ====================
  function positionModelPopover() {
    if (!agentMatrixPopover || !modelDropdownBtn || !agentMatrixPopover.classList.contains("open")) return;
    const popW = Math.min(490, window.innerWidth - 32);
    agentMatrixPopover.style.width = `${popW}px`;
    agentMatrixPopover.style.right = "auto";
    const parentEl = agentMatrixPopover.offsetParent;
    const btnRect = modelDropdownBtn.getBoundingClientRect();
    if (parentEl) {
      const parentRect = parentEl.getBoundingClientRect();
      const desiredLeft = Math.max(16, Math.min(btnRect.left, window.innerWidth - 16 - popW));
      agentMatrixPopover.style.left = `${desiredLeft - parentRect.left}px`;
    } else {
      agentMatrixPopover.style.left = "0px";
    }
  }

  if (modelDropdownBtn && agentMatrixPopover) {
    modelDropdownBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      agentMatrixPopover.classList.toggle("open");
      if (agentMatrixPopover.classList.contains("open")) {
        positionModelPopover();
        updateGeminiUsageBadge();
        checkKaggleStatus();
        checkOllamaStatus();
      }
    });
    window.addEventListener("resize", positionModelPopover);

    if (closePopoverBtn) {
      closePopoverBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        agentMatrixPopover.classList.remove("open");
      });
    }

    document.addEventListener("click", (e) => {
      if (!agentMatrixPopover.contains(e.target) && !modelDropdownBtn.contains(e.target)) {
        agentMatrixPopover.classList.remove("open");
      }
    });
  }

  // ==================== 10. SYSTEM CONFIG & KAGGLE ====================
  function updateModelOptionsAvailability(isKaggleOnline, isGeminiOnline, isOllamaOnline) {
    if (isKaggleOnline !== undefined) state.isKaggleOnline = Boolean(isKaggleOnline);
    if (isGeminiOnline !== undefined) state.isGeminiOnline = Boolean(isGeminiOnline);
    if (isOllamaOnline !== undefined) state.isOllamaOnline = Boolean(isOllamaOnline);

    // 1. Cập nhật các nút Quick Select (Mờ xám nhạt và chặn chọn khi Offline)
    const gpuButtons = document.querySelectorAll('.quick-select-btn[data-mode="gpu_finetune"], .quick-select-btn[data-mode="gpu_max"], .quick-select-btn[data-mode="hybrid"]');
    gpuButtons.forEach(btn => {
      if (!btn.dataset.defaultTitle) {
        btn.dataset.defaultTitle = btn.title || "";
      }
      if (!state.isKaggleOnline) {
        btn.classList.add("mode-offline-dimmed");
        btn.classList.remove("active");
        btn.title = "⚠️ Cụm Kaggle GPU chưa kết nối (Offline). Hãy khởi động Kaggle và nhập URL để kích hoạt.";
      } else {
        btn.classList.remove("mode-offline-dimmed");
        btn.title = btn.dataset.defaultTitle || "Sẵn sàng chạy trên cụm Kaggle Dual T4";
      }
    });

    // Cập nhật trạng thái GPU Max (Khi Online nhưng chưa tiến hành hoán đổi VRAM sang 32B)
    const gpuMaxBtn = document.querySelector('.quick-select-btn[data-mode="gpu_max"]');
    if (gpuMaxBtn) {
      if (state.isKaggleOnline && !isGpuMaxActive) {
        gpuMaxBtn.classList.add("gpu-max-unswapped");
        gpuMaxBtn.title = "⚡ GPU Max (Đại mô hình 32B AWQ - Nhấp để tiến hành hoán đổi VRAM)";
      } else {
        gpuMaxBtn.classList.remove("gpu-max-unswapped");
        if (state.isKaggleOnline && isGpuMaxActive) {
          gpuMaxBtn.title = "GPU Max (Đang hoạt động trên 32GB VRAM)";
        }
      }
    }

    const gpuFinetuneStatusTag = document.getElementById("gpuFinetuneStatusTag");
    if (gpuFinetuneStatusTag) {
      gpuFinetuneStatusTag.textContent = state.isKaggleOnline ? "Online" : "Offline";
    }

    const cpuMaxBtn = document.querySelector('.quick-select-btn[data-mode="cpu_max"]');
    const cpuMaxStatusTag = document.getElementById("cpuMaxStatusTag");
    if (cpuMaxStatusTag) {
      cpuMaxStatusTag.textContent = state.isOllamaOnline ? "Online" : "Offline";
    }
    if (cpuMaxBtn) {
      if (!state.isOllamaOnline) {
        cpuMaxBtn.classList.add("mode-offline-dimmed");
        cpuMaxBtn.classList.remove("active");
        cpuMaxBtn.title = "Nhấn chuột phải để bật CPU Max";
      } else {
        cpuMaxBtn.classList.remove("mode-offline-dimmed");
        cpuMaxBtn.title = "Nhấn chuột phải để tắt CPU Max";
      }
    }

    // 2. Cập nhật thẻ select của từng Agent
    agentModelSelects.forEach(select => {
      const options = select.options;
      for (let i = 0; i < options.length; i++) {
        const opt = options[i];
        if (opt.value.startsWith("kaggle") || opt.value.startsWith("gpu") || opt.value === "hybrid") {
          opt.disabled = !state.isKaggleOnline;
          if (!state.isKaggleOnline) {
            opt.dataset.connected = "false";
            opt.classList.add("model-option-disabled");
            if (!opt.textContent.includes("(Chưa kết nối)")) {
              opt.textContent = opt.textContent.replace(/\s*\(.*?\)/, "") + " (Chưa kết nối)";
            }
          } else {
            opt.dataset.connected = "true";
            opt.classList.remove("model-option-disabled");
            opt.textContent = opt.textContent.replace(/\s*\(.*?\)/, "") + " (Sẵn sàng)";
          }
        } else if (opt.value === "cpu_max") {
          opt.disabled = !state.isOllamaOnline;
          if (!state.isOllamaOnline) {
            opt.classList.add("model-option-disabled");
            if (!opt.textContent.includes("(Đang tắt)")) {
              opt.textContent = opt.textContent.replace(/\s*\(.*?\)/, "") + " (Đang tắt)";
            }
          } else {
            opt.classList.remove("model-option-disabled");
            opt.textContent = opt.textContent.replace(/\s*\(.*?\)/, "") + " (Sẵn sàng)";
          }
        } else if (opt.value === "gemini") {
          opt.disabled = false;
          if (!isGeminiOnline) {
            opt.dataset.connected = "false";
            opt.classList.add("model-option-disabled");
            if (!opt.textContent.includes("(Chưa kết nối)")) {
              opt.textContent = opt.textContent.replace(/\s*\(.*?\)/, "") + " (Chưa kết nối)";
            }
          } else {
            opt.dataset.connected = "true";
            opt.classList.remove("model-option-disabled");
            opt.textContent = opt.textContent.replace(/\s*\(.*?\)/, "") + " (Sẵn sàng)";
          }
        } else if (opt.value === "cpu_min") {
          opt.disabled = false;
          opt.dataset.connected = "true";
          opt.classList.remove("model-option-disabled");
        }
      }

      // Tự động fallback về cpu_min nếu option hiện tại đang bị disabled
      const curOpt = select.options[select.selectedIndex];
      if (curOpt && curOpt.disabled) {
        select.value = "cpu_min";
      }
    });

    syncModelLabelsFromDropdowns();
  }

  // ==================== GEMINI USAGE QUOTA TRACKER ====================
  let lastGeminiBadge = "0 / 1.500";

  function getCurrentSelectedMode() {
    const selects = Array.from(document.querySelectorAll(".agent-model-select"));
    if (selects.length > 0) {
      const firstVal = selects[0].value;
      if (firstVal && selects.every(s => s.value === firstVal)) {
        return firstVal;
      }
    }
    return localStorage.getItem("rag_preferred_mode") || "cpu_min";
  }

  function syncModelLabelsFromDropdowns() {
    const selects = Array.from(document.querySelectorAll(".agent-model-select"));
    if (!selects.length) return;
    const allValues = selects.map(s => s.value);
    const allSame = allValues.every(v => v === allValues[0]);

    if (allSame) {
      const mode = allValues[0];
      const label = MODE_LABELS[mode] || mode;
      quickSelectBtns.forEach(btn => {
        const btnMode = btn.dataset.mode;
        const isOffline = btn.classList.contains("mode-offline-dimmed") || (btn.parentElement && btn.parentElement.classList.contains("mode-offline-dimmed"));
        btn.classList.toggle("active", btnMode === mode && !isOffline);
      });
      if (quickActivePill) quickActivePill.textContent = label;
      if (activeModelLabel) activeModelLabel.textContent = label;
    } else {
      quickSelectBtns.forEach(btn => btn.classList.remove("active"));
      if (quickActivePill) quickActivePill.textContent = "Tùy biến";
      if (activeModelLabel) activeModelLabel.textContent = "Tùy biến";
    }
    updateGeminiPillVisibility();
  }

  function updateGeminiPillVisibility() {
    const geminiPillBadge = document.getElementById("geminiPillBadge");
    if (!geminiPillBadge) return;
    const anyGeminiSelected = Array.from(document.querySelectorAll(".agent-model-select")).some(s => s.value === "gemini");
    geminiPillBadge.style.display = anyGeminiSelected ? "inline-flex" : "none";
    if (lastGeminiBadge) {
      geminiPillBadge.textContent = lastGeminiBadge;
    }
  }

  async function updateGeminiUsageBadge() {
    try {
      const res = await fetch("/api/config/gemini-usage", { cache: "no-store" });
      if (!res.ok) return;
      const data = await res.json();
      const used = Number(data.used) || 0;
      const limit = Number(data.limit) || 1500;
      const remaining = data.remaining !== undefined ? Number(data.remaining) : Math.max(0, limit - used);
      const limitFormatted = limit.toLocaleString("vi-VN");
      lastGeminiBadge = data.badge || `${used} / ${limitFormatted}`;
      const tooltipText = `Hôm nay (${data.date || "Hôm nay"}): Đã dùng ${used} / ${limitFormatted} lượt gọi Gemini API (Còn lại: ${remaining} lượt)`;
      
      const popoverBadge = document.getElementById("geminiPopoverBadge");
      if (popoverBadge) {
        popoverBadge.textContent = lastGeminiBadge;
        popoverBadge.title = tooltipText;
      }
      
      const pillBadge = document.getElementById("geminiPillBadge");
      if (pillBadge) {
        pillBadge.textContent = lastGeminiBadge;
        pillBadge.title = tooltipText;
      }
      updateGeminiPillVisibility();
    } catch (e) {
      console.warn("Failed to update Gemini usage:", e);
    }
  }

  // Periodic poll every 15s to keep quota real-time
  setInterval(updateGeminiUsageBadge, 15000);

  // Variant 4: 2-Tab, Accordion & Right-click CPU Max Toggle
  document.querySelectorAll(".v4-tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".v4-tab-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      const tab = btn.dataset.v4Tab;
      const tabAi = document.getElementById("v4TabAi");
      const tabInfra = document.getElementById("v4TabInfra");
      if (tabAi) tabAi.classList.toggle("v4-hidden", tab !== "ai");
      if (tabInfra) tabInfra.classList.toggle("v4-hidden", tab !== "infra");
    });
  });

  const v4AgentsToggle = document.getElementById("v4AgentsToggle");
  if (v4AgentsToggle) {
    v4AgentsToggle.addEventListener("click", () => {
      const list = document.getElementById("v4AgentList");
      const sign = document.getElementById("v4AgentsSign");
      if (list) {
        const open = list.classList.toggle("open");
        if (sign) sign.textContent = open ? "−" : "+";
      }
    });
  }

  const cpuMaxRowBtn = document.getElementById("cpuMaxRowBtn");
  const cpuMaxContextMenu = document.getElementById("cpuMaxContextMenu");
  const cpuMaxContextToggleBtn = document.getElementById("cpuMaxContextToggleBtn");

  if (cpuMaxRowBtn && cpuMaxContextMenu && cpuMaxContextToggleBtn) {
    cpuMaxRowBtn.addEventListener("contextmenu", (e) => {
      e.preventDefault();
      e.stopPropagation();
      cpuMaxContextToggleBtn.textContent = state.isOllamaOnline ? "Tắt CPU Max" : "Bật CPU Max";
      cpuMaxContextMenu.style.left = `${e.clientX}px`;
      cpuMaxContextMenu.style.top = `${e.clientY}px`;
      cpuMaxContextMenu.classList.add("open");
    });

    document.addEventListener("click", (e) => {
      if (!e.target.closest("#cpuMaxContextMenu")) {
        cpuMaxContextMenu.classList.remove("open");
      }
    });

    cpuMaxContextToggleBtn.addEventListener("click", async () => {
      cpuMaxContextMenu.classList.remove("open");
      if (state.isOllamaOnline) {
        state.isOllamaOnline = false;
        updateModelOptionsAvailability(state.isKaggleOnline, state.isGeminiOnline, false);
        return;
      }
      const tag = document.getElementById("cpuMaxStatusTag");
      if (tag) tag.textContent = "...";
      try {
        const res = await fetch("/api/config/local-cpu/start", { method: "POST" });
        const data = await res.json();
        if (data.is_online) {
          state.isOllamaOnline = true;
          updateModelOptionsAvailability(undefined, undefined, true);
          setAllAgentsMode("cpu_max");
        } else {
          state.isOllamaOnline = false;
          updateModelOptionsAvailability(undefined, undefined, false);
          alert(data.message || "Chưa thể khởi động Ollama tự động. Vui lòng chạy lệnh 'ollama serve' trong terminal.");
        }
      } catch (err) {
        state.isOllamaOnline = false;
        updateModelOptionsAvailability(undefined, undefined, false);
        alert("Lỗi khi yêu cầu bật Ollama: " + err.message);
      }
    });
  }

  async function checkOllamaStatus() {
    try {
      const res = await fetch("/api/config/local-cpu/test");
      const data = await res.json();
      const isOnline = Boolean(data.is_online);
      state.isOllamaOnline = isOnline;
      updateModelOptionsAvailability(state.isKaggleOnline, state.isGeminiOnline, isOnline);
      return isOnline;
    } catch (e) {
      state.isOllamaOnline = false;
      updateModelOptionsAvailability(state.isKaggleOnline, state.isGeminiOnline, false);
      return false;
    }
  }

  async function loadSystemConfig() {
    try {
      const res = await fetch("/api/config");
      const config = await res.json();

      if (config.remote_worker && config.remote_worker !== "Local API") {
        kaggleUrlInput.value = config.remote_worker;
      }
      const kaggleTokenInput = document.getElementById("kaggleTokenInput");
      if (kaggleTokenInput && config.has_admin_token) {
        kaggleTokenInput.placeholder = "SUPERVISOR_ADMIN_TOKEN (đã cấu hình — nhập để đổi)";
      }

      await checkKaggleStatus();
      // Tự động kiểm tra lại khi người dùng quay lại tab trình duyệt
      window.addEventListener("focus", () => {
        checkKaggleStatus();
        checkOllamaStatus();
      });
      // Heartbeat kiểm tra định kỳ mỗi 15 giây
      setInterval(() => {
        checkKaggleStatus();
        checkOllamaStatus();
      }, 15000);
      checkOllamaStatus();

      // Khôi phục mode đã lưu của người dùng (mặc định là hybrid hoặc mode trước đó, không tự động nhảy vào GPU Max nếu chưa hoán đổi)
      let savedMode = localStorage.getItem("rag_preferred_mode") || "hybrid";
      if (savedMode === "gpu_max" && !isGpuMaxActive) {
        savedMode = state.isKaggleOnline ? "gpu_finetune" : "hybrid";
      }
      await setAllAgentsMode(savedMode);
      await updateGeminiUsageBadge();
    } catch (e) {
      console.warn("Failed to load /api/config:", e);
    }
  }

  let kaggleFailCount = 0;
  let _checkingKaggle = false;

  async function checkKaggleStatus() {
    if (_checkingKaggle) return state.isKaggleOnline;
    _checkingKaggle = true;
    try {
      const res = await fetch("/api/config/remote-url/test");
      const data = await res.json();
      const isOnline = Boolean(data.is_online);
      if (isOnline) {
        kaggleFailCount = 0;
        state.isKaggleOnline = true;
        const activeMode = (data.active_mode || (data.raw_health && data.raw_health.active_mode) || "").toLowerCase();
        isGpuMaxActive = Boolean(activeMode === "gpu_max");
        if (kaggleStatusBadge) {
          kaggleStatusBadge.textContent = "Online";
          kaggleStatusBadge.className = "kaggle-status-badge online";
        }
        updateGpuMutualExclusionUI(isGpuMaxActive);
        updateModelOptionsAvailability(true, state.isGeminiOnline, state.isOllamaOnline);
        return true;
      }

      kaggleFailCount += 1;
      if (state.isKaggleOnline && kaggleFailCount < 3) {
        return true;
      }

      state.isKaggleOnline = false;
      isGpuMaxActive = false;
      if (kaggleStatusBadge) {
        kaggleStatusBadge.textContent = "Offline";
        kaggleStatusBadge.className = "kaggle-status-badge";
      }
      updateGpuMutualExclusionUI(false);
      updateModelOptionsAvailability(false, state.isGeminiOnline, state.isOllamaOnline);
      return false;
    } catch (e) {
      kaggleFailCount += 1;
      if (state.isKaggleOnline && kaggleFailCount < 3) {
        return true;
      }
      state.isKaggleOnline = false;
      isGpuMaxActive = false;
      if (kaggleStatusBadge) {
        kaggleStatusBadge.textContent = "Offline";
        kaggleStatusBadge.className = "kaggle-status-badge";
      }
      updateGpuMutualExclusionUI(false);
      updateModelOptionsAvailability(false, state.isGeminiOnline, state.isOllamaOnline);
      return false;
    } finally {
      _checkingKaggle = false;
    }
  }

  if (saveKaggleBtn && kaggleUrlInput) {
    saveKaggleBtn.addEventListener("click", async () => {
      const url = kaggleUrlInput.value.trim();
      const tokenEl = document.getElementById("kaggleTokenInput");
      const token = tokenEl ? tokenEl.value.trim() : "";
      if (!url) {
        alert("Vui lòng nhập đường link Tunnel (ví dụ: https://xxxx.trycloudflare.com)");
        return;
      }

      saveKaggleBtn.textContent = "...";
      saveKaggleBtn.disabled = true;

      try {
        const payload = { remote_url: url };
        if (token) payload.admin_token = token;
        const res = await fetch("/api/config/remote-url", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });

        const data = await res.json();
        const isOnline = Boolean(data.is_online);
        const activeModeFromWorker = (data.raw_health && data.raw_health.active_mode) || "";
        const targetMode = isOnline
          ? ((isGpuMaxActive || activeModeFromWorker === "gpu_max") ? "gpu_max" : "gpu_finetune")
          : "cpu_min";

        await fetch("/api/config/mode", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ mode: targetMode }),
        });

        updateModelOptionsAvailability(isOnline, true);

        if (isOnline) {
          if (kaggleStatusBadge) {
            kaggleStatusBadge.textContent = "Online";
            kaggleStatusBadge.className = "kaggle-status-badge online";
          }
          if (tokenEl && token) {
            tokenEl.value = "";
            tokenEl.placeholder = "SUPERVISOR_ADMIN_TOKEN (đã cấu hình — nhập để đổi)";
          }
          await setAllAgentsMode(targetMode);
          alert("Kết nối thành công!\n\nCụm Kaggle Dual Tesla T4 đã Online.\nChi tiết: " + (data.details || "2x GPU sẵn sàng."));
        } else {
          if (kaggleStatusBadge) {
            kaggleStatusBadge.textContent = "Offline";
            kaggleStatusBadge.className = "kaggle-status-badge";
          }
          syncModelLabelsFromDropdowns();
          alert("Chưa thể kết nối đến Kaggle!\n\nChi tiết: " + (data.details || "Worker chưa phản hồi") + "\n\nNguyên nhân: Kaggle đang tải mô hình (khoảng 1-2 phút lần đầu). Vui lòng đợi một lát rồi bấm Lưu lại.");
        }
        saveKaggleBtn.textContent = "Đã lưu";

        setTimeout(() => {
          saveKaggleBtn.textContent = "Lưu";
          saveKaggleBtn.disabled = false;
        }, 1800);
      } catch (err) {
        console.error("Save Kaggle URL Error:", err);
        alert("Lỗi khi lưu URL: " + err.message);
        saveKaggleBtn.textContent = "Lưu";
        saveKaggleBtn.disabled = false;
      }
    });
  }

  
  // Autonomous Reflection Loops Control
  const loopBtns = document.querySelectorAll(".loop-select-btn");
  const loopsStatusVal = document.getElementById("reflectionLoopsStatus");
  if (loopBtns.length > 0) {
    const curLoops = state.maxReflectionLoops || 2;
    loopBtns.forEach(btn => {
      btn.classList.toggle("active", parseInt(btn.dataset.loops, 10) === curLoops);
      btn.addEventListener("click", () => {
        const loops = parseInt(btn.dataset.loops, 10) || 2;
        state.maxReflectionLoops = loops;
        localStorage.setItem("researchdesk_loops", loops);
        loopBtns.forEach(b => b.classList.toggle("active", b === btn));
        if (loopsStatusVal) {
          const labels = { 1: "1 Vòng (Nhanh)", 2: "2 Vòng (Khuyên dùng)", 3: "3 Vòng (Chuyên sâu)" };
          loopsStatusVal.textContent = labels[loops] || `${loops} Vòng`;
        }
      });
    });
    if (loopsStatusVal) {
      const labels = { 1: "1 Vòng (Nhanh)", 2: "2 Vòng (Khuyên dùng)", 3: "3 Vòng (Chuyên sâu)" };
      loopsStatusVal.textContent = labels[curLoops] || `${curLoops} Vòng`;
    }
  }

  // Tự động phân tích và chọn mô hình tối ưu nhất cho 5 Agent
  if (autoSelectBestBtn) {
    autoSelectBestBtn.addEventListener("click", async () => {
      const origHtml = autoSelectBestBtn.innerHTML;
      autoSelectBestBtn.innerHTML = `
        <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"></polygon></svg>
        <span>Đang phân tích...</span>
      `;
      autoSelectBestBtn.disabled = true;

      try {
        const res = await fetch("/api/config/agents/auto-select", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({}),
        });
        const data = await res.json();

        if (data.status === "success" && data.agent_modes) {
          // Cập nhật lại giá trị trên từng dropdown
          document.querySelectorAll(".agent-model-select").forEach(select => {
            const agentKey = select.dataset.agent;
            let targetMode = data.agent_modes[agentKey];
            if (targetMode === "cpu") targetMode = "cpu_min";
            if (targetMode === "model" || targetMode === "kaggle" || targetMode === "kaggle_max") targetMode = "gpu_max";
            if (targetMode === "kaggle_fn" || targetMode === "fn") targetMode = "gpu_finetune";
            if (targetMode === "api") targetMode = "gemini";
            if (targetMode) {
              const opt = Array.from(select.options).find(o => o.value === targetMode);
              if (opt && !opt.disabled) {
                select.value = targetMode;
              }
            }
          });

          syncModelLabelsFromDropdowns();

          autoSelectBestBtn.innerHTML = `
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polyline points="20 6 9 17 4 12"></polyline></svg>
            <span>Đã tối ưu!</span>
          `;
        }
      } catch (err) {
        console.warn("Auto-select error:", err);
      } finally {
        setTimeout(() => {
          autoSelectBestBtn.innerHTML = origHtml;
          autoSelectBestBtn.disabled = false;
        }, 1600);
      }
    });
  }

  async function setAllAgentsMode(mode) {
    let canonMode = mode;
    if (canonMode === "kaggle_fn" || canonMode === "fn") canonMode = "gpu_finetune";
    try { localStorage.setItem("rag_preferred_mode", canonMode); } catch (_) {}
    const agentModes = {};
    document.querySelectorAll(".agent-model-select").forEach(select => {
      const agentKey = select.dataset.agent;
      select.value = canonMode;
      if (!select.value) {
        const matchingOpt = Array.from(select.options).find(o => o.value === canonMode);
        if (matchingOpt) select.value = matchingOpt.value;
      }
      if (!select.value) {
        select.value = "cpu_min";
      }
      agentModes[agentKey] = select.value;
    });

    syncModelLabelsFromDropdowns();
    updateGeminiUsageBadge();

    try {
      await fetch("/api/config/agents", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ agent_modes: agentModes }),
      });
    } catch (e) {
      console.warn("Failed to persist agent modes:", e);
    }
  }

  // ==================== HOT-SWAP GPU VRAM MUTUAL EXCLUSION ====================
  let isGpuMaxActive = false;

  function updateGpuMutualExclusionUI(is32b) {
    isGpuMaxActive = Boolean(is32b);
    const hotSwapBanner = document.getElementById("hotSwapBanner");
    const gpuFnBtn = document.querySelector('.quick-select-btn[data-mode="gpu_finetune"]');

    if (isGpuMaxActive) {
      if (hotSwapBanner) hotSwapBanner.classList.add("show");
      if (gpuFnBtn) {
        gpuFnBtn.classList.add("vram-locked-dimmed");
        gpuFnBtn.title = "⚠️ Đang khóa: Toàn bộ 32GB VRAM đang được GPU Max 32B độc chiếm.";
      }
      document.querySelectorAll(".agent-model-select").forEach(sel => {
        Array.from(sel.options).forEach(opt => {
          if (opt.value === "gpu_finetune") {
            opt.disabled = true;
          }
        });
      });
    } else {
      if (hotSwapBanner) hotSwapBanner.classList.remove("show");
      if (gpuFnBtn) {
        gpuFnBtn.classList.remove("vram-locked-dimmed");
        gpuFnBtn.title = "Áp dụng GPU Finetune (Cụm 7 Mô Hình SOTA) cho toàn bộ 5 Agent";
      }
      document.querySelectorAll(".agent-model-select").forEach(sel => {
        Array.from(sel.options).forEach(opt => {
          if (opt.value === "gpu_finetune") {
            opt.disabled = false;
          }
        });
      });
    }
  }

  function showHotSwapModalDialog(targetMode) {
    const isTo32B = (targetMode === "gpu_max");
    const targetTitle = isTo32B ? "GPU Max (Đại mô hình Qwen-32B AWQ)" : "Cụm 7 Mô Hình SOTA Finetune";
    const estimatedSeconds = isTo32B ? 85 : 40;

    const existing = document.getElementById("hotSwapModalOverlay");
    if (existing) existing.remove();

    const overlay = document.createElement("div");
    overlay.id = "hotSwapModalOverlay";
    overlay.className = "hot-swap-overlay";
    overlay.innerHTML = `
      <div class="hot-swap-card">
        <div class="hot-swap-header">
          <div class="hot-swap-icon-badge">⚡</div>
          <div class="hot-swap-title">Tiến hành Hoán đổi VRAM</div>
        </div>
        <div class="hot-swap-desc" id="hotSwapDescText">
          Để kích hoạt <strong>${targetTitle}</strong>, hệ thống cần tiến hành hoán đổi VRAM trên cụm Dual Tesla T4 (khoảng ${estimatedSeconds}s).
          <br><br>
          Bạn có muốn tiến hành hoán đổi VRAM ngay bây giờ không?
        </div>
        
        <div class="hot-swap-actions" id="hotSwapActionBtns">
          <button class="hot-swap-btn btn-cancel" id="hotSwapCancelBtn">Huỷ</button>
          <button class="hot-swap-btn btn-ok" id="hotSwapConfirmBtn">OK</button>
        </div>

        <div class="hot-swap-progress-section" id="hotSwapProgressSection" style="display: none;">
          <div class="hot-swap-progress-bar-bg">
            <div class="hot-swap-progress-bar-fill" id="hotSwapProgressBar"></div>
          </div>
          <div class="hot-swap-status-text">
            <span class="hot-swap-pulse-dot" id="hotSwapPulseDot"></span>
            <span id="hotSwapStatusLabel">Đang tải tài nguyên...</span>
            <span class="hot-swap-countdown-badge" id="hotSwapCountdown">${estimatedSeconds}s</span>
          </div>
          <div style="margin-top: 6px; display: flex; justify-content: center;">
            <button class="hot-swap-btn btn-cancel" id="hotSwapAbortBtn" style="font-size: 12px; padding: 4px 14px;">Đóng</button>
          </div>
        </div>
      </div>
    `;
    document.body.appendChild(overlay);

    const cancelBtn = document.getElementById("hotSwapCancelBtn");
    const confirmBtn = document.getElementById("hotSwapConfirmBtn");
    const abortBtn = document.getElementById("hotSwapAbortBtn");
    const descText = document.getElementById("hotSwapDescText");
    const actionsGroup = document.getElementById("hotSwapActionBtns");
    const progressSection = document.getElementById("hotSwapProgressSection");
    const progressBar = document.getElementById("hotSwapProgressBar");
    const statusLabel = document.getElementById("hotSwapStatusLabel");
    const countdownBadge = document.getElementById("hotSwapCountdown");

    let isClosed = false;
    let pollTimer = null;
    let progressTimer = null;

    function cleanup() {
      isClosed = true;
      if (progressTimer) clearInterval(progressTimer);
      if (pollTimer) clearInterval(pollTimer);
      overlay.remove();
    }

    cancelBtn.addEventListener("click", cleanup);
    if (abortBtn) abortBtn.addEventListener("click", cleanup);

    confirmBtn.addEventListener("click", async () => {
      // 1. Chuyển đổi giao diện sang thanh tiến trình trắng đen
      actionsGroup.style.display = "none";
      progressSection.style.display = "flex";
      descText.innerHTML = `Hệ thống đang điều phối hoán đổi VRAM trên cụm Dual Tesla T4 để kích hoạt <strong>${targetTitle}</strong>. Quá trình nạp trọng số diễn ra tự động...`;

      let progress = 0;
      let remaining = estimatedSeconds;
      progressTimer = setInterval(() => {
        progress += (100 / (estimatedSeconds * 10));
        if (progress > 94) progress = 94;
        if (progressBar) progressBar.style.width = progress + "%";
        remaining -= 0.1;
        if (countdownBadge) {
          if (remaining > 0) {
            countdownBadge.textContent = Math.ceil(remaining) + "s";
          } else {
            countdownBadge.textContent = Math.abs(Math.floor(remaining)) + "s+";
            if (statusLabel && (statusLabel.textContent === "Đang tải tài nguyên..." || statusLabel.textContent.includes("tải"))) {
              statusLabel.textContent = "Đang khởi tạo engine inference...";
            }
          }
        }
      }, 100);

      // 2. Thăm dò real-time trạng thái supervisor
      pollTimer = setInterval(async () => {
        if (isClosed) return;
        try {
          const res = await fetch("/api/remote/gpu-status");
          if (!res.ok) return;
          const statusData = await res.json();
          if (statusData.switch_message) {
            statusLabel.textContent = statusData.switch_message;
          }
          const isTargetActive = (statusData.active_mode === targetMode);
          const isNotSwitching = !statusData.is_switching;
          const isWorkerHealthy = statusData.worker_health && (statusData.worker_health.worker_status === "online" || !statusData.worker_health.error);
          if (isTargetActive && (isNotSwitching || isWorkerHealthy)) {
            completeSuccess();
          }
        } catch (_) {}
      }, 2000);

      async function completeSuccess() {
        if (isClosed) return;
        clearInterval(progressTimer);
        clearInterval(pollTimer);
        if (progressBar) progressBar.style.width = "100%";
        if (statusLabel) statusLabel.textContent = "Hoàn tất nạp mô hình!";
        if (countdownBadge) countdownBadge.textContent = "Xong";

        setTimeout(async () => {
          cleanup();
          isGpuMaxActive = isTo32B;
          await setAllAgentsMode(targetMode);
          updateGpuMutualExclusionUI(isTo32B);
        }, 400);
      }

      // 3. Gửi lệnh hoán đổi
      try {
        const res = await fetch("/api/remote/switch-mode", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ target_mode: targetMode })
        });
        const data = await res.json();

        if (isClosed) return;

        if (!res.ok) {
          clearInterval(progressTimer);
          clearInterval(pollTimer);
          if (progressBar) progressBar.style.backgroundColor = "#ef4444";
          if (statusLabel) statusLabel.textContent = "Lỗi: " + (data.detail || res.statusText);
          if (countdownBadge) countdownBadge.style.display = "none";
          descText.innerHTML = `<span style="color:#b91c1c; font-weight:500;">Không thể hoàn tất hoán đổi VRAM: ${data.detail || "Worker gặp lỗi trên Kaggle."}</span>`;
          return;
        }

        completeSuccess();
      } catch (err) {
        if (isClosed) return;
        clearInterval(progressTimer);
        clearInterval(pollTimer);
        if (progressBar) progressBar.style.backgroundColor = "#ef4444";
        if (statusLabel) statusLabel.textContent = "Không thể kết nối đến Kaggle: " + err.message;
        descText.innerHTML = `<span style="color:#b91c1c; font-weight:500;">Mất kết nối tới máy chủ Kaggle: ${err.message}.</span>`;
      }
    });
  }

  // Hook revert button
  const revertTo7ModelsBtn = document.getElementById("revertTo7ModelsBtn");
  if (revertTo7ModelsBtn) {
    revertTo7ModelsBtn.addEventListener("click", () => {
      showHotSwapModalDialog("gpu_finetune");
    });
  }

  quickSelectBtns.forEach(btn => {
    btn.addEventListener("click", async () => {
      const mode = btn.dataset.mode;
      if (btn.classList.contains("mode-offline-dimmed") || (btn.parentElement && btn.parentElement.classList.contains("mode-offline-dimmed"))) {
        if (mode === "cpu_max") {
          alert("⚠️ Máy chủ CPU Max (Ollama) đang TẮT [OFF]!\n\nVui lòng nhấn nút [OFF] màu đỏ bên cạnh để khởi động máy chủ Ollama trên localhost:11434 trước khi chọn.");
        } else if (mode.startsWith("gpu") || mode === "hybrid") {
          alert("⚠️ Cụm Kaggle GPU chưa được kết nối [Offline]!\n\nVui lòng khởi chạy notebook trên Kaggle và nhập đường dẫn REMOTE_INFERENCE_URL vào ô cấu hình để kích hoạt các chế độ GPU.");
        }
        return;
      }
      if (btn.classList.contains("vram-locked-dimmed")) {
        alert("⚠️ Chế độ này đang bị tạm khóa vì GPU Max 32B đang độc chiếm toàn bộ 32GB VRAM. Hãy bấm nút 'Đổi về 7 Mô Hình' trên thanh banner để giải phóng 32B trước!");
        return;
      }
      if (mode === "gpu_max" && !isGpuMaxActive) {
        showHotSwapModalDialog("gpu_max");
        return;
      }
      setAllAgentsMode(mode);
      if (mode !== "gpu_max") {
        updateGpuMutualExclusionUI(false);
      }
    });
  });

  agentModelSelects.forEach(select => {
    select.addEventListener("change", async () => {
      const agent = select.dataset.agent;
      const mode = select.value;

      syncModelLabelsFromDropdowns();

      try {
        await fetch("/api/config/agents", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ agent, mode }),
        });
      } catch (e) {
        console.warn("Failed to update agent mode:", e);
      }
    });
  });

  function escapeHtml(str) {
    if (!str) return "";
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }

  function _buildCitationPillHtml(num, evidence) {
    const evIdx = parseInt(num, 10) - 1;
    const ev = (evidence && evIdx >= 0 && evIdx < evidence.length) ? evidence[evIdx] : null;
    if (!ev) return null;
    const evDocId = ev.document_id || ev.doc_id;
    const matchedDoc = state.documents && state.documents.find(d => d.id === evDocId);
    const fallbackDoc = state.documents && state.documents.find(d => d.id === state.selectedDocId);
    const rawDocName = (matchedDoc && (matchedDoc.name || matchedDoc.title))
      || ev.filename
      || (evDocId && !/^doc_\d+$/i.test(evDocId) ? evDocId : "")
      || (fallbackDoc && (fallbackDoc.name || fallbackDoc.title))
      || "Tài liệu";
    const docName = rawDocName.replace(/^(?:gemini|doc)_[a-f0-9]+_/i, "").replace(/\.(?:pdf|md|txt)$/i, "").replace(/_/g, " ").trim() || "Tài liệu";
    const shortName = docName.length > 20 ? docName.slice(0, 18) + "..." : docName;
    const pageNum = (ev.page || ev.page_no) ? (ev.page || ev.page_no) : "";
    const pageInfo = pageNum ? ` • Trang ${pageNum}` : "";
    const docAttr = evDocId ? ` data-doc="${escapeHtml(evDocId)}"` : "";
    const pageAttr = pageNum ? ` data-page="${pageNum}"` : "";
    return `<button class="inline-citation-badge" data-ev="${evIdx}"${pageAttr}${docAttr} title="Nhấn để mở và nhảy đến Trang ${pageNum || 1} của tài liệu">[${num}] ${escapeHtml(shortName)}${pageInfo}</button>`;
  }

  // Standard Markdown Renderer powered by marked.js + DOMPurify + KaTeX math protection
  function renderMarkdown(md, evidence = []) {
    if (!md) return "";
    let text = md.trim();

    // 1. Normalize inline code fences, stray '#', inline subtraction newlines, and citation groups
    text = text.replace(/\r\n/g, '\n');
    text = text.replace(/(\d+|[A-Za-z)=+])[ \t]*\n+[ \t]*-[ \t]*([A-Za-z0-9(\\$])/g, '$1 - $2');
    text = text.replace(/([^\n])```([a-z0-9_-]*)/gi, '$1\n\n```$2');
    text = text.replace(/^\s*#\s*$/gm, '');
    text = text.replace(/\[u(\d+)\]/g, '[$1]');
    text = text.replace(/\[(\d+(?:\s*,\s*\d+)+)\]/g, (m, nums) => nums.split(',').map(n => `[${n.trim()}]`).join(' '));

    // 2. Protect LaTeX math blocks (\[...\], \(...\), $$...$$, $...$) from Markdown mangling
    const mathBlocks = [];
    const pushMath = (match) => {
      const idx = mathBlocks.length;
      // Collapse accidental newline before minus sign inside formulas so KaTeX renders cleanly
      const normalizedMath = match.replace(/\n\s*-\s*/g, " - ");
      mathBlocks.push(escapeHtml(normalizedMath));
      return `@@MATH_BLOCK_${idx}@@`;
    };
    text = text.replace(/\\\[([\s\S]*?)\\\]/g, pushMath);
    text = text.replace(/\\\(([\s\S]{1,300}?)\\\)/g, pushMath);
    text = text.replace(/\$\$([\s\S]*?)\$\$/g, pushMath);
    text = text.replace(/(?<!\$)\$(?!\$)([^$]{1,250}?)(?<!\$)\$(?!\$)/g, pushMath);

    // 3. Parse standard Markdown with marked.js + DOMPurify
    let html = "";
    if (typeof marked !== "undefined" && typeof marked.parse === "function") {
      html = marked.parse(text, { gfm: true, breaks: true });
      if (typeof DOMPurify !== "undefined" && typeof DOMPurify.sanitize === "function") {
        html = DOMPurify.sanitize(html);
      }
    } else {
      html = `<p class="chat-paragraph">${escapeHtml(text).replace(/\n\n+/g, '</p><p class="chat-paragraph">').replace(/\n/g, '<br>')}</p>`;
    }

    // 4. Restore LaTeX math blocks
    mathBlocks.forEach((mb, idx) => {
      html = html.replace(`@@MATH_BLOCK_${idx}@@`, mb);
    });

    // 5. Post-process DOM: apply CSS classes & convert valid [N] citations outside code/em/quotes
    const container = document.createElement("div");
    container.innerHTML = html;

    container.querySelectorAll("pre").forEach(pre => pre.classList.add("code-block"));
    container.querySelectorAll("code").forEach(c => {
      if (!c.closest("pre")) c.classList.add("mono-code");
    });
    container.querySelectorAll("h1").forEach(h => h.classList.add("chat-h1"));
    container.querySelectorAll("h2").forEach(h => h.classList.add("chat-h2"));
    container.querySelectorAll("h3").forEach(h => h.classList.add("chat-h3"));
    container.querySelectorAll("h4").forEach(h => h.classList.add("chat-h4"));
    container.querySelectorAll("ul").forEach(u => u.classList.add("chat-bullet-list"));
    container.querySelectorAll("ol").forEach(o => o.classList.add("chat-number-list"));
    container.querySelectorAll("blockquote").forEach(b => b.classList.add("chat-blockquote"));
    container.querySelectorAll("p").forEach(p => p.classList.add("chat-paragraph"));
    container.querySelectorAll("table").forEach(tbl => {
      tbl.classList.add("chat-table");
      if (!tbl.parentElement || !tbl.parentElement.classList.contains("chat-table-wrapper")) {
        const wrap = document.createElement("div");
        wrap.className = "chat-table-wrapper";
        tbl.parentNode.insertBefore(wrap, tbl);
        wrap.appendChild(tbl);
      }
    });

    if (evidence && evidence.length > 0) {
      const walker = document.createTreeWalker(container, NodeFilter.SHOW_TEXT, null);
      const textNodes = [];
      let n;
      while ((n = walker.nextNode())) {
        if (!n.parentElement) continue;
        if (n.parentElement.closest("pre, code, em, button, a, .katex")) continue;
        if (/\[\d+\]/.test(n.nodeValue)) textNodes.push(n);
      }
      textNodes.forEach(tn => {
        const val = tn.nodeValue;
        let changed = false;
        const replaced = val.replace(/\[(\d+)\](?:\s*\(\s*Trang\s*\d+\s*\))?([ \t]+)([.,;:!?])/g, "[$1]$3").replace(/\[(\d+)\](?:\s*\(\s*Trang\s*\d+\s*\))?/gi, (match, num, offset, fullStr) => {
          const prevCh = offset > 0 ? fullStr[offset - 1] : "";
          const nextCh = fullStr[offset + match.length] || "";
          if (prevCh === "]" || nextCh === "[") return match;
          const pill = _buildCitationPillHtml(num, evidence);
          if (!pill) return match;
          changed = true;
          return pill;
        });
        if (changed) {
          const span = document.createElement("span");
          span.innerHTML = replaced;
          tn.parentNode.replaceChild(span, tn);
        }
      });
    }

    return container.innerHTML;
  }

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (sidecar) sidecar.classList.add("collapsed");
      if (agentMatrixPopover) agentMatrixPopover.classList.remove("open");
    }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      if (newChatBtn) newChatBtn.click();
    }
    if (e.ctrlKey && e.key.toLowerCase() === "s") {
      e.preventDefault();
      toggleSidebar();
    }
    if (e.ctrlKey && e.key.toLowerCase() === "b") {
      e.preventDefault();
      toggleSidecar();
    }
  });

  // ==================== 11. INITIALIZATION & SESSION RESTORE ====================
  
  // Global Click Delegation on messageFeed for all citation & page badges
  if (messageFeed) {
    messageFeed.addEventListener("click", (e) => {
      const citeBtn = e.target.closest(".inline-citation-badge");
      if (citeBtn) {
        e.preventDefault();
        e.stopPropagation();
        const pNum = citeBtn.dataset.page || 1;
        const dId = citeBtn.dataset.doc || state.selectedDocId;
        const evIdx = parseInt(citeBtn.dataset.ev, 10);
        let quote = citeBtn.title || "";
        if (!isNaN(evIdx) && state.currentEvidence && state.currentEvidence[evIdx]) {
          quote = state.currentEvidence[evIdx].quote || quote;
        }
        jumpToPdfPage(pNum, dId, quote);
        return;
      }

      const pageBtn = e.target.closest(".inline-page-badge");
      if (pageBtn) {
        e.preventDefault();
        e.stopPropagation();
        const pNum = pageBtn.dataset.page || 1;
        const dId = pageBtn.dataset.doc || state.selectedDocId;
        jumpToPdfPage(pNum, dId);
        return;
      }
    });
  }

  async function init() {
    try {
      await loadDocuments();
      await loadChatHistory();
      await loadSystemConfig();

      // KHÔI PHỤC ĐOẠN CHAT ĐANG MỞ HOẶC ĐOẠN CHAT MỚI NHẤT TRÊN TRANG
      const savedSession = localStorage.getItem("researchdesk_active_session");
      if (savedSession && state.sessions.some(s => s.id === savedSession)) {
        await selectSession(savedSession);
      } else if (state.sessions.length > 0) {
        await selectSession(state.sessions[0].id);
      } else {
        resetToWelcomeScreen();
      }
    } catch (err) {
      console.error("Initialization error:", err);
    }
  }

  init();
});


// ==================== SLASH COMMANDS AUTOCOMPLETE SYSTEM ====================
const SLASH_COMMANDS = [
  {
    cmd: "/tom-tat",
    label: "Tóm tắt tài liệu",
    desc: "Tóm tắt tổng quan nội dung, đóng góp cốt lõi và kết quả chính của tài liệu nghiên cứu.",
    prompt: "Tóm tắt tổng quan nội dung, các đóng góp cốt lõi và kết quả chính của tài liệu nghiên cứu.",
    category: "Phân tích",
    icon: "⌘"
  },
  {
    cmd: "/so-sanh",
    label: "So sánh đối chiếu",
    desc: "So sánh chi tiết các tài liệu đã chọn về phương pháp, kiến trúc, ưu nhược điểm và benchmark.",
    prompt: "So sánh chi tiết các tài liệu đã chọn về phương pháp tiếp cận, kiến trúc kỹ thuật, ưu nhược điểm và kết quả thực nghiệm.",
    category: "Phân tích",
    icon: "⇄"
  },
  {
    cmd: "/dong-gop",
    label: "Đóng góp & Điểm mới",
    desc: "Trích xuất những điểm mới và đóng góp khoa học cốt lõi (Novel contributions).",
    prompt: "Trích xuất và phân tích các đóng góp khoa học mới (novelty & contributions) được đề xuất trong tài liệu.",
    category: "Phân tích",
    icon: "✦"
  },
  {
    cmd: "/phuong-phap",
    label: "Phương pháp & Kiến trúc",
    desc: "Phân tích chi tiết kiến trúc mô hình, pipeline thuật toán hoặc quy trình thực hiện.",
    prompt: "Phân tích chi tiết phương pháp đề xuất, kiến trúc mô hình/thuật toán và quy trình thực hiện.",
    category: "Kỹ thuật",
    icon: "⚙"
  },
  {
    cmd: "/kiem-chung",
    label: "Kiểm chứng sự thật",
    desc: "Fact-check đối soát thông tin dựa trên bằng chứng nguyên văn trích dẫn từ tài liệu.",
    prompt: "Kiểm chứng tính xác thực của thông tin sau dựa trên bằng chứng nguyên văn trích dẫn từ tài liệu: ",
    category: "Kiểm chứng",
    icon: "✓"
  },
  {
    cmd: "/so-lieu",
    label: "Bảng số liệu & Benchmark",
    desc: "Trích xuất toàn bộ bảng số liệu định lượng, kết quả benchmark và metric đánh giá.",
    prompt: "Trích xuất các số liệu thực nghiệm định lượng, bảng benchmark và metric so sánh hiệu năng quan trọng nhất.",
    category: "Kỹ thuật",
    icon: "▦"
  },
  {
    cmd: "/thuat-ngu",
    label: "Giải thích thuật ngữ",
    desc: "Liệt kê các thuật ngữ chuyên môn, khái niệm cốt lõi và từ viết tắt kèm định nghĩa.",
    prompt: "Liệt kê các thuật ngữ chuyên môn, khái niệm cốt lõi và từ viết tắt trong tài liệu kèm theo định nghĩa chi tiết.",
    category: "Khái niệm",
    icon: "§"
  },
  {
    cmd: "/trich-dan",
    label: "Bằng chứng nguyên văn",
    desc: "Trích xuất các đoạn văn nguyên văn quan trọng nhất (verbatim quotes) kèm vị trí và số trang.",
    prompt: "Trích xuất các đoạn văn nguyên văn quan trọng nhất (verbatim quotes) kèm vị trí/ngữ cảnh liên quan đến chủ đề: ",
    category: "Kiểm chứng",
    icon: "❝"
  },
  {
    cmd: "/khoang-trong",
    label: "Khoảng trống nghiên cứu",
    desc: "Chỉ ra các hạn chế (limitations) và hướng phát triển tương lai được tác giả đề cập.",
    prompt: "Chỉ ra các hạn chế (limitations), khoảng trống nghiên cứu (research gaps) và hướng phát triển tương lai được tác giả đề cập.",
    category: "Phân tích",
    icon: "◌"
  },
  {
    cmd: "/cau-hoi",
    label: "Tạo câu hỏi phản biện",
    desc: "Sinh 5-10 câu hỏi phản biện chuyên sâu và câu hỏi thảo luận học thuật.",
    prompt: "Tạo 5-10 câu hỏi phản biện chuyên sâu và câu hỏi thảo luận học thuật xoay quanh nội dung và giả định của bài báo.",
    category: "Học thuật",
    icon: "?"
  },
  {
    cmd: "/scout",
    label: "Dò quét nhanh (Scout)",
    desc: "Dò quét nhanh cấu trúc, mục lục, phạm vi chủ đề và các phần chính trong tài liệu.",
    prompt: "Dò quét nhanh cấu trúc, mục lục, phạm vi chủ đề và các phần chính trong toàn bộ tài liệu.",
    category: "Học thuật",
    icon: "/"
  },
  {
    cmd: "/cpu-min",
    label: "Chế độ CPU Min",
    desc: "Kích hoạt chế độ siêu nhẹ (Zero-Ollama, RAM < 100MB, tốc độ < 1 giây).",
    action: "set_mode_cpu_min",
    category: "Hệ thống",
    icon: "●"
  },
  {
    cmd: "/cpu-max",
    label: "Chế độ CPU Max",
    desc: "Kích hoạt chế độ đa tác nhân tối đa (Deep Reasoning, Full Fact-checking).",
    action: "set_mode_cpu_max",
    category: "Hệ thống",
    icon: "▲"
  },
  {
    cmd: "/xuat-bao-cao",
    label: "Xuất báo cáo Markdown",
    desc: "Tải toàn bộ kết quả nghiên cứu và bằng chứng hiện tại về máy dưới dạng file .md.",
    action: "export_report",
    category: "Hệ thống",
    icon: "↓"
  },
  {
    cmd: "/clear",
    label: "Xóa & Làm mới",
    desc: "Làm mới khung nhập và đặt lại trạng thái hiển thị.",
    action: "clear_input",
    category: "Hệ thống",
    icon: "✕"
  }
];

function initSlashCommandsAutosuggest({ textarea, container, onAction }) {
  if (!textarea || !container) return;

  const popup = document.createElement("div");
  popup.className = "slash-command-popup";
  popup.style.display = "none";
  container.appendChild(popup);

  let activeIndex = 0;
  let currentMatches = [];
  let isPopupOpen = false;

  function getBadgeClass(cat) {
    switch (cat) {
      case "Ph\xc3\xa2n t\xc3\xadch": return "slash-badge-phan-tich";
      case "K\xe1\xbb\xb9 thu\xe1\xba\xb7t": return "slash-badge-ky-thuat";
      case "Ki\xe1\xbb\x83m ch\xe1\xbb\xa9ng": return "slash-badge-kiem-chung";
      case "H\xe1\xbb\x8dc thu\xe1\xba\xadt": return "slash-badge-hoc-thuat";
      case "H\xe1\xbb\x87 th\xe1\xbb\x91ng": return "slash-badge-he-thong";
      default: return "slash-badge-he-thong";
    }
  }

  function render(matches) {
    currentMatches = matches;
    if (matches.length === 0) {
      popup.innerHTML = `
        <div class="slash-empty-state">Không có lệnh nào khớp với từ khóa</div>
      `;
      popup.style.display = "flex";
      isPopupOpen = true;
      return;
    }

    if (activeIndex >= matches.length) activeIndex = 0;

    const listHtml = matches.map((m, idx) => `
      <li class="slash-command-item ${idx === activeIndex ? "active" : ""}" data-index="${idx}">
        <span class="slash-cmd-icon">${m.icon}</span>
        <span class="slash-cmd-name">${m.cmd.replace(/^\//, "")}</span>
        <span class="slash-cmd-desc">${m.desc}</span>
      </li>
    `).join("");

    popup.innerHTML = `
      <ul class="slash-command-list">${listHtml}</ul>
      <div class="slash-command-footer">
        <div class="slash-hints">
          <span><kbd>↑</kbd> <kbd>↓</kbd> Di chuyển</span>
          <span><kbd>↵</kbd> hoặc <kbd>Tab</kbd> Chọn</span>
          <span><kbd>Esc</kbd> Đóng</span>
        </div>
      </div>
    `;

    popup.style.display = "flex";
    isPopupOpen = true;

    const activeEl = popup.querySelector(".slash-command-item.active");
    if (activeEl) activeEl.scrollIntoView({ block: "nearest" });

    popup.querySelectorAll(".slash-command-item").forEach(itemEl => {
      itemEl.addEventListener("mousedown", (e) => {
        e.preventDefault();
        const idx = parseInt(itemEl.dataset.index, 10);
        executeSelection(currentMatches[idx]);
      });
    });
  }

  function close() {
    popup.style.display = "none";
    isPopupOpen = false;
    currentMatches = [];
    activeIndex = 0;
  }

  function executeSelection(item) {
    if (!item) return;

    if (item.action) {
      close();
      const val = textarea.value;
      const pos = textarea.selectionStart;
      const before = val.substring(0, pos);
      const after = val.substring(pos);
      const slashIdx = before.lastIndexOf("/");
      if (slashIdx !== -1) {
        textarea.value = (before.substring(0, slashIdx) + after).trim();
        textarea.dispatchEvent(new Event("input", { bubbles: true }));
      }
      if (onAction) onAction(item.action, item);
      return;
    }

    // Show ONLY item.cmd (e.g. "/tom-tat ") in input box, NOT the entire long prompt!
    const val = textarea.value;
    const pos = textarea.selectionStart;
    const before = val.substring(0, pos);
    const after = val.substring(pos);
    const slashIdx = before.lastIndexOf("/");
    const prefix = slashIdx !== -1 ? before.substring(0, slashIdx) : "";
    
    const insertion = item.cmd + " ";
    textarea.value = prefix + insertion + after;
    close();

    textarea.dispatchEvent(new Event("input", { bubbles: true }));
    textarea.focus();
    const newPos = prefix.length + insertion.length;
    textarea.setSelectionRange(newPos, newPos);
  }

  // Keydown capture to intercept navigation and selection before form submissions
  textarea.addEventListener("keydown", (e) => {
    if (!isPopupOpen) return;

    if (e.key === "ArrowDown") {
      e.preventDefault();
      e.stopPropagation();
      activeIndex = (activeIndex + 1) % currentMatches.length;
      render(currentMatches);
      return;
    }

    if (e.key === "ArrowUp") {
      e.preventDefault();
      e.stopPropagation();
      activeIndex = (activeIndex - 1 + currentMatches.length) % currentMatches.length;
      render(currentMatches);
      return;
    }

    if (e.key === "Enter" || e.key === "Tab") {
      if (currentMatches.length > 0) {
        e.preventDefault();
        e.stopPropagation();
        executeSelection(currentMatches[activeIndex]);
        return;
      }
    }

    if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      close();
      return;
    }
  }, true);

  // Input detection
  textarea.addEventListener("input", () => {
    const val = textarea.value;
    const pos = textarea.selectionStart;
    const before = val.substring(0, pos);

    const match = before.match(/(?:^|\s)\/([a-zA-Z0-9_-]*)$/);
    if (match) {
      const query = match[1].toLowerCase();
      const filtered = SLASH_COMMANDS.filter(c => {
        const cmdClean = c.cmd.replace(/^\//, "").toLowerCase();
        const lbl = c.label.toLowerCase();
        const d = c.desc.toLowerCase();
        return cmdClean.includes(query) || lbl.includes(query) || d.includes(query);
      });
      activeIndex = 0;
      render(filtered);
    } else {
      if (isPopupOpen) close();
    }
  });

  document.addEventListener("click", (e) => {
    if (isPopupOpen && !popup.contains(e.target) && e.target !== textarea) {
      close();
    }
  });
}


// Hook Slash Commands Autocomplete into Omni Input Dock
const monoInputEl = document.getElementById("promptInput");
const monoDockEl = document.querySelector(".input-dock-mono");
if (monoInputEl && monoDockEl) {
  initSlashCommandsAutosuggest({
    textarea: monoInputEl,
    container: monoDockEl,
    onAction: async (action) => {
      if (action === "set_mode_cpu_min") {
        if (typeof setAllAgentsMode === "function") {
          setAllAgentsMode("cpu_min");
        }
        alert("🟢 Đã chuyển sang chế độ CPU Min (Siêu nhẹ, RAM < 100MB, tốc độ < 1s)");
      } else if (action === "set_mode_cpu_max") {
        if (typeof setAllAgentsMode === "function") {
          setAllAgentsMode("cpu_max");
        }
        alert("🚀 Đã chuyển sang chế độ CPU Max (Đa tác nhân, Full Fact-checking, 100% benchmark)");
      } else if (action === "export_report") {
        const exportLink = document.querySelector(".export-link-ghost");
        if (exportLink && exportLink.href) {
          exportLink.click();
        } else if (state && state.activeRunId) {
          window.open("/api/runs/" + encodeURIComponent(state.activeRunId) + "/export?format=md", "_blank");
        } else {
          alert("Chưa có báo cáo nào hoàn tất để tải xuống.");
        }
      } else if (action === "clear_input") {
        monoInputEl.value = "";
        monoInputEl.style.height = "48px";
        monoInputEl.dispatchEvent(new Event("input", { bubbles: true }));
        monoInputEl.focus();
      }
    }
  });
}
