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
  const activeScopeBar = document.getElementById("activeScopeBar");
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
    autoScout: false,
    isKaggleOnline: false,
    isGeminiOnline: true,
    maxReflectionLoops: parseInt(localStorage.getItem("researchdesk_loops") || "2", 10),
  };

  // Non-blocking Toast Notification helper (replaces intrusive browser alert())
  function showToast(message, type = "info", duration = 2800) {
    const container = document.getElementById("toastContainer");
    if (!container || !message) return;
    const item = document.createElement("div");
    item.className = `toast-item toast-${type}`;
    const dot = document.createElement("span");
    dot.className = "toast-dot";
    const textSpan = document.createElement("span");
    textSpan.textContent = String(message).replace(/\s*\n+\s*/g, " — ");
    item.append(dot, textSpan);
    container.appendChild(item);
    requestAnimationFrame(() => item.classList.add("visible"));
    const removeAfter = Math.max(1600, duration);
    setTimeout(() => {
      item.classList.remove("visible");
      setTimeout(() => {
        if (item.parentElement) item.parentElement.removeChild(item);
      }, 220);
    }, removeAfter);
  }
  window.showResearchDeskToast = showToast;

  async function copyTextToClipboard(text) {
    const val = String(text || "");
    try {
      if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
        await navigator.clipboard.writeText(val);
        return true;
      }
    } catch (_) {}
    try {
      const ta = document.createElement("textarea");
      ta.value = val;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand("copy");
      document.body.removeChild(ta);
      return ok;
    } catch (_) {
      return false;
    }
  }

  function closeAllMoreDotsMenus() {
    document.querySelectorAll(".more-dots-menu.open").forEach(m => m.classList.remove("open"));
    document.querySelectorAll(".more-dots-btn.open").forEach(b => b.classList.remove("open"));
    document.querySelectorAll(".history-item.menu-open, .doc-item.menu-open").forEach(el => el.classList.remove("menu-open"));
  }

  // Close any open 3-dots menu when clicking outside
  document.addEventListener("click", (e) => {
    if (!e.target.closest(".more-dots-wrap")) {
      closeAllMoreDotsMenus();
    }
  });

  // Tracking Active Polling & Timer Intervals (prevents memory leak & overlapping poll cycles)
  let activePollInterval = null;
  let activePollTimeout = null;
  let activeTimerInterval = null;
  let activeMessageCard = null;
  let pendingSubmission = null;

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

  async function requestRunCancellation(runId) {
    try {
      const response = await fetch(`/api/runs/${encodeURIComponent(runId)}/cancel`, { method: "POST" });
      if (!response.ok) throw new Error("HTTP " + response.status);
    } catch (error) {
      console.warn("Không gửi được yêu cầu dừng run:", error);
    }
  }

  function handleSendBtnClick() {
    if (sendBtn && sendBtn.classList.contains("running")) {
      if (pendingSubmission) {
        pendingSubmission.cancelRequested = true;
      } else if (state.activeRunId) {
        void requestRunCancellation(state.activeRunId);
      }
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

  function classifySessionDateGroup(isoStr) {
    if (!isoStr) return "Cũ hơn";
    const parsed = new Date(isoStr);
    if (Number.isNaN(parsed.getTime())) return "Cũ hơn";
    const now = new Date();
    const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate());
    const startOfItem = new Date(parsed.getFullYear(), parsed.getMonth(), parsed.getDate());
    const diffDays = Math.floor((startOfToday - startOfItem) / (1000 * 60 * 60 * 24));
    if (diffDays <= 0) return "Hôm nay";
    if (diffDays <= 7) return "7 ngày qua";
    return "Cũ hơn";
  }

  function renderChatHistory() {
    if (!chatHistoryList) return;
    if (!state.sessions.length) {
      chatHistoryList.innerHTML = `<div class="doc-empty-state">Chưa có lịch sử nghiên cứu</div>`;
      return;
    }

    const groupOrder = ["Hôm nay", "7 ngày qua", "Cũ hơn"];
    const grouped = new Map(groupOrder.map(label => [label, []]));
    state.sessions.forEach(sess => {
      const bucket = classifySessionDateGroup(sess.updated_at || sess.created_at);
      grouped.get(bucket).push(sess);
    });

    const renderSessionRow = (sess) => {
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
    };

    const htmlParts = [];
    for (const label of groupOrder) {
      const items = grouped.get(label);
      if (!items || !items.length) continue;
      htmlParts.push(`<div class="history-date-group-label">${label}</div>`);
      htmlParts.push(items.map(renderSessionRow).join(""));
    }
    chatHistoryList.innerHTML = htmlParts.join("");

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
        const row = btn.closest(".history-item");
        const isOpen = menu.classList.contains("open");
        closeAllMoreDotsMenus();
        if (!isOpen) {
          menu.classList.add("open");
          btn.classList.add("open");
          if (row) row.classList.add("menu-open");
          // Flip menu upward if near bottom of chatHistoryList so it never clips
          if (chatHistoryList) {
            menu.style.top = "calc(100% + 4px)";
            menu.style.bottom = "auto";
            const rect = menu.getBoundingClientRect();
            const listRect = chatHistoryList.getBoundingClientRect();
            if (rect.bottom > listRect.bottom + 8 && rect.top - rect.height > listRect.top) {
              menu.style.top = "auto";
              menu.style.bottom = "calc(100% + 4px)";
            }
          }
        }
      });
    });

    // Rename chat session action
    chatHistoryList.querySelectorAll(".history-rename-action").forEach(btn => {
      btn.addEventListener("click", async (e) => {
        e.stopPropagation();
        closeAllMoreDotsMenus();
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
        closeAllMoreDotsMenus();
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

  async function selectSession(sessionId) {
    clearActivePolling();
    clearActiveTimer();
    state.activeSessionId = sessionId;
    localStorage.setItem("researchdesk_active_session", sessionId);

    if (chatHistoryList) {
      chatHistoryList.querySelectorAll(".history-item").forEach(el => {
        el.classList.toggle("active", el.dataset.id === sessionId);
      });
    }

    try {
      const res = await fetch(`/api/sessions/${sessionId}`);
      if (!res.ok) throw new Error("Session not found");
      const data = await res.json();
      const runs = data.runs || [];

      if (welcomeHero) welcomeHero.style.display = "none";
      setChatReadingMode(true);
      messageFeed.innerHTML = "";

      if (runs.length === 0) {
        resetToWelcomeScreen();
        return;
      }

      // Render TOÀN BỘ CÁC CÂU HỎI VÀ TRẢ LỜI CỦA ĐOẠN CHAT NÀY THEO THỨ TỰ
      for (let i = 0; i < runs.length; i++) {
        const run = runs[i];
        appendUserMessage(run.question || "Nội dung câu hỏi");

        const messageCard = createAgentSkeleton();
        messageFeed.appendChild(messageCard);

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

      const lastRun = runs[runs.length - 1];
      if (lastRun) {
        state.activeRunId = lastRun.id;
        const multiIds = Array.from(new Set([
          ...(Array.isArray(lastRun.document_ids) ? lastRun.document_ids : []),
          ...((Array.isArray(lastRun.evidence) ? lastRun.evidence : []).map(e => e && (e.document_id || e.doc_id)).filter(Boolean)),
        ])).filter(id => state.documents.some(d => d.id === id));
        if (multiIds.length >= 2) {
          state.checkedDocIds.clear();
          multiIds.forEach(id => state.checkedDocIds.add(id));
          state.selectedDocId = multiIds[0];
          renderDocuments();
          syncSidecarHeaderFromEvidence(lastRun.evidence || []);
        } else if (lastRun.document_id) {
          selectDocument(lastRun.document_id, false);
        }
      }

      setButtonState(promptInput && promptInput.value.trim().length > 0 ? "ready" : "idle");
      messageFeed.scrollTo({ top: messageFeed.scrollHeight, behavior: "smooth" });
    } catch (err) {
      console.error("Failed to restore session details:", err);
      resetToWelcomeScreen();
    }
  }

  // Alias for legacy run selection if ever called
  async function selectRun(runId) {
    if (state.activeSessionId) {
      await selectSession(state.activeSessionId);
    }
  }

  function setChatReadingMode(active) {
    document.body.classList.toggle("reading-mode", Boolean(active));
    const mainCanvas = document.getElementById("mainCanvas");
    if (mainCanvas) mainCanvas.classList.toggle("reading-mode", Boolean(active));
  }

  function resetToWelcomeScreen() {
    clearActivePolling();
    clearActiveTimer();
    messageFeed.innerHTML = "";
    if (welcomeHero) {
      messageFeed.appendChild(welcomeHero);
      welcomeHero.style.display = "flex";
    }
    setChatReadingMode(false);
    state.activeRunId = null;
    state.activeSessionId = null;
    state.selectedDocId = null;
    state.checkedDocIds.clear();
    localStorage.removeItem("researchdesk_active_run");
    localStorage.removeItem("researchdesk_active_session");
    updateSidecarEvidence([]);
    
    // Uncheck all document checkboxes
    if (docList) {
      docList.querySelectorAll(".doc-item").forEach(d => {
        d.classList.remove("selected");
        const chk = d.querySelector("input[type='checkbox']");
        if (chk) chk.checked = false;
      });
    }
    if (activeDocName) {
      activeDocName.innerHTML = state.autoScout ? '<span style="color:#1d4ed8; font-weight:600">Auto-Scout (ArXiv Toàn Cầu)</span>' : 'Chưa chọn tài liệu';
    }
    updateDocDeleteUI();
    renderActiveScopeBar();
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

      if (diffMins < 5) return "Vừa xong";
      if (diffMins < 60) return `${diffMins} phút trước`;
      if (diffHours < 24) return `${diffHours} giờ trước`;
      if (diffDays === 1) return "Hôm qua";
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
    renderActiveScopeBar();
  }

  function renderActiveScopeBar() {
    if (!activeScopeBar) return;
    if (state.autoScout) {
      activeScopeBar.innerHTML = `
        <span class="scope-pill scope-pill-scout" title="Agent 0 đang bật tự động tìm bài báo trên ArXiv &amp; CrossRef">
          <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><circle cx="12" cy="12" r="10"></circle><line x1="2" y1="12" x2="22" y2="12"></line><path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"></path></svg>
          <span class="scope-pill-label">Auto-Scout (ArXiv Toàn Cầu)</span>
          <button type="button" class="scope-pill-remove" data-remove-scout="1" title="Tắt Auto-Scout" aria-label="Tắt Auto-Scout">×</button>
        </span>
      `;
      const rmBtn = activeScopeBar.querySelector("[data-remove-scout]");
      if (rmBtn) rmBtn.addEventListener("click", () => toggleAutoScout(false));
      return;
    }

    const activeIds = Array.from(state.checkedDocIds || []);
    if (!activeIds.length && state.selectedDocId) {
      activeIds.push(state.selectedDocId);
    }

    const resolvedDocs = activeIds
      .map(id => state.documents.find(d => d.id === id))
      .filter(Boolean);

    if (!resolvedDocs.length) {
      activeScopeBar.innerHTML = `
        <span class="scope-pill-empty">
          <span>Chưa chọn tài liệu nghiên cứu</span>
          <button type="button" class="scope-quick-scout-btn" data-enable-scout="1">Bật Auto-Scout</button>
        </span>
      `;
      const enBtn = activeScopeBar.querySelector("[data-enable-scout]");
      if (enBtn) enBtn.addEventListener("click", () => toggleAutoScout(true));
      return;
    }

    const maxVisible = 3;
    const shown = resolvedDocs.slice(0, maxVisible);
    const overflowCount = resolvedDocs.length - shown.length;
    const pillsHtml = shown.map(doc => `
      <span class="scope-pill" title="${escapeHtml(doc.name || doc.title || doc.id)}">
        <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="flex-shrink:0; opacity:0.75;"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path><polyline points="14 2 14 8 20 8"></polyline></svg>
        <span class="scope-pill-label">${escapeHtml(doc.name || doc.title || doc.id)}</span>
        <button type="button" class="scope-pill-remove" data-remove-doc="${escapeHtml(doc.id)}" title="Bỏ chọn tài liệu này" aria-label="Bỏ chọn">×</button>
      </span>
    `).join("");

    const overflowHtml = overflowCount > 0
      ? `<span class="scope-pill scope-pill-more" title="${escapeHtml(resolvedDocs.slice(maxVisible).map(d => d.name).join(', '))}">+${overflowCount} tài liệu khác</span>`
      : "";

    const compareBadge = resolvedDocs.length >= 2
      ? `<span class="scope-pill scope-pill-compare">So sánh ${resolvedDocs.length} bài</span>`
      : "";

    activeScopeBar.innerHTML = pillsHtml + overflowHtml + compareBadge;
    activeScopeBar.querySelectorAll("[data-remove-doc]").forEach(btn => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const id = btn.dataset.removeDoc;
        if (id) toggleDocCheckbox(id, false, false);
      });
    });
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
                  <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"></path>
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

      // Clicking the checkbox toggles multi-select
      if (chk) {
        chk.addEventListener("click", (e) => {
          e.stopPropagation();
          toggleDocCheckbox(docId, chk.checked);
        });
      }

      // Clicking the row: immediately select & display the file (nhấn phát là hiện file luôn)
      item.addEventListener("click", (e) => {
        if (e.target.closest(".doc-more-dots-wrap") || e.target.closest("input[type='checkbox']")) {
          return;
        }
        toggleDocCheckbox(docId, true, false);
        viewDocumentInSidecar(docId);
      });
    });

    // Toggle 3-dots menu on document item
    docList.querySelectorAll(".doc-more-dots-btn").forEach(btn => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const menu = btn.parentElement.querySelector(".doc-dots-menu");
        const row = btn.closest(".doc-item");
        const isOpen = menu && menu.classList.contains("open");
        closeAllMoreDotsMenus();
        if (!isOpen && menu) {
          menu.classList.add("open");
          btn.classList.add("open");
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
        closeAllMoreDotsMenus();
        const docId = btn.dataset.id;
        toggleDocCheckbox(docId, true, false);
        viewDocumentInSidecar(docId);
      });
    });

    // Action: Xóa tài liệu
    docList.querySelectorAll(".doc-delete-action").forEach(btn => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        closeAllMoreDotsMenus();
        const docId = btn.dataset.id;
        deleteSingleDocument(docId);
      });
    });

    updateDocDeleteUI();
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
  }

  function selectDocument(docId, updatePdf = true) {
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
        currentPdfDoc = null;
        currentPdfUrl = null;
        const pdfjsContainer = document.getElementById("pdfjsContainer");
        const pdfjsToolbar = document.getElementById("pdfjsToolbar");
        if (pdfjsContainer) pdfjsContainer.style.display = "none";
        if (pdfjsToolbar) pdfjsToolbar.style.display = "none";
        const sidecarDocTitle = document.getElementById("sidecarDocTitle");
        if (sidecarDocTitle) {
          sidecarDocTitle.textContent = "Chưa có tài liệu được chọn";
        }
      }
      await loadDocuments();
      updateDocDeleteUI();
      showToast(`Đã xóa tài liệu "${docName}"`, "success");
    } catch (err) {
      console.error("Failed to delete document:", err);
      showToast("Không thể xóa tài liệu. Vui lòng thử lại!", "error");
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
        showToast("Vui lòng tích chọn ít nhất 1 tài liệu để xóa.", "warn");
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
      state.checkedDocIds.clear();
      if (docList) {
        docList.querySelectorAll(".doc-item").forEach(d => {
          d.classList.remove("selected");
          const chk = d.querySelector("input[type='checkbox']");
          if (chk) chk.checked = false;
        });
      }

      // 3. Cập nhật nhãn phạm vi trên thanh Canvas Header & Scope Bar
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
    updateDocDeleteUI();
    renderActiveScopeBar();
  }

  if (autoScoutToggleBtn) {
    autoScoutToggleBtn.addEventListener("click", () => {
      toggleAutoScout();
    });
  }

  // Quick Search Filter with Diacritics Removal
  if (docSearchInput) {
    docSearchInput.addEventListener("input", () => {
      const term = removeDiacritics(docSearchInput.value);
      if (!docList) return;
      document.querySelectorAll(".doc-item").forEach(item => {
        const text = removeDiacritics(item.querySelector(".doc-name").textContent);
        item.style.display = text.includes(term) ? "flex" : "none";
      });
    });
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

    clearActivePolling();
    promptInput.value = "";
    promptInput.style.height = "48px";
    setButtonState("running");

    if (welcomeHero) welcomeHero.style.display = "none";
    setChatReadingMode(true);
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
              • Tích chọn 1 hoặc nhiều tệp PDF nghiên cứu ở cột Kho Tài Liệu bên trái.<br>
              • Hoặc bật <b>Auto-Scout</b> để hệ thống tự động tìm bài báo trên ArXiv &amp; CrossRef.
            </div>
          </div>
        </div>
      `;
      messageFeed.appendChild(promptCard);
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

    const submission = { cancelRequested: false };
    pendingSubmission = submission;

    try {
      const selectedAgentModes = getSelectedAgentModes();
      const isCustomMix = isCustomAgentMix();
      const currentMode = isCustomMix ? "custom" : getCurrentSelectedMode();
      const payload = {
        query: text,
        document_ids: docIds,
        auto_scout: isAutoScout,
        mode: currentMode,
        model: isCustomMix ? null : currentMode,
        agent_modes: isCustomMix ? selectedAgentModes : null,
        max_iterations: state.maxReflectionLoops ?? 2,
        parallel_retrieval: true,
        comparison_plan: docIds.length >= 2,
        chat_history: getRecentChatHistory(3),
        session_id: state.activeSessionId || null,
      };
      if (Number.isInteger(state.tokenBudget) && state.tokenBudget > 0) {
        payload.token_budget = state.tokenBudget;
      }

      const res = await fetch("/api/runs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (!res.ok) {
        clearActiveTimer();
        throw new Error("HTTP " + res.status);
      }
      const data = await res.json();
      state.activeRunId = data.id;
      pendingSubmission = null;
      if (submission.cancelRequested) await requestRunCancellation(data.id);
      if (data.session_id) {
        state.activeSessionId = data.session_id;
        localStorage.setItem("researchdesk_active_session", data.session_id);
      }
      setButtonState("running");
      await loadChatHistory();

      pollRunStatus(data.id, messageCard, text, startTime, timerInterval);
    } catch (err) {
      clearActiveTimer();
      console.error("Submission failed:", err);
      updateAgentSkeletonError(messageCard, "Không thể kết nối đến máy chủ.");
      activeMessageCard = null;
      setButtonState(promptInput.value.trim().length > 0 ? "ready" : "idle");
    } finally {
      if (pendingSubmission === submission) pendingSubmission = null;
    }
  }

  // ==================== 5. POLLING STATUS ====================
  function pollRunStatus(runId, messageCard, query, startTime, timerInterval) {
    const maxPolls = 900;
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

        if (data.status === "completed") {
          isStopped = true;
          if (timerInterval) clearInterval(timerInterval);
          clearActiveTimer();
          clearActivePolling();
          activeMessageCard = null;
          const finalElapsed = startTime ? ((performance.now() - startTime) / 1000).toFixed(1) : null;
          updateThinkingTraces(messageCard, data, startTime, true, finalElapsed);
          if ((data.document_ids || []).some(id => !state.documents.some(doc => doc.id === id))) {
            await loadDocuments();
          }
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
            <div class="thinking-body thinking-traces-body">
              <div class="thinking-timeline thinking-traces-content">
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
    return rawBadge.replace(/^(cpu_min_|cpumin_|cpu_max_|cpumax_|hybrid_|gemini_|gpu_ft_|gpu_max_|gpuft_|gpumax_|kaggle_fn_|kaggle_max_)/i, "").replace(/agent$/i, "").toUpperCase();
  }

  function formatActionText(rawAction) {
    if (!rawAction) return "Đang xử lý...";
    const text = String(rawAction).trim();
    const actionMap = {
      "agent_handoff": "Đã gửi yêu cầu bổ sung",
      "agent_handoff_received": "Đã nhận yêu cầu bổ sung",
      "bypass_discovery": "Bỏ qua trinh sát (tài liệu đã có sẵn trong kho)",
      "gpu_ft_retrieval_completed": "Truy hồi tài liệu khoa học hoàn tất",
      "gpu_ft_reading_completed": "Đọc hiểu cấu trúc văn bản & BBox hoàn tất",
      "gpu_ft_page_summary_completed": "Tổng hợp trích đoạn & luận điểm hoàn tất",
      "gpu_ft_summarization_completed": "Tổng hợp trích đoạn & luận điểm hoàn tất",
      "gpu_ft_fact_check_completed": "Thẩm định đối soát luận điểm hoàn tất",
      "gpu_ft_report_written": "Biên soạn báo cáo học thuật hoàn tất",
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
    const action = String(lastTrace.action || "").toLowerCase();
    const agent = String(lastTrace.agent || lastTrace.node || "").toLowerCase();
    const s = `${action} ${agent}`;

    if ((action === "agent_handoff" || action === "agent_handoff_received") && lastTrace.recipient) {
      return { badge: formatAgentBadge(lastTrace.recipient), text: "Đang xử lý yêu cầu bổ sung..." };
    }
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

  function isLowLevelTelemetryTrace(t) {
    if (!t || typeof t !== "object") return false;
    const raw = String(t.action || "").toLowerCase().trim();
    return (
      raw === "provider_token_usage" ||
      raw === "token_usage" ||
      raw === "llm_usage" ||
      raw === "worker_inference_telemetry" ||
      raw === "heartbeat" ||
      raw.endsWith("_token_usage")
    );
  }

  function computeRunDurationSeconds(data, finalElapsed = null) {
    if (finalElapsed !== null && finalElapsed !== undefined && String(finalElapsed).trim() !== "") {
      const n = Number(finalElapsed);
      if (Number.isFinite(n) && n > 0) return n.toFixed(1);
    }
    if (!data || typeof data !== "object") return null;
    const directCandidates = [
      data.duration_seconds,
      data.elapsed_seconds,
      data.total_seconds,
      data.run_manifest && data.run_manifest.duration_seconds,
      data.result && data.result.duration_seconds,
    ];
    for (const c of directCandidates) {
      const n = Number(c);
      if (Number.isFinite(n) && n > 0) return n.toFixed(1);
    }
    const traces = Array.isArray(data.reasoning_trace) ? data.reasoning_trace : [];
    const numericTimestamps = traces
      .map(t => Number(t && t.timestamp))
      .filter(ts => Number.isFinite(ts) && ts > 0);
    if (numericTimestamps.length >= 2) {
      const span = numericTimestamps[numericTimestamps.length - 1] - numericTimestamps[0];
      if (span >= 0.05 && span < 7200) return span.toFixed(1);
    }
    const startIso = data.created_at || data.started_at;
    const endIso = data.completed_at || data.updated_at;
    if (startIso && endIso) {
      const sMs = Date.parse(startIso);
      const eMs = Date.parse(endIso);
      if (Number.isFinite(sMs) && Number.isFinite(eMs) && eMs > sMs) {
        const secs = (eMs - sMs) / 1000;
        if (secs >= 0.05 && secs < 7200) return secs.toFixed(1);
      }
    }
    return null;
  }

  function updateThinkingTraces(messageCard, data, startTime = null, isCompleted = false, finalElapsed = null) {
    const traceBox = messageCard.querySelector(".thinking-traces-content");
    if (!traceBox) return;

    const rawTraces = data?.reasoning_trace ?? data?.data?.handoffs ?? [];
    const traces = Array.isArray(rawTraces) ? rawTraces : [];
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

    // 1. Filter noisy low-level telemetry & collapse consecutive identical (badge, action) rows
    const groupedRows = [];
    traces.forEach((t, idx) => {
      if (isLowLevelTelemetryTrace(t)) return;
      const rawAction = String(t.action || "Đang xử lý...");
      const handoffMessage = (rawAction === "agent_handoff" || rawAction === "agent_handoff_received")
        ? (t.message || data?.events?.[idx]?.message) : null;
      const action = handoffMessage || formatActionText(rawAction);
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

      let stepSecs = 0.1;
      if (typeof t.duration === "number" && Number.isFinite(t.duration)) {
        stepSecs = Math.max(0.1, t.duration);
      } else if (typeof t.duration === "string") {
        const parsed = parseFloat(t.duration);
        if (Number.isFinite(parsed)) stepSecs = Math.max(0.1, parsed);
      } else if (t.timestamp && idx > 0 && traces[idx - 1].timestamp) {
        const diff = Number(t.timestamp) - Number(traces[idx - 1].timestamp);
        if (Number.isFinite(diff) && diff > 0) stepSecs = Math.max(0.1, diff);
      }

      const prev = groupedRows[groupedRows.length - 1];
      if (prev && prev.badge === badge && prev.action === action) {
        prev.count += 1;
        prev.totalSecs += stepSecs;
      } else {
        groupedRows.push({ badge, action, count: 1, totalSecs: stepSecs });
      }
    });

    let html = "";
    groupedRows.forEach((row) => {
      const durationStr = `${row.totalSecs.toFixed(1)}s`;
      const repeatHtml = row.count > 1 ? `<span class="node-repeat-badge">×${row.count}</span>` : "";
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
            <span class="node-badge">${escapeHtml(row.badge)}</span>
            <span class="node-text" title="${escapeHtml(row.action)}">${escapeHtml(row.action)}</span>
            ${repeatHtml}
          </div>
          <div class="node-time">${escapeHtml(durationStr)}</div>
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

  // ==================== 6. RENDER FINAL ANSWER ====================
  function buildFigureBoxPayload(ref) {
    if (!ref || typeof ref !== "object") return null;
    if (!ref.bbox && !ref.pdfjs_region) return null;
    return {
      bbox: Array.isArray(ref.bbox) ? ref.bbox : null,
      pdfjs_region: ref.pdfjs_region && typeof ref.pdfjs_region === "object" ? ref.pdfjs_region : null,
      label: ref.label || "Hình trích xuất",
      figure_id: ref.figure_id || "",
    };
  }

  function normalizeFigureCaptionText(raw) {
    return String(raw || "")
      .replace(/ﬁ/g, "fi")
      .replace(/ﬂ/g, "fl")
      .replace(/ﬀ/g, "ff")
      .replace(/ﬃ/g, "ffi")
      .replace(/ﬄ/g, "ffl")
      .replace(/þ/g, "+")
      .replace(/\(\s*\+\s*/g, "(+ ")
      .replace(/\s+/g, " ")
      .trim();
  }

  function appendAnswerFigures(container, figures) {
    if (!container || !Array.isArray(figures)) return;
    for (const ref of figures) {
      if (!ref || typeof ref.document_id !== "string" || !ref.document_id
          || /[/\\]/.test(ref.document_id) || /^\.{1,2}$/.test(ref.document_id)
          || !/^[\w-]+$/.test(ref.figure_id || "")
          || !Number.isSafeInteger(ref.page) || ref.page < 1) continue;
      const base = "/api/documents/" + encodeURIComponent(ref.document_id);
      const src = base + "/figures/" + encodeURIComponent(ref.figure_id);
      const cleanCaption = normalizeFigureCaptionText(ref.caption || ref.label || "");
      const figureBox = buildFigureBoxPayload(ref);
      const openFramedFigure = (ev) => {
        if (ev) {
          ev.preventDefault();
          ev.stopPropagation();
        }
        jumpToPdfPage(ref.page, ref.document_id, cleanCaption, {
          exactDocument: false,
          figureBox,
        });
      };

      const figure = document.createElement("figure");
      figure.className = "answer-figure";
      const img = document.createElement("img");
      img.alt = cleanCaption || "Hình trích từ tài liệu";
      img.title = "Nhấn để mở trang PDF gốc và đóng khung vùng ảnh này";
      img.loading = "lazy";
      img.addEventListener("click", openFramedFigure);
      img.addEventListener("error", () => {
        img.hidden = true;
        const message = document.createElement("span");
        message.textContent = "Không tải được hình gốc.";
        figure.prepend(message);
      }, { once: true });
      img.src = src;

      const caption = document.createElement("figcaption");
      if (cleanCaption) {
        const titleSpan = document.createElement("span");
        titleSpan.textContent = cleanCaption;
        caption.append(titleSpan);
      }
      const locateLink = document.createElement("a");
      locateLink.href = base + "/file#page=" + ref.page;
      locateLink.className = "figure-locate-link";
      locateLink.title = "Nhấn để mở trang PDF gốc với khung viền nổi bật quanh ảnh";
      locateLink.textContent = "Đóng khung trên PDF · " + (ref.document_name || "PDF") + " (Trang " + ref.page + ")";
      locateLink.addEventListener("click", openFramedFigure);
      caption.append(locateLink);

      const extLink = document.createElement("a");
      extLink.href = base + "/file#page=" + ref.page;
      extLink.target = "_blank";
      extLink.rel = "noopener noreferrer";
      extLink.className = "figure-ext-link";
      extLink.title = "Mở file PDF trong tab mới";
      extLink.textContent = "↗";
      caption.append(extLink);

      figure.append(img, caption);
      container.append(figure);
    }
  }

  function renderFinalAnswer(messageCard, data, query, finalElapsed = null) {
    if (!messageCard) return;
    const container = messageCard.querySelector(".agent-response-container");
    if (!container) return;
    const rawEvidence = data?.result?.evidence ?? data?.evidence ?? data?.evidence_spans;
    const evidence = Array.isArray(rawEvidence) ? rawEvidence : [];
    const figures = data?.result?.figures ?? data?.figures ?? [];
    const citations = readCitationReferences(data, evidence, figures);

    try {
      const acc = messageCard.querySelector(".thinking-accordion");
      if (acc) {
        acc.classList.remove("open");
        try { updateThinkingTraces(messageCard, data, null, true, finalElapsed); } catch (e) {}
        const titleDiv = acc.querySelector(".thinking-title");
        if (titleDiv) {
          const durationSec = computeRunDurationSeconds(data, finalElapsed);
          const timeStr = durationSec ? `${durationSec}s` : "";
          const runMode = (data && (data.execution_mode || data.mode)) || getCurrentSelectedMode();
          const modeLabel = MODE_LABELS[runMode] || (runMode ? runMode.toUpperCase() : "");
          const modeSuffix = modeLabel ? ` • <strong>${modeLabel}</strong>` : "";
          const labelHtml = timeStr
            ? `<span class="thinking-label-completed">Thought for</span><span class="thinking-timer">${timeStr}</span>`
            : `<span class="thinking-label-completed">Quá trình suy luận</span>`;
          titleDiv.innerHTML = `
            <span class="thinking-sparkle completed">
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                <polyline points="20 6 9 17 4 12"></polyline>
              </svg>
            </span>
            ${labelHtml}
            <span class="thinking-task-sep">•</span>
            <span class="thinking-task-text">Đã hoàn tất xử lý và đối soát${modeSuffix}</span>
          `;
        }
      }

      try { updateSidecarEvidence(evidence, figures); } catch (e) { console.warn("updateSidecarEvidence:", e); }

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
                ${renderMarkdown(cleanReportForSidecar, citations)}
              </div>
            `;
            appendAnswerFigures(reportPane.firstElementChild, figures);
          } catch (e) { console.warn("sidecarReportPane render:", e); }
        }
      }

      // 1. Extract the clean conversational AI answer (never dump raw dual-report chrome, repeated titles, or audit ledger)
      const rawReportClean = (report || "").replace(/<!--\s*DUAL_REPORT_SPLIT\s*-->[\s\S]*$/i, "").trim();

      // Detect leading low-confidence notice & verification status for a sleek top callout banner
      let confidenceNotice = "";
      let reportWithoutNotice = rawReportClean;
      const confMatch = reportWithoutNotice.match(
        /^(?:>\s*)?(?:\*\*)?(?:Độ\s+tin\s+cậy\s+thấp|Low\s+confidence)\.?(?:\*\*)?[^\n]*\s*\n+/i
      );
      if (confMatch) {
        confidenceNotice = confMatch[0].replace(/^>\s*/, "").replace(/\*\*/g, "").trim();
        reportWithoutNotice = reportWithoutNotice.slice(confMatch[0].length).trim();
      }
      const statusMatch = reportWithoutNotice.match(
        />\s*\*\*(?:Trạng thái Thẩm định|Verification Status):\*\*\s*\[`?([A-Z_]+)`?\]/i
      );
      const reportStatusCode = (statusMatch ? statusMatch[1] : ((data && data.answer_status) || "")).toUpperCase();

      let mainAnswer = "";
      const sec1Match = reportWithoutNotice.match(
        /##\s*1\.\s*(?:Nội\s*dung\s*Trả\s*lời(?:\s*&\s*Luận\s*điểm\s*Đã\s*Xác\s*minh)?|Verified\s*Answer(?:\s*&\s*Key\s*Findings)?|Tóm\s*tắt\s*Tổng\s*quan|Executive\s*Summary)[^\n]*\n([\s\S]*?)(?=\n##\s*[2-9]\.|\n#\s+[A-ZÀ-ỸĐ0-9]|\n<!--|$)/i
      );
      const directAnsMatch = reportWithoutNotice.match(
        /(?:>\s*\*\*Câu trả lời Trực tiếp:\*\*|###\s*Câu trả lời Trực tiếp)[\s\*]*([\s\S]*?)(?=\n---|##\s*1|$)/i
      );

      if (sec1Match && sec1Match[1].trim() && !sec1Match[1].includes("Thông tin nghiên cứu học thuật xác thực liên quan đến: tóm tắt.")) {
        mainAnswer = sec1Match[1].trim();
      } else if (directAnsMatch && directAnsMatch[1].trim()) {
        mainAnswer = directAnsMatch[1].trim();
      } else if (reportWithoutNotice) {
        // Figure reports or custom single-section answers: strip repeated report title, raw status line, and trailing reference bibliography
        const stripped = reportWithoutNotice
          .replace(/^#\s+(?:Báo cáo Nghiên cứu|Research Report|Thông báo Hệ thống|System Notice)[^\n]*\n+/i, "")
          .replace(/^>\s*\*\*(?:Trạng thái Thẩm định|Verification Status|Trạng thái|Status):\*\*[^\n]*\n+/im, "")
          .replace(/^-{3,}\s*\n+/m, "")
          .replace(/\n+(?:###?\s*(?:Nguồn trích dẫn PDF|PDF Evidence References|2\.\s*Danh mục Tài liệu Trích dẫn|2\.\s*Evidence References)[\s\S]*)$/i, "")
          .trim();
        mainAnswer = stripped || ((data && data.answer && data.answer.trim()) ? data.answer.trim() : "");
      }

      if (!mainAnswer && data && data.answer && data.answer.trim()) {
        mainAnswer = data.answer.trim();
      }
      if (!mainAnswer) {
        const claims = (data && data.verified_claims) || [];
        if (claims.length > 0) {
          mainAnswer = claims.map((c, i) => `${i + 1}. ${c.claim || c.text || c.evidence}`).join("\n\n");
        } else {
          mainAnswer = "Đã thẩm định và hoàn tất quy trình nghiên cứu.";
        }
      }

      // Format multi-claim flat walls of plain prose into a crisp lead paragraph + clean bullet list
      // (NEVER bulletize when lists, headings, blockquotes, code blocks, tables, or `$$` display equations exist)
      if (mainAnswer && !/^(?:\s*[-\*•]|\s*\d+\.\s|\s*#|\s*>|\s*```|\s*\||\s*\$\$)/m.test(mainAnswer) && !mainAnswer.includes("$$")) {
        const blocks = mainAnswer.split(/\n{2,}/).map(b => b.trim()).filter(Boolean);
        if (blocks.length >= 3) {
          mainAnswer = blocks[0] + "\n\n" + blocks.slice(1).map(b => `- ${b}`).join("\n");
        }
      }

      let statusCalloutHtml = "";
      if (confidenceNotice || reportStatusCode === "INSUFFICIENT_EVIDENCE" || reportStatusCode === "NOT_FOUND_IN_DOCUMENT") {
        const calloutText = confidenceNotice || "Bằng chứng trong tài liệu hiện tại chưa đủ để xác nhận toàn bộ câu trả lời.";
        statusCalloutHtml = `
          <div class="chat-status-callout callout-warn">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0; margin-top:1px;">
              <circle cx="12" cy="12" r="10"></circle><line x1="12" y1="8" x2="12" y2="12"></line><line x1="12" y1="16" x2="12.01" y2="16"></line>
            </svg>
            <span>${escapeHtml(calloutText)}</span>
          </div>
        `;
      } else if (reportStatusCode === "CLARIFICATION_NEEDED") {
        statusCalloutHtml = `
          <div class="chat-status-callout callout-info">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0; margin-top:1px;">
              <circle cx="12" cy="12" r="10"></circle><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"></path><line x1="12" y1="17" x2="12.01" y2="17"></line>
            </svg>
            <span>Cần làm rõ thêm phạm vi câu hỏi hoặc tài liệu mục tiêu.</span>
          </div>
        `;
      }

      const citationBadgesHtml = Array.from(citations.values()).filter(Boolean).slice(0, 6)
        .map(citation => renderCitationButton(citation)).join(" ");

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

      const card = document.createElement("div");
      card.className = "agent-output-block";
      card.innerHTML = `
        <!-- Chatbot AI Primary Answer -->
        <div class="chatbot-answer-container">
          ${statusCalloutHtml}
          <div class="chatbot-answer-body">
            ${renderMarkdown(mainAnswer, citations)}
          </div>

          ${citationBadgesHtml ? `
          <div class="chatbot-sources-row">
            <span class="sources-label">Nguồn trích dẫn:</span>
            ${citationBadgesHtml}
          </div>` : ''}

          <!-- Chatbot Action Toolbar -->
          <div class="chat-action-bar">
            <div class="chat-action-left">
              <button type="button" class="chat-act-btn btn-like" data-action="like" title="Đánh giá hữu ích" aria-label="Hữu ích">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 9V5a3 3 0 0 0-3-3l-4 9v11h11.28a2 2 0 0 0 2-1.7l1.38-9a2 2 0 0 0-2-2.3zM7 22H4a2 2 0 0 1-2-2v-7a2 2 0 0 1 2-2h3"></path></svg>
              </button>
              <button type="button" class="chat-act-btn btn-dislike" data-action="dislike" title="Báo chưa chính xác" aria-label="Chưa chuẩn">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M10 15v4a3 3 0 0 0 3 3l4-9V2H5.72a2 2 0 0 0-2 1.7l-1.38 9a2 2 0 0 0 2 2.3zm7-13h3a2 2 0 0 1 2 2v7a2 2 0 0 1-2 2h-3"></path></svg>
              </button>
              <button type="button" class="chat-act-btn btn-reload" data-action="reload" title="Tạo lại câu trả lời" aria-label="Tạo lại câu trả lời">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="23 4 23 10 17 10"></polyline><polyline points="1 20 1 14 7 14"></polyline><path d="M3.51 9a9 9 0 0 1 14.85-3.36L23 10M1 14l4.64 4.36A9 9 0 0 0 20.49 15"></path></svg>
              </button>
              <button type="button" class="chat-act-btn btn-copy" data-action="copy" title="Sao chép câu trả lời" aria-label="Sao chép câu trả lời">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path></svg>
              </button>
            </div>
          </div>

          <!-- Collapsible Dual Academic Report & Audit Ledger -->
          <div class="academic-report-collapsible">
            <div class="academic-collapse-header">
              <button type="button" class="academic-collapse-toggle" data-action="toggle-report" title="Bấm để mở hoặc đóng báo cáo">
                <svg class="toggle-arrow" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polyline points="9 18 15 12 9 6"></polyline></svg>
                <span class="toggle-main-title">Báo cáo Học thuật &amp; Sổ cái Đối soát</span>
              </button>

              <div class="academic-actions-toolbar">
                <span class="evidence-count-badge">${evidence ? evidence.length : 0} trích dẫn</span>
                <button type="button" class="academic-action-icon-btn btn-export-md" data-action="export-md" title="Xuất file Markdown (.md)">
                  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path><polyline points="14 2 14 8 20 8"></polyline><line x1="16" y1="13" x2="8" y2="13"></line><line x1="16" y1="17" x2="8" y2="17"></line></svg>
                  <span class="action-btn-label">MD</span>
                </button>
                <button type="button" class="academic-action-icon-btn btn-export-pdf" data-action="export-pdf" title="Xuất file PDF (.pdf)">
                  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M6 9V2h12v7"></path><path d="M6 18H4a2 2 0 0 1-2-2v-5a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2h-2"></path><rect x="6" y="14" width="12" height="8"></rect></svg>
                  <span class="action-btn-label">PDF</span>
                </button>
                <button type="button" class="academic-action-icon-btn btn-copy-report" data-action="copy-report" title="Sao chép nội dung báo cáo">
                  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path></svg>
                </button>
              </div>
            </div>

            <div class="academic-collapse-content" style="display:none;">
              <!-- Minimalist Segmented Tabs -->
              <div class="report-segmented-control">
                <button type="button" class="report-segment-tab active" data-target="academic">Báo cáo Hoàn chỉnh</button>
                <button type="button" class="report-segment-tab" data-target="audit">Sổ cái Kiểm chứng</button>
              </div>

              <!-- Tab Pane 1: Full Academic Report -->
              <div class="report-pane-container pane-academic-report" style="display:block;">
                <div class="academic-content-inner report-markdown-view">
                  ${renderMarkdown(academicReportMd, citations)}
                </div>
              </div>

              <!-- Tab Pane 2: Audit Ledger -->
              <div class="report-pane-container pane-audit-ledger" style="display:none;">
                <div class="academic-content-inner report-markdown-view">
                  ${renderMarkdown(auditLedgerMd, citations)}
                </div>
              </div>
            </div>
          </div>
        </div>
      `;

      // Collapsible toggle handler
      appendAnswerFigures(card.querySelector(".chatbot-answer-body"), figures);
      const toggleBtn = card.querySelector(".academic-collapse-toggle");
      const contentDiv = card.querySelector(".academic-collapse-content");
      const arrowSvg = card.querySelector(".toggle-arrow");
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
          const targetKey = tab.dataset.target;
          const p1 = card.querySelector(".pane-academic-report");
          const p2 = card.querySelector(".pane-audit-ledger");
          if (p1 && p2) {
            p1.style.display = targetKey === "academic" ? "block" : "none";
            p2.style.display = targetKey === "audit" ? "block" : "none";
          }
        });
      });

      // Like / Dislike feedback state persisted per runId
      const feedbackKey = `researchdesk_feedback_${(data && data.id) || query || "default"}`;
      const likeBtn = card.querySelector(".btn-like");
      const dislikeBtn = card.querySelector(".btn-dislike");
      const syncFeedbackButtons = (val) => {
        if (likeBtn) likeBtn.classList.toggle("active-like", val === "like");
        if (dislikeBtn) dislikeBtn.classList.toggle("active-dislike", val === "dislike");
      };
      try {
        syncFeedbackButtons(localStorage.getItem(feedbackKey) || "");
      } catch (_) {}

      if (likeBtn) {
        likeBtn.addEventListener("click", () => {
          const next = likeBtn.classList.contains("active-like") ? "" : "like";
          try {
            if (next) localStorage.setItem(feedbackKey, next);
            else localStorage.removeItem(feedbackKey);
          } catch (_) {}
          syncFeedbackButtons(next);
          if (next) showToast("Cảm ơn đánh giá hữu ích của bạn!", "success", 2000);
        });
      }
      if (dislikeBtn) {
        dislikeBtn.addEventListener("click", () => {
          const next = dislikeBtn.classList.contains("active-dislike") ? "" : "dislike";
          try {
            if (next) localStorage.setItem(feedbackKey, next);
            else localStorage.removeItem(feedbackKey);
          } catch (_) {}
          syncFeedbackButtons(next);
          if (next) showToast("Đã ghi nhận phản hồi để cải thiện độ chính xác.", "info", 2200);
        });
      }

      // Reload / regenerate button
      const reloadBtn = card.querySelector(".btn-reload");
      if (reloadBtn) {
        reloadBtn.addEventListener("click", () => {
          if (sendBtn && sendBtn.classList.contains("running")) {
            showToast("Đang xử lý một yêu cầu khác. Vui lòng đợi hoặc bấm Dừng trước.", "warn");
            return;
          }
          const retryQuery = (query || (data && data.question) || "").trim();
          if (!retryQuery) {
            showToast("Không tìm thấy câu hỏi gốc để chạy lại.", "warn");
            return;
          }
          showToast("Đang tạo lại câu trả lời...", "info", 1800);
          submitQuery(retryQuery);
        });
      }

      // Export Markdown button
      const exportMdBtn = card.querySelector(".btn-export-md");
      if (exportMdBtn) {
        exportMdBtn.addEventListener("click", (e) => {
          e.stopPropagation();
          const activeTab = card.querySelector(".report-segment-tab.active");
          const isAudit = activeTab && activeTab.dataset.target === "audit";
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
          showToast("Đã tải xuống tệp Markdown (.md)", "success", 2000);
        });
      }

      // Export PDF button (Print layout with full KaTeX & Academic CSS)
      const exportPdfBtn = card.querySelector(".btn-export-pdf");
      if (exportPdfBtn) {
        exportPdfBtn.addEventListener("click", (e) => {
          e.stopPropagation();
          const activeTab = card.querySelector(".report-segment-tab.active");
          const isAudit = activeTab && activeTab.dataset.target === "audit";
          const pane = card.querySelector(isAudit ? ".pane-audit-ledger" : ".pane-academic-report");
          const rawHtml = pane ? pane.innerHTML : "";
          const docTitle = isAudit ? "Sổ cái Thẩm định & Đối soát Bằng chứng" : "Báo cáo Nghiên cứu Khoa học";
          const safeTitle = escapeHtml(docTitle);
          const sanitizedHtml = (typeof DOMPurify !== "undefined" && DOMPurify.sanitize)
            ? DOMPurify.sanitize(rawHtml, { FORBID_TAGS: ["script", "iframe", "object", "embed"] })
            : rawHtml.replace(/<script\b[^<]*(?:(?!<\/script>)<[^<]*)*<\/script>/gi, "")
                     .replace(/<iframe\b[^<]*(?:(?!<\/iframe>)<[^<]*)*<\/iframe>/gi, "");

          const printWin = window.open("", "_blank", "width=880,height=920");
          if (printWin) {
            printWin.document.write(`
              <!DOCTYPE html>
              <html lang="vi">
              <head>
                <meta charset="utf-8">
                <title>${safeTitle}</title>
                <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" crossorigin="anonymous">
                <style>
                  body { font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; padding: 36px; color: #18181b; line-height: 1.65; font-size: 11pt; }
                  h1 { font-size: 17pt; border-bottom: 2px solid #e4e4e7; padding-bottom: 8px; margin-bottom: 14px; color: #09090b; }
                  h2 { font-size: 13.5pt; margin-top: 22px; color: #18181b; border-bottom: 1px solid #f4f4f5; padding-bottom: 4px; }
                  h3 { font-size: 11.5pt; margin-top: 16px; color: #27272a; }
                  p, li { line-height: 1.62; color: #27272a; }
                  table { width: 100%; border-collapse: collapse; margin: 14px 0; font-size: 9.8pt; page-break-inside: auto; }
                  tr { page-break-inside: avoid; }
                  th, td { border: 1px solid #d4d4d8; padding: 7px 10px; text-align: left; vertical-align: top; }
                  th { background: #f4f4f5; font-weight: 600; color: #09090b; }
                  tr:nth-child(even) { background: #fafafa; }
                  blockquote { border-left: 3px solid #71717a; margin: 14px 0; padding: 8px 14px; background: #f8fafc; font-style: italic; color: #3f3f46; }
                  code { font-family: ui-monospace, SFMono-Regular, Consolas, monospace; background: #f1f5f9; padding: 1.5px 4px; font-size: 9.5pt; border-radius: 3px; }
                  .math-block { margin: 12px 0; padding: 10px 14px; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; text-align: center; page-break-inside: avoid; }
                  .status-pill { display: inline-block; padding: 1px 8px; border-radius: 999px; font-size: 9pt; font-weight: 600; background: #f1f5f9; border: 1px solid #cbd5e1; }
                  .status-pill-ok { background: #ecfdf5; color: #047857; border-color: #a7f3d0; }
                  .inline-citation-badge { display: inline-block; padding: 1px 6px; border-radius: 999px; font-size: 9pt; background: #f4f4f5; border: 1px solid #d4d4d8; color: #3f3f46; }
                  .answer-figure { margin: 14px 0; text-align: center; page-break-inside: avoid; }
                  .answer-figure img { max-width: 100%; max-height: 420px; border: 1px solid #e4e4e7; border-radius: 6px; }
                  @media print { body { padding: 0; } @page { margin: 1.5cm; } }
                </style>
              </head>
              <body>
                ${sanitizedHtml}
                <script>
                  window.onload = function() {
                    const triggerPrint = () => setTimeout(() => { window.print(); }, 250);
                    if (document.fonts && document.fonts.ready) {
                      document.fonts.ready.then(triggerPrint).catch(triggerPrint);
                    } else {
                      triggerPrint();
                    }
                  };
                <\/script>
              </body>
              </html>
            `);
            printWin.document.close();
          } else {
            showToast("Trình duyệt đang chặn cửa sổ pop-up in PDF.", "warn");
          }
        });
      }

      const checkSvgHtml = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg>';

      // Copy report button
      const copyReportBtn = card.querySelector(".btn-copy-report");
      if (copyReportBtn) {
        const origHtml = copyReportBtn.innerHTML;
        copyReportBtn.addEventListener("click", async (e) => {
          e.stopPropagation();
          const activeTab = card.querySelector(".report-segment-tab.active");
          const isAudit = activeTab && activeTab.dataset.target === "audit";
          const textToCopy = isAudit ? auditLedgerMd : academicReportMd;
          await copyTextToClipboard(textToCopy || report);
          copyReportBtn.classList.add("copied");
          copyReportBtn.innerHTML = checkSvgHtml;
          showToast(isAudit ? "Đã sao chép Sổ cái Kiểm chứng" : "Đã sao chép Báo cáo Học thuật", "success", 2000);
          setTimeout(() => {
            copyReportBtn.classList.remove("copied");
            copyReportBtn.innerHTML = origHtml;
          }, 1600);
        });
      }

      // Copy primary answer button with checkmark swap + toast
      const copyBtn = card.querySelector(".btn-copy");
      if (copyBtn) {
        const origHtml = copyBtn.innerHTML;
        copyBtn.addEventListener("click", async () => {
          await copyTextToClipboard(mainAnswer);
          copyBtn.title = "Đã sao chép";
          copyBtn.classList.add("copied");
          copyBtn.innerHTML = checkSvgHtml;
          showToast("Đã sao chép câu trả lời", "success", 1900);
          setTimeout(() => {
            copyBtn.title = "Sao chép câu trả lời";
            copyBtn.classList.remove("copied");
            copyBtn.innerHTML = origHtml;
          }, 1800);
        });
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
            ${renderMarkdown(fallbackText, citations)}
          </div>
        </div>
      `;
      container.appendChild(fallbackCard);
      appendAnswerFigures(fallbackCard.querySelector(".chatbot-answer-body"), figures);
      fallbackCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }

  // ==================== 7. UPDATE SIDECAR EVIDENCE ====================
  function renderSidecarQuoteHtml(rawQuote) {
    const quoteStr = String(rawQuote || "").trim();
    if (!quoteStr) return "";
    const hasMath = /\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|(?<!\\)\$[^$\n]+?\$|\\\([\s\S]+?\\\)/.test(quoteStr);
    if (!hasMath) {
      return `“${escapeHtml(quoteStr)}”`;
    }
    const mathTokens = [];
    const renderPiece = (expr, displayMode) => {
      const idx = mathTokens.length;
      const cleaned = normalizeUnicodeMathForKatex((expr || "").trim());
      let html = "";
      if (typeof window !== "undefined" && window.katex && typeof window.katex.renderToString === "function") {
        try {
          html = window.katex.renderToString(cleaned, { displayMode, throwOnError: false });
          html = displayMode
            ? `<div class="ev-math-block">${html}</div>`
            : `<span class="ev-math-inline">${html}</span>`;
        } catch (_err) {
          html = "";
        }
      }
      if (!html) {
        html = displayMode
          ? `<div class="ev-math-block">${escapeHtml(cleaned)}</div>`
          : `<code class="mono-code">${escapeHtml(cleaned)}</code>`;
      }
      const tok = `@@EVMATH${idx}@@`;
      mathTokens.push({ tok, html });
      return tok;
    };
    let staged = quoteStr.replace(/\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]/g, (_m, d1, d2) => renderPiece(d1 || d2, true));
    staged = staged.replace(/(?<!\\)\$([^\$\n]+?)\$|\\\(([\s\S]+?)\\\)/g, (_m, i1, i2) => renderPiece(i1 || i2, false));
    // Also render bare LaTeX symbols in Vision equation legends (e.g. `\widehat{m}_t`, `\beta_1`, `\theta_t`, `\epsilon`)
    staged = staged.replace(
      /\\(?:widehat|widetilde|hat|tilde|bar|mathbf|mathcal|mathbb|sqrt|alpha|beta|gamma|delta|epsilon|varepsilon|theta|lambda|mu|sigma|tau|phi|psi|omega|nabla|partial)(?:\{[^{}]+\})*(?:[_^](?:\{[^{}]+\}|\\[a-zA-Z]+|[A-Za-z0-9]+))*/g,
      (bareSym) => renderPiece(bareSym, false)
    );
    let safe = escapeHtml(staged);
    mathTokens.forEach(({ tok, html }) => {
      safe = safe.replace(tok, () => html);
    });
    return safe;
  }

  function cleanDisplayDocTitle(rawTitle) {
    return String(rawTitle || "")
      .replace(/^(?:gemini|doc)_corpus_[a-f0-9]+_/i, "")
      .replace(/^(?:gemini|doc)_[a-f0-9]+_/i, "")
      .replace(/\.(?:pdf|md|txt)$/i, "")
      .replace(/_/g, " ")
      .trim();
  }

  function syncSidecarHeaderFromEvidence(evidence) {
    const sidecarDocTitle = document.getElementById("sidecarDocTitle");
    if (!sidecarDocTitle) return;
    if (evidence && evidence.length > 0) {
      const seenLabels = [];
      const seenKeys = new Set();
      for (const ev of evidence) {
        const docId = ev.document_id || ev.doc_id || ev.filename || "";
        const docObj = docId ? resolveTargetDocument(docId) : null;
        const rawTitle = (docObj && (docObj.title || docObj.name)) || ev.doc_title || ev.title || docId || "";
        const label = cleanDisplayDocTitle(rawTitle);
        const key = label.toLowerCase();
        if (label && !seenKeys.has(key)) {
          seenKeys.add(key);
          seenLabels.push(label);
        }
      }
      if (seenLabels.length >= 2) {
        const summaryTitle = seenLabels.length === 2
          ? `${seenLabels[0]} + ${seenLabels[1]}`
          : `${seenLabels[0]} + ${seenLabels[1]} (+${seenLabels.length - 2})`;
        sidecarDocTitle.textContent = summaryTitle;
        sidecarDocTitle.title = `Đối soát ${seenLabels.length} tài liệu: ${seenLabels.join(", ")}`;
        return;
      }
      if (seenLabels.length === 1) {
        const rawPage = Number(evidence[0].page ?? evidence[0].page_no);
        const pageSuffix = Number.isSafeInteger(rawPage) && rawPage > 0 ? ` • Trang ${rawPage}` : "";
        sidecarDocTitle.textContent = `${seenLabels[0]}${pageSuffix}`;
        sidecarDocTitle.title = `${seenLabels[0]}${pageSuffix}`;
        return;
      }
    }
    const selectedIds = Array.from(state.checkedDocIds || []);
    if (selectedIds.length === 1) {
      const docObj = resolveTargetDocument(selectedIds[0]);
      if (docObj) {
        const displayTitle = cleanDisplayDocTitle(docObj.title || docObj.name) || "Tài liệu học thuật";
        sidecarDocTitle.textContent = displayTitle;
        sidecarDocTitle.title = displayTitle;
        return;
      }
    } else if (selectedIds.length > 1) {
      const names = selectedIds
        .map(id => {
          const d = resolveTargetDocument(id);
          return d ? cleanDisplayDocTitle(d.title || d.name) : "";
        })
        .filter(Boolean);
      const multiLabel = names.length >= 2
        ? (names.length === 2 ? `${names[0]} + ${names[1]}` : `${names[0]} + ${names[1]} (+${names.length - 2})`)
        : `So sánh ${selectedIds.length} tài liệu`;
      sidecarDocTitle.textContent = multiLabel;
      sidecarDocTitle.title = names.length ? `Đang đối soát: ${names.join(", ")}` : `Đang đối soát ${selectedIds.length} tài liệu`;
    }
  }

  function matchFigureForEvidence(ev, figuresList) {
    const figs = Array.isArray(figuresList) ? figuresList : [];
    if (!figs.length || !ev) return null;
    const chunkId = String(ev.chunk_id || ev.source_unit_id || ev.unit_id || "");
    if (chunkId.startsWith("fig-")) {
      const figId = chunkId.split(":")[0];
      const exact = figs.find(f => f && f.figure_id === figId);
      if (exact) return buildFigureBoxPayload(exact);
    }
    const rawPage = Number(ev.page ?? ev.page_no);
    const quoteStr = String(ev.quote || ev.text || "").trim();
    const isFigQuote = /^(?:fig(?:ure)?\.?|hình(?:\s+vẽ)?|biểu\s+đồ|sơ\s+đồ)\s*[A-Z]?\d+/i.test(quoteStr)
      || /\b(?:illustrated\s+in|shown\s+in)\s+fig(?:ure)?\.?\s*[A-Z]?\d+/i.test(quoteStr);
    if (isFigQuote && Number.isSafeInteger(rawPage) && rawPage > 0) {
      const evDocKey = normalizeDocLookupKey(ev.document_id || ev.doc_id || ev.filename || "");
      const pageMatch = figs.find(f => {
        if (!f || Number(f.page) !== rawPage) return false;
        if (!evDocKey) return true;
        const fDocKey = normalizeDocLookupKey(f.document_id || f.document_name || "");
        return f.document_id === ev.document_id || !fDocKey || fDocKey === evDocKey || fDocKey.includes(evDocKey) || evDocKey.includes(fDocKey);
      });
      if (pageMatch) return buildFigureBoxPayload(pageMatch);
    }
    return null;
  }

  function updateSidecarEvidence(evidence, figures = []) {
    const safeEvidence = Array.isArray(evidence) ? evidence : [];
    const safeFigures = Array.isArray(figures) ? figures : [];
    state.activeEvidence = safeEvidence;
    state.activeFigures = safeFigures;
    evidenceCountBadge.textContent = `${safeEvidence.length} trích dẫn`;
    syncSidecarHeaderFromEvidence(safeEvidence);

    if (!safeEvidence.length) {
      sidecarEvidenceList.innerHTML = `
        <div class="empty-sidecar">
          <p>Không có trích dẫn trực tiếp nào cho câu hỏi này.</p>
        </div>
      `;
      return;
    }

    const uniqueDocs = new Set(safeEvidence.map(ev => ev.document_id || ev.doc_id || ev.filename || "").filter(Boolean));
    const showDocLabel = uniqueDocs.size > 1;

    sidecarEvidenceList.innerHTML = safeEvidence.map((ev, idx) => {
      const rawPage = parseInt(ev.page ?? ev.page_no, 10);
      const pageNum = Number.isSafeInteger(rawPage) && rawPage > 0 ? rawPage : null;
      const quoteStr = ev.quote || ev.text || '';
      const docId = ev.document_id || ev.doc_id || ev.filename || "";
      const docObj = docId ? resolveTargetDocument(docId) : null;
      const shortDocName = ((docObj && (docObj.title || docObj.name)) || docId || "")
        .replace(/^(?:gemini|doc)_[a-f0-9]+_/i, "")
        .replace(/\.(?:pdf|md|txt)$/i, "")
        .replace(/_/g, " ")
        .trim();
      let matchScore = 100;
      if (typeof ev.score === 'number' && !isNaN(ev.score)) {
        matchScore = Math.max(10, Math.min(100, Math.round(ev.score > 1 ? ev.score : ev.score * 100)));
      } else if (typeof ev.confidence_score === 'number' && !isNaN(ev.confidence_score)) {
        matchScore = Math.max(10, Math.min(100, Math.round(ev.confidence_score > 1 ? ev.confidence_score : ev.confidence_score * 100)));
      }
      const hasDisplayMath = /\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]/.test(quoteStr);
      const matchedFig = matchFigureForEvidence(ev, safeFigures);
      return `
        <div class="evidence-card-mono" data-idx="${idx}" title="Nhấn để mở trang PDF gốc và đánh dấu vị trí trích dẫn">
          <div class="ev-header">
            <div class="ev-header-left">
              <span class="ev-badge-mono">${matchScore}% Khớp</span>
              ${matchedFig ? `<span class="ev-doc-chip" style="background:#fffbeb;border-color:#fde68a;color:#b45309;">Khung ${escapeHtml(matchedFig.label || "Hình")}</span>` : ""}
              ${showDocLabel && shortDocName ? `<span class="ev-doc-chip" title="${escapeHtml(shortDocName)}">${escapeHtml(shortDocName.slice(0, 26))}</span>` : ""}
            </div>
            <span class="ev-page">${pageNum ? `Trang ${pageNum}` : "Chưa xác định trang"}</span>
          </div>
          <div class="ev-quote${hasDisplayMath ? " ev-quote-math" : ""}">${renderSidecarQuoteHtml(quoteStr)}</div>
        </div>
      `;
    }).join("");

    sidecarEvidenceList.querySelectorAll(".evidence-card-mono").forEach(card => {
      card.addEventListener("click", () => {
        const idx = Number(card.dataset.idx);
        const ev = safeEvidence[idx];
        if (!ev) return;
        const parsedPage = parseInt(ev.page ?? ev.page_no, 10);
        const pageNum = Number.isSafeInteger(parsedPage) && parsedPage > 0 ? parsedPage : 1;
        const docId = ev.document_id || ev.doc_id || ev.filename || state.selectedDocId || null;
        const regions = Array.isArray(ev.regions) && ev.regions.length
          ? ev.regions
          : (Array.isArray(ev.bbox) && ev.bbox.length >= 4 ? [{ page: pageNum, bbox: ev.bbox }] : []);
        const figureBox = matchFigureForEvidence(ev, safeFigures);
        jumpToPdfPage(pageNum, docId, ev.quote || ev.text || "", {
          exactDocument: false,
          regions,
          figureBox,
        });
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
    if ((targetTab === "reportViewTab" || targetTab === "evidenceTab") && Array.isArray(state.activeEvidence) && state.activeEvidence.length > 0) {
      syncSidecarHeaderFromEvidence(state.activeEvidence);
    }
  }

  // ==================== PDF.JS TEXT LAYER & EXACT CITATION HIGHLIGHT OVERLAY ====================
  let currentPdfDoc = null;
  let currentPdfUrl = null;
  let currentPdfPage = 1;
  let currentPdfScale = 1.0;
  let pdfAutoFitMode = true;
  let currentHighlightPhrase = null;
  let currentHighlightRegions = [];
  let currentFigureBox = null;
  let isPdfjsRendering = false;
  let pdfRenderJobCounter = 0;
  let activePdfCanvasTask = null;

  function computePdfFitWidthScale(page, containerEl) {
    const baseViewport = page.getViewport({ scale: 1.0 });
    const rawW = (containerEl && containerEl.clientWidth)
      || (sidecar && sidecar.clientWidth)
      || 480;
    const availW = Math.max(260, rawW - 28);
    const ratio = availW / Math.max(1, baseViewport.width);
    return Math.min(1.85, Math.max(0.55, Math.round(ratio * 100) / 100));
  }

  function syncPdfFitWidthButton() {
    const fitBtn = document.getElementById("pdfFitWidthBtn");
    if (fitBtn) fitBtn.classList.toggle("active", pdfAutoFitMode);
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

  function computeOverlayRectFromDescriptor(desc, viewport, scale) {
    if (!desc || !viewport) return null;
    const regionObj = desc.pdfjs_region && typeof desc.pdfjs_region === "object" ? desc.pdfjs_region : desc;
    const normBox = Array.isArray(regionObj.normalized_bbox) && regionObj.normalized_bbox.length >= 4
      ? regionObj.normalized_bbox
      : null;
    if (normBox) {
      const [nx0, ny0, nx1, ny1] = normBox.map(Number);
      if ([nx0, ny0, nx1, ny1].every(Number.isFinite) && nx1 > nx0 && ny1 > ny0) {
        return {
          left: nx0 * viewport.width,
          top: ny0 * viewport.height,
          width: (nx1 - nx0) * viewport.width,
          height: (ny1 - ny0) * viewport.height,
        };
      }
    }
    const rawBox = (Array.isArray(regionObj.visual_bbox) && regionObj.visual_bbox.length >= 4)
      ? regionObj.visual_bbox
      : ((Array.isArray(regionObj.bbox) && regionObj.bbox.length >= 4) ? regionObj.bbox : null);
    if (rawBox) {
      const [x0, y0, x1, y1] = rawBox.map(Number);
      if ([x0, y0, x1, y1].every(Number.isFinite) && x1 > x0 && y1 > y0) {
        const effScale = Number.isFinite(scale) && scale > 0 ? scale : 1.0;
        return {
          left: x0 * effScale,
          top: y0 * effScale,
          width: (x1 - x0) * effScale,
          height: (y1 - y0) * effScale,
        };
      }
    }
    return null;
  }

  function renderPdfRegionOverlays(highlightLayer, viewport, scale, regions = [], figureBox = null, textMatchedCount = 0) {
    if (!highlightLayer) return null;
    highlightLayer.innerHTML = "";
    let primaryOverlayEl = null;

    // 1. Prominent framed bounding box for extracted Figures
    if (figureBox) {
      const rect = computeOverlayRectFromDescriptor(figureBox, viewport, scale);
      if (rect) {
        const pad = 4;
        const frame = document.createElement("div");
        frame.className = "pdf-figure-frame";
        frame.style.left = `${Math.max(0, rect.left - pad)}px`;
        frame.style.top = `${Math.max(0, rect.top - pad)}px`;
        frame.style.width = `${Math.min(viewport.width, rect.width + pad * 2)}px`;
        frame.style.height = `${Math.min(viewport.height, rect.height + pad * 2)}px`;

        const badge = document.createElement("span");
        badge.className = "pdf-figure-frame-badge";
        badge.textContent = `Khung ảnh trích xuất · ${figureBox.label || "Figure"}`;
        frame.appendChild(badge);

        highlightLayer.appendChild(frame);
        primaryOverlayEl = frame;
      }
    }

    // 2. Coordinate-backed yellow highlight boxes when text-layer match is absent (e.g., equations/tables with bbox)
    if (Array.isArray(regions) && regions.length > 0 && textMatchedCount === 0) {
      for (const reg of regions) {
        if (!reg || (reg.page && Number(reg.page) !== currentPdfPage)) continue;
        const rect = computeOverlayRectFromDescriptor(reg, viewport, scale);
        if (!rect) continue;
        const box = document.createElement("div");
        box.className = "pdf-region-yellow-box";
        box.style.left = `${Math.max(0, rect.left - 2)}px`;
        box.style.top = `${Math.max(0, rect.top - 2)}px`;
        box.style.width = `${Math.min(viewport.width, rect.width + 4)}px`;
        box.style.height = `${Math.min(viewport.height, rect.height + 4)}px`;
        highlightLayer.appendChild(box);
        if (!primaryOverlayEl) primaryOverlayEl = box;
      }
    }

    return primaryOverlayEl;
  }

  async function renderPdfWithHighlight(docFileUrl, pageNo, highlightText = null, { regions = [], figureBox = null } = {}) {
    const pdfjsContainer = document.getElementById("pdfjsContainer");
    const pdfjsToolbar = document.getElementById("pdfjsToolbar");
    const pdfWrapper = document.getElementById("pdfFrameWrapper");
    const mdViewer = document.getElementById("docMdViewer");
    const canvas = document.getElementById("pdfCanvas");
    const pageWrapper = document.getElementById("pdfPageWrapper");
    const highlightLayer = document.getElementById("pdfHighlightLayer");
    const textLayerDiv = document.getElementById("pdfTextLayer");

    if (typeof window.pdfjsLib === "undefined" || !canvas || !textLayerDiv) {
      console.warn("PDF.js library not ready, falling back to native iframe");
      if (pdfjsContainer) pdfjsContainer.style.display = "none";
      if (pdfjsToolbar) pdfjsToolbar.style.display = "none";
      if (pdfWrapper) pdfWrapper.style.display = "block";
      return false;
    }

    const myJobId = ++pdfRenderJobCounter;
    if (activePdfCanvasTask && typeof activePdfCanvasTask.cancel === "function") {
      try { activePdfCanvasTask.cancel(); } catch (_) {}
      activePdfCanvasTask = null;
    }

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

      let pdfDocToUse = currentPdfDoc;
      if (currentPdfUrl !== docFileUrl || !pdfDocToUse) {
        const initCtx = canvas.getContext("2d");
        if (initCtx) initCtx.clearRect(0, 0, canvas.width, canvas.height);
        textLayerDiv.innerHTML = "";
        if (highlightLayer) highlightLayer.innerHTML = "";
        currentPdfDoc = null;

        const loadedDoc = await window.pdfjsLib.getDocument(docFileUrl).promise;
        if (myJobId !== pdfRenderJobCounter) return true;
        currentPdfUrl = docFileUrl;
        currentPdfDoc = loadedDoc;
        pdfDocToUse = loadedDoc;
      }

      const targetPage = Math.min(Math.max(1, parseInt(pageNo, 10) || 1), pdfDocToUse.numPages);
      const page = await pdfDocToUse.getPage(targetPage);
      if (myJobId !== pdfRenderJobCounter) return true;

      currentPdfPage = targetPage;
      currentHighlightPhrase = highlightText;
      currentHighlightRegions = Array.isArray(regions) ? regions : [];
      currentFigureBox = figureBox || null;
      if (pdfjsContainer) pdfjsContainer.style.display = "block";
      if (pdfAutoFitMode) {
        currentPdfScale = computePdfFitWidthScale(page, pdfjsContainer);
      }
      syncPdfFitWidthButton();
      const viewport = page.getViewport({ scale: currentPdfScale });

      const ctx = canvas.getContext("2d");
      canvas.width = viewport.width;
      canvas.height = viewport.height;
      if (pageWrapper) {
        pageWrapper.style.width = `${viewport.width}px`;
        pageWrapper.style.height = `${viewport.height}px`;
        pageWrapper.style.setProperty("--scale-factor", String(currentPdfScale));
      }
      if (highlightLayer) {
        highlightLayer.innerHTML = "";
        highlightLayer.style.width = `${viewport.width}px`;
        highlightLayer.style.height = `${viewport.height}px`;
      }

      textLayerDiv.innerHTML = "";
      textLayerDiv.style.width = `${viewport.width}px`;
      textLayerDiv.style.height = `${viewport.height}px`;
      textLayerDiv.style.setProperty("--scale-factor", String(currentPdfScale));

      // 1. Render canvas with cancellation guard
      activePdfCanvasTask = page.render({ canvasContext: ctx, viewport });
      await activePdfCanvasTask.promise;
      activePdfCanvasTask = null;
      if (myJobId !== pdfRenderJobCounter) return true;

      // 2. Render text layer
      const textContent = await page.getTextContent();
      if (myJobId !== pdfRenderJobCounter) return true;

      if (window.pdfjsLib.renderTextLayer) {
        textLayerDiv.innerHTML = "";
        await window.pdfjsLib.renderTextLayer({
          textContentSource: textContent,
          container: textLayerDiv,
          viewport: viewport,
          textDivs: []
        }).promise;
      }
      if (myJobId !== pdfRenderJobCounter) return true;

      // 3. Apply precision warm yellow highlight on matching text/table/equation spans
      const { matchedCount, firstMatchedSpan } = applyYellowHighlightOnTextLayer(textLayerDiv, highlightText);

      // 4. Render coordinate overlays (framed box for Figures + fallback yellow region boxes)
      const primaryOverlayEl = renderPdfRegionOverlays(
        highlightLayer,
        viewport,
        currentPdfScale,
        currentHighlightRegions,
        currentFigureBox,
        matchedCount
      );

      // Show PDF.js view and ensure native iframe stays hidden
      if (pdfWrapper) pdfWrapper.style.display = "none";
      if (pdfjsContainer) pdfjsContainer.style.display = "block";
      if (pdfjsToolbar) pdfjsToolbar.style.display = "flex";

      // Update toolbar page indicator
      const pageInd = document.getElementById("pdfPageIndicator");
      if (pageInd) pageInd.textContent = `Trang ${currentPdfPage} / ${pdfDocToUse.numPages}`;
      const zoomInd = document.getElementById("pdfZoomIndicator");
      if (zoomInd) zoomInd.textContent = `${Math.round(currentPdfScale * 100)}%`;

      // Smoothly scroll to the framed figure (priority) or highlighted yellow text span
      const scrollTarget = primaryOverlayEl || firstMatchedSpan;
      if (scrollTarget) {
        setTimeout(() => {
          try {
            scrollTarget.scrollIntoView({ behavior: "smooth", block: "center", inline: "nearest" });
          } catch (_) {}
        }, 80);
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

  function normPdfHighlightString(input) {
    let s = String(input || "")
      .replace(/ﬁ/g, "fi")
      .replace(/ﬂ/g, "fl")
      .replace(/ﬀ/g, "ff")
      .replace(/ﬃ/g, "ffi")
      .replace(/ﬄ/g, "ffl")
      .replace(/þ/g, "+")
      .replace(/[−–—]/g, "-")
      .replace(/[“”«»]/g, '"')
      .replace(/[‘’]/g, "'");
    if (typeof removeDiacritics === "function") {
      s = removeDiacritics(s);
    }
    return s
      .toLowerCase()
      .replace(/([a-z0-9])-\s+([a-z])/g, "$1$2")
      .replace(/[\r\n\t]+/g, " ")
      .replace(/\s+/g, " ")
      .trim();
  }

  function applyYellowHighlightOnTextLayer(textLayerDiv, highlightText) {
    if (!highlightText || !textLayerDiv) return { matchedCount: 0, firstMatchedSpan: null };
    const spans = Array.from(textLayerDiv.querySelectorAll("span"));
    if (!spans.length) return { matchedCount: 0, firstMatchedSpan: null };

    const rawQuote = String(highlightText).trim().replace(/^[“"']+|[”"']+$/g, "").trim();
    if (!rawQuote) return { matchedCount: 0, firstMatchedSpan: null };

    const highlighted = new Set();
    let firstMatchedSpan = null;
    const markSpan = (sp) => {
      if (!sp) return;
      sp.classList.add("pdf-highlight-match");
      highlighted.add(sp);
      if (!firstMatchedSpan) firstMatchedSpan = sp;
    };

    const pdfScale = Math.max(
      0.5,
      parseFloat(textLayerDiv.style?.getPropertyValue?.("--scale-factor") || "") ||
        (typeof currentPdfScale === "number" ? currentPdfScale : 1.0) ||
        1.0
    );
    const sameLineTol = Math.max(4.5, 6.4 * pdfScale);
    const paraGapLimit = Math.max(16, 22 * pdfScale);

    // Helper: group textLayer spans into visual horizontal lines (scale-aware for table rows & equations)
    const buildVisualLines = () => {
      const items = spans
        .map(sp => {
          const t = (sp.textContent || "").trim();
          const topVal = parseFloat(sp.style.top || "0") || sp.offsetTop || 0;
          const leftVal = parseFloat(sp.style.left || "0") || sp.offsetLeft || 0;
          return { span: sp, text: t, norm: normPdfHighlightString(t), top: topVal, left: leftVal };
        })
        .filter(it => it.norm.length > 0);
      items.sort((a, b) => (a.top - b.top) || (a.left - b.left));
      const lines = [];
      for (const it of items) {
        let bestLine = null;
        let bestDist = Infinity;
        for (let li = lines.length - 1; li >= Math.max(0, lines.length - 4); li--) {
          const d = Math.abs(lines[li].top - it.top);
          if (d <= sameLineTol && d < bestDist) {
            bestDist = d;
            bestLine = lines[li];
          }
        }
        if (bestLine) {
          bestLine.items.push(it);
          // Anchor line baseline using longer prose/token spans so isolated sub/superscripts don't skew `top`
          if (it.text.length >= 3) {
            bestLine.anchorTops.push(it.top);
            bestLine.anchorTops.sort((x, y) => x - y);
            bestLine.top = bestLine.anchorTops[Math.floor(bestLine.anchorTops.length / 2)];
          }
        } else {
          lines.push({ top: it.top, anchorTops: [it.top], items: [it] });
        }
      }
      lines.sort((a, b) => a.top - b.top);
      lines.forEach(ln => {
        ln.items.sort((a, b) => a.left - b.left);
        ln.text = ln.items.map(x => x.norm).join(" ");
      });
      return lines;
    };

    // MODE B: Markdown pipe-table row matching (e.g. `| BioASQ 4b | S | 20.01 | 27.33 | ... |`)
    if (/^\s*\|.+\|\s*$/m.test(rawQuote) || (rawQuote.includes("|") && rawQuote.split("|").length >= 4)) {
      const cells = rawQuote
        .split("|")
        .map(c => normPdfHighlightString(c))
        .filter(c => c && !/^[:\-\s]+$/.test(c));
      const numericCells = [];
      const textCells = [];
      for (const c of cells) {
        const nums = c.match(/\d+(?:\.\d+)?%?/g) || [];
        nums.forEach(n => { if (n.length >= 2) numericCells.push(n); });
        if (!nums.length && c.length >= 2 && !/^(col_\d+|datasets?|metrics?)$/.test(c)) {
          textCells.push(c);
        }
      }
      const uniqueNums = Array.from(new Set(numericCells));
      const uniqueTexts = Array.from(new Set(textCells));
      if (uniqueNums.length >= 2 || (uniqueNums.length >= 1 && uniqueTexts.length >= 1)) {
        const lines = buildVisualLines();
        let bestLine = null;
        let bestScore = 0;
        for (const ln of lines) {
          let score = 0;
          let hits = 0;
          for (const n of uniqueNums) {
            if (ln.text.includes(n)) { score += 2.5; hits += 1; }
          }
          for (const t of uniqueTexts) {
            if (ln.text.includes(t)) { score += 1.5; hits += 1; }
          }
          if (hits >= 2 && score > bestScore) {
            bestScore = score;
            bestLine = ln;
          }
        }
        if (bestLine && bestScore >= 3.5) {
          bestLine.items.forEach(it => markSpan(it.span));
          return { matchedCount: highlighted.size, firstMatchedSpan };
        }
      }
    }

    // MODE A: Contiguous exact / multi-anchor prose passage match on normalized page text
    let fullNorm = "";
    const spanRanges = [];
    for (const sp of spans) {
      const rawTxt = sp.textContent || "";
      if (!rawTxt.trim()) continue;
      let piece = normPdfHighlightString(rawTxt);
      if (!piece) continue;
      // Join hyphenated line-ends across consecutive spans (`pre-` + `trained` -> `pretrained`)
      if (fullNorm.endsWith("-") && /^[a-z]/.test(piece)) {
        fullNorm = fullNorm.slice(0, -1);
      } else if (fullNorm.length > 0) {
        fullNorm += " ";
      }
      const start = fullNorm.length;
      fullNorm += piece;
      spanRanges.push({ span: sp, start, end: fullNorm.length, norm: piece });
    }

    const highlightRange = (startIdx, endIdx) => {
      for (const r of spanRanges) {
        if (r.end > startIdx && r.start < endIdx) {
          markSpan(r.span);
        }
      }
    };

    const normQuoteFull = normPdfHighlightString(
      rawQuote.replace(/\$\$[\s\S]*?\$\$/g, " ").replace(/\|/g, " ")
    ).replace(/^[:;,\s]+|[:;,\s]+$/g, "").trim();
    const isMathQuote = rawQuote.includes("$$") || /\\[a-z]+/i.test(rawQuote);
    if (normQuoteFull.length >= 12) {
      // A1: Try exact match of the full quote or its individual sentences
      const candidatePhrases = [normQuoteFull];
      const sentSplit = normQuoteFull.split(/(?<=[.!?])\s+/).filter(s => s.length >= 14);
      if (sentSplit.length > 1) candidatePhrases.push(...sentSplit);

      let exactHit = false;
      for (const phrase of candidatePhrases) {
        const idx = fullNorm.indexOf(phrase);
        if (idx !== -1) {
          highlightRange(idx, idx + phrase.length);
          exactHit = true;
          if (phrase === normQuoteFull) break;
        }
      }
      if (exactHit && highlighted.size > 0) {
        // When an equation quote's label matched verbatim on one visual line (e.g. `(Compute bias-corrected first moment estimate)`),
        // expand the highlight across that same single visual line so the formula beside the label is highlighted too.
        if (isMathQuote && firstMatchedSpan) {
          const lines = buildVisualLines();
          const matchedLine = lines.find(ln => ln.items.some(it => highlighted.has(it.span)));
          if (matchedLine) {
            matchedLine.items.forEach(it => markSpan(it.span));
          }
        }
        return { matchedCount: highlighted.size, firstMatchedSpan };
      }

      // A2: Sliding 4-word shingle anchor clustering (handles minor OCR/ligature/linebreak drift)
      const qWords = normQuoteFull
        .split(/\s+/)
        .map(w => w.replace(/^[:;,()[\]]+|[:;,()[\]]+$/g, ""))
        .filter(Boolean);
      if (qWords.length >= 4) {
        const hitPositions = [];
        const step = qWords.length > 18 ? 2 : 1;
        for (let i = 0; i <= qWords.length - 4; i += step) {
          const shingle = qWords.slice(i, i + 4).join(" ");
          if (shingle.length < 14) continue;
          const pos = fullNorm.indexOf(shingle);
          if (pos !== -1) {
            hitPositions.push({ start: pos, end: pos + shingle.length });
          }
        }
        if (hitPositions.length >= 1) {
          hitPositions.sort((a, b) => a.start - b.start);
          const maxSpanLen = Math.max(normQuoteFull.length * 1.5, 260);
          let bestCluster = [hitPositions[0]];
          for (let i = 0; i < hitPositions.length; i++) {
            const cluster = [hitPositions[i]];
            for (let j = i + 1; j < hitPositions.length; j++) {
              if (hitPositions[j].end - hitPositions[i].start <= maxSpanLen) {
                cluster.push(hitPositions[j]);
              } else {
                break;
              }
            }
            if (cluster.length > bestCluster.length) {
              bestCluster = cluster;
            }
          }
          const cStart = bestCluster[0].start;
          const cEnd = bestCluster[bestCluster.length - 1].end;
          highlightRange(cStart, cEnd);
          if (highlighted.size > 0) {
            return { matchedCount: highlighted.size, firstMatchedSpan };
          }
        }
      }
    }

    // MODE C: Precision Vision LaTeX equation / algorithm / hyperparameter line matching
    // Matches numeric literals, Unicode Greek/math symbols translated from LaTeX, equation numbers,
    // and descriptive prose terms on 1-line or tight adjacent 2-line windows (never crossing paragraph gaps).
    if (isMathQuote) {
      const eqNumMatch = rawQuote.match(/\(\s*(\d{1,2})\s*\)/);
      const eqNumTok = eqNumMatch ? `(${eqNumMatch[1]})` : null;

      // 1. High-precision numeric anchors (e.g. `0.001`, `0.9`, `0.999`, `10`)
      const rawNums = Array.from(new Set(
        (rawQuote.match(/\b\d+\.\d+%?|\b\d{2,}%?/g) || [])
      ));

      // 2. Map LaTeX Greek letters & operators -> actual Unicode glyphs present in PDF text layers
      const latexToGlyphs = [
        [/\\alpha\b/i, ["α"]],
        [/\\beta\b/i, ["β"]],
        [/\\gamma\b/i, ["γ"]],
        [/\\delta\b/i, ["δ", "∆", "Δ"]],
        [/\\(?:var)?epsilon\b/i, ["ϵ", "ε"]],
        [/\\theta\b/i, ["θ"]],
        [/\\lambda\b/i, ["λ"]],
        [/\\mu\b/i, ["μ"]],
        [/\\sigma\b/i, ["σ", "Σ"]],
        [/\\eta\b/i, ["η"]],
        [/\\rho\b/i, ["ρ"]],
        [/\\tau\b/i, ["τ"]],
        [/\\(?:var)?phi\b/i, ["φ", "ϕ"]],
        [/\\psi\b/i, ["ψ"]],
        [/\\omega\b/i, ["ω", "Ω"]],
        [/\\pi\b/i, ["π"]],
        [/\\leftarrow\b/i, ["←"]],
        [/\\rightarrow\b/i, ["→"]],
        [/\\sqrt\b/i, ["√"]],
        [/\\nabla\b/i, ["∇"]],
        [/\\sum\b/i, ["∑"]],
        [/\\prod\b/i, ["∏"]],
      ];
      const mathGlyphGroups = [];
      for (const [rx, glyphs] of latexToGlyphs) {
        if (rx.test(rawQuote)) mathGlyphGroups.push(glyphs);
      }
      // Also detect direct subscripted indices like `\beta_1` vs `\beta_2`
      const hasSub1 = /\\beta_\{?1\}?|first\b/i.test(rawQuote);
      const hasSub2 = /\\beta_\{?2\}?|second\b/i.test(rawQuote);

      // 3. Meaningful prose keywords from label BEFORE/OUTSIDE `$$...$$` (keeps `update`, `parameter`, `default`, etc.)
      const latexStop = new Set([
        "text", "mathrm", "frac", "left", "right", "mathcal", "mathbb", "mathbf", "widehat", "widetilde",
        "leftarrow", "rightarrow", "cdot", "sqrt", "sum", "prod", "begin", "end", "aligned", "quad", "qquad",
        "the", "and", "for", "with", "from", "that", "this", "rule", "formula", "equation", "function",
      ]);
      const proseOnly = rawQuote.replace(/\$\$[\s\S]*?\$\$/g, " ");
      const proseKeywords = Array.from(new Set(
        (normPdfHighlightString(proseOnly).match(/[a-z]{3,}/g) || [])
          .filter(w => !latexStop.has(w))
      ));

      const lines = buildVisualLines();
      const rawLineTexts = lines.map(ln => ln.items.map(x => x.text).join(" "));
      const scoreWindow = (winLines, winRawTexts) => {
        const joinedNorm = winLines.map(l => l.text).join(" ");
        const compactNorm = joinedNorm.replace(/(\d)\s*\.\s*(\d)/g, "$1.$2");
        const joinedRaw = winRawTexts.join(" ");
        let score = 0;
        let anchorHits = 0;

        if (eqNumTok && joinedNorm.includes(eqNumTok)) {
          score += 4.5;
          anchorHits += 2;
        }
        for (const num of rawNums) {
          if (compactNorm.includes(num)) {
            score += num.includes(".") ? 3.2 : 1.4;
            anchorHits += 1;
          }
        }
        for (const glyphs of mathGlyphGroups) {
          if (glyphs.some(g => joinedRaw.includes(g))) {
            score += (glyphs[0] === "√" || glyphs[0] === "∑" || glyphs[0] === "∏") ? 1.8 : 1.25;
            anchorHits += 1;
          }
        }
        if (/[=←∇√∑∏]/.test(joinedRaw)) {
          score += 0.6;
        }
        for (const kw of proseKeywords) {
          const stem = kw.length >= 6 ? kw.slice(0, kw.length - 1) : kw;
          if (joinedNorm.includes(kw) || (stem.length >= 5 && joinedNorm.includes(stem))) {
            score += 1.8;
            anchorHits += 1;
          }
        }
        // Subtle tie-breaker for β_1 vs β_2 lines
        if (hasSub1 && !hasSub2 && /β\s*t?\s*1|first/i.test(joinedRaw)) score += 0.8;
        if (hasSub2 && !hasSub1 && /β\s*t?\s*2|second/i.test(joinedRaw)) score += 0.8;
        return { score, anchorHits };
      };

      const isMultilineLatex = /\\begin\{aligned\}|\\\\/.test(rawQuote);
      const maxWin = isMultilineLatex ? 3 : 2;
      let bestSingle = null;
      let bestSingleScore = 0;
      let bestSingleHits = 0;
      let bestMulti = null;
      let bestMultiScore = 0;
      let bestMultiHits = 0;

      for (let i = 0; i < lines.length; i++) {
        // Always evaluate tight 1-line candidate first
        const r1 = scoreWindow([lines[i]], [rawLineTexts[i]]);
        if (r1.anchorHits >= 2 && r1.score > bestSingleScore) {
          bestSingleScore = r1.score;
          bestSingleHits = r1.anchorHits;
          bestSingle = [lines[i]];
        }
        // Evaluate adjacent multi-line window ONLY when lines are tightly stacked (scale-aware, no paragraph break!)
        for (let winLen = 2; winLen <= maxWin && i + winLen <= lines.length; winLen++) {
          const sliceLines = lines.slice(i, i + winLen);
          let hasParaGap = false;
          for (let g = 1; g < sliceLines.length; g++) {
            if (sliceLines[g].top - sliceLines[g - 1].top > paraGapLimit) {
              hasParaGap = true;
              break;
            }
          }
          if (hasParaGap) break;
          const rM = scoreWindow(sliceLines, rawLineTexts.slice(i, i + winLen));
          if (rM.anchorHits >= 2 && rM.score > bestMultiScore) {
            bestMultiScore = rM.score;
            bestMultiHits = rM.anchorHits;
            bestMulti = sliceLines;
          }
        }
      }

      // Prefer 1-line surgical highlight unless a tight 2-line window meaningfully adds new anchors (>= +30%)
      let chosenBand = null;
      if (bestSingle && bestSingleScore >= 3.0) {
        if (bestMulti && bestMultiScore > bestSingleScore * 1.30 && bestMultiHits > bestSingleHits) {
          chosenBand = bestMulti;
        } else {
          chosenBand = bestSingle;
        }
      } else if (bestMulti && bestMultiScore >= 3.2) {
        chosenBand = bestMulti;
      }

      if (chosenBand) {
        // Trim unrelated leading/trailing sentences on inline prose lines (e.g. `... g_t. Good default ... 10^-8. All operations...`)
        const bandItems = chosenBand.flatMap(ln => ln.items);
        const isSentenceEndSpan = (idx) => {
          const txt = (bandItems[idx]?.text || "").trim();
          const nextTxt = (bandItems[idx + 1]?.text || "").trim();
          if (!txt) return false;
          if (!/[.!?]$/.test(txt)) return false;
          // Ignore decimal points (`0.`), abbreviations (`e.g.`, `al.`, `Fig.`, `Eq.`), or ellipses
          if (/\d\.$/.test(txt) && /^\d/.test(nextTxt)) return false;
          if (txt === "." && idx > 0 && /^\d+$/.test((bandItems[idx - 1]?.text || "").trim()) && /^\d/.test(nextTxt)) return false;
          if (/(?:e\.g|i\.e|al|vs|eq|fig|sec|ref|dr|no)\.$/i.test(txt)) return false;
          return !nextTxt || /^[A-ZÀ-Ỹ]/.test(nextTxt);
        };
        const isAnchorItem = (idx) => {
          const it = bandItems[idx];
          if (!it) return false;
          const winCompact = bandItems
            .slice(Math.max(0, idx - 1), Math.min(bandItems.length, idx + 2))
            .map(x => x.norm)
            .join(" ")
            .replace(/(\d)\s*\.\s*(\d)/g, "$1.$2");
          if (eqNumTok && it.norm.includes(eqNumTok)) return true;
          for (const num of rawNums) {
            if (it.norm.includes(num) || (num.includes(".") && winCompact.includes(num) && /[\d.]/.test(it.text))) return true;
          }
          for (const glyphs of mathGlyphGroups) {
            if (glyphs.some(g => it.text.includes(g))) return true;
          }
          for (const kw of proseKeywords) {
            const stem = kw.length >= 6 ? kw.slice(0, kw.length - 1) : kw;
            if (it.norm.includes(kw) || (stem.length >= 5 && it.norm.includes(stem))) return true;
          }
          return false;
        };

        let firstAnchor = -1;
        let lastAnchor = -1;
        for (let k = 0; k < bandItems.length; k++) {
          if (isAnchorItem(k)) {
            if (firstAnchor === -1) firstAnchor = k;
            lastAnchor = k;
          }
        }
        let trimStart = 0;
        let trimEnd = bandItems.length - 1;
        if (firstAnchor !== -1 && lastAnchor !== -1) {
          // Walk back from firstAnchor to right after the preceding sentence-ending period (if any)
          for (let k = firstAnchor - 1; k >= 0; k--) {
            if (isSentenceEndSpan(k)) {
              trimStart = k + 1;
              break;
            }
          }
          // Walk forward from lastAnchor to the sentence-ending period closing this sentence (if any)
          for (let k = lastAnchor; k < bandItems.length; k++) {
            if (isSentenceEndSpan(k)) {
              trimEnd = k;
              break;
            }
          }
        }
        for (let k = trimStart; k <= trimEnd; k++) {
          markSpan(bandItems[k].span);
        }
        return { matchedCount: highlighted.size, firstMatchedSpan };
      }
    }

    // MODE D: Contiguous high-overlap token cluster fallback (keeps numbers & acronyms, never scatters highlights)
    const stopWords = new Set([
      "cua", "cho", "cac", "khi", "voi", "mot", "nhu", "nay", "nhung", "trong", "duoc",
      "theo", "tren", "duoi", "hoac", "nhieu", "hon", "cung", "can", "the", "and", "for",
      "with", "that", "this", "from", "are", "was", "were", "have", "has", "had"
    ]);
    const targetTokens = new Set(
      normQuoteFull
        .split(/[^a-z0-9.%_-]+/)
        .filter(w => (w.length >= 3 || /^\d+(?:\.\d+)?%?$/.test(w)) && !stopWords.has(w))
    );
    if (!targetTokens.size) return { matchedCount: 0, firstMatchedSpan: null };

    const spanTokenSets = spanRanges.map(r => {
      const toks = r.norm
        .split(/[^a-z0-9.%_-]+/)
        .filter(w => (w.length >= 3 || /^\d+(?:\.\d+)?%?$/.test(w)) && !stopWords.has(w));
      const matched = toks.filter(t => targetTokens.has(t));
      return { span: r.span, matched, total: toks.length };
    });

    let bestWin = null;
    let bestWinScore = 0;
    const winLimit = Math.min(10, spanTokenSets.length);
    for (let i = 0; i < spanTokenSets.length; i++) {
      if (!spanTokenSets[i].matched.length) continue;
      const seen = new Set();
      let lastHit = i;
      for (let j = i; j < Math.min(spanTokenSets.length, i + winLimit); j++) {
        if (spanTokenSets[j].matched.length) {
          spanTokenSets[j].matched.forEach(t => seen.add(t));
          lastHit = j;
        }
        const spanLen = lastHit - i + 1;
        const density = seen.size / Math.max(1, spanLen * 0.6);
        const score = seen.size * 2 + density;
        if (seen.size >= 2 && score > bestWinScore) {
          bestWinScore = score;
          bestWin = [i, lastHit];
        }
      }
    }
    if (bestWin) {
      for (let k = bestWin[0]; k <= bestWin[1]; k++) {
        if (spanTokenSets[k].matched.length || (k > bestWin[0] && k < bestWin[1])) {
          markSpan(spanTokenSets[k].span);
        }
      }
    }

    return { matchedCount: highlighted.size, firstMatchedSpan };
  }

  // Bind PDF.js Toolbar Controls
  const prevBtn = document.getElementById("pdfPrevPageBtn");
  if (prevBtn) {
    prevBtn.addEventListener("click", () => {
      if (currentPdfDoc && currentPdfPage > 1) {
        renderPdfWithHighlight(currentPdfUrl, currentPdfPage - 1, null, { regions: [], figureBox: null });
      }
    });
  }
  const nextBtn = document.getElementById("pdfNextPageBtn");
  if (nextBtn) {
    nextBtn.addEventListener("click", () => {
      if (currentPdfDoc && currentPdfPage < currentPdfDoc.numPages) {
        renderPdfWithHighlight(currentPdfUrl, currentPdfPage + 1, null, { regions: [], figureBox: null });
      }
    });
  }
  const fitWidthBtn = document.getElementById("pdfFitWidthBtn");
  if (fitWidthBtn) {
    fitWidthBtn.addEventListener("click", () => {
      pdfAutoFitMode = true;
      syncPdfFitWidthButton();
      if (currentPdfDoc && currentPdfUrl) {
        renderPdfWithHighlight(currentPdfUrl, currentPdfPage, currentHighlightPhrase, {
          regions: currentHighlightRegions,
          figureBox: currentFigureBox,
        });
      }
    });
  }
  const zoomInBtn = document.getElementById("pdfZoomInBtn");
  if (zoomInBtn) {
    zoomInBtn.addEventListener("click", () => {
      if (currentPdfDoc && currentPdfScale < 2.5) {
        pdfAutoFitMode = false;
        syncPdfFitWidthButton();
        currentPdfScale = Math.min(2.5, Math.round((currentPdfScale + 0.15) * 100) / 100);
        renderPdfWithHighlight(currentPdfUrl, currentPdfPage, currentHighlightPhrase, {
          regions: currentHighlightRegions,
          figureBox: currentFigureBox,
        });
      }
    });
  }
  const zoomOutBtn = document.getElementById("pdfZoomOutBtn");
  if (zoomOutBtn) {
    zoomOutBtn.addEventListener("click", () => {
      if (currentPdfDoc && currentPdfScale > 0.55) {
        pdfAutoFitMode = false;
        syncPdfFitWidthButton();
        currentPdfScale = Math.max(0.55, Math.round((currentPdfScale - 0.15) * 100) / 100);
        renderPdfWithHighlight(currentPdfUrl, currentPdfPage, currentHighlightPhrase, {
          regions: currentHighlightRegions,
          figureBox: currentFigureBox,
        });
      }
    });
  }

  // ==================== JUMP TO EXACT PDF PAGE ====================
  async function jumpToPdfPage(pageNo = 1, docId = null, highlightText = null, { exactDocument = false, regions = [], figureBox = null } = {}) {
    let targetDoc = docId
      ? (state.documents.find(doc => doc.id === docId) || resolveTargetDocument(docId))
      : resolveTargetDocument(null);
    if (!targetDoc) {
      await loadDocuments();
      targetDoc = docId
        ? (state.documents.find(doc => doc.id === docId) || resolveTargetDocument(docId))
        : resolveTargetDocument(null);
    }
    if (!targetDoc) return;

    openSidecar();
    switchSidecarTab("pdfViewerTab");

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
      const externalUrl = exactDocument ? docFileUrl : (targetDoc.source_url || docFileUrl);
      openExtBtn.href = `${externalUrl}#page=${p}`;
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

    // Attempt interactive PDF.js rendering with Warm Yellow Highlight & Figure Bounding Frame
    const renderedPdfjs = await renderPdfWithHighlight(docFileUrl, p, highlightText, { regions, figureBox });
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

  async function viewDocumentInSidecar(docId) {
    let doc = resolveTargetDocument(docId);
    if (!doc) {
      doc = { id: docId, name: docId };
    }
    state.selectedDocId = doc.id;

    const sidecarDocTitle = document.getElementById("sidecarDocTitle");
    if (sidecarDocTitle) {
      const displayTitle = doc.title || doc.name || "Tài liệu học thuật";
      sidecarDocTitle.textContent = displayTitle;
      sidecarDocTitle.title = displayTitle;
    }

    const docFileUrl = `/api/documents/${encodeURIComponent(doc.id)}/file`;
    const docNameLow = (doc.name || "").toLowerCase();
    const docPathLow = (doc.path || "").toLowerCase();
    const hasPdf = Boolean(doc.has_pdf || doc.doc_type === "pdf" || docNameLow.endsWith(".pdf") || docPathLow.endsWith(".pdf"));

    // Download button: ONLY show if real PDF exists
    const downloadBtn = document.getElementById("downloadDocBtn");
    if (downloadBtn) {
      if (hasPdf) {
        downloadBtn.href = docFileUrl;
        downloadBtn.download = doc.name || "academic_paper.pdf";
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
      tabPdfLabel.textContent = hasPdf ? "Bài Báo PDF Gốc" : "Hồ Sơ & Tham Chiếu Gốc";
    }

    const pdfWrapper = document.getElementById("pdfFrameWrapper");
    const mdViewer = document.getElementById("docMdViewer");
    const pdfjsContainer = document.getElementById("pdfjsContainer");
    const pdfjsToolbar = document.getElementById("pdfjsToolbar");

    // Increment render job counter to cancel any in-flight PDF.js highlight render
    pdfRenderJobCounter++;
    if (activePdfCanvasTask && typeof activePdfCanvasTask.cancel === "function") {
      try { activePdfCanvasTask.cancel(); } catch (_) {}
      activePdfCanvasTask = null;
    }

    openSidecar();
    switchSidecarTab("pdfViewerTab");

    if (hasPdf) {
      if (mdViewer) mdViewer.style.display = "none";
      const renderedPdfjs = await renderPdfWithHighlight(docFileUrl, 1, null, { regions: [], figureBox: null });
      if (renderedPdfjs) {
        if (pdfWrapper) pdfWrapper.style.display = "none";
        if (pdfFrame && pdfFrame.src !== "about:blank") pdfFrame.src = "about:blank";
        return;
      }

      // Fallback to native Chromium iframe ONLY if PDF.js is unavailable
      if (pdfjsContainer) pdfjsContainer.style.display = "none";
      if (pdfjsToolbar) pdfjsToolbar.style.display = "none";
      if (pdfWrapper) pdfWrapper.style.display = "block";
      if (pdfFrame) {
        pdfFrame.src = `${docFileUrl}#page=1`;
      }
    } else {
      if (pdfjsContainer) pdfjsContainer.style.display = "none";
      if (pdfjsToolbar) pdfjsToolbar.style.display = "none";
      if (pdfWrapper) pdfWrapper.style.display = "none";
      if (pdfFrame && pdfFrame.src !== "about:blank") pdfFrame.src = "about:blank";
      if (mdViewer) {
        mdViewer.style.display = "block";
        const titleStr = doc.title || doc.name || "Tài liệu học thuật";
        const authorsStr = (doc.authors && doc.authors.length) ? (Array.isArray(doc.authors) ? doc.authors.join(", ") : doc.authors) : "Nhóm nghiên cứu";
        const sourceStr = doc.source || "Kho Lưu Trữ Học Thuật Quốc Tế";
        const sourceUrl = doc.source_url || "";
        const yearStr = doc.year || 2024;
        const abstractStr = doc.abstract || "";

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

    openSidecar();
    switchSidecarTab("pdfViewerTab");
  }

  const sidebarResizer = document.getElementById("sidebarResizer");
  const sidecarResizer = document.getElementById("sidecarResizer");

  function syncSidecarResizerVisibility() {
    if (sidecarResizer && sidecar) {
      sidecarResizer.classList.toggle("hidden-resizer", sidecar.classList.contains("collapsed"));
    }
  }

  function initPaneResizers() {
    const rootStyle = document.documentElement.style;
    const MIN_SIDEBAR_W = 228;
    const savedSidebarW = parseInt(localStorage.getItem("researchdesk_sidebar_w") || "", 10);
    if (Number.isFinite(savedSidebarW) && savedSidebarW >= MIN_SIDEBAR_W && savedSidebarW <= 440) {
      rootStyle.setProperty("--sidebar-w", `${savedSidebarW}px`);
    } else if (Number.isFinite(savedSidebarW) && savedSidebarW < MIN_SIDEBAR_W) {
      rootStyle.setProperty("--sidebar-w", `${MIN_SIDEBAR_W}px`);
      localStorage.setItem("researchdesk_sidebar_w", String(MIN_SIDEBAR_W));
    }
    const savedSidecarW = parseInt(localStorage.getItem("researchdesk_sidecar_w") || "", 10);
    if (Number.isFinite(savedSidecarW) && savedSidecarW >= 300 && savedSidecarW <= Math.floor(window.innerWidth * 0.72)) {
      rootStyle.setProperty("--sidecar-w", `${savedSidecarW}px`);
    }
    syncSidecarResizerVisibility();

    const attachDrag = (handleEl, side) => {
      if (!handleEl) return;
      handleEl.addEventListener("dblclick", () => {
        if (side === "left") {
          localStorage.removeItem("researchdesk_sidebar_w");
          rootStyle.removeProperty("--sidebar-w");
        } else {
          localStorage.removeItem("researchdesk_sidecar_w");
          rootStyle.removeProperty("--sidecar-w");
          if (pdfAutoFitMode && currentPdfDoc && currentPdfUrl) {
            requestAnimationFrame(() => {
              renderPdfWithHighlight(currentPdfUrl, currentPdfPage, currentHighlightPhrase, {
                regions: currentHighlightRegions,
                figureBox: currentFigureBox,
              });
            });
          }
        }
      });

      handleEl.addEventListener("pointerdown", (e) => {
        if (e.button !== 0) return;
        e.preventDefault();
        handleEl.classList.add("dragging");
        document.body.classList.add("is-resizing");
        try { handleEl.setPointerCapture(e.pointerId); } catch (_) {}

        const onMove = (ev) => {
          const vw = window.innerWidth;
          const minCenter = 320;
          if (side === "left") {
            const sidecarOpen = sidecar && !sidecar.classList.contains("collapsed");
            const sidecarW = sidecarOpen ? sidecar.getBoundingClientRect().width : 0;
            const maxLeft = Math.max(MIN_SIDEBAR_W, Math.min(440, vw - sidecarW - minCenter));
            const nextW = Math.round(Math.min(maxLeft, Math.max(MIN_SIDEBAR_W, ev.clientX)));
            rootStyle.setProperty("--sidebar-w", `${nextW}px`);
          } else {
            const sidebarOpen = sidebar && !sidebar.classList.contains("collapsed");
            const sidebarW = sidebarOpen ? sidebar.getBoundingClientRect().width : 0;
            const maxRight = Math.max(300, Math.min(Math.floor(vw * 0.72), vw - sidebarW - minCenter));
            const nextW = Math.round(Math.min(maxRight, Math.max(300, vw - ev.clientX)));
            rootStyle.setProperty("--sidecar-w", `${nextW}px`);
          }
        };

        const onUp = (ev) => {
          handleEl.classList.remove("dragging");
          document.body.classList.remove("is-resizing");
          try { handleEl.releasePointerCapture(ev.pointerId); } catch (_) {}
          window.removeEventListener("pointermove", onMove);
          window.removeEventListener("pointerup", onUp);
          window.removeEventListener("pointercancel", onUp);
          if (side === "left" && sidebar) {
            localStorage.setItem("researchdesk_sidebar_w", String(Math.round(sidebar.getBoundingClientRect().width)));
          } else if (side === "right" && sidecar) {
            localStorage.setItem("researchdesk_sidecar_w", String(Math.round(sidecar.getBoundingClientRect().width)));
            if (pdfAutoFitMode && currentPdfDoc && currentPdfUrl) {
              requestAnimationFrame(() => {
                renderPdfWithHighlight(currentPdfUrl, currentPdfPage, currentHighlightPhrase, {
                  regions: currentHighlightRegions,
                  figureBox: currentFigureBox,
                });
              });
            }
          }
        };

        window.addEventListener("pointermove", onMove);
        window.addEventListener("pointerup", onUp);
        window.addEventListener("pointercancel", onUp);
      });
    };

    attachDrag(sidebarResizer, "left");
    attachDrag(sidecarResizer, "right");
  }

  function openSidecar() {
    if (sidecar) {
      sidecar.classList.remove("collapsed");
      if (toggleSidecarBtn) toggleSidecarBtn.classList.add("active");
      syncSidecarResizerVisibility();
    }
  }

  function toggleSidecar() {
    if (!sidecar) return;
    const isNowCollapsed = sidecar.classList.toggle("collapsed");
    if (toggleSidecarBtn) {
      toggleSidecarBtn.classList.toggle("active", !isNowCollapsed);
    }
    syncSidecarResizerVisibility();
    if (!isNowCollapsed) {
      if (state.selectedDocId) {
        viewDocumentInSidecar(state.selectedDocId);
      } else if (state.documents.length > 0) {
        viewDocumentInSidecar(state.documents[0].id);
      }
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

  // Initial sync for panel buttons & pane resizers
  if (sidebar && toggleSidebarBtn) {
    toggleSidebarBtn.classList.toggle("active", !sidebar.classList.contains("collapsed"));
  }
  if (sidecar && toggleSidecarBtn) {
    toggleSidecarBtn.classList.toggle("active", !sidecar.classList.contains("collapsed"));
  }
  initPaneResizers();

  if (toggleSidebarBtn) toggleSidebarBtn.addEventListener("click", toggleSidebar);
  if (toggleSidecarBtn) toggleSidecarBtn.addEventListener("click", toggleSidecar);
  if (closeSidecarBtn) {
    closeSidecarBtn.addEventListener("click", () => {
      if (sidecar) sidecar.classList.add("collapsed");
      if (toggleSidecarBtn) toggleSidecarBtn.classList.remove("active");
      syncSidecarResizerVisibility();
    });
  }

  // Return to main Welcome screen (used by Logo click and "Mới" button)
  function returnToHomeScreen() {
    state.activeSessionId = null;
    state.activeRunId = null;
    localStorage.removeItem("researchdesk_active_run");
    localStorage.removeItem("researchdesk_active_session");
    resetToWelcomeScreen();
  }

  // Click Logo / Brand -> Return to main Welcome screen
  const brandHomeBtn = document.getElementById("brandHomeBtn") || document.querySelector(".brand-badge");
  if (brandHomeBtn) {
    brandHomeBtn.addEventListener("click", returnToHomeScreen);
    brandHomeBtn.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        returnToHomeScreen();
      }
    });
  }

  // Click "Mới" Button -> Reset session & clear active run
  if (newChatBtn) {
    newChatBtn.addEventListener("click", returnToHomeScreen);
  }

  if (sendBtn) sendBtn.addEventListener("click", handleSendBtnClick);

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
          state.checkedDocIds.add(data.document.id);
          activeDocName.textContent = data.document.name;
          renderDocuments();
          showToast(`Đã tải lên "${data.document.name}"`, "success");
        }
      } catch (err) {
        console.error("PDF Upload Error:", err);
        showToast("Lỗi khi tải tệp lên: " + err.message, "error", 3600);
      } finally {
        uploadPdfBtn.innerHTML = originalBtnHtml;
        uploadPdfBtn.style.opacity = "1";
        uploadPdfBtn.disabled = false;
        pdfFileInput.value = "";
      }
    });
  }

  // ==================== 9. MODEL POPOVER ====================
  function positionAgentMatrixPopover() {
    if (!agentMatrixPopover || !agentMatrixPopover.classList.contains("open")) return;
    agentMatrixPopover.style.left = "0px";
    agentMatrixPopover.style.width = "";
    const canvasEl = document.getElementById("mainCanvas");
    const anchorRect = modelDropdownBtn.getBoundingClientRect();
    const availTop = Math.max(240, anchorRect.top - 22);
    agentMatrixPopover.style.maxHeight = `${Math.min(620, Math.floor(availTop))}px`;
    if (canvasEl) {
      const cRect = canvasEl.getBoundingClientRect();
      const targetW = Math.max(340, Math.min(486, Math.floor(cRect.width - 28)));
      agentMatrixPopover.style.width = `${targetW}px`;
      const popRect = agentMatrixPopover.getBoundingClientRect();
      if (popRect.right > cRect.right - 12) {
        const shift = popRect.right - (cRect.right - 12);
        const maxShift = Math.max(0, anchorRect.left - (cRect.left + 12));
        agentMatrixPopover.style.left = `${-Math.min(shift, maxShift)}px`;
      }
    }
  }

  if (modelDropdownBtn && agentMatrixPopover) {
    modelDropdownBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      agentMatrixPopover.classList.toggle("open");
      if (agentMatrixPopover.classList.contains("open")) {
        positionAgentMatrixPopover();
        updateGeminiUsageBadge();
        checkKaggleStatus();
        checkOllamaStatus();
      }
    });

    window.addEventListener("resize", () => {
      if (agentMatrixPopover.classList.contains("open")) {
        positionAgentMatrixPopover();
      }
    });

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
      if (!state.isKaggleOnline) {
        btn.classList.add("mode-offline-dimmed");
        btn.classList.remove("active");
        btn.title = "⚠️ Cụm Kaggle GPU chưa kết nối (Offline). Hãy khởi động Kaggle và nhập URL để kích hoạt.";
      } else {
        btn.classList.remove("mode-offline-dimmed");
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

    const cpuMaxBtn = document.querySelector('.quick-select-btn[data-mode="cpu_max"]');
    const cpuMaxSplit = document.getElementById("cpuMaxSplit");
    if (cpuMaxBtn && cpuMaxSplit) {
      if (!state.isOllamaOnline) {
        cpuMaxSplit.classList.add("mode-offline-dimmed");
        cpuMaxBtn.classList.add("mode-offline-dimmed");
        cpuMaxBtn.classList.remove("active");
        cpuMaxBtn.title = "⚠️ Máy chủ Ollama CPU Max đang TẮT (OFF). Hãy nhấn nút [OFF] màu đỏ bên cạnh để bật.";
      } else {
        cpuMaxSplit.classList.remove("mode-offline-dimmed");
        cpuMaxBtn.classList.remove("mode-offline-dimmed");
        cpuMaxBtn.title = "Áp dụng CPU Max cho toàn bộ 5 Agent";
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

  function getSelectedAgentModes() {
    const modes = {};
    document.querySelectorAll(".agent-model-select").forEach(select => {
      const key = select.dataset.agent;
      if (key && select.value) {
        modes[key] = select.value;
      }
    });
    return modes;
  }

  function isCustomAgentMix() {
    const selects = Array.from(document.querySelectorAll(".agent-model-select"));
    if (selects.length === 0) return false;
    const firstVal = selects[0].value;
    return !firstVal || !selects.every(s => s.value === firstVal);
  }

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
      if (res.status === 401) {
        window.location.reload();
        return;
      }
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

  // Ollama CPU Status Check & 1-Click Power Button (top-level scope inside DOMContentLoaded)
  const ollamaToggleBtn = document.getElementById("ollamaToggleBtn");

  async function checkOllamaStatus() {
    if (!ollamaToggleBtn) return false;
    try {
      const res = await fetch("/api/config/local-cpu/test");
      const data = await res.json();
      const isOnline = Boolean(data.is_online);
      state.isOllamaOnline = isOnline;
      if (isOnline) {
        ollamaToggleBtn.className = "split-action-btn online";
        ollamaToggleBtn.innerHTML = '<span class="action-text">ON</span>';
        ollamaToggleBtn.title = "Ollama CPU đang chạy (Online).";
      } else {
        ollamaToggleBtn.className = "split-action-btn offline";
        ollamaToggleBtn.innerHTML = '<span class="action-text">OFF</span>';
        ollamaToggleBtn.title = "Ollama CPU chưa bật. Nhấp để bật ngay.";
      }
      updateModelOptionsAvailability(state.isKaggleOnline, state.isGeminiOnline, isOnline);
      return isOnline;
    } catch (e) {
      state.isOllamaOnline = false;
      if (ollamaToggleBtn) {
        ollamaToggleBtn.className = "split-action-btn offline";
        ollamaToggleBtn.innerHTML = '<span class="action-text">OFF</span>';
        ollamaToggleBtn.title = "Chưa kết nối server CPU. Nhấp để bật.";
      }
      updateModelOptionsAvailability(state.isKaggleOnline, state.isGeminiOnline, false);
      return false;
    }
  }

  if (ollamaToggleBtn) {
    ollamaToggleBtn.addEventListener("click", async (e) => {
      e.stopPropagation();
      e.preventDefault();

      ollamaToggleBtn.className = "split-action-btn loading";
      ollamaToggleBtn.innerHTML = '<span class="action-text">...</span>';
      ollamaToggleBtn.disabled = true;

      try {
        const res = await fetch("/api/config/local-cpu/start", { method: "POST" });
        const data = await res.json();

        if (data.is_online) {
          ollamaToggleBtn.className = "split-action-btn online";
          ollamaToggleBtn.innerHTML = '<span class="action-text">ON</span>';
          ollamaToggleBtn.title = "Ollama CPU đang chạy (Online)";
          state.isOllamaOnline = true;
          updateModelOptionsAvailability(undefined, undefined, true);
          setAllAgentsMode("cpu_max");
          showToast(data.message || "Đã khởi động Ollama CPU thành công.", "success");
        } else {
          ollamaToggleBtn.className = "split-action-btn offline";
          ollamaToggleBtn.innerHTML = '<span class="action-text">OFF</span>';
          showToast(data.message || "Chưa thể khởi động Ollama tự động. Hãy chạy 'ollama serve' trong terminal.", "warn", 4000);
        }
      } catch (err) {
        ollamaToggleBtn.className = "split-action-btn offline";
        ollamaToggleBtn.innerHTML = '<span class="action-text">OFF</span>';
        showToast("Lỗi khi yêu cầu bật Ollama: " + err.message, "error", 3600);
      } finally {
        ollamaToggleBtn.disabled = false;
      }
    });
  }

  async function loadSystemConfig() {
    try {
      const res = await fetch("/api/config");
      const config = await res.json();

      if (config.remote_worker && config.remote_worker !== "Local API") {
        kaggleUrlInput.value = config.remote_worker;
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


      // Khôi phục cấu hình từng Agent (Tùy biến) nếu người dùng đã chỉnh tay, ngược lại khôi phục preset chung
      let restoredCustom = false;
      try {
        const rawCustom = localStorage.getItem("rag_custom_agent_modes");
        if (rawCustom) {
          const parsed = JSON.parse(rawCustom);
          if (parsed && typeof parsed === "object" && Object.keys(parsed).length > 0) {
            document.querySelectorAll(".agent-model-select").forEach(select => {
              const key = select.dataset.agent;
              let val = parsed[key];
              if (val === "gpu_ft" || val === "kaggle_fn" || val === "fn" || val === "ft") {
                val = "gpu_finetune";
              }
              if (val === "gpu_max" && !isGpuMaxActive) {
                val = state.isKaggleOnline ? "gpu_finetune" : "hybrid";
              }
              if (val && Array.from(select.options).some(o => o.value === val)) {
                select.value = val;
              }
            });
            syncModelLabelsFromDropdowns();
            await fetch("/api/config/agents", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ agent_modes: getSelectedAgentModes() }),
            });
            restoredCustom = true;
          }
        }
      } catch (_) {}
      if (!restoredCustom) {
        let savedMode = localStorage.getItem("rag_preferred_mode") || "hybrid";
        if (savedMode === "gpu_ft" || savedMode === "kaggle_fn" || savedMode === "fn" || savedMode === "ft") {
          savedMode = "gpu_finetune";
        }
        if (savedMode === "gpu_max" && !isGpuMaxActive) {
          savedMode = state.isKaggleOnline ? "gpu_finetune" : "hybrid";
        }
        await setAllAgentsMode(savedMode);
      }
      await updateGeminiUsageBadge();
    } catch (e) {
      console.warn("Failed to load /api/config:", e);
    }
  }

  let kaggleFailCount = 0;

  async function checkKaggleStatus() {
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
    }
  }

  if (saveKaggleBtn && kaggleUrlInput) {
    saveKaggleBtn.addEventListener("click", async () => {
      const url = kaggleUrlInput.value.trim();
      if (!url) {
        showToast("Vui lòng nhập link Cloudflare hoặc Ngrok (ví dụ: https://xxxx.trycloudflare.com)", "warn", 3200);
        return;
      }

      saveKaggleBtn.textContent = "...";
      saveKaggleBtn.disabled = true;

      try {
        const res = await fetch("/api/config/remote-url", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ remote_url: url }),
        });

        const data = await res.json();
        const isOnline = Boolean(data.is_online);
        
        await fetch("/api/config/mode", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ mode: isOnline ? "kaggle_gpu" : "local_api" }),
        });

        updateModelOptionsAvailability(isOnline, true);

        if (isOnline) {
          if (kaggleStatusBadge) {
            kaggleStatusBadge.textContent = "Online";
            kaggleStatusBadge.className = "kaggle-status-badge online";
          }
          const defaultOnlineMode = isGpuMaxActive ? "gpu_max" : "gpu_finetune";
          await setAllAgentsMode(defaultOnlineMode);
          showToast("Kết nối Kaggle Dual T4 thành công! " + (data.details || "2x GPU sẵn sàng."), "success", 3500);
        } else {
          if (kaggleStatusBadge) {
            kaggleStatusBadge.textContent = "Offline";
            kaggleStatusBadge.className = "kaggle-status-badge";
          }
          syncModelLabelsFromDropdowns();
          showToast("Chưa thể kết nối đến Kaggle: " + (data.details || "Worker chưa phản hồi. Đợi mô hình nạp xong rồi bấm Lưu lại."), "warn", 4500);
        }
        saveKaggleBtn.textContent = "Đã lưu";

        setTimeout(() => {
          saveKaggleBtn.textContent = "Lưu";
          saveKaggleBtn.disabled = false;
        }, 1800);
      } catch (err) {
        console.error("Save Kaggle URL Error:", err);
        showToast("Lỗi khi lưu URL: " + err.message, "error", 3600);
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
            if (targetMode === "kaggle_fn" || targetMode === "fn" || targetMode === "gpu_ft") targetMode = "gpu_finetune";
            if (targetMode === "api") targetMode = "gemini";
            if (targetMode) {
              const opt = Array.from(select.options).find(o => o.value === targetMode);
              if (opt && !opt.disabled) {
                select.value = targetMode;
              }
            }
          });

          syncModelLabelsFromDropdowns();
          try {
            if (isCustomAgentMix()) {
              localStorage.setItem("rag_custom_agent_modes", JSON.stringify(getSelectedAgentModes()));
            } else {
              localStorage.removeItem("rag_custom_agent_modes");
              localStorage.setItem("rag_preferred_mode", getCurrentSelectedMode());
            }
          } catch (_) {}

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
    if (canonMode === "kaggle_fn" || canonMode === "fn" || canonMode === "gpu_ft" || canonMode === "ft") canonMode = "gpu_finetune";
    try {
      localStorage.setItem("rag_preferred_mode", canonMode);
      localStorage.removeItem("rag_custom_agent_modes");
    } catch (_) {}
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
          showToast("Máy chủ Ollama (CPU Max) đang tắt. Hãy bấm nút [OFF] ngay bên cạnh để bật.", "warn", 3500);
        } else if (mode.startsWith("gpu") || mode === "hybrid") {
          showToast("Cụm Kaggle GPU chưa kết nối. Hãy dán link Tunnel bên dưới và bấm Lưu.", "warn", 3500);
        }
        return;
      }
      if (btn.classList.contains("vram-locked-dimmed")) {
        showToast("GPU Max 32B đang độc chiếm VRAM. Hãy bấm 'Đổi về 7 Mô Hình' trước.", "warn", 3500);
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
        if (isCustomAgentMix()) {
          localStorage.setItem("rag_custom_agent_modes", JSON.stringify(getSelectedAgentModes()));
        } else {
          localStorage.removeItem("rag_custom_agent_modes");
          localStorage.setItem("rag_preferred_mode", mode);
        }
      } catch (_) {}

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

  function readCitationReferences(data, evidence, figures = []) {
    const source = data?.result?.citation_references ?? data?.citation_references;
    const citations = new Map();
    if (!source || typeof source !== "object") return citations;

    const evidenceById = new Map(evidence.filter(span => span?.id).map(span => [span.id, span]));
    const documentsById = new Map(state.documents.map(doc => [doc.id, doc]));
    const listFormat = Array.isArray(source);
    for (const [key, ref] of Object.entries(source)) {
      const refId = Number(ref?.ref_id ?? (listFormat ? undefined : key));
      const documentId = ref?.document_id;
      const page = Number(ref?.page);
      if (!Number.isSafeInteger(refId) || refId < 1 || !Number.isSafeInteger(page) || page < 1 ||
          typeof documentId !== "string" || !documentId.trim()) continue;
      if (citations.has(refId)) {
        citations.set(refId, null);
        continue;
      }

      const span = evidenceById.get(ref.evidence_id);
      const match = (span?.document_id === documentId || span?.doc_id === documentId) &&
        Number(span.page ?? span.page_no) === page;
      const doc = documentsById.get(documentId);
      const name = doc?.name || doc?.title || ref.filename || documentId;
      const regions = [];
      if (ref.pdfjs_region && typeof ref.pdfjs_region === "object") {
        regions.push({ page, ...ref.pdfjs_region });
      } else if (Array.isArray(ref.bbox) && ref.bbox.length >= 4) {
        regions.push({ page, bbox: ref.bbox });
      } else if (match && Array.isArray(span?.regions) && span.regions.length) {
        regions.push(...span.regions);
      }
      const figureBox = match ? matchFigureForEvidence(span, figures) : null;
      citations.set(refId, {
        documentId,
        page,
        name,
        quote: match ? (span.quote || span.text || "") : "",
        regions,
        figureBox,
      });
    }
    return citations;
  }

  function renderCitationButton({ documentId, page, name, quote, regions, figureBox }, marker = "") {
    const shortName = name.length > 20 ? name.slice(0, 18) + "..." : name;
    const regionsAttr = Array.isArray(regions) && regions.length
      ? ` data-regions="${escapeHtml(JSON.stringify(regions))}"`
      : "";
    const figAttr = figureBox
      ? ` data-figure-box="${escapeHtml(JSON.stringify(figureBox))}"`
      : "";
    return `<button type="button" class="inline-citation-badge" data-doc="${escapeHtml(documentId)}" data-page="${page}" data-quote="${escapeHtml(quote)}"${regionsAttr}${figAttr} title="Mở ${escapeHtml(name)} tại trang ${page}">${marker}${escapeHtml(shortName)} • Trang ${page}</button>`;
  }

  function renderUnverifiedCitation(marker) {
    return `<span title="Trích dẫn chưa xác minh">${marker}</span>`;
  }

  // Shared Unicode-to-LaTeX math normalizer for KaTeX (chat + sidecar)
  function normalizeUnicodeMathForKatex(input) {
    return (input || "")
      .replace(/−/g, "-")
      .replace(/×/g, " \\times ")
      .replace(/⋅/g, " \\cdot ")
      .replace(/≤/g, " \\le ")
      .replace(/≥/g, " \\ge ")
      .replace(/≠/g, " \\ne ")
      .replace(/≈/g, " \\approx ")
      .replace(/∈/g, " \\in ")
      .replace(/∑/g, " \\sum ")
      .replace(/∏/g, " \\prod ")
      .replace(/∫/g, " \\int ")
      .replace(/√\s*\(([^)]+)\)/g, "\\sqrt{$1}")
      .replace(/√\s*([A-Za-z0-9_]+)/g, "\\sqrt{$1}")
      .replace(/²/g, "^{2}")
      .replace(/³/g, "^{3}")
      .replace(/₁/g, "_{1}")
      .replace(/₂/g, "_{2}");
  }

  // Enhanced Markdown Renderer with Code Blocks, Lists, Tables, Semantic Badges & KaTeX
  function renderMarkdown(md, citations) {
    if (!md) return "";
    // Strip internal HTML splitter comments so they NEVER leak into visible UI
    let text = String(md).replace(/<!--[\s\S]*?-->/g, "").trim();

    // 1. Pre-process code blocks and mathematical formula blocks ($$...$$, \[...\], $...$, \(...\))
    const codeBlocks = [];
    text = text.replace(/```([a-z0-9_-]*)\n([\s\S]*?)```/gim, (match, lang, code) => {
      const idx = codeBlocks.length;
      codeBlocks.push(`<pre class="code-block"><code class="language-${lang}">${escapeHtml(code.trim())}</code></pre>`);
      return `@@CODEBLOCK${idx}@@`;
    });

    const mathBlocks = [];
    const stashMath = (rawExpr, displayMode) => {
      const idx = mathBlocks.length;
      const expr = (rawExpr || "").trim();
      const katexExpr = normalizeUnicodeMathForKatex(expr);
      let rendered = "";
      if (typeof window !== "undefined" && window.katex && typeof window.katex.renderToString === "function") {
        try {
          rendered = window.katex.renderToString(katexExpr, { displayMode, throwOnError: false });
          rendered = displayMode
            ? `<div class="math-block katex-block-wrap">${rendered}</div>`
            : `<span class="math-inline">${rendered}</span>`;
        } catch (_err) {
          rendered = "";
        }
      }
      if (!rendered) {
        rendered = displayMode
          ? `<div class="math-block">${escapeHtml(expr)}</div>`
          : `<code class="mono-code math-inline">${escapeHtml(expr)}</code>`;
      }
      const token = displayMode ? `@@MATHBLOCKD${idx}@@` : `@@MATHBLOCKI${idx}@@`;
      mathBlocks.push({ token, html: rendered });
      return token;
    };
    text = text.replace(/\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]/g, (m, d1, d2) => {
      if (d2 !== undefined) {
        const inner = d2.trim();
        // Never treat escaped citation brackets like \[149\] or \[2, 3\] as LaTeX display math!
        if (/^[uU]?\d+(?:\s*[,–-]\s*[uU]?\d+)*$/.test(inner)) {
          return `\\[${inner}]`;
        }
        // Reject accidental capture between two separate escaped citations across prose
        if (inner.length > 180 && !/[\\=^_{}+<>∑∏∫√]/.test(inner)) {
          return m;
        }
      }
      return stashMath(d1 || d2, true);
    });
    text = text.replace(/(?<!\\)\$([^\$\n]+?)\$|\\\(([\s\S]+?)\\\)/g, (_m, i1, i2) => stashMath(i1 || i2, false));
    // Convert stray bare LaTeX comparison/operator macros outside math delimiters (`(\ge 11)` -> `(≥ 11)`)
    text = text
      .replace(/\\(?:geq|ge)\b/g, "≥")
      .replace(/\\(?:leq|le)\b/g, "≤")
      .replace(/\\(?:neq|ne)\b/g, "≠")
      .replace(/\\approx\b/g, "≈")
      .replace(/\\pm\b/g, "±");

    // 2. Escape HTML
    let html = escapeHtml(text);

    // Restore code blocks using callback so `$&` / `$$` inside code snippets are never mangled
    codeBlocks.forEach((cb, idx) => {
      html = html.replace(`@@CODEBLOCK${idx}@@`, () => cb);
    });

    // 3. Inline code & Semantic Status Pills
    html = html.replace(/`([^`]+)`/gim, '<code class="mono-code">$1</code>');
    html = html
      .replace(/(?:<code class="mono-code">)?\[SUPPORT\s*-\s*KHỚP\s*100%\](?:<\/code>)?/gi, '<span class="status-pill status-pill-ok">✓ Khớp 100%</span>')
      .replace(/(?:<code class="mono-code">)?\[SUPPORT\s*-\s*XÁC\s*MINH\](?:<\/code>)?/gi, '<span class="status-pill status-pill-ok">✓ Đã xác minh</span>')
      .replace(/(?:<code class="mono-code">)?\[PASS\s*-\s*VERIFIED\](?:<\/code>)?/gi, '<span class="status-pill status-pill-ok">✓ Pass</span>')
      .replace(/(?:<code class="mono-code">)?\[TRÍCH\s*DẪN\s*NGUYÊN\s*VĂN\](?:<\/code>)?/gi, '<span class="status-pill status-pill-info">Trích dẫn gốc</span>')
      .replace(/\[<code class="mono-code">(?:ANSWERED_DIRECT_QUOTE|ANSWERED)<\/code>\]/gi, '<span class="status-pill status-pill-ok">✓ Đã xác minh</span>')
      .replace(/\[<code class="mono-code">(?:INSUFFICIENT_EVIDENCE|NOT_FOUND_IN_DOCUMENT)<\/code>\]/gi, '<span class="status-pill status-pill-warn">Chưa đủ bằng chứng</span>')
      .replace(/\[<code class="mono-code">CLARIFICATION_NEEDED<\/code>\]/gi, '<span class="status-pill status-pill-info">Cần làm rõ</span>');

    // 4. Headers (ensure newline separation even if glued to previous sentence)
    html = html.replace(/([^\n])\s*(#{1,4}\s+[^\n]+)/g, '$1\n\n$2\n');
    html = html.replace(/^#### (.*$)/gim, '<h4 class="chat-h4">$1</h4>');
    html = html.replace(/^### (.*$)/gim, '<h3 class="chat-h3">$1</h3>');
    html = html.replace(/^## (.*$)/gim, '<h2 class="chat-h2">$1</h2>');
    html = html.replace(/^# (.*$)/gim, '<h1 class="chat-h1">$1</h1>');

    // 5. Bold & Italic (line-scoped so asterisks in formulas or across lines never corrupt paragraphs)
    html = html.replace(/\*\*([^*\n]+?)\*\*/g, '<strong>$1</strong>');
    html = html.replace(/(?<!\*)\*([^*\n]+?)\*(?!\*)/g, '<em>$1</em>');

    // 5.5 Markdown Tables (with GFM column alignment & escaped-pipe tolerance)
    html = html.replace(/(?:^|\n)((?:\|[^\r\n]+\|\r?\n?)+)/g, (match, tableBlock) => {
      const rows = tableBlock.trim().split(/\r?\n/).map(r => r.trim()).filter(Boolean);
      if (rows.length < 2) return match;
      const splitCells = (row) => row.replace(/\\\|/g, "&#124;").split('|').slice(1, -1).map(c => c.trim());
      const hasSeparator = /^\|[\s|:\-]+\|$/.test(rows[1]);
      const aligns = hasSeparator
        ? splitCells(rows[1]).map(sep => {
            const left = sep.startsWith(':');
            const right = sep.endsWith(':');
            if (left && right) return 'center';
            if (right) return 'right';
            return 'left';
          })
        : [];
      const parseRow = (row, isHeader = false) => {
        const cells = splitCells(row);
        const tag = isHeader ? 'th' : 'td';
        return '<tr>' + cells.map((c, idx) => {
          const align = aligns[idx] ? ` style="text-align:${aligns[idx]}"` : '';
          return `<${tag}${align}>${c}</${tag}>`;
        }).join('') + '</tr>';
      };
      const thead = '<thead>' + parseRow(rows[0], true) + '</thead>';
      const dataRows = hasSeparator ? rows.slice(2) : rows.slice(1);
      const tbody = '<tbody>' + dataRows.map(r => parseRow(r, false)).join('') + '</tbody>';
      return `\n<div class="chat-table-wrapper"><table class="chat-table">${thead}${tbody}</table></div>\n`;
    });

    // 5.6 Ensure inline numbered items glued after ':' or ';' start on fresh lines without breaking 'Figure 3.' or 'Table 2.'
    // (NOTE: Do NOT split mid-line `- ` or `* ` — that destroys hyphenated prose, math `(1 - \beta_1)`, and status badges!)
    html = html.replace(/([:\;])[ \t]+([0-9]+\.\s+(?:\*\*|<strong>|[A-ZÀ-ỸĐ]))/gi, '$1\n\n$2');
    html = html.replace(/([\.\!\?])[ \t]+(•\s+)/g, '$1\n$2');

    // 6. Clean up extra whitespace before punctuation and tidy orphan leading comma after display-math blocks
    html = html.replace(/[ \t]+([,\.])/g, '$1');
    html = html.replace(/(@@MATHBLOCKD\d+@@)[ \t]*\n*[,;][ \t]+([a-zà-ỹ])/g, (_m, tok, ch) => `${tok}\n\n${ch.toUpperCase()}`);

    // 7. Structured List Parsing with Lookahead & Tag Symmetry
    const lines = html.split(/\r?\n/);
    const processedLines = [];
    let currentListType = null; // null | 'ul' | 'ol'

    function closeCurrentList() {
      if (currentListType === 'ul') {
        processedLines.push('</ul>');
      } else if (currentListType === 'ol') {
        processedLines.push('</ol>');
      }
      currentListType = null;
    }

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      const trimmed = line.trim();

      // Blank line handling: Check lookahead to prevent breaking loose lists
      if (trimmed.length === 0) {
        let nextListType = null;
        for (let j = i + 1; j < lines.length; j++) {
          const nextTrimmed = lines[j].trim();
          if (nextTrimmed.length === 0) continue;
          if (nextTrimmed.match(/^(\s*)[-\*•]\s+/)) {
            nextListType = 'ul';
          } else if (nextTrimmed.match(/^(\s*)\d+\.\s+/)) {
            nextListType = 'ol';
          }
          break;
        }

        if (currentListType && nextListType === currentListType) {
          // Keep current list open across blank line between items
          continue;
        } else {
          closeCurrentList();
          continue;
        }
      }

      if (/^[-*_]{3,}$/.test(trimmed)) {
        closeCurrentList();
        processedLines.push('<hr class="chat-hr">');
        continue;
      }

      const ulMatch = line.match(/^(\s*)[-\*•]\s+(.*)$/);
      const olMatch = line.match(/^(\s*)(\d+)\.\s+(.*)$/);

      if (ulMatch) {
        if (currentListType !== 'ul') {
          closeCurrentList();
          processedLines.push('<ul class="chat-bullet-list">');
          currentListType = 'ul';
        }
        const isSub = ulMatch[1].length >= 2;
        const subClass = isSub ? ' class="chat-sub-bullet"' : '';
        processedLines.push(`<li${subClass}>${ulMatch[2]}</li>`);
      } else if (olMatch) {
        if (currentListType !== 'ol') {
          closeCurrentList();
          const startNum = parseInt(olMatch[2], 10);
          const startAttr = Number.isFinite(startNum) && startNum > 1 ? ` start="${startNum}"` : '';
          processedLines.push(`<ol class="chat-number-list"${startAttr}>`);
          currentListType = 'ol';
        }
        processedLines.push(`<li>${olMatch[3]}</li>`);
      } else {
        closeCurrentList();
        if (line.startsWith('&gt; ')) {
          processedLines.push(`<blockquote class="chat-blockquote">${line.slice(5)}</blockquote>`);
        } else if (!line.startsWith('<h1') && !line.startsWith('<h2') && !line.startsWith('<h3') && !line.startsWith('<h4') && !line.startsWith('<hr') && !line.startsWith('<pre') && !line.startsWith('<div') && !/^@@MATHBLOCKD\d+@@$/.test(line.trim())) {
          processedLines.push(`<p class="chat-paragraph">${line}</p>`);
        } else {
          processedLines.push(line);
        }
      }
    }
    closeCurrentList();

    // Replace citation markers & unescape Markdown punctuation BEFORE restoring KaTeX HTML so
    // LaTeX `\\` matrix line-breaks, `\_`, `\|`, and `[1]` inside `<annotation>` are NEVER corrupted.
    let finalHtml = processedLines.join("\n");
    const withCitations = finalHtml.replace(
      /<code\b[^>]*>[\s\S]*?<\/code>|(\\?)\[(u?\d+(?:[ \t]*,[ \t]*u?\d+)*)\](?:[ \t]*(?:<em>)?\([ \t]*Trang[ \t]*(\d+)[ \t]*\)(?:<\/em>)?)?/gi,
      (match, escaped, markers, statedPage) => {
        if (!markers) return match;
        if (escaped) return renderUnverifiedCitation(match.slice(1));
        const ids = markers.split(",").map(marker => marker.trim());
        if (statedPage && (ids.length !== 1 || citations.get(Number(ids[0]))?.page !== Number(statedPage))) {
          return renderUnverifiedCitation(match);
        }
        if (!ids.some(id => citations.get(Number(id)))) return renderUnverifiedCitation(match);
        return ids.map(id => {
          const citation = citations.get(Number(id));
          return citation ? renderCitationButton(citation, `[${id}] `) : renderUnverifiedCitation(`[${id}]`);
        }).join(" ");
      }
    );
    let unescapedHtml = withCitations.replace(
      /(<(?:code|pre)\b[^>]*>[\s\S]*?<\/(?:code|pre)>)|\\([_*#|<>!~[\]\\`])/gi,
      (m, codeSpan, ch) => codeSpan ? codeSpan : ch
    );

    // Restore protected KaTeX math blocks LAST using callback `() => html` so `$$` / `$&` in annotations stay intact
    mathBlocks.forEach(({ token, html: mb }) => {
      unescapedHtml = unescapedHtml.replace(token, () => mb);
    });
    return unescapedHtml;
  }

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (sidecar) sidecar.classList.add("collapsed");
      if (toggleSidecarBtn) toggleSidecarBtn.classList.remove("active");
      syncSidecarResizerVisibility();
      if (agentMatrixPopover) agentMatrixPopover.classList.remove("open");
    }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      if (newChatBtn) newChatBtn.click();
    }
    if (e.ctrlKey && e.key.toLowerCase() === "b") {
      e.preventDefault();
      toggleSidecar();
    }
  });

  // ==================== 11. INITIALIZATION & SESSION RESTORE ====================
  
  function resolveContextualQuoteForBadge(button, fallbackQuote) {
    const pageNum = parseInt(button?.dataset?.page || "", 10);
    const samePageEv = Array.isArray(state.activeEvidence)
      ? state.activeEvidence.filter(ev => Number(ev?.page ?? ev?.page_no) === pageNum && (ev?.quote || ev?.text))
      : [];
    if (samePageEv.length <= 1) return fallbackQuote;

    // Collect text from the paragraph containing the clicked badge + its immediately following formula block (if any)
    const hostBlock = button.closest("p, li, td, div.chat-paragraph") || button.parentElement;
    let ctxText = hostBlock ? (hostBlock.textContent || "") : "";
    const nextEl = hostBlock ? hostBlock.nextElementSibling : null;
    if (nextEl && (nextEl.classList.contains("math-display-block") || nextEl.querySelector?.("annotation"))) {
      const texAnn = Array.from(nextEl.querySelectorAll("annotation"))
        .map(a => a.textContent || "")
        .join(" ");
      ctxText += " " + (texAnn || nextEl.textContent || "");
    }
    const normCtx = normPdfHighlightString(ctxText);
    const ctxNums = new Set(ctxText.match(/\b\d+\.\d+%?|\b\d{2,}%?/g) || []);
    const ctxLatex = new Set((ctxText.match(/\\[a-z]+(?:_\{?[0-9a-z]+\}?)?/gi) || []).map(s => s.toLowerCase()));

    let bestEv = null;
    let bestScore = 0;
    for (const ev of samePageEv) {
      const q = String(ev.quote || ev.text || "");
      let score = 0;
      for (const n of (q.match(/\b\d+\.\d+%?|\b\d{2,}%?/g) || [])) {
        if (ctxNums.has(n)) score += 3.5;
      }
      for (const ltx of (q.match(/\\[a-z]+(?:_\{?[0-9a-z]+\}?)?/gi) || [])) {
        if (ctxLatex.has(ltx.toLowerCase())) score += 2.2;
      }
      // Distinguish first/second/theta/default cues in bilingual Vietnamese/English sentences
      if (/\\beta_1|first moment/i.test(q) && (/\\beta_1|bậc nhất|bac nhat|first/i.test(ctxText))) score += 4.0;
      if (/\\beta_2|second moment/i.test(q) && (/\\beta_2|bậc hai|bac hai|second/i.test(ctxText))) score += 4.0;
      if (/\\theta|parameter update/i.test(q) && (/\\theta|cập nhật tham số|cap nhat tham so|update/i.test(ctxText))) score += 4.0;
      if (/default|0\.001|0\.999/i.test(q) && (/mặc định|mac dinh|siêu tham số|sieu tham so|0\.001|0\.999/i.test(ctxText))) score += 4.0;
      for (const w of (normPdfHighlightString(q.replace(/\$\$[\s\S]*?\$\$/g, " ")).match(/[a-z]{4,}/g) || [])) {
        if (normCtx.includes(w)) score += 1.0;
      }
      if (score > bestScore) {
        bestScore = score;
        bestEv = ev;
      }
    }
    if (bestEv && bestScore >= 2.5) {
      return bestEv.quote || bestEv.text || fallbackQuote;
    }
    return fallbackQuote;
  }

  function handleCitationClick(event) {
    const button = event.target.closest(".inline-citation-badge");
    if (!button) return false;
    event.preventDefault();
    event.stopPropagation();
    let regions = [];
    let figureBox = null;
    try {
      if (button.dataset.regions) regions = JSON.parse(button.dataset.regions);
    } catch (_) {}
    try {
      if (button.dataset.figureBox) figureBox = JSON.parse(button.dataset.figureBox);
    } catch (_) {}
    const resolvedQuote = resolveContextualQuoteForBadge(button, button.dataset.quote);
    jumpToPdfPage(button.dataset.page, button.dataset.doc, resolvedQuote, {
      exactDocument: false,
      regions,
      figureBox,
    });
    return true;
  }

  document.getElementById("sidecarReportPane")?.addEventListener("click", handleCitationClick);
  if (messageFeed) {
    messageFeed.addEventListener("click", (e) => {
      if (handleCitationClick(e)) return;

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

  const authDialog = document.getElementById("workspaceAuthDialog");
  const authForm = document.getElementById("workspaceAuthForm");
  const authMessage = document.getElementById("workspaceAuthMessage");
  const passwordInput = document.getElementById("workspacePassword");
  const logoutButton = document.getElementById("workspaceLogout");

  authDialog.addEventListener("cancel", (event) => event.preventDefault());
  authForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const submitButton = authForm.querySelector("button[type=submit]");
    submitButton.disabled = true;
    authMessage.textContent = "";
    try {
      const response = await fetch("/api/auth/login", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({password: passwordInput.value}),
      });
      if (response.ok) {
        window.location.reload();
        return;
      }
      authMessage.textContent = response.status === 401
        ? "Mật khẩu không đúng."
        : "Không thể đăng nhập. Hãy thử lại sau.";
      passwordInput.focus();
    } catch {
      authMessage.textContent = "Không kết nối được tới ResearchDesk.";
    } finally {
      passwordInput.value = "";
      submitButton.disabled = false;
    }
  });

  logoutButton.addEventListener("click", async () => {
    try {
      const response = await fetch("/api/auth/logout", {method: "POST"});
      if (!response.ok) throw new Error("Logout failed");
      window.location.reload();
    } catch {
      showToast("Không thể đăng xuất. Hãy thử lại.", "error");
    }
  });

  async function startWorkspace() {
    try {
      const response = await fetch("/api/auth/status", {cache: "no-store"});
      if (!response.ok) throw new Error("Authentication status unavailable");
      const auth = await response.json();
      if (auth.authenticated) {
        logoutButton.hidden = auth.dev_mode;
        setInterval(updateGeminiUsageBadge, 15000);
        await init();
        return;
      }
      authForm.hidden = !auth.configured;
      if (!auth.configured) {
        authMessage.textContent = "Máy chủ chưa cấu hình mật khẩu workspace.";
      }
    } catch {
      authForm.hidden = true;
      authMessage.textContent = "Không kết nối được tới ResearchDesk.";
    }
    authDialog.showModal();
  }

  startWorkspace();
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
      case "Phân tích": return "slash-badge-phan-tich";
      case "Kỹ thuật": return "slash-badge-ky-thuat";
      case "Kiểm chứng": return "slash-badge-kiem-chung";
      case "Khái niệm": return "slash-badge-khai-niem";
      case "Học thuật": return "slash-badge-hoc-thuat";
      case "Hệ thống": return "slash-badge-he-thong";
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
        <div class="slash-cmd-main">
          <div class="slash-cmd-top-row">
            <span class="slash-cmd-name">${m.cmd}</span>
            <span class="slash-cmd-label">${m.label}</span>
            <span class="slash-cmd-badge ${getBadgeClass(m.category)}">${m.category}</span>
          </div>
          <span class="slash-cmd-desc">${m.desc}</span>
        </div>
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
      const notify = (msg, type = "info") => {
        if (typeof window.showResearchDeskToast === "function") {
          window.showResearchDeskToast(msg, type, 2800);
        }
      };
      if (action === "set_mode_cpu_min") {
        const btn = document.querySelector('.quick-select-btn[data-mode="cpu_min"]');
        if (btn) btn.click();
        notify("Đã chuyển sang chế độ CPU Min (siêu nhẹ, phản hồi nhanh).", "success");
      } else if (action === "set_mode_cpu_max") {
        const btn = document.querySelector('.quick-select-btn[data-mode="cpu_max"]');
        if (btn) btn.click();
      } else if (action === "export_report") {
        const exportBtns = document.querySelectorAll(".btn-export-md");
        const latestExportBtn = exportBtns.length ? exportBtns[exportBtns.length - 1] : null;
        if (latestExportBtn) {
          latestExportBtn.click();
        } else {
          notify("Chưa có báo cáo nào hoàn tất để tải xuống.", "warn");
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
