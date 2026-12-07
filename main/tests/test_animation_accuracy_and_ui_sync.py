"""Regression suite for all 10 mandatory Animation, Evidence Sync, Multi-PDF, P2P & UI accuracy invariants."""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path

import pytest

from api.research_runs import (
    ResearchRunService,
    _build_initial_live_progress,
    _extract_step_handoff,
    _infer_next_active_dispatch,
)
from core import db
from core.agent_executor import AgentTaskExecutor
from core.agent_protocol import AgentTask
from core.motion_events import (
    bind_motion_event_emitter,
    build_claim_verifications,
    resolve_evidence_verdict_map,
)

ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = ROOT / "main" / "web"
MOTION_JS = (WEB_DIR / "assets" / "js" / "agent-motion.js").as_posix()
APP_JS = WEB_DIR / "assets" / "js" / "app.js"
MOTION_CSS = WEB_DIR / "assets" / "css" / "agent-motion.css"
INDEX_HTML = WEB_DIR / "index.html"


def _run_node(code: str) -> dict:
    proc = subprocess.run(
        ["node"],
        input=code,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=25,
    )
    lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
    return json.loads(lines[-1])


# ---------------------------------------------------------------------------
# 1. Reader must NEVER pull round-robin evidence or unrelated Figure blindly
# ---------------------------------------------------------------------------
def test_01_reader_does_not_steal_random_evidence_or_unrelated_figure():
    data = _run_node(f"""
const mod = require({json.dumps(MOTION_JS)});
const sb = mod.compileRunToStoryboard({{
  id: 'run_no_round_robin',
  status: 'completed',
  question: 'Check evidence linkage',
  reasoning_trace: [
    {{ agent: 'reader', action: 'reader_completed' }},
    {{ agent: 'reader', action: 'reader_figure_extracted', evidence_ids: ['ev_2'] }}
  ],
  evidence_spans: [
    {{ id: 'ev_1', page_no: 1, doc_id: 'doc_a', quote: 'Unlinked page 1 quote.' }},
    {{ id: 'ev_2', page_no: 5, doc_id: 'doc_a', quote: 'Explicitly linked page 5 quote.' }}
  ],
  figures: [
    {{ figure_id: 'fig_1', page: 3, document_id: 'doc_a', label: 'Figure 1', caption: 'Unrelated chart', bbox: [10, 10, 100, 100] }}
  ]
}});
const readerSteps = sb.steps.filter(s => s.agentKey === 'reader');
console.log(JSON.stringify({{
  unlinked: readerSteps[0] || null,
  linked: readerSteps[1] || null,
}}));
""")
    unlinked = data["unlinked"]
    linked = data["linked"]
    assert unlinked is not None
    assert unlinked["pdfPage"] is None, f"Unlinked reader step stole page: {unlinked}"
    assert unlinked["quote"] is None, f"Unlinked reader step stole quote: {unlinked}"
    assert unlinked.get("figureBox") is None, f"Unlinked reader step stole Figure: {unlinked}"
    assert "Đang xử lý evidence" in unlinked["excerpt"]

    assert linked is not None
    assert linked["pdfPage"] == 5
    assert "Explicitly linked page 5 quote" in (linked["quote"] or "")


# ---------------------------------------------------------------------------
# 2. Multi-PDF same page (page 1) -> 2 distinct chips & zero cross-doc leak
# ---------------------------------------------------------------------------
def test_02_multi_pdf_same_page_preserves_distinct_quotes_and_chips():
    data = _run_node(f"""
const mod = require({json.dumps(MOTION_JS)});

// Minimal DOM shim for InlineLiveMotionStage chip rendering
function makeEl(tag) {{
  const el = {{
    tagName: tag.toUpperCase(),
    dataset: {{}},
    style: {{ setProperty() {{}} }},
    children: [],
    _html: '',
    _text: '',
    _attrs: {{}},
    _classes: new Set(),
    classList: {{
      add(...c) {{ c.forEach(x => el._classes.add(x)); }},
      remove(...c) {{ c.forEach(x => el._classes.delete(x)); }},
      toggle(c, f) {{ if (f === undefined) {{ if (el._classes.has(c)) el._classes.delete(c); else el._classes.add(c); }} else if (f) el._classes.add(c); else el._classes.delete(c); }},
      contains(c) {{ return el._classes.has(c); }},
    }},
    setAttribute(k, v) {{ el._attrs[k] = String(v); }},
    getAttribute(k) {{ return el._attrs[k] || null; }},
    addEventListener() {{}},
    closest() {{ return null; }},
    querySelector(sel) {{
      if (sel === '.inline-live-stage') return el._stage || (el._stage = makeEl('div'));
      if (sel === '.ils-evidence-chips') return el._chips || (el._chips = makeEl('div'));
      if (sel === '.ils-status-badge') return el._sb || (el._sb = makeEl('span'));
      if (sel === '.ils-status-label') return el._sl || (el._sl = makeEl('span'));
      if (sel === '.ils-hub-mode') return el._hm || (el._hm = makeEl('span'));
      if (sel === '.ils-round-pill') return el._rp || (el._rp = makeEl('span'));
      if (sel === '.ils-handoff-arc') return el._ha || (el._ha = makeEl('span'));
      if (sel === '.ils-step-counter') return el._sc || (el._sc = makeEl('span'));
      if (sel === '.ils-spoke-flow') return el._sf || (el._sf = makeEl('line'));
      if (sel === '.ils-handoff-svg-arc') return el._hsa || (el._hsa = makeEl('path'));
      if (sel === '.ils-cursor') return el._cur || (el._cur = makeEl('div'));
      if (sel === '.ils-spotlight') return el._sp || (el._sp = makeEl('div'));
      if (sel === '.ils-spotlight-agent') return el._spa || (el._spa = makeEl('span'));
      if (sel === '.ils-spotlight-dur') return el._spd || (el._spd = makeEl('span'));
      if (sel === '.ils-spotlight-metrics') return el._spm || (el._spm = makeEl('div'));
      if (sel === '.ils-spotlight-title') return el._spt || (el._spt = makeEl('div'));
      if (sel === '.ils-activity-feed') return el._af || (el._af = makeEl('div'));
      return makeEl('div');
    }},
    querySelectorAll(sel) {{
      if (sel === '.ils-node') {{
        const roles = ['supervisor', 'scout', 'retrieval', 'reader', 'summarizer', 'fact_checker', 'writer'];
        return roles.map(r => {{ const n = makeEl('button'); n.dataset.role = r; return n; }});
      }}
      return [];
    }},
    set innerHTML(v) {{ el._html = String(v); }},
    get innerHTML() {{ return el._html; }},
    set textContent(v) {{ el._text = String(v); }},
    get textContent() {{ return el._text; }},
  }};
  return el;
}}
global.document = {{ createElement: makeEl }};

const run = {{
  id: 'run_multi_pdf_p1',
  status: 'completed',
  question: 'Compare Paper A and Paper B page 1',
  reasoning_trace: [
    {{
      agent: 'writer',
      action: 'citation_audit',
      citation_audit: {{
        references: [
          {{ ref_id: 1, page: 1, evidence_id: 'ev_a1', document_id: 'doc_a', doc_name: 'Paper A' }},
          {{ ref_id: 2, page: 1, evidence_id: 'ev_b1', document_id: 'doc_b', doc_name: 'Paper B' }}
        ]
      }}
    }}
  ],
  evidence_spans: [
    {{ id: 'ev_a1', page_no: 1, document_id: 'doc_a', doc_name: 'Paper A', quote: 'Alpha result is 91.2%.' }},
    {{ id: 'ev_b1', page_no: 1, document_id: 'doc_b', doc_name: 'Paper B', quote: 'Beta result is 84.5%.' }}
  ]
}};
const meta = {{ documents: [{{ id: 'doc_a', title: 'Paper A' }}, {{ id: 'doc_b', title: 'Paper B' }}] }};
const sb = mod.compileRunToStoryboard(run, meta);

const host = makeEl('div');
const stage = mod.createInlineLiveMotionStage(host, {{}});
stage.loadCompletedRun(run, meta);
const chipsHtml = host._stage._chips.innerHTML;

console.log(JSON.stringify({{
  pool: sb.evidencePool.map(e => ({{ docId: e.docId, page: e.page, quote: e.quote }})),
  chipsHtml,
}}));
""")
    pool = data["pool"]
    assert len(pool) == 2
    by_doc = {p["docId"]: p["quote"] for p in pool}
    assert "Alpha result" in by_doc["doc_a"]
    assert "Beta result" in by_doc["doc_b"]
    chips_html = data["chipsHtml"]
    assert chips_html.count("ils-ev-chip") == 2, f"Expected 2 distinct chips for 2 PDFs on page 1: {chips_html}"
    assert "Paper A" in chips_html and "Paper B" in chips_html


# ---------------------------------------------------------------------------
# 3. Multi-PDF Theatre switches to PDF B BEFORE highlighting (never onto A)
# ---------------------------------------------------------------------------
def test_03_multi_pdf_theatre_switches_doc_and_resolve_targets_dedups_by_doc():
    app_src = APP_JS.read_text(encoding="utf-8")
    assert "const dedupDoc = itemDocKey || normDocKey({ docId, docName })" in app_src
    assert "const key = `${dedupDoc}:${page}:${quote.slice(0, 64)}:${isFigure ? \"fig\" : \"txt\"}`;" in app_src

    data = _run_node(f"""
const mod = require({json.dumps(MOTION_JS)});

function makeEl(tag) {{
  const el = {{
    tagName: tag.toUpperCase(),
    dataset: {{}},
    style: {{ setProperty() {{}} }},
    children: [],
    parentNode: null,
    clientWidth: 480,
    clientHeight: 640,
    offsetTop: 0,
    offsetHeight: 600,
    scrollTop: 0,
    _classes: new Set(),
    classList: {{
      add(...c) {{ c.forEach(x => el._classes.add(x)); }},
      remove(...c) {{ c.forEach(x => el._classes.delete(x)); }},
      toggle(c, f) {{ if (f) el._classes.add(c); else el._classes.delete(c); }},
      contains(c) {{ return el._classes.has(c); }},
    }},
    setAttribute() {{}},
    getAttribute() {{ return null; }},
    addEventListener() {{}},
    appendChild(child) {{ child.parentNode = el; el.children.push(child); return child; }},
    append(...kids) {{ kids.forEach(k => el.appendChild(k)); }},
    getContext() {{ return {{ save() {{}}, restore() {{}}, clearRect() {{}}, scale() {{}}, setTransform() {{}} }}; }},
    remove() {{}},
    querySelector() {{ return null; }},
    querySelectorAll() {{ return []; }},
    set innerHTML(v) {{ el._html = String(v); el.children = []; }},
    get innerHTML() {{ return el._html || ''; }},
  }};
  return el;
}}

const pdfStack = makeEl('div');
const domById = {{
  agentTheatreView: makeEl('section'),
  theatrePdfStack: pdfStack,
  theatrePdfScroll: makeEl('div'),
  theatrePdfDocName: makeEl('span'),
  theatrePdfPageInd: makeEl('span'),
}};
global.document = {{
  getElementById: (id) => domById[id] || null,
  createElement: makeEl,
  createDocumentFragment: () => makeEl('frag'),
  querySelectorAll: () => [],
}};
global.performance = {{ now: () => Date.now() }};
global.window = {{ devicePixelRatio: 1 }};
global.requestAnimationFrame = (fn) => setTimeout(() => fn(Date.now()), 1);
global.cancelAnimationFrame = (id) => clearTimeout(id);

function makeFakePdf(docId) {{
  return {{
    _docId: docId,
    numPages: 3,
    async getPage() {{
      return {{
        getViewport: ({{ scale }}) => ({{ width: 480 * scale, height: 640 * scale, scale }}),
        render: () => ({{ promise: Promise.resolve() }}),
        getTextContent: async () => ({{ items: [] }}),
      }};
    }}
  }};
}}

const loadCalls = [];
const theatre = mod.createAgentTheatre({{
  loadPdfForRun: async (_run, _meta, preferredDocId) => {{
    loadCalls.push(preferredDocId || 'default');
    if (preferredDocId === 'doc_missing') return null;
    const id = preferredDocId || 'doc_a';
    return {{ pdfDoc: makeFakePdf(id), docId: id, docName: id === 'doc_b' ? 'Paper B' : 'Paper A' }};
  }},
  computeExactHighlightRects: () => ({{
    ribbons: [{{ left: 20, top: 40, width: 120, height: 14 }}],
    figureRect: null,
    clusterBounds: {{ left: 20, top: 40, width: 120, height: 14 }},
  }}),
}});

(async () => {{
  const run = {{ id: 'r_multi', status: 'completed', document_ids: ['doc_a', 'doc_b'], reasoning_trace: [] }};
  theatre.setVisible(true);
  theatre.openRun(run, {{ documents: [{{ id: 'doc_a', title: 'Paper A' }}, {{ id: 'doc_b', title: 'Paper B' }}] }});
  await new Promise(r => setTimeout(r, 40));
  const beforeDoc = theatre.getDebugState().mountedDocId;

  // Target belongs to doc_b with waitForScroll: false -> MUST still switch to doc_b!
  const recB = await theatre.extractAndSweepTarget({{
    agentKey: 'writer',
    target: {{ page: 1, docId: 'doc_b', quote: 'Beta result' }},
    waitForScroll: false,
    instant: true,
    clusterKey: 'c_b',
  }});
  const afterDocB = theatre.getDebugState().mountedDocId;

  // Target belongs to doc_missing -> MUST return null and NEVER highlight onto doc_b!
  const recMissing = await theatre.extractAndSweepTarget({{
    agentKey: 'writer',
    target: {{ page: 1, docId: 'doc_missing', quote: 'Ghost result' }},
    waitForScroll: false,
    instant: true,
    clusterKey: 'c_missing',
  }});

  console.log(JSON.stringify({{
    loadCalls,
    beforeDoc,
    afterDocB,
    paintedDocB: Boolean(recB && recB.docId === 'doc_b'),
    blockedMissing: recMissing === null,
  }}));
}})();
""")
    assert data["beforeDoc"] == "doc_a"
    assert data["afterDocB"] == "doc_b"
    assert data["paintedDocB"] is True
    assert data["blockedMissing"] is True
    assert "doc_b" in data["loadCalls"]


# ---------------------------------------------------------------------------
# 4 & 5. P2P accepted/executed draws P2P arc; rejected/offered does NOT,
#        and never taints later non-P2P Supervisor handoffs!
# ---------------------------------------------------------------------------
def test_04_and_05_p2p_arc_accuracy_and_no_contamination():
    data = _run_node(f"""
const mod = require({json.dumps(MOTION_JS)});

const sbAccepted = mod.compileRunToStoryboard({{
  id: 'run_p2p_ok',
  status: 'completed',
  reasoning_trace: [
    {{ agent: 'reader', action: 'peer_offer_sent', sender: 'reader', recipient: 'retrieval', detail: 'Need missing page 7' }},
    {{ agent: 'retrieval', action: 'peer_offer_accepted', sender: 'reader', recipient: 'retrieval', detail: 'Accepted page 7 fetch' }},
    {{ agent: 'retrieval', action: 'peer_handoff_executed', sender: 'reader', recipient: 'retrieval', detail: 'Delivered page 7' }},
    {{ agent: 'fact_checker', action: 'agent_handoff', sender: 'fact_checker', recipient: 'summarizer', message: 'revise_rejected_claims' }}
  ]
}});

const sbRejected = mod.compileRunToStoryboard({{
  id: 'run_p2p_rej',
  status: 'completed',
  reasoning_trace: [
    {{ agent: 'reader', action: 'peer_offer_sent', sender: 'reader', recipient: 'retrieval', detail: 'Offer page 9' }},
    {{ agent: 'retrieval', action: 'peer_offer_rejected', sender: 'reader', recipient: 'retrieval', detail: 'Budget exceeded' }},
    {{ agent: 'fact_checker', action: 'agent_handoff', sender: 'fact_checker', recipient: 'summarizer', message: 'revise_rejected_claims' }}
  ]
}});

console.log(JSON.stringify({{
  accSteps: sbAccepted.steps.map(s => ({{ action: s.action, isP2P: s.isP2P, from: s.handoffFromRole, to: s.handoffToRole, draw: s.handoff?.shouldDrawArc || false }})),
  rejSteps: sbRejected.steps.map(s => ({{ action: s.action, isP2P: s.isP2P, from: s.handoffFromRole, to: s.handoffToRole, draw: s.handoff?.shouldDrawArc || false }})),
}}));
""")
    # Accepted + Executed P2P: draws arc cleanly, and deduplicates paired accept+execute
    p2p_executed = [s for s in data["accSteps"] if s["isP2P"] and s["draw"]]
    assert len(p2p_executed) == 1, f"Expected exactly 1 deduplicated executed P2P arc: {data['accSteps']}"
    assert p2p_executed[0]["from"] == "reader"
    assert p2p_executed[0]["to"] == "retrieval"

    # Follow-up non-P2P Supervisor handoff in the SAME run MUST NOT have isP2P=True!
    non_p2p_handoff = [s for s in data["accSteps"] if s["action"] == "agent_handoff"]
    assert len(non_p2p_handoff) == 1
    assert non_p2p_handoff[0]["isP2P"] is False

    # Rejected / Offered P2P: MUST NEVER draw arc or set from/to!
    rej_p2p = [s for s in data["rejSteps"] if str(s["action"]).startswith("peer_")]
    assert len(rej_p2p) >= 1
    for s in rej_p2p:
        assert s["isP2P"] is False, f"Rejected/offered P2P must not mark isP2P=True: {s}"
        assert s["from"] is None and s["to"] is None
        assert s["draw"] is False
    # And subsequent non-P2P handoff in rejected run stays non-P2P
    rej_non_p2p = [s for s in data["rejSteps"] if s["action"] == "agent_handoff"]
    assert len(rej_non_p2p) == 1 and rej_non_p2p[0]["isP2P"] is False


# ---------------------------------------------------------------------------
# 6 & 7. Writer NEVER fake auto-verifies after 420ms; Fact-Checker verifies
#        truthfully by ID & isRunVerificationPositive handles 0/0 & INSUFFICIENT
# ---------------------------------------------------------------------------
def test_06_and_07_truthful_verification_and_no_writer_auto_verify():
    motion_src = Path(MOTION_JS).read_text(encoding="utf-8")
    # Ensure the old 420ms auto-verify hack in launchWriterTypewriter is completely gone
    assert "Math.round(420 / Math.max(0.5, state.speed))" not in motion_src

    data = _run_node(f"""
const mod = require({json.dumps(MOTION_JS)});

const vZeroZero = mod.isRunVerificationPositive({{ supportCount: 0, rejectCount: 0, verificationStatus: 'COMPLETED' }});
const vInsuff = mod.isRunVerificationPositive({{ supportCount: 2, rejectCount: 0, verificationStatus: 'INSUFFICIENT_EVIDENCE' }});
const vRejected = mod.isRunVerificationPositive({{ supportCount: 1, rejectCount: 1, verificationStatus: 'PARTIAL' }});
const vPositive = mod.isRunVerificationPositive({{ supportCount: 3, rejectCount: 0, verificationStatus: 'VERIFIED' }});

// Test 4-state evidence labeling from Fact-Checker verified_claims / rejected_claims
const sb = mod.compileRunToStoryboard({{
  id: 'run_4state',
  status: 'completed',
  verified_claims: [{{ id: 'c1', evidence_ids: ['ev_ok'] }}],
  rejected_claims: [{{ id: 'c2', evidence_ids: ['ev_bad'] }}],
  reasoning_trace: [
    {{
      agent: 'writer',
      action: 'citation_audit',
      citation_audit: {{
        references: [
          {{ ref_id: 1, page: 1, evidence_id: 'ev_ok', document_id: 'doc_1' }},
          {{ ref_id: 2, page: 2, evidence_id: 'ev_cited', document_id: 'doc_1' }},
          {{ ref_id: 3, page: 3, evidence_id: 'ev_bad', document_id: 'doc_1' }}
        ]
      }}
    }}
  ],
  evidence_spans: [
    {{ id: 'ev_ok', page_no: 1, document_id: 'doc_1', quote: 'Supported statement.' }},
    {{ id: 'ev_cited', page_no: 2, document_id: 'doc_1', quote: 'Cited but unverified statement.' }},
    {{ id: 'ev_bad', page_no: 3, document_id: 'doc_1', quote: 'Rejected contradicted statement.' }},
    {{ id: 'ev_raw', page_no: 4, document_id: 'doc_1', quote: 'Retrieved only statement.' }}
  ]
}});

const states = Object.fromEntries(sb.evidencePool.map(e => [e.evidenceId, e.verificationState]));
console.log(JSON.stringify({{ vZeroZero, vInsuff, vRejected, vPositive, states }}));
""")
    assert data["vZeroZero"] is False
    assert data["vInsuff"] is False
    assert data["vRejected"] is False
    assert data["vPositive"] is True
    assert data["states"]["ev_ok"] == "verified"
    assert data["states"]["ev_cited"] == "cited"
    assert data["states"]["ev_bad"] == "rejected"
    assert data["states"]["ev_raw"] == "retrieved"


# ---------------------------------------------------------------------------
# 8. Backend live_progress truthfulness: initial start, queued vs predicted,
#    and failed/cancelled sync
# ---------------------------------------------------------------------------
def test_08_backend_live_progress_initial_predicted_and_finalize(monkeypatch):
    # 8a. Initial live_progress starts cleanly at Supervisor with NO fake scout or page 1
    init_lp = _build_initial_live_progress("run_init", "Check initial", [{"id": "doc_1", "name": "Paper.pdf"}])
    assert init_lp["status"] == "processing"
    assert init_lp["active_roles"] == ["supervisor"]
    assert init_lp["next_active_roles"] == []
    assert init_lp["pages"] == []
    assert init_lp["targets"] == []
    assert init_lp["activity_source"] == "actual"

    # 8b. _infer_next_active_dispatch distinguishes queued vs predicted vs completed
    roles_q, _tasks_q, src_q = _infer_next_active_dispatch(
        "supervisor",
        {"pending_tasks": [{"agent_role": "reader", "task_id": "t1"}]},
        {},
        [],
    )
    assert roles_q == ["reader"] and src_q == "queued"

    roles_p, _tasks_p, src_p = _infer_next_active_dispatch("retrieval", {}, {}, [])
    assert roles_p == ["reader"] and src_p == "predicted"

    roles_c, _tasks_c, src_c = _infer_next_active_dispatch("writer", {}, {}, [])
    assert roles_c == [] and src_c == "completed"

    # 8c. _extract_step_handoff distinguishes executed P2P vs rejected P2P
    h_exec = _extract_step_handoff([
        {"action": "peer_handoff_executed", "sender": "reader", "recipient": "retrieval", "detail": "ok"}
    ])
    assert h_exec is not None and h_exec["is_p2p"] is True and h_exec["executed"] is True and h_exec["should_draw_arc"] is True

    h_rej = _extract_step_handoff([
        {"action": "peer_offer_rejected", "sender": "reader", "recipient": "retrieval", "detail": "no"}
    ])
    assert h_rej is not None and h_rej["executed"] is False and h_rej["should_draw_arc"] is False

    # 8d. ResearchRunService._finalize_live_progress syncs live_progress on failed & cancelled
    service = ResearchRunService()
    run_id = "run_finalize_test"
    service._record_live_progress(run_id, _build_initial_live_progress(run_id, "Fail test", []))

    service._finalize_live_progress(run_id, status="failed", error="Provider timeout", active_roles=[])
    lp_failed = service.get_live_progress(run_id)
    assert lp_failed is not None
    assert lp_failed["status"] == "failed"
    assert lp_failed["active_roles"] == []
    assert lp_failed["next_active_roles"] == []
    assert lp_failed["error"] == "Provider timeout"

    # Test cancel() also finalizes live_progress cleanly
    run_id_cancel = "run_cancel_test"
    service._record_live_progress(run_id_cancel, _build_initial_live_progress(run_id_cancel, "Cancel test", []))
    monkeypatch.setattr(db, "cancel_run", lambda rid: "cancelled" if rid == run_id_cancel else None)
    status = asyncio.run(service.cancel(run_id_cancel))
    assert status == "cancelled"
    lp_cancelled = service.get_live_progress(run_id_cancel)
    assert lp_cancelled is not None
    assert lp_cancelled["status"] == "cancelled"
    assert lp_cancelled["active_roles"] == []
    assert lp_cancelled["next_active_roles"] == []


# ---------------------------------------------------------------------------
# 9. Lazy-load Theatre: 0 loadPdfForRun calls while hidden; mounts on visible
# ---------------------------------------------------------------------------
def test_09_theatre_lazy_loads_only_when_visible():
    data = _run_node(f"""
const mod = require({json.dumps(MOTION_JS)});

function makeEl(tag) {{
  const el = {{
    tagName: tag.toUpperCase(),
    dataset: {{}},
    style: {{ setProperty() {{}} }},
    children: [],
    _classes: new Set(),
    classList: {{
      add(...c) {{ c.forEach(x => el._classes.add(x)); }},
      remove(...c) {{ c.forEach(x => el._classes.delete(x)); }},
      toggle(c, f) {{ if (f) el._classes.add(c); else el._classes.delete(c); }},
      contains(c) {{ return el._classes.has(c); }},
    }},
    setAttribute() {{}},
    addEventListener() {{}},
    appendChild(c) {{ el.children.push(c); return c; }},
    append(...k) {{ k.forEach(c => el.children.push(c)); }},
    querySelector() {{ return null; }},
    querySelectorAll() {{ return []; }},
  }};
  return el;
}}

const domById = {{
  agentTheatreView: makeEl('section'),
  theatrePdfStack: makeEl('div'),
  theatrePdfScroll: makeEl('div'),
  theatreWaitingBanner: makeEl('div'),
}};
global.document = {{
  getElementById: (id) => domById[id] || null,
  createElement: makeEl,
  createDocumentFragment: () => makeEl('frag'),
  querySelectorAll: () => [],
}};
global.performance = {{ now: () => Date.now() }};
global.window = {{ devicePixelRatio: 1 }};
global.requestAnimationFrame = (fn) => setTimeout(() => fn(Date.now()), 1);
global.cancelAnimationFrame = (id) => clearTimeout(id);

let pdfLoadCount = 0;
const theatre = mod.createAgentTheatre({{
  loadPdfForRun: async () => {{
    pdfLoadCount += 1;
    return {{
      docId: 'doc_1',
      docName: 'Paper.pdf',
      pdfDoc: {{
        numPages: 2,
        getPage: async () => ({{
          getViewport: ({{ scale }}) => ({{ width: 400 * scale, height: 600 * scale, scale }}),
          render: () => ({{ promise: Promise.resolve() }}),
          getTextContent: async () => ({{ items: [] }}),
        }}),
      }},
    }};
  }},
}});

(async () => {{
  const liveRun = {{
    id: 'run_lazy_1',
    status: 'processing',
    question: 'Lazy load test',
    live_progress: {{
      status: 'processing',
      events: [{{ step: 1, node: 'retrieval', role: 'retrieval', pages: [1], targets: [] }}],
      next_active_roles: ['reader'],
      next_activity_source: 'queued',
      pages: [1],
    }},
  }};

  // Theatre is hidden (isVisible === false) -> MUST NOT call loadPdfForRun!
  theatre.onLiveRunStart(liveRun, {{}});
  await theatre.onLiveRunUpdate(liveRun, {{}});
  await new Promise(r => setTimeout(r, 25));
  const loadsWhileHidden = pdfLoadCount;

  // User switches to Theatre tab -> NOW loads PDF lazily!
  theatre.setVisible(true);
  await new Promise(r => setTimeout(r, 40));
  const loadsAfterVisible = pdfLoadCount;

  // Switching away pauses cleanly without error
  theatre.setVisible(false);

  console.log(JSON.stringify({{ loadsWhileHidden, loadsAfterVisible }}));
}})();
""")
    assert data["loadsWhileHidden"] == 0, f"Theatre eagerly loaded PDF while hidden: {data}"
    assert data["loadsAfterVisible"] == 1, f"Theatre failed to lazy-load PDF when opened: {data}"


# ---------------------------------------------------------------------------
# 10. prefers-reduced-motion + 6 separate specialist agents (including Scout)
#     + 4-panel UI controls in index.html
# ---------------------------------------------------------------------------
def test_10_reduced_motion_six_separate_agents_and_ui_hooks():
    css = MOTION_CSS.read_text(encoding="utf-8")
    assert "@media (prefers-reduced-motion: reduce)" in css
    reduced_section = css.split("@media (prefers-reduced-motion: reduce)", 1)[1]
    assert "animation: none !important;" in reduced_section
    assert ".ils-node.is-pulsing .ils-node-ring" in reduced_section
    assert ".pdf-live-scanbeam" in reduced_section
    assert ".ils-handoff-svg-arc.is-visible" in reduced_section

    html = INDEX_HTML.read_text(encoding="utf-8")
    assert 'id="amsKpiStrip"' in html
    assert 'id="theatrePdfDocSelect"' in html
    assert 'id="theatreCiteFilterBar"' in html

    # Verify InlineLiveMotionStage renders Scout as a separate 7th node (NOT collapsed into retrieval!)
    data = _run_node(f"""
const mod = require({json.dumps(MOTION_JS)});
let capturedHtml = '';
const host = {{
  set innerHTML(v) {{ capturedHtml = String(v); }},
  get innerHTML() {{ return capturedHtml; }},
  closest() {{ return null; }},
  querySelector() {{
    return {{
      dataset: {{}},
      style: {{ setProperty() {{}} }},
      classList: {{ add() {{}}, remove() {{}}, toggle() {{}} }},
      setAttribute() {{}},
      addEventListener() {{}},
      querySelector() {{
        return {{
          dataset: {{}},
          style: {{ setProperty() {{}} }},
          classList: {{ add() {{}}, remove() {{}}, toggle() {{}} }},
          setAttribute() {{}},
          addEventListener() {{}},
          querySelectorAll: () => [],
        }};
      }},
      querySelectorAll() {{ return []; }},
    }};
  }},
}};
global.document = {{ createElement: () => ({{}}) }};
mod.createInlineLiveMotionStage(host, {{}});
const roles = Array.from(capturedHtml.matchAll(/data-role="([^"]+)"/g)).map(m => m[1]);
console.log(JSON.stringify({{ roles }}));
""")
    assert data["roles"] == [
        "supervisor",
        "scout",
        "retrieval",
        "reader",
        "summarizer",
        "fact_checker",
        "writer",
    ], f"Expected Hub + 6 separate specialist agents including scout, got: {data['roles']}"


# ---------------------------------------------------------------------------
# 11. PR 0 Contract, TaskScheduler/AgentTaskExecutor real-time lifecycle,
#     per-claim mixed verdicts, out-of-order/dedup normalizer, & renderContext
# ---------------------------------------------------------------------------
def test_11_pr0_lifecycle_per_claim_verdicts_and_theatre_render_context():
    # 11a. Real-time parallel task_created -> task_started -> task_completed via AgentTaskExecutor
    service = ResearchRunService()
    run_id = "run_pr0_parallel"
    service._record_live_progress(run_id, _build_initial_live_progress(run_id, "Parallel lifecycle", []))
    captured_live: list[dict] = []

    def _runner_retrieval(task_state):
        import time as _t
        _t.sleep(0.03)
        return {"retrieved_docs": [{"page_no": 2, "doc_id": "doc_a", "text": "Evidence A"}]}

    def _runner_reader(task_state):
        import time as _t
        _t.sleep(0.03)
        return {"source_units": [{"id": "su_b", "page_no": 4, "doc_id": "doc_b", "text": "Evidence B"}]}

    executor = AgentTaskExecutor(
        {"retrieval": _runner_retrieval, "reader": _runner_reader},
        max_concurrency=2,
    )
    tasks = [
        AgentTask(task_id="t_ret_1", role="retrieval", objective="Search A", run_id=run_id, parent_task_id="t_root", metadata={"target_doc_id": "doc_a.pdf"}),
        AgentTask(task_id="t_read_2", role="reader", objective="Read B", run_id=run_id, parent_task_id="t_root", metadata={"target_doc_id": "doc_b.pdf"}),
    ]

    with bind_motion_event_emitter(run_id, lambda ev: (captured_live.append(ev), service._on_live_motion_event(run_id, ev))):
        batch = executor.execute_tasks(tasks, {"run_id": run_id, "query": "Compare A & B"})

    event_types_by_task: dict[str, list[str]] = {}
    for ev in captured_live:
        tid = ev.get("task_id")
        if tid:
            event_types_by_task.setdefault(tid, []).append(ev["event_type"])
    assert event_types_by_task["t_ret_1"] == ["task_created", "task_started", "task_completed"]
    assert event_types_by_task["t_read_2"] == ["task_created", "task_started", "task_completed"]
    assert all(ev["parent_task_id"] == "t_root" for ev in captured_live if ev.get("task_id"))
    completed_evs = [ev for ev in captured_live if ev["event_type"] == "task_completed"]
    assert all(ev["started_at"] and ev["finished_at"] and ev["duration_ms"] is not None for ev in completed_evs)
    assert len(batch.lifecycle_events) == 6
    lp = service.get_live_progress(run_id)
    assert lp is not None and len(lp.get("motion_events") or []) >= 6

    # 11b. Per-claim mixed verdicts (E1 -> SUPPORT, E2 -> CONTRADICT on same Claim C1)
    claim_vers = build_claim_verifications(
        verified_claims=[
            {
                "claim_id": "claim_01",
                "claim_text": "Model X reaches 92% accuracy.",
                "evidence_results": [
                    {"evidence_id": "ev_01", "verdict": "SUPPORT", "rationale": "Matches Table 2"},
                    {"evidence_id": "ev_02", "verdict": "CONTRADICT", "rationale": "Appendix reports 81%"},
                ],
            }
        ]
    )
    verdict_map = resolve_evidence_verdict_map(claim_vers)
    assert verdict_map["ev_01"]["verification_state"] == "verified"
    assert verdict_map["ev_01"]["rationale"] == "Matches Table 2"
    assert verdict_map["ev_02"]["verification_state"] == "rejected"
    assert verdict_map["ev_02"]["rationale"] == "Appendix reports 81%"

    # 11c. Frontend MotionEventNormalizer: out-of-order sorting, duplicate event_id dedup,
    #      and Theatre ingestLiveEvents + renderContext late-PDF rejection
    data = _run_node(f"""
const mod = require({json.dumps(MOTION_JS)});

// Out-of-order + duplicate event_id normalization
const norm = mod.normalizeMotionEvents({{
  id: 'run_norm',
  status: 'processing',
  motion_events: [
    {{ event_id: 'evt_3', sequence: 3, task_id: 't2', parent_task_id: 't1', role: 'reader', event_type: 'task_completed', status: 'completed', started_at: '2026-12-06T10:00:01Z', finished_at: '2026-12-06T10:00:02Z', duration_ms: 1000 }},
    {{ event_id: 'evt_1', sequence: 1, task_id: 't1', parent_task_id: null, role: 'retrieval', event_type: 'task_started', status: 'running', started_at: '2026-12-06T10:00:00Z' }},
    {{ event_id: 'evt_2', sequence: 2, task_id: 't2', parent_task_id: 't1', role: 'reader', event_type: 'task_started', status: 'running', started_at: '2026-12-06T10:00:01Z' }},
    {{ event_id: 'evt_2', sequence: 2, task_id: 't2', parent_task_id: 't1', role: 'reader', event_type: 'task_started', status: 'running', started_at: '2026-12-06T10:00:01Z' }}
  ]
}});

// Theatre renderContext stale async PDF switch test + headless ingestLiveEvents accumulation
function makeEl(tag) {{
  const el = {{
    tagName: tag.toUpperCase(),
    dataset: {{}},
    style: {{ setProperty() {{}} }},
    children: [],
    parentNode: null,
    clientWidth: 480,
    clientHeight: 640,
    offsetTop: 0,
    offsetHeight: 600,
    scrollTop: 0,
    _classes: new Set(),
    classList: {{
      add(...c) {{ c.forEach(x => el._classes.add(x)); }},
      remove(...c) {{ c.forEach(x => el._classes.delete(x)); }},
      toggle(c, f) {{ if (f) el._classes.add(c); else el._classes.delete(c); }},
      contains(c) {{ return el._classes.has(c); }},
    }},
    setAttribute() {{}},
    addEventListener() {{}},
    appendChild(child) {{ child.parentNode = el; el.children.push(child); return child; }},
    append(...kids) {{ kids.forEach(k => el.appendChild(k)); }},
    getContext() {{ return {{ save() {{}}, restore() {{}}, clearRect() {{}}, scale() {{}}, setTransform() {{}} }}; }},
    remove() {{}},
    querySelector() {{ return null; }},
    querySelectorAll() {{ return []; }},
  }};
  return el;
}}
const domById = {{
  agentTheatreView: makeEl('section'),
  theatrePdfStack: makeEl('div'),
  theatrePdfScroll: makeEl('div'),
  theatrePdfDocName: makeEl('span'),
}};
global.document = {{
  getElementById: (id) => domById[id] || null,
  createElement: makeEl,
  createDocumentFragment: () => makeEl('frag'),
  querySelectorAll: () => [],
}};
global.performance = {{ now: () => Date.now() }};
global.window = {{ devicePixelRatio: 1 }};
global.requestAnimationFrame = (fn) => setTimeout(() => fn(Date.now()), 1);
global.cancelAnimationFrame = (id) => clearTimeout(id);

function makeFakePdf(docId) {{
  return {{
    _docId: docId,
    numPages: 3,
    async getPage() {{
      return {{
        getViewport: ({{ scale }}) => ({{ width: 480 * scale, height: 640 * scale, scale }}),
        render: () => ({{ promise: Promise.resolve() }}),
        getTextContent: async () => ({{ items: [] }}),
      }};
    }},
  }};
}}

let resolveSlowA = null;
const theatre = mod.createAgentTheatre({{
  loadPdfForRun: async (_run, _meta, preferredDocId) => {{
    if (preferredDocId === 'doc_slow_a') {{
      return await new Promise(r => {{ resolveSlowA = () => r({{ pdfDoc: makeFakePdf('doc_slow_a'), docId: 'doc_slow_a', docName: 'Slow A' }}); }});
    }}
    const id = preferredDocId || 'doc_init';
    return {{ pdfDoc: makeFakePdf(id), docId: id, docName: id }};
  }},
  computeExactHighlightRects: () => ({{
    ribbons: [{{ left: 10, top: 20, width: 100, height: 14 }}],
    figureRect: null,
    clusterBounds: {{ left: 10, top: 20, width: 100, height: 14 }},
  }}),
}});

(async () => {{
  // Hidden ingestion across 2 polls keeps BOTH events even if poll 2 drops event 1
  theatre.onLiveRunStart({{ id: 'r_buf', status: 'processing' }}, {{}});
  await theatre.onLiveRunUpdate({{ id: 'r_buf', status: 'processing', live_progress: {{ events: [{{ event_id: 'e1', sequence: 1, role: 'retrieval' }}] }} }}, {{}});
  await theatre.onLiveRunUpdate({{ id: 'r_buf', status: 'processing', live_progress: {{ events: [{{ event_id: 'e2', sequence: 2, role: 'reader' }}] }} }}, {{}});
  const ingestedWhileHidden = theatre.getDebugState().ingestedEventCount;

  // Now test rapid PDF switch: doc_slow_a starts, doc_fast_b finishes first, then doc_slow_a resolves LATE -> MUST be rejected!
  theatre.setVisible(true);
  theatre.openRun({{ id: 'r_race', status: 'completed', document_ids: ['doc_init', 'doc_slow_a', 'doc_fast_b'] }}, {{}});
  await new Promise(r => setTimeout(r, 30));

  const pSlowA = theatre.extractAndSweepTarget({{
    agentKey: 'writer',
    target: {{ page: 1, docId: 'doc_slow_a', quote: 'Slow A quote' }},
    instant: true,
    clusterKey: 'c_slow_a',
  }});
  await new Promise(r => setTimeout(r, 10));
  const recFastB = await theatre.extractAndSweepTarget({{
    agentKey: 'writer',
    target: {{ page: 2, docId: 'doc_fast_b', quote: 'Fast B quote' }},
    instant: true,
    clusterKey: 'c_fast_b',
  }});
  if (resolveSlowA) resolveSlowA();
  const recSlowA = await pSlowA;
  const finalMountedDoc = theatre.getDebugState().mountedDocId;

  console.log(JSON.stringify({{
    normSeqs: norm.map(e => e.sequence),
    normIds: norm.map(e => e.event_id),
    normParent: norm[1]?.parent_task_id || null,
    normDurMs: norm[2]?.duration_ms ?? null,
    ingestedWhileHidden,
    recFastBDoc: recFastB?.docId || null,
    recSlowARejected: recSlowA === null,
    finalMountedDoc,
  }}));
}})();
""")
    assert data["normSeqs"] == [1, 2, 3]
    assert data["normIds"] == ["evt_1", "evt_2", "evt_3"]
    assert data["normParent"] == "t1"
    assert data["normDurMs"] == 1000
    assert data["ingestedWhileHidden"] == 2
    assert data["recFastBDoc"] == "doc_fast_b"
    assert data["recSlowARejected"] is True
    assert data["finalMountedDoc"] == "doc_fast_b"
